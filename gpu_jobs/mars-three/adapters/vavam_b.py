"""VaVAM-B (Bartoccioni et al., arXiv:2502.15672), Video Action Model for Autonomous Driving.

Official code: valeoai/VideoActionModel (MIT) @738050ec7000fc23b7af0c3ca14693d75abb056e.
Official weights: GitHub release v1.0.0:
  - VQ_ds16_16384_llamagen_encoder.jit (118 MB TorchScript image tokenizer)
  - VAM_width_1024_pretrained_139k.pt (1.75 GB, VaVAM-B: 318M video backbone + 38M action expert)

Official inference path (inference/runner.py:VAMRunner) -> this adapter:
  image    single nuScenes CAM_FRONT (rendered at 512x288 matching NeuroNCAPTransform 900x1600 / 3.125),
           normalized to [-1, 1], tokenized by VQ_ds16_16384_llamagen_encoder.jit into discrete visual tokens.
           Maintains a rolling buffer of up to 8 frames at 2 Hz (cleared on reset()).
  command  high-level command: 0 = RIGHT, 1 = LEFT, 2 = STRAIGHT (mapped from NAVSIM 4-hot [L, S, R, U]).
  output   6 [x_forward, y_left] waypoints at 2 Hz (3.0 s horizon) in the ego frame, converted to Plan via
           derive_heading().

Deviations from upstream (none changes a weight):
  1. Uses FP16 autocast on CUDA (FP32 on CPU) instead of the example's BF16 autocast, so it runs natively on
     a 16 GB T4 (~2.5-3.5 GB VRAM) with PyTorch SDPA (no FlashAttention).
  2. Stubs unused GUI/plotting modules (matplotlib, tkinter) if imported transitively by vam.utils.
  3. Isolated deps in cache/pydeps/vavam_b (never touches torch, torchvision, or numpy).
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import types
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("vavam_b")
TARGET_HW = (288, 512)
NUM_FUTURE = 6
MAX_CONTEXT_FRAMES = 8

VAVAM_DEPS = (
    "mup==1.0.0",
    "einops==0.8.0",
    "omegaconf==2.3.0",
    "antlr4-python3-runtime==4.9.3",
    "hydra-core==1.3.2",
    "tqdm==4.67.1",
    "pyyaml==6.0.2",
    "packaging==24.2",
)
DEPS_MARKER = ".deps_v1_vavam"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *VAVAM_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def _stub_unused_modules() -> None:
    """Avoid importing Lightning / matplotlib (and tkinter) pulled in by package __init__ files."""
    if "lightning_utilities" not in sys.modules:
        lu = types.ModuleType("lightning_utilities")
        lu_core = types.ModuleType("lightning_utilities.core")
        lu_rz = types.ModuleType("lightning_utilities.core.rank_zero")

        def rank_zero_only(fn):
            return fn

        rank_zero_only.rank = 0
        lu_rz.rank_zero_only = rank_zero_only
        lu_rz.rank_prefixed_message = lambda msg, rank=0: msg
        sys.modules["lightning_utilities"] = lu
        sys.modules["lightning_utilities.core"] = lu_core
        sys.modules["lightning_utilities.core.rank_zero"] = lu_rz


    if "matplotlib" not in sys.modules:
        mpl = types.ModuleType("matplotlib")
        plt = types.ModuleType("matplotlib.pyplot")
        fig = types.ModuleType("matplotlib.figure")
        mpl.pyplot = plt
        mpl.figure = fig
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = plt
        sys.modules["matplotlib.figure"] = fig


def _namespace_pkg(name: str, path: Path) -> None:
    """Register a package without executing its __init__.py (those import Lightning)."""
    if name in sys.modules and getattr(sys.modules[name], "__path__", None):
        return
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    sys.modules[name] = mod


def command_to_vam(command: list[float] | tuple[float, ...]) -> int:
    """Map NAVSIM 4-hot [left, straight, right, unknown] -> VaVAM Command (0=RIGHT, 1=LEFT, 2=STRAIGHT)."""
    if not command:
        return 2
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: 1, 1: 2, 2: 0, 3: 2}.get(idx, 2)


def preprocess_front_image(img: np.ndarray) -> torch.Tensor:
    """Match NeuroNCAPTransform: RGB uint8 -> (3, 288, 512) float32 in [-1, 1]."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"vavam_b: expected (H, W, 3) RGB for cam_f0, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0)  # (1, 3, H, W)
    if t.shape[-2:] != TARGET_HW:
        t = F.interpolate(t, size=TARGET_HW, mode="bilinear", align_corners=False, antialias=True)
    t = (t.squeeze(0) / 255.0) * 2.0 - 1.0  # [-1, 1]
    return t.contiguous()


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("vavam_b: expected at least one frame")
    last = frames[-1]
    if "cam_f0" not in last:
        raise ValueError("vavam_b: missing cam_f0 in frames[-1]")
    return {
        "frame_tensor": preprocess_front_image(last["cam_f0"]),  # (3, 288, 512) float32 in [-1, 1]
        "command_id": command_to_vam(ego.get("command", [0.0, 1.0, 0.0, 0.0])),
    }


def load_models(repo_dir: Path, ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    _stub_unused_modules()
    repo_str = str(repo_dir)
    if repo_str not in sys.path:
        sys.path.append(repo_str)  # append, NEVER insert ahead of our mars-three dir

    import mup
    _namespace_pkg("vam", repo_dir / "vam")
    _namespace_pkg("vam.action_expert", repo_dir / "vam" / "action_expert")
    _namespace_pkg("vam.video_pretraining", repo_dir / "vam" / "video_pretraining")
    _namespace_pkg("vam.utils", repo_dir / "vam" / "utils")
    import importlib
    _ranked = importlib.import_module("vam.utils.cmd_line_logging")
    sys.modules["vam.utils"].RankedLogger = _ranked.RankedLogger
    _gpt = importlib.import_module("vam.video_pretraining.mup_gpt2")
    sys.modules["vam.video_pretraining"].MupGPT2 = _gpt.MupGPT2
    from vam.action_expert.video_action_model import VideoActionModelInference

    tok_path = ckpt_root / "VQ_ds16_16384_llamagen_encoder.jit"
    vam_path = ckpt_root / "VAM_width_1024_pretrained_139k.pt"

    image_tokenizer = torch.jit.load(str(tok_path), map_location=device)
    image_tokenizer.eval()

    ckpt = torch.load(str(vam_path), map_location="cpu", weights_only=False)
    config = ckpt["hyper_parameters"]["vam_conf"].copy()
    config.pop("_target_", None)
    config.pop("_recursive_", None)
    config.gpt_checkpoint_path = None
    config.action_checkpoint_path = None
    config.gpt_mup_base_shapes = None
    config.action_mup_base_shapes = None

    vam = VideoActionModelInference(**config)
    state_dict = OrderedDict((k.replace("vam.", "", 1) if k.startswith("vam.") else k, v)
                             for k, v in ckpt["state_dict"].items())
    vam.load_state_dict(state_dict, strict=True)
    mup.set_base_shapes(vam.gpt, ckpt["gpt_mup_base_shapes"], rescale_params=False)
    # Upstream checkpoint key has a double 's' typo ('action_mup_base_shapess')
    act_shapes = ckpt.get("action_mup_base_shapess", ckpt.get("action_mup_base_shapes"))
    mup.set_base_shapes(vam.action_expert, act_shapes, rescale_params=False)
    vam.requires_grad_(False)
    vam.eval()
    vam.to(device)
    del ckpt
    gc.collect()

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    n_params = sum(p.numel() for p in vam.parameters())
    info = {
        "model": "VaVAM-B (width 1024 GPT2 + flow-matching ActionExpert + LlamaGen VQ-ds16)",
        "checkpoint": str(vam_path),
        "tokenizer": str(tok_path),
        "params": n_params,
        "context_length": int(vam.context_length),
        "device": device,
        "dtype": str(dtype),
    }
    return {
        "image_tokenizer": image_tokenizer,
        "vam": vam,
        "device": device,
        "dtype": dtype,
        "context_length": int(vam.context_length),
        "prev_frames": None,
        "step_idx": 0,
    }, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    device = bundle["device"]
    dtype = bundle["dtype"]
    max_t = int(bundle.get("context_length", MAX_CONTEXT_FRAMES))
    cur = inputs["frame_tensor"].unsqueeze(0)  # (1, 3, 288, 512)
    prev = bundle.get("prev_frames")
    if prev is None:
        buf = cur
    else:
        buf = torch.cat([prev, cur], dim=0)[-max_t:]
    bundle["prev_frames"] = buf

    cmd_id = int(inputs["command_id"])
    cmd_tensor = torch.tensor([[cmd_id]], dtype=torch.long, device=device)
    step_idx = int(bundle.get("step_idx", 0))
    bundle["step_idx"] = step_idx + 1

    with torch.no_grad():
        tokens = bundle["image_tokenizer"](buf.to(device))  # (T, H_tok, W_tok)
        visual_tokens = tokens.unsqueeze(0).long()  # (1, T, H_tok, W_tok)
        torch.manual_seed(step_idx)
        if str(device).startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                traj = bundle["vam"](visual_tokens, cmd_tensor, torch.float16)
        else:
            traj = bundle["vam"](visual_tokens, cmd_tensor, torch.float32)

    xy = traj.detach().float().cpu().reshape(NUM_FUTURE, 2)
    return xy, {"command_id": cmd_id, "context_frames": int(buf.shape[0])}


class VavamBAdapter(Adapter):
    rover = "vavam_b"

    def setup(self) -> None:
        ensure_deps(Path(os.environ.get("VAVAM_B_DEPS", str(self.cache / "pydeps" / self.rover))))
        provenance.ensure_repo(self.cache / "repos" / "VideoActionModel", SPEC.repo, SPEC.repo_sha)
        if not os.environ.get("VAVAM_B_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo_dir = self.cache / "repos" / "VideoActionModel"
        ckpt_root = Path(os.environ.get("VAVAM_B_CKPT", str(self.cache / "weights" / "vavam_b")))
        deps_dir = Path(os.environ.get("VAVAM_B_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(repo_dir, ckpt_root, deps_dir, device=self.device)

    def reset(self) -> None:
        if isinstance(self.model, dict):
            self.model["prev_frames"] = None
            self.model["step_idx"] = 0

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        xy = np.asarray(raw.detach().cpu(), dtype=np.float64).reshape(NUM_FUTURE, 2).tolist()
        poses = plan_mod.derive_heading(xy)
        traj = torch.tensor([poses], dtype=torch.float32)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        img = np.zeros((288, 512, 3), dtype=np.uint8)
        img[:130] = [180, 200, 220]
        img[130:] = [90, 85, 80]
        img[130:, 200:312] = [60, 60, 65]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [8.0, 0.0], "acceleration": [0.0, 0.0]}
        self.open()
        p, extra, _rec = self.step([{"cam_f0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 1x 512x288 CAM_FRONT, straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(VavamBAdapter)
