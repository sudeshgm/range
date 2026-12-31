"""Latent-WAM (arXiv:2603.24581), Latent World Action Modeling for End-to-End Autonomous Driving.

Official code: yukki555/Latent-WAM (Apache-2.0) @504508a73e92f846a099fae11bcfd97d41278d55.
Official weights: ModelScope Jinhsi555/Latent-WAM (config.json + model.safetensors, 402 MB).

Official NAVSIM inference path (navsim/agents/latent_wam/{agent,features,preprocessing,model}.py) -> this adapter:
  images   3 front NAVSIM cameras (cam_l0, cam_f0, cam_r0) at current frame only; bicubic resize to (256, 455),
           center crop to (224, 448), ImageNet normalization.
  ego      8-D vector [driving_command (4), ego_velocity (2), ego_acceleration (2)] at current frame.
  model    DINOv2-Base with 16 scene queries/view + 4-layer Transformer trajectory decoder (4 command modes).
  output   8 [x, y, heading] poses at 2 Hz (4.0 s horizon) in the NAVSIM ego frame (+x forward, +y left).

Deviations from upstream (none changes a weight):
  1. Instantiates Dinov2Model directly from Dinov2Config (facebook/dinov2-base architecture) before loading
     model.safetensors strictly (n/n tensors matched), avoiding an extra HF download of base DINOv2 weights
     and avoiding pytorch_lightning / nuplan imports at inference.
  2. Runs in FP16 autocast on CUDA (FP32 on CPU); no BF16, no FlashAttention.
  3. Isolated deps in cache/pydeps/latent_wam (never touches torch or numpy).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("latent_wam")
CAMERA_NAMES = ("cam_l0", "cam_f0", "cam_r0")
DINO_RESIZE_SIZE = (256, 455)
DINO_CROP_SIZE = (224, 448)

LATENT_WAM_DEPS = (
    "transformers==4.57.1",
    "tokenizers==0.22.1",
    "huggingface-hub==0.35.3",
    "safetensors==0.5.3",
    "packaging==24.2",
    "pyyaml==6.0.2",
    "requests==2.32.3",
    "urllib3==2.3.0",
    "charset-normalizer==3.4.1",
    "idna==3.10",
    "certifi==2025.1.31",
    "tqdm==4.67.1",
    "regex==2024.11.6",
    "filelock==3.16.1",
)
DEPS_MARKER = ".deps_v1_tf4571"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *LATENT_WAM_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def preprocess_camera_images(
    images: torch.Tensor,
    resize_size: tuple[int, int] = DINO_RESIZE_SIZE,
    crop_size: tuple[int, int] = DINO_CROP_SIZE,
) -> torch.Tensor:
    """Exact match to navsim/agents/latent_wam/preprocessing.py:preprocess_camera_images."""
    if images.dtype != torch.uint8 or images.ndim < 3 or images.shape[-1] != 3:
        raise ValueError("latent_wam: camera images must be channel-last uint8 tensors")
    rh, rw = resize_size
    ch, cw = crop_size
    lead = images.shape[:-3]
    flat = images.reshape(-1, *images.shape[-3:]).permute(0, 3, 1, 2).float()
    resized = F.interpolate(flat, size=resize_size, mode="bicubic", align_corners=False, antialias=True)
    top = (rh - ch) // 2
    left = (rw - cw) // 2
    cropped = resized[:, :, top : top + ch, left : left + cw]
    result = cropped.round().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    return result.reshape(*lead, ch, cw, 3).contiguous()


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("latent_wam: expected at least one frame")
    last = frames[-1]
    imgs = []
    for key in CAMERA_NAMES:
        if key not in last:
            raise ValueError(f"latent_wam: missing {key} in frames[-1]")
        arr = np.asarray(last[key])
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"latent_wam: expected (H, W, 3) RGB for {key}, got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        imgs.append(arr)
    stacked = torch.from_numpy(np.stack(imgs, axis=0))  # (3, H, W, 3) uint8
    cropped = preprocess_camera_images(stacked)  # (3, 224, 448, 3) uint8

    cmd = [float(x) for x in ego.get("command", [0.0, 1.0, 0.0, 0.0])][:4]
    if len(cmd) < 4:
        cmd = cmd + [0.0] * (4 - len(cmd))
    vel = [float(x) for x in ego.get("velocity", [0.0, 0.0])][:2]
    acc = [float(x) for x in ego.get("acceleration", [0.0, 0.0])][:2]
    ego_status = torch.tensor(cmd + vel + acc, dtype=torch.float32)  # (8,)
    return {"images": cropped, "ego_status": ego_status}


def _import_latent_wam_modules(repo_dir: Path):
    """Load navsim.agents.latent_wam.{config,model} without putting repo_dir ahead of ours on sys.path."""
    pkg_root = repo_dir / "navsim" / "agents" / "latent_wam"
    # Register minimal namespace packages for navsim.agents.latent_wam without importing navsim/__init__.py
    for pkg_name, pkg_path in (
        ("navsim", repo_dir / "navsim"),
        ("navsim.agents", repo_dir / "navsim" / "agents"),
        ("navsim.agents.latent_wam", pkg_root),
        ("navsim.agents.latent_wam.modules", pkg_root / "modules"),
    ):
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = m

    def _load(mod_name: str, file_path: Path):
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load("navsim.agents.latent_wam.config", pkg_root / "config.py")
    _load("navsim.agents.latent_wam.outputs", pkg_root / "outputs.py")
    _load("navsim.agents.latent_wam.preprocessing", pkg_root / "preprocessing.py")
    _load("navsim.agents.latent_wam.schema", pkg_root / "schema.py")
    _load("navsim.agents.latent_wam.modules.rope", pkg_root / "modules" / "rope.py")
    _load("navsim.agents.latent_wam.modules.temporal_world_model", pkg_root / "modules" / "temporal_world_model.py")
    model_mod = _load("navsim.agents.latent_wam.model", pkg_root / "model.py")
    return cfg_mod, model_mod



def _fix_state_index(model_mod) -> None:
    """navsim StateSE2Index exposes HEADING via @classmethod @property.

    That returns the integer member on Python 3.10 (the GCP image). On Python 3.13 it
    returns the bound method, and indexing the pose tensor fails. Bind the integer.
    """
    idx = model_mod.StateSE2Index
    if not isinstance(idx.HEADING, int):
        idx.HEADING = idx._HEADING
        idx.X = idx._X
        idx.Y = idx._Y


def load_models(repo_dir: Path, ckpt_root: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    from safetensors.torch import load_file
    from transformers import AutoModel, Dinov2Config, Dinov2Model

    cfg_mod, model_mod = _import_latent_wam_modules(repo_dir)
    _fix_state_index(model_mod)
    cfg_path = ckpt_root / "config.json"
    cfg_dict = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    # Released ModelScope config.json carries data.schema_version, which this code revision's
    # DataConfig does not declare. It is metadata only and does not change the architecture.
    if isinstance(cfg_dict.get("data"), dict):
        cfg_dict["data"] = {k: v for k, v in cfg_dict["data"].items() if k != "schema_version"}
    cfg = cfg_mod.LatentWAMConfig.from_dict(cfg_dict)

    # Instantiate DINOv2-Base from config without hitting HF Hub, then load model.safetensors strictly.
    # Upstream builds the encoder with AutoModel.from_pretrained("facebook/dinov2-base").
    # Build the same architecture from config so inference never downloads base DINOv2;
    # every tensor is then loaded from model.safetensors.
    orig_from_pretrained = AutoModel.from_pretrained

    def _from_config_only(model_id, *args, **kwargs):
        if model_id == "facebook/dinov2-base":
            dino_cfg = Dinov2Config(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                patch_size=14,
                image_size=518,
                layerscale_value=1.0,
                qkv_bias=True,
                use_swiglu_ffn=False,
            )
            return Dinov2Model(dino_cfg)
        return orig_from_pretrained(model_id, *args, **kwargs)

    AutoModel.from_pretrained = _from_config_only
    try:
        model = model_mod.LatentWAMModel(cfg, build_target_encoder=False)
    finally:
        AutoModel.from_pretrained = orig_from_pretrained

    weights_path = ckpt_root / "model.safetensors"
    state_dict = load_file(str(weights_path), device="cpu")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("target_dino_encoder.")}
    incompatible = model.load_state_dict(state_dict, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    model.to(device)
    model.eval()
    gc.collect()

    n_params = sum(p.numel() for p in model.parameters())
    dtype = "float16-autocast" if str(device).startswith("cuda") else "float32"
    info = {
        "model": "Latent-WAM (DINOv2-Base + 4-layer Transformer trajectory decoder)",
        "checkpoint": str(weights_path),
        "matched_tensors": len(state_dict),
        "params": n_params,
        "device": device,
        "dtype": dtype,
    }
    return {"model": model, "device": device, "cfg": cfg}, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    device = bundle["device"]
    feats = {
        "images": inputs["images"].unsqueeze(0).to(device),       # (1, 3, 224, 448, 3) uint8
        "ego_status": inputs["ego_status"].unsqueeze(0).to(device),  # (1, 8) float32
    }
    with torch.no_grad():
        if str(device).startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model.predict(feats["images"], feats["ego_status"])
        else:
            out = model.predict(feats["images"], feats["ego_status"])
    traj = out["trajectory"].detach().float().cpu()  # (1, 8, 3)
    if traj.ndim == 2:
        traj = traj.unsqueeze(0)
    cmd_idx = int(inputs["ego_status"][:4].argmax().item())
    return traj, {"command_idx": cmd_idx}


class LatentWamAdapter(Adapter):
    rover = "latent_wam"

    def setup(self) -> None:
        ensure_deps(Path(os.environ.get("LATENT_WAM_DEPS", str(self.cache / "pydeps" / self.rover))))
        provenance.ensure_repo(self.cache / "repos" / "Latent-WAM", SPEC.repo, SPEC.repo_sha)
        if not os.environ.get("LATENT_WAM_CKPT"):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        repo_dir = self.cache / "repos" / "Latent-WAM"
        ckpt_root = Path(os.environ.get("LATENT_WAM_CKPT", str(self.cache / "weights" / "latent_wam")))
        deps_dir = Path(os.environ.get("LATENT_WAM_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(repo_dir, ckpt_root, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = raw.detach().float().cpu()
        if traj.ndim == 2:
            traj = traj.unsqueeze(0)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego")

    def single(self) -> dict:
        img = np.zeros((288, 512, 3), dtype=np.uint8)
        img[:130] = [180, 200, 220]
        img[130:] = [90, 85, 80]
        img[130:, 200:312] = [60, 60, 65]
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
        }
        self.open()
        p, extra, _rec = self.step([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 3x 512x288 front cameras, 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(LatentWamAdapter)
