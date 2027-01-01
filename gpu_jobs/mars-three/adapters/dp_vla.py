"""DP-VLA, the supervised base model of Hyper-Diffusion Planner (HDP), NAVSIM.

Weights: Hugging Face ZhengYinan2001/DP-VLA model.safetensors (4,342,290,188 B, sha256
  95714b75bea1f63ea8685eb495a0439f2255ba4bb523aaf891153e1f7778c1ee), FP32, 1.03 B params.
Code: ZhengYinan-AIR/Hyper-Diffusion-Planner @f37cb9f, HDP-navsim/hdp_navsim/agent/dp_vla.

Inputs (preprocessing/dp_vla_feature_builder.py, training_utils/dataset.py):
  image_obs  current cam_l0, cam_f0, cam_r0, each resized to 384x384 bicubic, ImageNet normalisation, (1, 3, 1, 3, 384, 384)
  language   prompt from the current ego status: steering angle from yaw rate and speed (Pacifica wheel base 3.089 m,
             zero below 0.2 m/s), speed, acceleration magnitude, navigation direction from the driving command.
  history    ego poses (x, y, heading) of the last 4 frames, flattened to 12.
  No LiDAR, no goal or target point.
Output: DPM-Solver++ diffusion sampling, 8 waypoints (x, y, cos, sin) at 0.5 s (4 s). Heading from cos/sin.
Florence-2-large encoder is built from its config (no separate weight download); the checkpoint holds all weights.
Precision: FP32 on CPU, FP16 on CUDA.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command
from adapters.system_torch import is_local_torch, remove_local_torch, use_system_torch

REPO = "https://github.com/ZhengYinan-AIR/Hyper-Diffusion-Planner.git"
REPO_SHA = "f37cb9ffc36986510691155126a1fe7a0ea89c32"
CKPT_BYTES = 4342290188
FLORENCE_REPO = "microsoft/Florence-2-large"
FLORENCE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "preprocessor_config.json",
               "configuration_florence2.py", "modeling_florence2.py",
               "processing_florence2.py")
CAMS = ("cam_l0", "cam_f0", "cam_r0")
POSES = 8
DT = 0.5
WHEEL_BASE = 3.089
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEP_SOURCES = {"transformers": "svwam", "peft": "svwam", "timm": "e2edriver", "einops": "amc_drive",
               "safetensors": "amc_drive", "tokenizers": "svwam",
               "huggingface_hub": "svwam"}


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def _pip_cmd():
    import shutil
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"]
    if shutil.which("uv"):
        return ["uv", "pip", "install", "--python", sys.executable]
    raise RuntimeError("neither pip nor uv available")


@use_system_torch
def ensure_deps(deps_dir: Path) -> Path:
    import shutil
    deps_dir = Path(deps_dir)
    deps_dir.mkdir(parents=True, exist_ok=True)
    # svwam holds transformers 4.57.1 + peft and their pure-Python dependencies (requests, regex, ...).
    src = deps_dir.parent / "svwam"
    if src.is_dir():
        for d in src.iterdir():
            if is_local_torch(d.name) or d.name in ("torch", "triton", "cuda", "__pycache__") or d.name.startswith(("torch-", "nvidia", "cuda_", "triton-")):
                continue
            if not (deps_dir / d.name).exists():
                shutil.copytree(d, deps_dir / d.name) if d.is_dir() else shutil.copy2(d, deps_dir / d.name)
    for pkg, src_name in (("timm", "e2edriver"), ("einops", "amc_drive")):
        src = deps_dir.parent / src_name
        if not (deps_dir / pkg).is_dir() and (src / pkg).is_dir():
            shutil.copytree(src / pkg, deps_dir / pkg, dirs_exist_ok=True)
            for d in src.glob(pkg + "-*"):
                if d.is_dir():
                    shutil.copytree(d, deps_dir / d.name, dirs_exist_ok=True)
    missing = [p for p in ("transformers", "peft", "timm", "einops", "safetensors") if not (deps_dir / p).is_dir()]
    if missing:
        import subprocess
        subprocess.run([*_pip_cmd(), "--quiet", "--no-deps", "--target", str(deps_dir),
                        "transformers==4.57.1", "peft==0.17.1", "timm==1.0.15", "einops", "safetensors",
                        "tokenizers", "huggingface_hub"], check=True)
    for d in list(deps_dir.iterdir()):
        if d.name in ("torch", "triton", "functorch", "torchgen") or d.name.startswith(("torch-", "nvidia", "cuda_", "triton-")):
            shutil.rmtree(d) if d.is_dir() else d.unlink()
    s = str(deps_dir)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    return deps_dir


def ensure_florence_files(folder: Path) -> Path:
    import urllib.request
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in FLORENCE_FILES:
        if not (folder / f).is_file():
            urllib.request.urlretrieve(f"https://huggingface.co/{FLORENCE_REPO}/resolve/main/{f}", folder / f)
    return folder


def find_ckpt(folder: Path) -> Path | None:
    folder = Path(folder)
    for p in [folder / "model.safetensors", *sorted(folder.rglob("*.safetensors"))]:
        if p.is_file() and p.stat().st_size == CKPT_BYTES:
            return p
    return None


def load_model(repo: Path, weights: Path, device: str):
    src = str(Path(repo) / "HDP-navsim")
    if src not in sys.path:
        sys.path.insert(1, src)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
    from safetensors.torch import load_file
    from hdp_navsim.agent.dp_vla.model.configuration_dp_vla import DpVlaConfig
    from hdp_navsim.agent.dp_vla.model.modeling_dp_vla import DpVlaModel
    from hdp_navsim.agent.dp_vla.model.decoder import CustomDiT
    from hdp_navsim.agent.dp_vla.model.diffusion_utils.diffusion_sde import DiffusionSDE, TimeSampler
    from hdp_navsim.agent.dp_vla.model.diffusion_utils.dpm_solver_pytorch import NoiseScheduleVP

    ckpt = find_ckpt(weights)
    if ckpt is None:
        raise FileNotFoundError(f"DP-VLA checkpoint missing under {weights}. "
                                "Run ROVER=dp_vla bash gpu_jobs/mars-three/download_weights.sh first.")
    fl = ensure_florence_files(Path(weights) / "florence2")
    cfg = json.loads((ckpt.parent / "config.json").read_text()) if (ckpt.parent / "config.json").is_file() else {}
    keys = ("cfg_scale", "depth", "dim_action", "dim_y", "encoder_name", "hidden_size", "lora_alpha",
            "lora_dropout", "lora_r", "mlp_ratio", "num_actions", "num_heads", "with_encoder")
    conf = DpVlaConfig(**{k: cfg[k] for k in keys if k in cfg})
    model = DpVlaModel.__new__(DpVlaModel)
    torch.nn.Module.__init__(model)
    model.config = conf
    fc = AutoConfig.from_pretrained(str(fl), trust_remote_code=True)
    model.encoder = AutoModelForCausalLM.from_config(fc, trust_remote_code=True, attn_implementation="eager")
    del model.encoder.language_model.model.decoder
    del model.encoder.language_model.lm_head
    model.decoder = CustomDiT(num_actions=conf.num_actions, dim_action=conf.dim_action, dim_y=conf.dim_y,
                              hidden_size=conf.hidden_size, depth=conf.depth, num_heads=conf.num_heads,
                              mlp_ratio=conf.mlp_ratio)
    missing, unexpected = model.load_state_dict(load_file(str(ckpt)), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"DP-VLA checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype).eval()
    tok = AutoProcessor.from_pretrained(str(fl), trust_remote_code=True).tokenizer
    sde = DiffusionSDE(sde=NoiseScheduleVP(schedule="linear"), time_sampler=TimeSampler(sample_method="uniform", eps=1e-3, alpha=1.0, beta=1.5),
                       sample_steps=25, sample_order=2, sample_skip_type="logSNR", sample_method="multistep",
                       denoise_to_zero=True)
    info = {"model": "DP-VLA (HDP base: Florence-2-large encoder + 12-block DiT diffusion decoder)",
            "params": int(sum(p.numel() for p in model.parameters())),
            "weights": "real ZhengYinan2001/DP-VLA model.safetensors", "dtype": str(dtype)}
    return (model, tok, sde), info


def language_prompt(ego: dict) -> str:
    hist = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])]
    vel = ego.get("velocity") or [0.0, 0.0]
    acc = ego.get("acceleration") or [0.0, 0.0]
    speed = math.hypot(float(vel[0]), float(vel[1]))
    accel = math.hypot(float(acc[0]), float(acc[1]))
    if len(hist) >= 2:
        d = hist[-1][2] - hist[-2][2]
        yaw_rate = ((d + math.pi) % (2 * math.pi) - math.pi) / 0.5
    else:
        yaw_rate = 0.0
    steering = 0.0 if speed < 0.2 else math.atan(yaw_rate * WHEEL_BASE / speed)
    cmd = ego.get("command")
    dirs = ["left", "straight", "right", "unknown"]
    direction = dirs[int(np.argmax([float(v) for v in list(cmd)[:4]]))] if cmd is not None and any(float(v) for v in list(cmd)[:4]) else "unknown"
    return (f"- Steering: {steering:.2f} degrees\n"
            f"- Speed: {speed:.2f} m/s\n"
            f"- Acceleration: {accel:.2f} m/s^2\n"
            f"- Navigation: {direction}\n"
            f"\nWhat trajectory comes next?")


def history_feature(ego: dict) -> torch.Tensor:
    hist = [[float(v) for v in h[:3]] for h in (ego.get("history") or [])][-4:]
    if not hist:
        hist = [[0.0, 0.0, 0.0]]
    while len(hist) < 4:
        hist.insert(0, list(hist[0]))
    return torch.tensor(hist, dtype=torch.float32).reshape(1, 12)


def image_tensor(img) -> torch.Tensor:
    from PIL import Image
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB").resize((384, 384), Image.BICUBIC)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def build_inputs(frames: list[dict], ego: dict) -> dict:
    last = frames[-1]
    imgs = torch.stack([image_tensor(last[c]) for c in CAMS]).reshape(1, 3, 1, 3, 384, 384)
    return {"image_obs": imgs, "language": language_prompt(ego), "history": history_feature(ego)}


def forward(bundle, inputs: dict) -> tuple[torch.Tensor, dict]:
    model, tok, sde = bundle
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ids = tok(inputs["language"], return_tensors="pt", padding="max_length", max_length=40, truncation=True)["input_ids"].to(dev)
    with torch.no_grad():
        enc = model.encode(ids, inputs["image_obs"].to(device=dev, dtype=dtype))
        pred = model.generate(diffusion_sde=sde, encoder_hidden_states=enc.last_hidden_state,
                              proprio=inputs["history"].to(device=dev, dtype=dtype),
                              sample_temperature=0.5, attention_mask=enc.attention_mask)
    pred = pred.detach().float().cpu()
    return pred.reshape(1, POSES, 4), {"finite": bool(torch.isfinite(pred).all())}


class DpVlaAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "hdp")
        ensure_deps(self.cache / "pydeps" / "dp_vla")
        ensure_florence_files(self.cache / "weights" / "dp_vla" / "florence2")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _deps(self) -> None:
        s = str(self.cache / "pydeps" / "dp_vla")
        remove_local_torch(s)
        if (Path(s) / "transformers").is_dir():
            if s in sys.path:
                sys.path.remove(s)
            sys.path.insert(0, s)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._deps()
        self.model, info = load_model(self.repo, self.cache / "weights" / "dp_vla", self.device)
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        self._deps()
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        a = raw.reshape(POSES, 4)
        heading = torch.atan2(a[:, 3], a[:, 2]).unsqueeze(1)
        traj = torch.cat([a[:, :2], heading], dim=1).unsqueeze(0)
        return plan_mod.Plan(trajectory=traj.float(), dt=DT, frame="navsim_ego", heading_source="model")

    def single(self) -> dict:
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {c: g for c in CAMS}
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [6.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        self.open()
        raw, extra = self.forward(self.preprocess([frame] * 4, ego))
        plan = self.to_plan(raw)
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x 3 cameras (left, front, right), straight 6 m/s history, go straight",
                "trajectory": plan.trajectory[0].tolist(), **extra,
                "command": legacy_single_command(plan.trajectory)}
