"""JEWAM (WU-CVGL/JEWAM @5744406) as a Range rover: ROVER=jewam. Plain zero-shot inference of the released NAVSIM
checkpoint, no adaptation.

Model (jewam/eval/navsim/agents/vjepa_ac_agent.py, configs/eval/jewam_navsim_inference.yaml, the NAVSIM v1 92.08 PDMS /
v2 90.98 EPDMS checkpoint): frame-causal V-JEPA 2.1 ViT-G/16 encoder over the front camera, 4 history frames at 2 Hz,
resized by the model to 240x320 (torchvision resize, antialias) and ImageNet-normalised -> mixture-of-transformers
predictor (wam_ff, 24 layers) conditioned on the current frame's ego dynamics (velocity 2 + acceleration 2, rotated
into the current ego frame) and the current NAVSIM driving command (4 classes: left, straight, right, unknown) ->
8 poses (x, y, heading) at 0.5 s in the current ego frame, in one forward pass (action-only inference,
predict_future_latents_at_inference false). NO goal point, NO route polyline, NO map, NO LiDAR (cam_f0 only).
1589 tensors, 2386.8 M parameters including the EMA teacher encoder (1010 M) that inference does not run.

Checkpoint: https://huggingface.co/RestartZero/JEWAM/resolve/main/navsim/steps_20000_pytorch_model.pt,
9 547 594 044 B, sha256 ab0b32e0...b0870 (model card), MIT, not gated. It is a complete VJEPA_WAM state dict, so the
separate V-JEPA 2.1 ViT-G pretraining file is not needed (encoder_checkpoint null in the inference config).
History ego poses: the agent expresses the 4 history poses in the oldest history frame; ego["history"] gives them in
the current ego frame, so they are re-expressed relative to the oldest of the 4 (same transform). Per-frame velocity
and acceleration come from ego["can_bus_frames"] (registry ego_can_bus), each in its own body frame as NAVSIM stores
them; without them the current velocity / acceleration is repeated (only the current frame's values are read by the
model: dynamic_command_frame_indices [3]). The driving command of the current frame is ego["command"].
Precision: fp32 on CPU; on CUDA the official agent runs bfloat16 autocast, and so does this adapter.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import registry
from adapters.base import Adapter, run

SPEC = registry.get("jewam")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_NAME = SPEC.weights[0].files[0]
CONFIG = "configs/eval/jewam_navsim_inference.yaml"
HISTORY = 4
TENSORS = 1589
PIP_PACKAGES = ("omegaconf", "torchvision", "pillow")
PIP_MODULES = ("omegaconf", "torchvision", "PIL")


def ensure_repo(dest: Path) -> Path:
    if not (dest / "jewam" / "model" / "framework" / "WM4A" / "vjepa_wam.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--quiet", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--quiet", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"JEWAM HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_deps(cache: Path) -> dict:
    """omegaconf + torchvision + pillow. Never touches torch or numpy."""
    import importlib.util

    torch_before = torch.__version__
    pins = cache / "pip_constraints_jewam.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    pins.write_text(f"torch=={torch_before}\nnumpy=={np.__version__}\n")
    need = [pkg for mod, pkg in zip(PIP_MODULES, PIP_PACKAGES) if importlib.util.find_spec(mod) is None]
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__}


def build_model(repo: Path, ckpt: Path) -> torch.nn.Module:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from omegaconf import OmegaConf
    from jewam.model.framework import build_framework, prepare_config_for_from_pretrained

    cfg = prepare_config_for_from_pretrained(OmegaConf.load(repo / CONFIG), ckpt)
    return build_framework(cfg)


def load_model(repo: Path, ckpt: Path, device: str) -> tuple[torch.nn.Module, dict]:
    model = build_model(repo, ckpt)
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    bad = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad:
        raise RuntimeError(f"JEWAM checkpoint matched {len(own) - len(missing)}/{len(own)}: missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(bad)} {bad[:6]}")
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).float().eval()
    return model, {"weights_matched": f"{len(own)}/{len(own)}", "tensors": len(own),
                   "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}


def _pad_oldest(items: list, n: int) -> list:
    items = list(items)[-n:]
    if not items:
        raise ValueError("empty history")
    return [items[0]] * (n - len(items)) + items


def first_frame_poses(history: list) -> torch.Tensor:
    """ego["history"] (current ego frame, current last) -> [4, 7] poses in the oldest history frame
    (x, y, 0, qx, qy, qz, qw), as VJepaACNavsimAgent._build_first_frame_ego_pose_data."""
    poses = np.asarray(_pad_oldest([list(map(float, h)) for h in history], HISTORY), dtype=np.float64)
    fx, fy, fyaw = poses[0]
    dx = poses[:, :2] - np.array([fx, fy])[None]
    c, s = math.cos(fyaw), math.sin(fyaw)
    out = np.zeros((HISTORY, 7), dtype=np.float32)
    out[:, 0] = c * dx[:, 0] + s * dx[:, 1]
    out[:, 1] = -s * dx[:, 0] + c * dx[:, 1]
    yaw = (poses[:, 2] - fyaw + math.pi) % (2 * math.pi) - math.pi
    out[:, 5] = np.sin(yaw * 0.5)
    out[:, 6] = np.cos(yaw * 0.5)
    return torch.from_numpy(out)


def dynamics_in_current_frame(ego: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame body velocity / acceleration rotated into the current ego frame (reference index 3)."""
    vel_now = np.asarray(ego["velocity"], dtype=np.float32).ravel()[:2]
    acc_now = np.asarray(ego["acceleration"], dtype=np.float32).ravel()[:2]
    can = ego.get("can_bus_frames")
    if can:
        can = _pad_oldest(list(can), HISTORY)
        vel = np.asarray([f["vel"] for f in can], dtype=np.float32)
        acc = np.asarray([f["acc"] for f in can], dtype=np.float32)
    else:
        vel = np.repeat(vel_now[None], HISTORY, axis=0)
        acc = np.repeat(acc_now[None], HISTORY, axis=0)
    hist = np.asarray(_pad_oldest([list(map(float, h)) for h in (ego.get("history") or [[0, 0, 0]])], HISTORY))
    rel = hist[:, 2] - hist[-1, 2]  # yaw of each frame relative to the current frame
    rot = np.stack([np.stack([np.cos(rel), -np.sin(rel)], -1), np.stack([np.sin(rel), np.cos(rel)], -1)], -2)
    return (np.einsum("tij,tj->ti", rot, vel).astype(np.float32),
            np.einsum("tij,tj->ti", rot, acc).astype(np.float32))


class JewamAdapter(Adapter):
    def weights_file(self) -> Path:
        w = self.spec.weights[0]
        path = self.cache / "weights" / w.subdir / w.files[0]
        if not path.exists() or path.stat().st_size < 9_000_000_000:
            raise FileNotFoundError(f"JEWAM weight missing: expected {path}. Run bash gpu_jobs/mars-three/"
                                    f"download_weights.sh with ROVER={self.rover} first. No command invented.")
        return path

    def setup(self) -> None:
        self.ckpt = self.weights_file()
        self.versions = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "JEWAM")

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, cfg = load_model(self.repo, self.ckpt, self.device)
        self.info = {"checkpoint": self.ckpt.name, "repo_sha": REPO_SHA,
                     "device": f"{self.device} " + ("bf16 autocast" if self.device == "cuda" else "fp32"),
                     "deps": self.versions, **cfg}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        from PIL import Image

        hist = _pad_oldest(list(frames), HISTORY)
        images = [Image.fromarray(np.asarray(f["cam_f0"], dtype=np.uint8)).convert("RGB") for f in hist]
        vel, acc = dynamics_in_current_frame(ego)
        cmd = np.asarray(ego["command"], dtype=np.float32).ravel()
        if cmd.size != 4:
            raise ValueError(f"driving_command must have 4 values, got {cmd.size}")
        history = ego.get("history") or [[0.0, 0.0, 0.0]] * HISTORY
        return {"image": images, "ego_pose": first_frame_poses(history),
                "ego_velocity": torch.from_numpy(vel), "ego_acceleration": torch.from_numpy(acc),
                "driving_command": torch.from_numpy(np.repeat(cmd[None], HISTORY, axis=0))}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        cuda = self.device == "cuda"
        with torch.no_grad(), torch.autocast(device_type=self.device, dtype=torch.bfloat16, enabled=cuda):
            out = self.model.history_rollout_eval([inputs], context_frames=HISTORY, future_frames=8)
        traj = out["predicted_navsim_poses"].detach().float().cpu()
        if tuple(traj.shape[-2:]) != (8, 3):
            raise RuntimeError(f"JEWAM trajectory shape {tuple(traj.shape)} is not (B, 8, 3)")
        if not torch.isfinite(traj).all():
            raise RuntimeError("JEWAM trajectory has non-finite values")
        return traj, {}

    def single(self) -> dict:
        self.open()
        frames = [{"cam_f0": np.full((1080, 1920, 3), 128, dtype=np.uint8)}] * HISTORY
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * HISTORY}
        plan, extra, _rec = self.step(frames, ego)
        first = [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()]
        return {"state": "loaded", "command": legacy_single_command(plan.trajectory), **self.info,
                "input": "uniform grey front camera 1920x1080 x4 frames, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]), "first_pose": first, **extra}
