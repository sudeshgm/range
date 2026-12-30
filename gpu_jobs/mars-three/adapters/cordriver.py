"""CorDriver (Drive in Corridors: Enhancing the Safety of End-to-End Autonomous Driving via Corridor Learning and
Planning; Zhang et al., arXiv:2504.07507), official nuScenes ResNet-50 Stage-2 model.

Official code: Fudan-MAGIC-Lab/Drive-in-Corridors @5a0ef06cb84156f6fa8510f5bf584403bf91c3dc.
Official weights: Google Drive 1rVqycviJQOsJP3FYJLqNwsIEZ34lex5B (CorDriver_stage2.pth).

Runtime library:
  Built directly on hustvl/VAD (projects/configs/VAD/Corridor_stage_2.py). Reuses Bench2DriveZoo's pure-Python
  merged mmcv/mmdet/mmdet3d runtime (same as adapters/vad.py, no compiled CUDA ops) plus CorDriver's own
  projects/mmdet3d_plugin/VAD/ and projects/DifferentiableLQR/ (pure-PyTorch qpth QPControl + CorridorClipper).
  All multi-scale deformable attention calls use pure-PyTorch multi_scale_deformable_attn_pytorch (FP32).

Official test path (Corridor_stage_2.py + VAD.forward_test, video_test_mode=True) -> this adapter:
  images        6 nuScenes cameras (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT) at 1280x720
                (0.8 scale), normalized to RGB and padded to 1280x736.
  can_bus       18-value nuScenes CAN bus per keyframe (4 keyframes at 0.5 s intervals).
  ego_lcf_feat  9-value ego kinematic feature [vx, vy, ax, ay, yaw_rate, length, width, speed, steer=0.0] in the
                LiDAR frame (no steering invented; 0.0 when unmeasured).
  command       3-way driving command (Right, Left, Straight) mapped from NAVSIM 4-way one-hot.
  output        bbox_result['ego_fut_mpc'] (differentiable corridor QP trajectory; automatic fallback to
                bbox_result['ego_fut_preds'] if QP fails), 6 offsets at 0.5 s (3.0 s horizon), cumsummed and
                converted from nuScenes LiDAR frame to NAVSIM ego frame via adapters.vad.lidar_to_plan.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters import vad as vad_mod
from adapters.base import Adapter, run

SPEC = registry.get("cordriver")
CKPT_FILE = "CorDriver_stage2.pth"
NUM_POSES = 6
EGO_LENGTH = 4.084
EGO_WIDTH = 1.85

CORDRIVER_DEPS = (
    "shapely==2.0.7",
    "scipy==1.15.2",
)
DEPS_MARKER = ".deps_v1_shapely"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *CORDRIVER_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


def _install_numba_fallback() -> None:
    """Provide a pure-Python no-op @numba.jit decorator if numba is not installed."""
    if "numba" in sys.modules:
        return
    try:
        import numba  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("numba")

    def jit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(fn):
            return fn

        return deco

    mod.jit = jit  # type: ignore[attr-defined]
    mod.njit = jit  # type: ignore[attr-defined]
    sys.modules["numba"] = mod


def build_ego_lcf_feat(ego: dict) -> torch.Tensor:
    """Build CorDriver's 9-value ego_lcf_feat tensor [1, 1, 1, 9] in the nuScenes LiDAR frame.

    nuScenes LiDAR frame: +x right, +y forward. NAVSIM ego frame: +x forward, +y left.
    So (vx_lidar, vy_lidar) = (-vy_ego, vx_ego), (ax_lidar, ay_lidar) = (-ay_ego, ax_ego).
    """
    vx_e, vy_e = ego.get("velocity", (0.0, 0.0))[:2]
    ax_e, ay_e = ego.get("acceleration", (0.0, 0.0))[:2]
    can_frames = ego.get("can_bus_frames") or []
    yaw_rate = float(can_frames[-1]["yaw_rate"] if can_frames else ego.get("yaw_rate", 0.0))
    speed = float(np.hypot(float(vx_e), float(vy_e)))
    feat = np.array([
        -float(vy_e),
        float(vx_e),
        -float(ay_e),
        float(ax_e),
        yaw_rate,
        EGO_LENGTH,
        EGO_WIDTH,
        speed,
        0.0,  # unmeasured steering angle (never invented)
    ], dtype=np.float32)
    return torch.from_numpy(feat).view(1, 1, 1, 9)


def _can_bus_list(ego: dict, n: int) -> list[np.ndarray]:
    gravity = float(ego.get("gravity", 9.81))
    can_frames = list(ego.get("can_bus_frames") or [])
    if len(can_frames) >= n:
        return [vad_mod.can_bus_vector(f, gravity) for f in can_frames[-n:]]
    vx, vy = ego.get("velocity", (0.0, 0.0))[:2]
    ax, ay = ego.get("acceleration", (0.0, 0.0))[:2]
    yaw_rate = float(ego.get("yaw_rate", 0.0))
    fallback = {
        "pos": [0.0, 0.0, 0.0],
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "vel": [float(vx), float(vy)],
        "acc": [float(ax), float(ay)],
        "yaw_rate": yaw_rate,
    }
    padded = [fallback] * (n - len(can_frames)) + can_frames
    return [vad_mod.can_bus_vector(f, gravity) for f in padded]


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("cordriver: expected at least one camera frame")
    images = [vad_mod.image_tensor(f) for f in frames]
    can_buses = _can_bus_list(ego, len(frames))
    cmd = vad_mod.vad_command(list(ego.get("command", [0.0, 1.0, 0.0, 0.0])))
    ego_lcf_feat = build_ego_lcf_feat(ego)
    return {
        "images": images,
        "can_buses": can_buses,
        "cmd": cmd,
        "ego_lcf_feat": ego_lcf_feat,
    }


def load_models(cache: Path, ckpt_path: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    _install_numba_fallback()

    repo_dir = provenance.ensure_repo(SPEC, cache)
    lib_dir = vad_mod.ensure_lib(cache / "repos" / "bench2drivezoo_mmcv")
    imp = vad_mod.import_official(lib_dir)

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from mmcv.core.bbox.structures import LiDARInstance3DBoxes
    from mmcv.models import build_model
    from mmcv.utils import Config

    # Register CorDriver's plugin modules (VAD, VADHead, QPControl, CorridorClipper)
    import projects.mmdet3d_plugin.VAD  # noqa: F401

    cfg_path = repo_dir / "projects" / "configs" / "VAD" / "Corridor_stage_2.py"
    cfg = Config.fromfile(str(cfg_path))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    raw = torch.load(str(ckpt_path), map_location="cpu")
    sd = raw.get("state_dict", raw)
    missing, unexpected = model.load_state_dict(sd, strict=False)

    model.to(device)
    model.eval()
    gc.collect()

    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "CorDriver (VAD-R50 + Differentiable Corridor QP)",
        "checkpoint": str(ckpt_path),
        "dtype": "torch.float32",
        "device": device,
        "params": n_params,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "msda_patched": imp.get("msda_patched"),
    }
    return {"model": model, "box_type": LiDARInstance3DBoxes, "device": device}, info


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    box_type = bundle["box_type"]
    device = bundle["device"]

    images = inputs["images"]
    can_buses = inputs["can_buses"]
    cmd = int(inputs["cmd"])
    ego_cmd = vad_mod.command_tensor(cmd).to(device)
    ego_lcf = inputs["ego_lcf_feat"].to(device)

    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    result = None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for img, cb in zip(images, can_buses):
            metas = vad_mod.metas_for(cb, "mars-call", box_type)
            result = model.forward_test(
                img_metas=[[metas]],
                img=[img.to(device, copy=True)],
                ego_fut_cmd=[ego_cmd],
                ego_lcf_feat=[ego_lcf],
            )
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}

    pts = result[0]["pts_bbox"]
    used_mpc = "ego_fut_mpc" in pts and pts["ego_fut_mpc"] is not None
    raw_preds = pts["ego_fut_mpc"] if used_mpc else pts["ego_fut_preds"]
    preds = raw_preds.detach().float().cpu()
    if preds.ndim == 2 and preds.shape == (NUM_POSES, 2):
        path = preds.cumsum(dim=-2).unsqueeze(0)
    else:
        if preds.shape != (3, NUM_POSES, 2) or not torch.isfinite(preds).all():
            preds = pts["ego_fut_preds"].detach().float().cpu()
            used_mpc = False
        path = preds[cmd].cumsum(dim=-2).unsqueeze(0)

    extra = {
        "vad_command": vad_mod.VAD_NAMES[cmd],
        "used_mpc": bool(used_mpc),
    }
    return path, extra


class CorDriverAdapter(Adapter):
    rover = "cordriver"

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_path = Path(os.environ.get("CORDRIVER_CKPT", str(self.cache / "weights" / "cordriver" / CKPT_FILE)))
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"CorDriver weight missing: {ckpt_path}. Run ROVER=cordriver bash gpu_jobs/mars-three/download_weights.sh first."
            )
        deps_dir = Path(os.environ.get("CORDRIVER_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(self.cache, ckpt_path, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = vad_mod.lidar_to_plan(raw)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        frame = {c: np.full((720, 1280, 3), 110, dtype=np.uint8) for c in vad_mod.CAMS}
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "yaw_rate": 0.0,
            "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        p, extra, _rec = self.step([frame] * 4, ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 4x6x 1280x720 nuScenes rig at 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
        }


if __name__ == "__main__":
    run(CorDriverAdapter)
