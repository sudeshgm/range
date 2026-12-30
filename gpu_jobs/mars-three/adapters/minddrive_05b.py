"""MindDrive-0.5B (Fu, Zhang, Zhao et al., ECCV 2026, arXiv:2512.13636), Qwen2-0.5B + EVA02-PETR VLA planner
trained via online RL on Bench2Drive.

Official code: xiaomi-mlab/MindDrive @1a4085dab1c20895a0c8d2b67b4f8e65712fa8de.
Official weights: Hugging Face poleyzdk/Minddrive:
  - minddrive_rltrain.pth (6.59 GB)
  - llava-qwen2-0.5b/ (model.safetensors 1.89 GB + tokenizer/config files)

Official test path (team_code/minddrive_b2d_agent.py + adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py) ->
this adapter:
  images   6 Bench2Drive / CARLA surround cameras (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT,
           BACK_RIGHT) rendered at 1600x900 (FOV 70 deg, BACK 110 deg), resized to 640x640 and normalized
           with EVA02 ImageNet mean/std (RGB).
  can_bus  18-value Bench2Drive CAN bus (pose, quaternion, speed, acceleration, angular velocity, heading)
           + 6-way Bench2Drive driving command mapped from NAVSIM 4-way one-hot (0=left, 1=right, 2=straight).
           No CARLA target point is passed to the model (in official minddrive_b2d_agent.py, local_command_xy
           is only consumed by CARLA's downstream PID controller, never by Minddrive.forward_test).
  output   pts_bbox['ego_fut_preds'] (6 poses at 0.5 s = 3.0 s horizon in Bench2Drive LiDAR frame:
           x right, y forward), converted to NAVSIM ego frame (+x forward, +y left).

Deviations from upstream (none changes a weight):
  1. flash_attn=False on EVAViT, map_head, and pts_bbox_head so it runs natively on a 16 GB T4 with pure
     PyTorch attention (no FlashAttention, no BF16; FP16/FP32 only).
  2. Isolated deps in cache/pydeps/minddrive_05b (transformers==4.45.2, peft==0.13.2, timm, einops, without
     touching torch or numpy).
"""

from __future__ import annotations

import gc
import importlib.abc
import importlib.machinery
import math
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import pinned_fetch as provenance
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("minddrive_05b")
CAMS = ("cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2")
B2D_CAM_NAMES = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
IMG_SIZE = 640
NUM_POSES = 6
IMG_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMG_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

# Exact Bench2Drive lidar2ego and lidar2cam from team_code/minddrive_b2d_agent.py
LIDAR2EGO = np.array([
    [0.0, 1.0, 0.0, -0.39],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.84],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

LIDAR2CAM = {
    "cam_f0": np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.24],
        [0.0, 1.0, 0.0, -1.19],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "cam_r0": np.array([
        [0.57357644, -0.81915204, 0.0, 0.22517331],
        [0.0, 0.0, -1.0, -0.24],
        [0.81915204, 0.57357644, 0.0, -0.82909407],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "cam_l0": np.array([
        [0.57357644, 0.81915204, 0.0, -0.22517331],
        [0.0, 0.0, -1.0, -0.24],
        [-0.81915204, 0.57357644, 0.0, -0.82909407],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "cam_b0": np.array([
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.24],
        [0.0, -1.0, 0.0, -1.61],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "cam_l2": np.array([
        [-0.34202014, 0.93969262, 0.0, -0.25388956],
        [0.0, 0.0, -1.0, -0.24],
        [-0.93969262, -0.34202014, 0.0, -0.49288953],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
    "cam_r2": np.array([
        [-0.34202014, -0.93969262, 0.0, 0.25388956],
        [0.0, 0.0, -1.0, -0.24],
        [0.93969262, -0.34202014, 0.0, -0.49288953],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64),
}

COMMAND_TEMPLATES = (
    "The current driving instruction is to turn left.",
    "The current driving instruction is to turn right.",
    "The current driving instruction is to go straight.",
    "The current driving instruction is to drive following the lane.",
    "The current driving instruction is to change lanes to the left.",
    "The current driving instruction is to change lanes to the right.",
)

MINDDRIVE_DEPS = (
    "transformers==4.45.2",
    "tokenizers==0.20.3",
    "huggingface-hub==0.25.2",
    "safetensors==0.5.3",
    "accelerate==1.1.1",
    "peft==0.13.2",
    "timm==1.0.9",
    "einops==0.8.0",
    "scipy==1.15.2",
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
DEPS_MARKER = ".deps_v1_tf4452"


def ensure_deps(deps_dir: Path) -> Path:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps", "--quiet",
            "--target", str(deps_dir), *MINDDRIVE_DEPS,
        ]
        subprocess.run(cmd, check=True)
        marker.write_text("ok\n")
    s = str(deps_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    return deps_dir


class _Stub(types.ModuleType):
    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        val = _Stub(f"{self.__name__}.{name}")
        setattr(self, name, val)
        return val

    def __call__(self, *args, **kwargs):
        return _Stub(f"{self.__name__}()")

    def __mro_entries__(self, bases):
        return (object,)


class _MindDriveShim(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stubs optional / training-only imports (flash_attn, mmcv._ext, black, zmq, etc.) when imported from MindDrive."""

    ALWAYS_STUB = ("mmcv._ext", "flash_attn", "black", "zmq")

    def __init__(self, repo_root: Path) -> None:
        self.root = str(repo_root.resolve()) + "/"

    def find_spec(self, name, path, target=None):
        top = name.split(".")[0]
        if name in self.ALWAYS_STUB or top in self.ALWAYS_STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        pass


def navsim_to_b2d_cmd(command: list[float] | tuple[float, ...]) -> int:
    """Map NAVSIM 4-way one-hot [left, straight, right, unknown] -> Bench2Drive 0..5 index."""
    if not command:
        return 2
    idx = int(np.argmax(np.asarray(command[:4], dtype=np.float64)))
    return {0: 0, 1: 2, 2: 1}.get(idx, 3)


def cam_intrinsic_640(fov_deg: float) -> np.ndarray:
    """CARLA 1600x900 pinhole K scaled to 640x640 (matching ResizeMultiview3D keep_ratio=False)."""
    w, h = 1600.0, 900.0
    f = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    sx = IMG_SIZE / w
    sy = IMG_SIZE / h
    K = np.eye(4, dtype=np.float64)
    K[0, 0] = f * sx
    K[1, 1] = f * sy
    K[0, 2] = (w / 2.0) * sx
    K[1, 2] = (h / 2.0) * sy
    return K


def build_lidar2img_all() -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for c in CAMS:
        fov = 110.0 if c == "cam_b0" else 70.0
        K = cam_intrinsic_640(fov)
        out.append((K @ LIDAR2CAM[c]).astype(np.float32))
    return out


def preprocess_images(frame: dict) -> torch.Tensor:
    """Resize 6 cameras to 640x640 and normalize with EVA02 RGB mean/std -> (1, 6, 3, 640, 640)."""
    imgs: list[np.ndarray] = []
    for c in CAMS:
        if c not in frame:
            raise ValueError(f"minddrive_05b: missing {c} in frame")
        arr = np.asarray(frame[c])
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"minddrive_05b: expected (H, W, 3) RGB for {c}, got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil = Image.fromarray(arr, mode="RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        x = (np.asarray(pil, dtype=np.float32) - IMG_MEAN) / IMG_STD
        imgs.append(x.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(0).contiguous()


def build_can_bus(ego: dict) -> np.ndarray:
    vx, vy = ego.get("velocity", (0.0, 0.0))[:2]
    ax, ay = ego.get("acceleration", (0.0, 0.0))[:2]
    can_frames = ego.get("can_bus_frames") or []
    yaw_rate = float(can_frames[-1]["yaw_rate"] if can_frames else ego.get("yaw_rate", 0.0))
    speed = float(math.hypot(float(vx), float(vy)))
    cb = np.zeros(18, dtype=np.float32)
    cb[3] = 1.0  # identity quaternion (w=1, x=y=z=0) in local ego frame
    cb[7] = speed
    cb[10] = float(ax)
    cb[11] = float(ay)
    cb[15] = yaw_rate
    return cb


def b2d_lidar_to_plan(raw: torch.Tensor) -> torch.Tensor:
    """Convert (6, 2) Bench2Drive LiDAR waypoints (x right, y forward) -> (1, 6, 3) NAVSIM ego poses."""
    pts = np.asarray(raw.detach().cpu(), dtype=np.float64).reshape(NUM_POSES, 2)
    # In Bench2Drive LiDAR frame: +x is right, +y is forward -> NAVSIM ego: x_ego = y_lidar, y_ego = -x_lidar
    xy_ego = [[float(y), float(-x)] for x, y in pts]
    poses = plan_mod.derive_heading(xy_ego)
    return torch.tensor([poses], dtype=torch.float32)


def build_inputs(frames: list[dict], ego: dict) -> dict:
    if not frames:
        raise ValueError("minddrive_05b: expected at least one camera frame")
    cmd_idx = navsim_to_b2d_cmd(ego.get("command", [0.0, 1.0, 0.0, 0.0]))
    ego_fut_cmd = np.zeros(6, dtype=np.float32)
    ego_fut_cmd[cmd_idx] = 1.0
    return {
        "img": preprocess_images(frames[-1]),
        "can_bus": build_can_bus(ego),
        "cmd_idx": cmd_idx,
        "ego_fut_cmd": torch.from_numpy(ego_fut_cmd).view(1, 1, 1, 6),
        "command_text": COMMAND_TEMPLATES[cmd_idx],
    }


def _disable_flash_attn_recursive(obj) -> None:
    if isinstance(obj, dict):
        if "flash_attn" in obj:
            obj["flash_attn"] = False
        for v in obj.values():
            _disable_flash_attn_recursive(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _disable_flash_attn_recursive(v)


def load_models(cache: Path, ckpt_path: Path, llm_dir: Path, deps_dir: Path, device: str = "cpu") -> tuple[dict, dict]:
    ensure_deps(deps_dir)
    repo_dir = provenance.ensure_repo(cache / "repos" / SPEC.name, SPEC.repo, SPEC.repo_sha)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    sys.meta_path.insert(0, _MindDriveShim(repo_dir))

    from mmcv.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
    from mmcv.models import build_model
    from mmcv.utils import Config

    cfg_path = repo_dir / "adzoo" / "minddrive" / "configs" / "minddrive_qwen2_05B_infer.py"
    cfg = Config.fromfile(str(cfg_path))
    cfg.model.tokenizer = str(llm_dir)
    cfg.model.lm_head = str(llm_dir)
    cfg.model.pretrained = None
    _disable_flash_attn_recursive(cfg.model)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    raw = torch.load(str(ckpt_path), map_location="cpu")
    sd = raw.get("state_dict", raw)
    missing, unexpected = model.load_state_dict(sd, strict=False)

    model.to(device)
    model.eval()
    gc.collect()

    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "model": "MindDrive-0.5B (Qwen2-0.5B + EVA02-PETR, flash_attn=False)",
        "checkpoint": str(ckpt_path),
        "llm_dir": str(llm_dir),
        "dtype": "torch.float32",
        "device": device,
        "params": n_params,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }
    return {
        "model": model,
        "box_type": LiDARInstance3DBoxes,
        "device": device,
        "lidar2img": build_lidar2img_all(),
        "cam_intrinsics": [cam_intrinsic_640(110.0 if c == "cam_b0" else 70.0).astype(np.float32) for c in CAMS],
    }, info


def _build_minddrive_input_ids(model, command_text: str, device: str) -> list[torch.Tensor]:
    """Build the two-turn MindDrive inference token sequence (meta-action + decoupled waypoint tokens)."""
    from mmcv.datasets.pipelines.transforms_3d import preprocess_qwen2

    q1 = [
        {"from": "human", "value": "<image>\nYou are driving a car.What actions should the car be taking?"},
        {"from": "gpt", "value": "The car should be <maintain_moderate_speed>"},
    ]
    q2 = [
        {
            "from": "human",
            "value": (
                f" {command_text} Based on the above information, please provide a safe, executable, "
                "and reasonable planning trajectory for the ego car."
            ),
        },
        {"from": "gpt", "value": "Here is the planning trajectory <waypoint_ego> <path_waypoint_ego>"},
    ]
    ids1 = preprocess_qwen2([q1], model.tokenizer, True, training_mode=False, only_one_system_prompt=False)["input_ids"][0]
    ids2 = preprocess_qwen2([q2], model.tokenizer, True, training_mode=False, only_one_system_prompt=False)["input_ids"][0]
    return [ids1.to(device), ids2.to(device)]


def run_forward(bundle: dict, inputs: dict) -> tuple[torch.Tensor, dict]:
    model = bundle["model"]
    device = bundle["device"]
    ego_pose = torch.from_numpy(LIDAR2EGO.astype(np.float32)).unsqueeze(0).to(device)
    ego_pose_inv = torch.from_numpy(np.linalg.inv(LIDAR2EGO).astype(np.float32)).unsqueeze(0).to(device)
    img_metas = [[{
        "scene_token": "mars-call",
        "can_bus": inputs["can_bus"],
        "lidar2img": bundle["lidar2img"],
        "cam_intrinsic": bundle["cam_intrinsics"],
        "img_shape": [(IMG_SIZE, IMG_SIZE, 3)] * len(CAMS),
        "pad_shape": [(IMG_SIZE, IMG_SIZE, 3)] * len(CAMS),
        "ori_shape": [(900, 1600, 3)] * len(CAMS),
        "scale_factor": 1.0,
        "box_type_3d": bundle["box_type"],
        "lidar2ego": LIDAR2EGO.copy(),
    }]]
    input_ids = _build_minddrive_input_ids(model, inputs["command_text"], device)
    data = {
        "img": [inputs["img"].to(device)],
        "img_metas": img_metas,
        "input_ids": [[input_ids]],
        "ego_fut_cmd": [inputs["ego_fut_cmd"].to(device)],
        "can_bus": [torch.from_numpy(inputs["can_bus"]).unsqueeze(0).to(device)],
        "lidar2img": [torch.from_numpy(np.stack(bundle["lidar2img"], axis=0)).unsqueeze(0).to(device)],
        "cam_intrinsic": [torch.from_numpy(np.stack(bundle["cam_intrinsics"], axis=0)).unsqueeze(0).to(device)],
        "timestamp": [torch.zeros((1, 1), dtype=torch.float64, device=device)],
        "ego_pose": [ego_pose],
        "ego_pose_inv": [ego_pose_inv],
        "command": [torch.tensor([inputs["cmd_idx"]], dtype=torch.long, device=device)],
    }
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = model(data, return_loss=False)
    pts = out[0]["pts_bbox"]
    traj = pts["ego_fut_preds"].detach().float().cpu()
    if traj.ndim == 3:
        traj = traj[0]
    extra = {"b2d_command": inputs["cmd_idx"], "command_text": inputs["command_text"]}
    return traj[:NUM_POSES], extra


class MindDrive05bAdapter(Adapter):
    rover = "minddrive_05b"

    def setup(self) -> None:
        """Pinned repo, deps and weight files (download_weights.sh fetches the same files; idempotent)."""
        provenance.ensure_repo(self.cache / "repos" / self.rover, SPEC.repo, SPEC.repo_sha)
        ensure_deps(Path(os.environ.get("MINDDRIVE_05B_DEPS", str(self.cache / "pydeps" / self.rover))))
        if not (os.environ.get("MINDDRIVE_05B_CKPT") or os.environ.get("MINDDRIVE_05B_LLM")):
            provenance.ensure_weights(self.cache / "weights", SPEC.weights)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_path = Path(os.environ.get("MINDDRIVE_05B_CKPT", str(self.cache / "weights" / "minddrive_05b" / "minddrive_rltrain.pth")))
        llm_dir = Path(os.environ.get("MINDDRIVE_05B_LLM", str(self.cache / "weights" / "minddrive_05b" / "llava-qwen2-0.5b")))
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"MindDrive-0.5B weight missing: {ckpt_path}. Run ROVER=minddrive_05b bash gpu_jobs/mars-three/download_weights.sh first."
            )
        deps_dir = Path(os.environ.get("MINDDRIVE_05B_DEPS", str(self.cache / "pydeps" / self.rover)))
        self.model, self.info = load_models(self.cache, ckpt_path, llm_dir, deps_dir, device=self.device)

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return build_inputs(frames, ego)

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return run_forward(self.model, inputs)

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        traj = b2d_lidar_to_plan(raw)
        return plan_mod.Plan(trajectory=traj, dt=self.spec.plan.dt, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        frame = {c: np.full((900, 1600, 3), 110, dtype=np.uint8) for c in CAMS}
        ego = {
            "command": [0.0, 1.0, 0.0, 0.0],
            "velocity": [8.0, 0.0],
            "acceleration": [0.0, 0.0],
            "yaw_rate": 0.0,
        }
        self.open()
        p, extra, _rec = self.step([frame], ego)
        return {
            "state": "loaded",
            **self.info,
            "input": "synthetic 6x 1600x900 Bench2Drive rig resized to 640x640, 8 m/s straight",
            "trajectory": p.trajectory[0].tolist(),
            "extra": extra,
            "command": legacy_single_command(p.trajectory),
        }


if __name__ == "__main__":
    run(MindDrive05bAdapter)
