"""LaDrive (Karypidis, Zablocki, Boulch et al., arXiv:2612.25437), world-action model on a frozen vision foundation model.

Official code: Sta8is/LaDrive @4cd56d5fcbd7191a66002e8d1bb687ba21091087.
Official weights (Hugging Face, self-contained, include the frozen VFM and feature statistics):
  ladrive_dinov2  Sta8is/LaDrive_dinov2 model.ckpt     (1,944,766,731 B, sha256 297b408f...)
  ladrive_vjepa   Sta8is/LaDrive_vjepa2.1 model.ckpt   (2,829,794,707 B, sha256 fc0039d7...)

Official test path (ladrive/agent.py LaDriveAgent.compute_trajectory, ladrive/features.py) -> this adapter:
  cameras   cam_f0 of the 4 history frames (0.5 s apart, current last), resized by PIL to 224x448 (DINOv2) or
            256x512 (V-JEPA 2.1), ImageNet norm. lidar_pc=False.
  ego       past_actions [4, 3] = consecutive ego-motion deltas (dx, dy, dyaw) of the 4 history poses in the current
            ego frame (first copies the second); current velocity [2], acceleration [2], driving command one-hot [4].
  model     ladrive.checkpoint.build_model (LaDriveModel), FP32 everywhere. The official eval autocast is bf16 on
            CUDA; bf16 is not allowed here, so no autocast (FP32).
  output    future action deltas [1, 8, 3]; poses = cumsum over the 8 deltas, 0.5 s apart, NAVSIM ego frame.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import registry
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/Sta8is/LaDrive.git"
REPO_SHA = "4cd56d5fcbd7191a66002e8d1bb687ba21091087"
CKPT_FILE = "model.ckpt"
VARIANTS = {
    "ladrive_dinov2": {"bytes": 1944766731, "agent": "ladrive_dinov2", "img": (224, 448)},
    "ladrive_vjepa": {"bytes": 2829794707, "agent": "ladrive_vjepa", "img": (256, 512)},
}
HIST = 4
POSES = 8

DEPS_MARKER = ".ladrive_deps_v1"
LADRIVE_DEPS = (
    "timm==1.0.15",
    "einops==0.8.1",
    "omegaconf==2.3.0",
    "antlr4-python3-runtime==4.9.3",
    "PyYAML==6.0.2",
)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path, rover: str = "ladrive_dinov2") -> Path:
    path = Path(folder) / CKPT_FILE
    want = VARIANTS[rover]["bytes"]
    if not (path.is_file() and path.stat().st_size == want):
        raise FileNotFoundError(
            f"LaDrive weight missing or not {want} bytes: {path}. "
            f"Run ROVER={rover} bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def _pip_install_target(deps_dir: Path, pkgs) -> None:
    import importlib.util, shutil
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    else:
        raise RuntimeError("Neither pip nor uv is available to install rover-local dependencies")
    subprocess.run(cmd, check=True)


def _stub_torchvision_if_missing() -> None:
    try:
        import torchvision  # noqa: F401
        return
    except ImportError:
        pass

    class _StubMod(types.ModuleType):
        def __getattr__(self, item):
            if item.startswith("__"):
                raise AttributeError(item)
            return object
    for sub in ("torchvision", "torchvision.ops", "torchvision.ops.misc", "torchvision.datasets",
                "torchvision.transforms", "torchvision.transforms.functional", "torchvision.models"):
        m = _StubMod(sub)
        m.__path__ = []
        m.__spec__ = importlib.machinery.ModuleSpec(sub, None, is_package=True)
        sys.modules[sub] = m
    sys.modules["torchvision.ops.misc"].FrozenBatchNorm2d = torch.nn.BatchNorm2d
    sys.modules["torchvision"].ops = sys.modules["torchvision.ops"]
    sys.modules["torchvision.ops"].misc = sys.modules["torchvision.ops.misc"]
    sys.modules["torchvision"].datasets = sys.modules["torchvision.datasets"]
    sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]

    class _Interp:
        NEAREST = "nearest"
        BILINEAR = "bilinear"
        BICUBIC = "bicubic"
        BOX = "box"
        HAMMING = "hamming"
        LANCZOS = "lanczos"
        NEAREST_EXACT = "nearest-exact"
    sys.modules["torchvision.transforms"].InterpolationMode = _Interp
    sys.modules["torchvision.transforms.functional"].InterpolationMode = _Interp
    sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]


def ensure_deps(deps_dir: Path) -> dict:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _pip_install_target(deps_dir, LADRIVE_DEPS)
        marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()
    _stub_torchvision_if_missing()
    import einops
    import omegaconf
    import timm
    return {"torch": torch.__version__, "timm": timm.__version__, "einops": einops.__version__,
            "omegaconf": omegaconf.__version__}


def _use_repo(repo: Path) -> None:
    s = str(repo)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for k in list(sys.modules):
        if k == "ladrive" or k.startswith("ladrive."):
            del sys.modules[k]


def load_model(repo: Path, ckpt_path: Path, rover: str = "ladrive_dinov2") -> tuple[torch.nn.Module, dict]:
    _use_repo(repo)
    from ladrive.checkpoint import build_model

    model = build_model(str(ckpt_path), agent=VARIANTS[rover]["agent"])
    model.float().eval()
    n = int(sum(p.numel() for p in model.parameters()))
    info = {
        "model": f"LaDrive ({'DINOv2 ViT-B/14-reg' if rover == 'ladrive_dinov2' else 'V-JEPA 2.1 ViT-L/16'}), navtrain",
        "params": n,
        "img_size": list(model.vfm.img_size),
        "frames_per_step": int(model.frames_per_step),
        "infer_steps": 1,
        "dtype": "torch.float32",
    }
    return model, info


def past_actions(history) -> torch.Tensor:
    """ladrive/features.py past_actions: deltas between consecutive history poses (current ego frame), first = second."""
    poses = torch.tensor([[float(v) for v in h[:3]] for h in (history or [])][-HIST:], dtype=torch.float32).reshape(-1, 3)
    if poses.shape[0] == 0:
        poses = torch.zeros(1, 3)
    while poses.shape[0] < HIST:
        poses = torch.cat([poses[:1], poses], dim=0)
    deltas = torch.cat([torch.zeros(1, 3), poses[1:] - poses[:-1]], dim=0)
    deltas[0] = deltas[1]
    return deltas[None]


def frames_tensor(images: list[np.ndarray], img_size) -> torch.Tensor:
    from PIL import Image

    def prep_image(image, size):  # = ladrive/preprocess.py prep_image (PIL resize, ImageNet norm)
        im = Image.fromarray(image).resize((size[1], size[0]))
        im = (np.asarray(im, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return torch.from_numpy(im).permute(2, 0, 1).contiguous()
    imgs = list(images)[-HIST:]
    while len(imgs) < HIST:
        imgs.insert(0, imgs[0])
    return torch.stack([prep_image(np.ascontiguousarray(im), tuple(img_size)) for im in imgs])[None]


def forward(model: torch.nn.Module, past_frames: torch.Tensor, actions: torch.Tensor, velocity, acceleration,
            command) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    vel = torch.tensor([list(velocity)], dtype=torch.float32, device=device)
    acc = torch.tensor([list(acceleration)], dtype=torch.float32, device=device)
    cmd = torch.tensor([list(command)], dtype=torch.float32, device=device)
    with torch.no_grad():
        deltas = model.plan(past_frames.to(device), actions.to(device), vel, acc, cmd, steps=1)
    poses = torch.cumsum(deltas.float()[0, :POSES], dim=0)[None].cpu()
    if not torch.isfinite(poses).all():
        raise RuntimeError("LaDrive trajectory has non-finite values")
    return poses, {}


class _LaDriveBase(Adapter):
    rover_key = "ladrive_dinov2"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "LaDrive")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover, self.rover)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt, self.rover)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device, "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        return {
            "past_frames": frames_tensor([f["cam_f0"] for f in frames], self.model.vfm.img_size),
            "past_actions": past_actions(ego.get("history")),
            "velocity": list(ego["velocity"]),
            "acceleration": list(ego["acceleration"]),
            "command": list(ego["command"]),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["past_frames"], inputs["past_actions"], inputs["velocity"],
                       inputs["acceleration"], inputs["command"])

    def single(self) -> dict:
        self.open()
        H, W = self.model.vfm.img_size
        grad = np.linspace(50, 200, 1920, dtype=np.float64)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        pf = frames_tensor([grad] * HIST, (H, W))
        pa = past_actions(None)
        traj, extra = forward(self.model, pf, pa, [0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        return {
            "state": "loaded",
            **self.info,
            "input": f"gradient 1920x1080 front camera x{HIST} history frames, straight command, zero speed",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }


class LaDriveDinov2Adapter(_LaDriveBase):
    rover_key = "ladrive_dinov2"


class LaDriveVjepaAdapter(_LaDriveBase):
    rover_key = "ladrive_vjepa"
