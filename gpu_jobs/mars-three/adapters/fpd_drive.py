"""FPD-Drive (arXiv:2610.13232), DINOv2 ViT-S FPDplanner proposal generator + 12-layer DDIM Refiner + native scorer.

Official code: CountNemoChan/FPD-Drive @2c41d8e7ca1b11305da13c137eef7e03fac881d7.
Official weights: Hugging Face countnemochan/FPD-Drive-ckpt base_v1.pt (123,500,239 B, sha256 110d173f...; 728 tensors,
self-contained including DINOv2 ViT-S + LoRA and DDIM Refiner).

Official test path (fpd_drive/model.py, configs/inference/base_v1.yaml) -> this adapter:
  cameras   cam_f0, cam_b0, cam_l0, cam_r0 (DrivoR order), 1148x672 RGB uint8, ImageNet norm.
  ego       (1, 1, 11) = [0, 0, 0, vx, vy, ax, ay, cmd0, cmd1, cmd2, cmd3].
  model     FPDDriveModel(cfg) in FP32 (no BF16, no FlashAttention; deterministic DDIM noise seed 27 per step).
  output    (1, 8, 3) poses at 0.5 s in the NAVSIM ego frame.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/CountNemoChan/FPD-Drive.git"
REPO_SHA = "2c41d8e7ca1b11305da13c137eef7e03fac881d7"
CKPT_FILE = "base_v1.pt"
CKPT_BYTES = 123500239

CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
IMG_W, IMG_H = 1148, 672
POSES = 8
STATUS_DIM = 11
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEPS_MARKER = ".fpd_drive_deps_v1"
FPD_DEPS = (
    "timm==1.0.15",
    "einops==0.8.1",
    "safetensors==0.5.3",
    "PyYAML==6.0.2",
    "omegaconf==2.3.0",
    "antlr4-python3-runtime==4.9.3",
)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(
            f"FPD-Drive weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=fpd_drive bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def _pip_install_target(deps_dir: Path, pkgs: tuple[str, ...] | list[str]) -> None:
    import importlib.util, shutil
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), *pkgs]
    else:
        raise RuntimeError("Neither pip nor uv is available to install rover-local dependencies")
    subprocess.run(cmd, check=True)


def ensure_deps(deps_dir: Path) -> dict:
    marker = deps_dir / DEPS_MARKER
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        _pip_install_target(deps_dir, FPD_DEPS)
        marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()

    # Stub optional navsim/pandas/msgpack imports pulled by fpd_drive/navsim.py when only _load_checkpoint_state_dict is used.
    for mod_name in ("pandas", "msgpack", "tqdm"):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                m = types.ModuleType(mod_name)
                m.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
                if mod_name == "tqdm":
                    m.tqdm = lambda x, *a, **k: x
                sys.modules[mod_name] = m

    import einops
    import omegaconf
    import safetensors
    try:
        import torchvision  # noqa: F401
    except ImportError:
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

    import timm

    return {
        "torch": torch.__version__,
        "timm": timm.__version__,
        "einops": einops.__version__,
        "safetensors": safetensors.__version__,
        "omegaconf": omegaconf.__version__,
    }


@contextlib.contextmanager
def _no_pretrained_download():
    import timm

    real = timm.create_model

    def create_model(name, *args, **kwargs):
        kwargs["pretrained"] = False
        kwargs.pop("pretrained_cfg_overlay", None)
        return real(name[len("timm/"):] if name.startswith("timm/") else name, *args, **kwargs)

    timm.create_model = create_model
    try:
        yield
    finally:
        timm.create_model = real


def _use_repo(repo: Path) -> None:
    s = str(repo)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for k in list(sys.modules):
        if k.startswith(("fpd_drive", "diffsynth")):
            del sys.modules[k]


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    _use_repo(repo)
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(repo / "configs/inference/base_v1.yaml")
    OmegaConf.set_struct(cfg, False)
    cfg.model.config.image_backbone.model_weights = None
    cfg.evaluation.dtype = "fp32"
    cfg.evaluation.ranking_precision = "fp32_sigmoid_numpy_fp64"
    cfg.evaluation.source = "scene_loader"

    from fpd_drive.model import FPDDriveModel, load_checkpoint

    with _no_pretrained_download():
        model = FPDDriveModel(cfg)
    load_checkpoint(model, str(ckpt_path))
    model.float().eval()
    info = {
        "model": "FPD-Drive base_v1 (DINOv2 ViT-S FPDplanner + 12-layer DDIM Refiner)",
        "params": int(sum(p.numel() for p in model.parameters())),
        "num_cams": int(model.fpd_planner.num_cams),
        "num_poses": int(cfg.model.config.num_poses),
        "ddim_steps": int(cfg.joint.refiner.num_inference_steps),
        "dtype": "torch.float32",
    }
    return model, info


def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    if len(images) != len(CAMS):
        raise ValueError(f"{len(images)} images, expected {len(CAMS)} ({CAMS})")
    arrs = []
    for name, im in zip(CAMS, images):
        if im.shape != (IMG_H, IMG_W, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name}: {im.shape} {im.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        arrs.append(((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arrs).astype(np.float32))[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    vec = torch.tensor([0.0, 0.0, 0.0, *velocity, *acceleration, *command], dtype=torch.float32)
    if vec.numel() != STATUS_DIM:
        raise ValueError(f"status has {vec.numel()} values, expected {STATUS_DIM}")
    return vec.reshape(1, 1, STATUS_DIM)


def forward(model: torch.nn.Module, image: torch.Tensor, status: torch.Tensor, token: str = "mars_step_0") -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {
        "image": image.to(device=device, dtype=torch.float32),
        "ego_status": status.to(device=device, dtype=torch.float32),
    }
    with torch.inference_mode():
        out = model(feats, [token])
    if isinstance(out, dict):
        traj = out["trajectory"]
    elif isinstance(out, tuple):
        traj = out[0]
    else:
        traj = out
    traj = traj.detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :]
    return traj, {}


class FPDDriveAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "FPD-Drive")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device, "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        last = frames[-1]
        return {
            "image": image_tensor([last[c] for c in CAMS]),
            "ego_status": status_tensor(ego["velocity"], ego["acceleration"], ego["command"]),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["image"], inputs["ego_status"], token=f"mars_step_{self.forwards}")

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        image = image_tensor([grad] * len(CAMS))
        status = status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        traj, extra = forward(self.model, image, status, token="single")
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 1148x672 x4 cameras, straight command, zero speed",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
