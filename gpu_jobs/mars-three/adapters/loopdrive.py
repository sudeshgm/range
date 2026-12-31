"""LoopDrive (Weng, Li, Zhao et al., arXiv:2612.06316), Compact End-to-End Autonomous Driving with Selectively Looped
Transformers, built on DrivoR.

Official code: AFARI-Research/LoopDrive @2626255371cb87053c79132b44a6f7cb38551e4d.
Official weights: Hugging Face AFARI-Research/LoopDrive weights/navtest-simscale134k-max-best.ckpt (85,044,070 B,
sha256 db40579f...; 315 self-contained tensors including DINOv2 ViT-S + LoRA).

Official test path (navsim/agents/loopdrive/agent.py) -> this adapter:
  cameras   cam_f0, cam_b0, cam_l0, cam_r0 (DrivoRFeatureBuilder order), 1148x672 RGB uint8, ImageNet norm.
  ego       (1, 1, 11) = [0, 0, 0, vx, vy, ax, ay, cmd0, cmd1, cmd2, cmd3].
  model     LoopDriveModel(config, variant="main") with encoder_count=10, trajectory_count=8, scorer_count=8
            (configs/navtest.yaml), merge_adapters(). FP32 on CPU/GPU (no BF16, no FlashAttention).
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

import navsim_path
import pinned_fetch
import registry
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/AFARI-Research/LoopDrive.git"
REPO_SHA = "2626255371cb87053c79132b44a6f7cb38551e4d"
CKPT_FILE = "weights/navtest-simscale134k-max-best.ckpt"
CKPT_BYTES = 85044070
CKPT_PREFIX = "model."
WEIGHTS_EXPECTED = 315

CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
IMG_W, IMG_H = 1148, 672
POSES = 8
STATUS_DIM = 11
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ENCODER_COUNT = 10
TRAJECTORY_COUNT = 8
SCORER_COUNT = 8

DEPS_MARKER = ".loopdrive_deps_v1"
LOOPDRIVE_DEPS = (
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
            f"LoopDrive weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=loopdrive bash gpu_jobs/mars-three/download_weights.sh first."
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
        _pip_install_target(deps_dir, LOOPDRIVE_DEPS)
        marker.write_text("ok\n")
    s = str(deps_dir)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    importlib.invalidate_caches()

    # Stub hydra.utils.instantiate and pytorch_lightning.utilities.rank_zero_only if absent.
    if "hydra" not in sys.modules:
        hydra_pkg = types.ModuleType("hydra")
        hydra_pkg.__path__ = []
        hydra_utils = types.ModuleType("hydra.utils")

        def _instantiate(cfg, *args, **kwargs):
            target = cfg.get("_target_") if isinstance(cfg, dict) else getattr(cfg, "_target_", None)
            if not target:
                return cfg
            mod_name, cls_name = target.rsplit(".", 1)
            cls = getattr(importlib.import_module(mod_name), cls_name)
            params = {k: v for k, v in dict(cfg).items() if k != "_target_"}
            params.update(kwargs)
            return cls(*args, **params)

        hydra_utils.instantiate = _instantiate
        hydra_pkg.utils = hydra_utils
        sys.modules["hydra"] = hydra_pkg
        sys.modules["hydra.utils"] = hydra_utils

    if "pytorch_lightning" not in sys.modules:
        pl = types.ModuleType("pytorch_lightning")
        pl.__path__ = []
        util = types.ModuleType("pytorch_lightning.utilities")
        util.rank_zero_only = lambda fn: fn
        pl.utilities = util
        sys.modules["pytorch_lightning"] = pl
        sys.modules["pytorch_lightning.utilities"] = util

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


def _read_config(repo: Path):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(repo / "navsim/agents/loopdrive/planner.yaml").config
    navtest = OmegaConf.load(repo / "configs/navtest.yaml")
    OmegaConf.set_struct(cfg, False)
    for k, v in navtest.selector.items():
        cfg[k] = float(v)
    cfg["long_trajectory_additional_poses"] = int(navtest.get("long_trajectory_poses", 2))
    cfg["image_backbone"]["model_weights"] = None
    return cfg


def build_model(repo: Path):
    s = str(repo)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for k in list(sys.modules):
        if k == "navsim" or k.startswith("navsim."):
            del sys.modules[k]
    for pkg_name, pkg_dir in (("navsim", repo / "navsim"), ("navsim.agents", repo / "navsim" / "agents")):
        m = types.ModuleType(pkg_name)
        m.__path__ = [str(pkg_dir)]
        m.__spec__ = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
        sys.modules[pkg_name] = m
    sys.modules["navsim"].agents = sys.modules["navsim.agents"]
    cfg = _read_config(repo)
    from navsim.agents.loopdrive.model import LoopDriveModel

    with _no_pretrained_download():
        model = LoopDriveModel(cfg, variant="main")
    return model, cfg


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, cfg = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(
            f"LoopDrive checkpoint mismatch: {len(state)} tensors, missing={len(missing)} {missing[:5]}, "
            f"unexpected={len(unexpected)} {unexpected[:5]}, wrong={len(wrong)} {wrong[:5]}"
        )
    model.load_state_dict(state, strict=True)
    model.set_inference_counts(ENCODER_COUNT, TRAJECTORY_COUNT, SCORER_COUNT)
    model.merge_adapters()
    model.float().eval()
    info = {
        "model": "LoopDrive (DINOv2 ViT-S selectively looped transformer + LoRA, navtest-simscale134k-max)",
        "weights_matched": f"{len(state)}/{len(own)}",
        "params": int(sum(p.numel() for p in model.parameters())),
        "num_cams": int(model.num_cams),
        "num_poses": int(cfg.num_poses),
        "encoder_count": ENCODER_COUNT,
        "trajectory_count": TRAJECTORY_COUNT,
        "scorer_count": SCORER_COUNT,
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


def forward(model: torch.nn.Module, image: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {
        "image": image.to(device=device, dtype=torch.float32),
        "ego_status": status.to(device=device, dtype=torch.float32),
    }
    with torch.inference_mode():
        out = model(feats)
    traj = out["trajectory"].detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    traj = traj[:, :POSES, :]
    extra = {}
    if "pdm_score" in out and torch.is_tensor(out["pdm_score"]):
        extra["max_pdm_score"] = round(float(out["pdm_score"].max().item()), 4)
    return traj, extra


class LoopDriveAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "LoopDrive")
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
        return forward(self.model, inputs["image"], inputs["ego_status"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        image = image_tensor([grad] * len(CAMS))
        status = status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        traj, extra = forward(self.model, image, status)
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
