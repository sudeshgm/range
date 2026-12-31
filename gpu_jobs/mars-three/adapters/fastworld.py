"""FastWorld (arXiv:2611.28779), NAVSIM v1 camera-only ResNet-34 + BEVFormer + selective trajectory planner +
action-conditioned world utility.

Official code: MoyangSensei/FastWorld @79bd0f4db745ec1194a4e6c8e7850e026397d544.
Official weights: Google Drive file 17ajsxTVtJBcGohSmCtlDpiOhUfYgV_Aq -> fastworld_navsim_v1_92p2.pt (136,818,542 B,
sha256 fbf8caa5...; 456 self-contained tensors).

Official test path (src/fastworld/agent.py, release_frontend_fastworld.py, planner.py) -> this adapter:
  cameras   cam_b0, cam_f0, cam_l0, cam_r0 rendered at 0.4x NAVSIM 1920x1080 = 768x432 RGB uint8, channel-swapped
            ([2,1,0] per release_frontend_fastworld.py / mmcv imnormalize to_rgb=True), normalized with
            mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375), bottom-padded to 768x448 (divisor 32).
  lidar2img exact 4x4 projection matrices from registry.NAVSIM_RIG + intrinsics scaled by 0.4.
  ego       (1, 1, 11) = [0, 0, 0, vx, vy, ax, ay, cmd0, cmd1, cmd2, cmd3].
  model     FastWorldPlanner() in FP32 (no CUDA Graph / -O requirement, no BF16, no FlashAttention; pure-PyTorch
            multi_scale_deformable_attn_pytorch so no compiled mmcv CUDA extension is needed).
  output    (1, 8, 3) poses at 0.5 s in the NAVSIM ego frame.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import math
import os
import subprocess
import sys
import tarfile
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pinned_fetch
import registry
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/MoyangSensei/FastWorld.git"
REPO_SHA = "79bd0f4db745ec1194a4e6c8e7850e026397d544"
CKPT_FILE = "fastworld_navsim_v1_92p2.pt"
CKPT_BYTES = 136818542
WEIGHTS_EXPECTED = 456

CAMS = ("cam_b0", "cam_f0", "cam_l0", "cam_r0")
SCALE = 0.4
IMG_W, IMG_H = 768, 432
PAD_W, PAD_H = 768, 448
POSES = 8
STATUS_DIM = 11
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

MMCV_URL = "https://files.pythonhosted.org/packages/source/m/mmcv/mmcv-1.7.2.tar.gz"
MMCV_SHA256 = "2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be"

DEPS_MARKER = ".fastworld_deps_v1"
FASTWORLD_DEPS = (
    "timm==1.0.15",
    "einops==0.8.1",
    "safetensors==0.5.3",
    "PyYAML==6.0.2",
    "addict==2.4.0",
    "yapf==0.40.2",
    "packaging==24.2",
    "mmdet==2.28.2",
    "terminaltables==3.1.10",
    "scipy==1.15.2",
    "importlib-metadata==8.5.0",
    "platformdirs==4.3.6",
    "tomli==2.2.1",
    "six==1.17.0",
)


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(
            f"FastWorld weight missing or not {CKPT_BYTES} bytes: {path}. "
            "Run ROVER=fastworld bash gpu_jobs/mars-three/download_weights.sh first."
        )
    return path


def _stub_gui_and_optional() -> None:
    """Stub tkinter and matplotlib (headless GCP Python 3.10.12 has no tkinter) and cv2 if missing."""
    for name in ("tkinter", "_tkinter"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        class _MpStub(types.ModuleType):
            def __getattr__(self, item):
                if item.startswith("__"):
                    raise AttributeError(item)
                return object
        for sub in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches", "matplotlib.collections", "matplotlib.colors"):
            m = _MpStub(sub)
            m.__path__ = []
            m.__spec__ = importlib.machinery.ModuleSpec(sub, None, is_package=True)
            sys.modules[sub] = m
        sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
        sys.modules["matplotlib"].patches = sys.modules["matplotlib.patches"]
        sys.modules["matplotlib"].collections = sys.modules["matplotlib.collections"]
        sys.modules["matplotlib"].colors = sys.modules["matplotlib.colors"]
    try:
        import pycocotools  # noqa: F401
    except ImportError:
        pc = types.ModuleType("pycocotools")
        pc.__path__ = []
        sys.modules["pycocotools"] = pc
        sys.modules["pycocotools.mask"] = types.ModuleType("pycocotools.mask")
        sys.modules["pycocotools.coco"] = types.ModuleType("pycocotools.coco")
        sys.modules["pycocotools.cocoeval"] = types.ModuleType("pycocotools.cocoeval")
    try:
        import cv2  # noqa: F401
    except ImportError:
        class _Cv2Stub(types.ModuleType):
            def __getattr__(self, item):
                if item.startswith("__"):
                    raise AttributeError(item)
                return 0
        sys.modules["cv2"] = _Cv2Stub("cv2")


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
        _pip_install_target(deps_dir, FASTWORLD_DEPS)
        marker.write_text("ok\n")

    mmcv_src = deps_dir / "mmcv-1.7.2"
    if not (mmcv_src / "mmcv" / "__init__.py").is_file():
        tar = deps_dir / "mmcv-1.7.2.tar.gz"
        urllib.request.urlretrieve(MMCV_URL, tar)
        digest = hashlib.sha256(tar.read_bytes()).hexdigest()
        if digest != MMCV_SHA256:
            raise RuntimeError(f"mmcv-1.7.2.tar.gz sha256 {digest} != {MMCV_SHA256}")
        with tarfile.open(tar) as handle:
            try:
                handle.extractall(deps_dir, filter="data")
            except TypeError:
                handle.extractall(deps_dir)
        tar.unlink(missing_ok=True)

    for p in (str(deps_dir), str(mmcv_src)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()
    _stub_gui_and_optional()

    for name in [m for m in sys.modules if m == "mmcv" or m.startswith("mmcv.")]:
        del sys.modules[name]
    # mmcv imports torch.utils.cpp_extension -> setuptools; on Ubuntu's py3.10 the setuptools
    # _distutils_hack asserts when stdlib distutils is already loaded. Use stdlib distutils.
    os.environ["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"
    import mmcv
    import mmcv.utils.ext_loader as ext_loader

    class _MissingExt:
        def __init__(self, name: str) -> None:
            self._name = name

        def __getattr__(self, attr: str):
            raise RuntimeError(f"compiled mmcv op {self._name}.{attr} is not built")

    real_load_ext = ext_loader.load_ext

    def _load_ext(name, funcs):
        try:
            return real_load_ext(name, funcs)
        except (ImportError, AssertionError, ModuleNotFoundError):
            return _MissingExt(name)

    ext_loader.load_ext = _load_ext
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
    _install_mmcv_ops_msda()

    return {"torch": torch.__version__, "mmcv": mmcv.__version__, "timm": timm.__version__}


def _multi_scale_deformable_attn_pytorch(
    value: torch.Tensor,
    value_spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact pure-PyTorch implementation of mmcv.ops.multi_scale_deformable_attn.multi_scale_deformable_attn_pytorch."""
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, num_heads, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([int(h) * int(w) for h, w in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level, (h_, w_) in enumerate(value_spatial_shapes):
        h_i, w_i = int(h_), int(w_)
        value_l_ = value_list[level].flatten(2).transpose(1, 2).reshape(bs * num_heads, embed_dims, h_i, w_i)
        sampling_grid_l_ = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = F.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(
        bs * num_heads, 1, num_queries, num_levels * num_points
    )
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(
        bs, num_heads * embed_dims, num_queries
    )
    return output.transpose(1, 2).contiguous()


def _install_mmcv_ops_msda() -> None:
    import mmcv
    class _OpsMod(types.ModuleType):
        def __getattr__(self, item):
            if item.startswith("__"):
                raise AttributeError(item)
            return object
    ops_mod = _OpsMod("mmcv.ops")
    ops_mod.__path__ = []
    ops_mod.__spec__ = importlib.machinery.ModuleSpec("mmcv.ops", None, is_package=True)
    msda_mod = types.ModuleType("mmcv.ops.multi_scale_deformable_attn")
    msda_mod.__spec__ = importlib.machinery.ModuleSpec("mmcv.ops.multi_scale_deformable_attn", None)
    msda_mod.multi_scale_deformable_attn_pytorch = _multi_scale_deformable_attn_pytorch
    msda_mod.MultiScaleDeformableAttention = object
    ops_mod.multi_scale_deformable_attn = msda_mod
    ops_mod.multi_scale_deformable_attn_pytorch = _multi_scale_deformable_attn_pytorch
    mmcv.ops = ops_mod
    sys.modules["mmcv.ops"] = ops_mod
    sys.modules["mmcv.ops.multi_scale_deformable_attn"] = msda_mod
    class _MmcvOpsFinder:
        def find_spec(self, fullname, path, target=None):
            if fullname.startswith("mmcv.ops.") and fullname not in sys.modules:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None
        def create_module(self, spec):
            return _OpsMod(spec.name)
        def exec_module(self, module):
            pass
    sys.meta_path.append(_MmcvOpsFinder())
    import mmcv.cnn.bricks.transformer as _mbt
    if not hasattr(_mbt, "MultiScaleDeformableAttention"):
        _mbt.MultiScaleDeformableAttention = object


def _force_pytorch_msda() -> None:
    """Replace FastWorld's CUDA MultiScaleDeformableAttnFunction with mmcv's pure-PyTorch implementation."""
    from mmcv.ops.multi_scale_deformable_attn import multi_scale_deformable_attn_pytorch
    import fastworld.models.bevformer.multi_scale_deformable_attn_function as fw_msda

    class _PytorchMSDA:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=64):
            return multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    fw_msda.MultiScaleDeformableAttnFunction_fp32 = _PytorchMSDA
    fw_msda.MultiScaleDeformableAttnFunction_fp16 = _PytorchMSDA
    for name, mod in list(sys.modules.items()):
        if mod is not None and name.startswith("fastworld."):
            for attr in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16"):
                if hasattr(mod, attr):
                    setattr(mod, attr, _PytorchMSDA)
            if hasattr(mod, "multi_scale_deformable_attn_pytorch"):
                setattr(mod, "multi_scale_deformable_attn_pytorch", _multi_scale_deformable_attn_pytorch)


def build_lidar2img() -> torch.Tensor:
    """(1, 4, 4, 4) lidar2img for [cam_b0, cam_f0, cam_l0, cam_r0] from registry.NAVSIM_RIG scaled by 0.4."""
    K = np.array([[1545.0, 0.0, 960.0], [0.0, 1545.0, 560.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    scale = np.eye(4, dtype=np.float64)
    scale[0, 0] = SCALE
    scale[1, 1] = SCALE
    mats = []
    for name in CAMS:
        fwd, left, up, yaw_deg, pitch_deg = registry.NAVSIM_RIG[name]
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Camera optical axis (+z_cam) points along yaw (left+) then pitch (down+) in NAVSIM ego (x fwd, y left, z up).
        # x_cam = right, y_cam = down, z_cam = forward.
        z_ego = np.array([cy * cp, sy * cp, -sp], dtype=np.float64)
        x_ego = np.array([sy, -cy, 0.0], dtype=np.float64)
        y_ego = np.cross(z_ego, x_ego)
        R_c2e = np.stack([x_ego, y_ego, z_ego], axis=1)  # sensor2lidar_rotation
        t_c2e = np.array([fwd, left, up], dtype=np.float64)
        R_e2c = R_c2e.T
        t_e2c = -(R_e2c @ t_c2e)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_e2c
        T[:3, 3] = t_e2c
        V = np.eye(4, dtype=np.float64)
        V[:3, :3] = K
        mats.append((scale @ (V @ T)).astype(np.float32))
    return torch.from_numpy(np.stack(mats))[None]


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    src = str(repo / "src")
    while src in sys.path:
        sys.path.remove(src)
    sys.path.insert(0, src)
    for k in list(sys.modules):
        if k == "fastworld" or k.startswith("fastworld."):
            del sys.modules[k]

    from fastworld.planner import FastWorldPlanner

    _force_pytorch_msda()
    model = FastWorldPlanner()
    _force_pytorch_msda()

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if saved.get("format") != "fastworld_navsim_v1_inference":
        raise ValueError(f"Unexpected FastWorld checkpoint format: {saved.get('format')!r}")
    sd = saved["state_dict"]
    if len(sd) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"FastWorld expected {WEIGHTS_EXPECTED} tensors, got {len(sd)}")
    model.load_state_dict(sd, strict=True)
    model.float().eval().requires_grad_(False)

    info = {
        "model": "FastWorld NAVSIM v1 (ResNet-34 + BEVFormer + selective planner + ActionFutureWorld)",
        "weights_matched": f"{len(sd)}/{len(model.state_dict())}",
        "params": int(sum(p.numel() for p in model.parameters())),
        "num_cams": len(CAMS),
        "num_poses": POSES,
        "dtype": "torch.float32",
        "msda": "pure-PyTorch multi_scale_deformable_attn_pytorch",
    }
    return model, info


def image_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """[cam_b0, cam_f0, cam_l0, cam_r0] 768x432 uint8 RGB -> (1, 4, 3, 448, 768) float32."""
    if len(images) != len(CAMS):
        raise ValueError(f"{len(images)} images, expected {len(CAMS)} ({CAMS})")
    arrs = []
    for name, im in zip(CAMS, images):
        if im.shape != (IMG_H, IMG_W, 3) or im.dtype != np.uint8:
            raise ValueError(f"{name}: {im.shape} {im.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        # Matches release_frontend_fastworld.py: image[:, [2, 1, 0]] - MEAN, / STD, pad bottom to 448
        norm = (im[:, :, [2, 1, 0]].astype(np.float32) - MEAN) / STD
        arrs.append(norm.transpose(2, 0, 1))
    t = torch.from_numpy(np.stack(arrs).astype(np.float32))
    t = F.pad(t, (0, PAD_W - IMG_W, 0, PAD_H - IMG_H), value=0.0)
    return t[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    vec = torch.tensor([0.0, 0.0, 0.0, *velocity, *acceleration, *command], dtype=torch.float32)
    if vec.numel() != STATUS_DIM:
        raise ValueError(f"status has {vec.numel()} values, expected {STATUS_DIM}")
    return vec.reshape(1, 1, STATUS_DIM)


def forward(model: torch.nn.Module, camera_feature: torch.Tensor, img_shape: torch.Tensor,
            lidar2img: torch.Tensor, ego_status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {
        "camera_feature": camera_feature.to(device=device, dtype=torch.float32),
        "img_shape": img_shape.to(device=device, dtype=torch.float32),
        "lidar2img": lidar2img.to(device=device, dtype=torch.float32),
        "ego_status": ego_status.to(device=device, dtype=torch.float32),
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


class FastWorldAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "FastWorld")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def prepare_preprocess(self) -> None:
        self._lidar2img = build_lidar2img()
        self._img_shape = torch.tensor([[[float(PAD_H), float(PAD_W), 3.0]] * len(CAMS)], dtype=torch.float32)

    def load(self) -> None:
        self.prepare_preprocess()
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device, "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        last = frames[-1]
        return {
            "camera_feature": image_tensor([last[c] for c in CAMS]),
            "img_shape": self._img_shape,
            "lidar2img": self._lidar2img,
            "ego_status": status_tensor(ego["velocity"], ego["acceleration"], ego["command"]),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(
            self.model,
            inputs["camera_feature"],
            inputs["img_shape"],
            inputs["lidar2img"],
            inputs["ego_status"],
        )

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        cam = image_tensor([grad] * len(CAMS))
        status = status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        traj, extra = forward(self.model, cam, self._img_shape, self._lidar2img, status)
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 768x432 (padded 768x448) x4 cameras, straight command, zero speed",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
