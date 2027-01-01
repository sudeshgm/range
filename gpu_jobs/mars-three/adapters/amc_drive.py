"""AMC-Drive (NAVSIM v1, PDMS 93.9), V-JEPA 2 ViT-L video backbone + BEVFormer-style deformable decoder + proposal scorer.

Official code: lumen2023/AMC-Drive @d15fa539bf0db761c875d085af38b29b3376a6a8 (navsim_v1_overlay).
V-JEPA 2 backbone code: facebookresearch/vjepa2 @204698b45b3712590f06245fbfba32d3be539812 (the encoder builds it from
./vjepa2 relative to the working directory; the adapter imports it from the pinned checkout instead).
Official weights: Hugging Face Lumen-SEU/AMC-Drive-NAVSIM-v1 checkpoints/AMC-Drive_navsimv1_pdms93.9.ckpt
  (1,245,121,396 B, sha256 2fc81a59...; FP32, 495 tensors, self-contained including the V-JEPA 2 ViT-L backbone).

Official test path (amc_drive_features.py, bev_feature_build.py, amc_drive_model.py) -> this adapter:
  cameras   BEV branch: cam_b0, cam_f0, cam_l0, cam_r0 of the current frame at 1920x1080 RGB, mmcv imnormalize
            (mean 123.675/116.28/103.53, std 58.395/57.12/57.375, to_rgb=True channel swap), scale 0.4 -> 768x432,
            pad to 768x448. Front branch: cam_f0 of the previous and current frame, rows [28:-28], cv2 resize to
            512x256, ToTensor, ImageNet norm. The LiDAR feature builder is defined but never called.
  lidar2img 4x4 projections from registry.NAVSIM_RIG + intrinsics scaled by 0.4 (model keeps index 1 = cam_f0).
  ego       (1, T, 11) = [pose(3), velocity(2), acceleration(2), driving_command(4)]; model uses the last frame,
            current pose in its own frame = [0, 0, 0].
  model     AMCDriveModel in FP32 on CPU / FP16 on CUDA (no BF16); pure-PyTorch deformable attention.
  output    (1, 8, 3) poses at 0.5 s in the NAVSIM ego frame.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import math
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
from adapters.distutils_compat import prepare_distutils_for_mmcv

REPO = "https://github.com/lumen2023/AMC-Drive.git"
REPO_SHA = "d15fa539bf0db761c875d085af38b29b3376a6a8"
VJEPA_REPO = "https://github.com/facebookresearch/vjepa2.git"
VJEPA_SHA = "204698b45b3712590f06245fbfba32d3be539812"
CKPT_FILE = "checkpoints/AMC-Drive_navsimv1_pdms93.9.ckpt"
CKPT_BYTES = 1245121396

CAMS = ("cam_b0", "cam_f0", "cam_l0", "cam_r0")
SCALE = 0.4
IMG_W, IMG_H = 1920, 1080
POSES = 8
STATUS_DIM = 11

MMCV_URL = "https://files.pythonhosted.org/packages/source/m/mmcv/mmcv-1.7.2.tar.gz"
MMCV_SHA256 = "2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be"

DEPS_MARKER = ".amc_drive_deps_v1"
AMC_DEPS = (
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


def ensure_vjepa(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, VJEPA_REPO, VJEPA_SHA)


def ensure_weights(folder: Path) -> Path:
    folder = Path(folder)
    for path in (folder / CKPT_FILE, folder / "amc_drive" / CKPT_FILE, folder / Path(CKPT_FILE).name):
        if path.is_file() and path.stat().st_size == CKPT_BYTES:
            return path
    raise FileNotFoundError(
        f"AMC-Drive weight missing or not {CKPT_BYTES} bytes under {folder}. "
        "Run ROVER=amc_drive bash gpu_jobs/mars-three/download_weights.sh first."
    )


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
        _pip_install_target(deps_dir, AMC_DEPS)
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
    prepare_distutils_for_mmcv()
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
    prepare_distutils_for_mmcv()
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
    deform_mod = types.ModuleType("mmcv.ops.multi_scale_deform_attn")
    deform_mod.__spec__ = importlib.machinery.ModuleSpec("mmcv.ops.multi_scale_deform_attn", None)
    deform_mod.multi_scale_deformable_attn_pytorch = _multi_scale_deformable_attn_pytorch
    deform_mod.MultiScaleDeformableAttention = object
    ops_mod.multi_scale_deform_attn = deform_mod
    sys.modules["mmcv.ops.multi_scale_deform_attn"] = deform_mod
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
    """Route AMC-Drive's CUDA MultiScaleDeformableAttnFunction through the pure-PyTorch implementation."""
    import navsim.agents.amc_drive.bevformer.multi_scale_deformable_attn_function as fn

    def forward(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step=64):
        return _multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    for name in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16"):
        cls = getattr(fn, name, None)
        if cls is not None:
            cls.forward = staticmethod(forward)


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



def _stub_nuplan() -> None:
    try:
        import nuplan  # noqa: F401
        return
    except ImportError:
        pass
    from enum import Enum

    class TrajectorySampling:
        def __init__(self, num_poses=None, time_horizon=4, interval_length=0.5):
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = num_poses if num_poses is not None else int(time_horizon / interval_length)

    class _Any(Enum):
        LANE = 1
        INTERSECTION = 2
        WALKWAYS = 3
        LANE_CONNECTOR = 4
        CZONE_SIGN = 5
        BARRIER = 6
        TRAFFIC_CONE = 7
        GENERIC_OBJECT = 8
        VEHICLE = 9
        PEDESTRIAN = 10

    mods = {
        "nuplan": None,
        "nuplan.common": None,
        "nuplan.common.actor_state": None,
        "nuplan.common.maps": None,
        "nuplan.planning": None,
        "nuplan.planning.simulation": None,
        "nuplan.planning.simulation.trajectory": None,
    }
    for n in mods:
        m = types.ModuleType(n)
        m.__path__ = []
        m.__spec__ = importlib.machinery.ModuleSpec(n, None, is_package=True)
        sys.modules[n] = m
    t = types.ModuleType("nuplan.common.actor_state.tracked_objects_types")
    t.__spec__ = importlib.machinery.ModuleSpec(t.__name__, None)
    t.TrackedObjectType = _Any
    sys.modules[t.__name__] = t
    a = types.ModuleType("nuplan.common.maps.abstract_map")
    a.__spec__ = importlib.machinery.ModuleSpec(a.__name__, None)
    a.SemanticMapLayer = _Any
    sys.modules[a.__name__] = a
    ts = types.ModuleType("nuplan.planning.simulation.trajectory.trajectory_sampling")
    ts.__spec__ = importlib.machinery.ModuleSpec(ts.__name__, None)
    ts.TrajectorySampling = TrajectorySampling
    sys.modules[ts.__name__] = ts


def load_model(repo: Path, vjepa: Path, ckpt_path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    _stub_nuplan()
    overlay = str(Path(repo) / "navsim_v1_overlay")
    for pth in (overlay, str(Path(vjepa).parent), str(vjepa)):
        while pth in sys.path:
            sys.path.remove(pth)
        sys.path.insert(0, pth)
    importlib.invalidate_caches()

    # The encoder reads ./vjepa2/configs/eval/vitl/in1k.yaml relative to the working directory.
    import yaml
    real_open = open
    cfg_path = Path(vjepa) / "vjepa2" / "configs" / "eval" / "vitl" / "in1k.yaml"
    if not cfg_path.is_file():
        cfg_path = Path(vjepa) / "configs" / "eval" / "vitl" / "in1k.yaml"

    def patched_open(file, *a, **kw):
        if isinstance(file, (str, Path)) and str(file).endswith("vjepa2/configs/eval/vitl/in1k.yaml") and not Path(file).is_file():
            file = cfg_path
        return real_open(file, *a, **kw)

    import builtins
    builtins.open = patched_open
    try:
        from navsim.agents.amc_drive.amc_drive_model import AMCDriveModel
        from navsim.agents.amc_drive.amc_drive_config import AMCDriveConfig
        _force_pytorch_msda()
        model = AMCDriveModel(AMCDriveConfig())
    finally:
        builtins.open = real_open
    _force_pytorch_msda()

    saved = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, mmap=True)
    sd = saved["state_dict"] if "state_dict" in saved else saved
    sd = {k[len("_pad_model."):] if k.startswith("_pad_model.") else k: v for k, v in sd.items()}
    sd = {k[len("agent."):] if k.startswith("agent.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing]
    if missing or unexpected:
        raise RuntimeError(f"AMC-Drive checkpoint mismatch: missing {missing[:5]} ({len(missing)}) unexpected {list(unexpected)[:5]} ({len(unexpected)})")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    info = {
        "model": "AMC-Drive NAVSIM v1 (V-JEPA 2 ViT-L + deformable decoder + proposal scorer)",
        "checkpoint_tensors": f"{len(sd)}/{len(model.state_dict())}",
        "params": int(sum(p.numel() for p in model.parameters())),
        "weights": "real Lumen-SEU/AMC-Drive-NAVSIM-v1 pdms93.9",
        "dtype": str(dtype),
    }
    return model, info


def _front(im: np.ndarray) -> torch.Tensor:
    import cv2
    from torchvision import transforms
    f0 = im[28:-28]
    resized = cv2.resize(f0, (512, 256))
    t = transforms.ToTensor()(np.ascontiguousarray(resized))
    return transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))(t)


def bev_tensor(images: list[np.ndarray]) -> torch.Tensor:
    import cv2
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    arrs = []
    for im in images:
        img = im.astype(np.float32)[:, :, ::-1]  # mmcv imnormalize to_rgb=True
        img = (img - mean) / std
        img = cv2.resize(img, (int(img.shape[1] * SCALE), int(img.shape[0] * SCALE)))
        arrs.append(img.transpose(2, 0, 1))
    t = torch.from_numpy(np.stack(arrs).astype(np.float32))
    h, w = t.shape[-2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    return F.pad(t, (0, pw, 0, ph))[None]


def status_tensor(velocity, acceleration, command) -> torch.Tensor:
    vec = torch.tensor([0.0, 0.0, 0.0, *velocity, *acceleration, *command], dtype=torch.float32)
    return vec.reshape(1, 1, STATUS_DIM)


def forward(model, camera_feature, front_prev, front_cur, img_shape, lidar2img, ego_status):
    p = next(model.parameters())
    feats = {
        "camera_feature": camera_feature.to(p.device, p.dtype),
        "camera_feature_1": front_cur.to(p.device, p.dtype),
        "camera_feature_2": front_prev.to(p.device, p.dtype),
        "img_shape": img_shape.to(p.device),
        "lidar2img": lidar2img.to(p.device, p.dtype),
        "ego_status": ego_status.to(p.device, p.dtype),
    }
    with torch.inference_mode():
        out = model(feats)
    traj = out["trajectory"].detach().float().cpu()
    if traj.ndim == 2:
        traj = traj[None]
    return traj[:, :POSES, :], {"finite": bool(torch.isfinite(traj).all())}


class AMCDriveAdapter(Adapter):
    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "AMC-Drive")
        self.vjepa = ensure_vjepa(self.cache / "repos" / "vjepa2")
        self.deps = ensure_deps(self.cache / "pydeps" / self.rover)
        self.ckpt = ensure_weights(self.cache / "weights" / self.rover)

    def prepare_preprocess(self) -> None:
        self._lidar2img = build_lidar2img()
        self._img_shape = torch.tensor([[[448.0, 768.0, 3.0]] * len(CAMS)], dtype=torch.float32)

    def load(self) -> None:
        self.prepare_preprocess()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, info = load_model(self.repo, self.vjepa, self.ckpt, self.device)
        self.info = {**info, "device": f"{self.device} {'fp16' if self.device == 'cuda' else 'fp32'}", "deps": self.deps}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        prev = frames[-2] if len(frames) >= 2 else frames[-1]
        last = frames[-1]
        return {
            "camera_feature": bev_tensor([last[c] for c in CAMS]),
            "front_prev": _front(prev["cam_f0"])[None],
            "front_cur": _front(last["cam_f0"])[None],
            "img_shape": self._img_shape,
            "lidar2img": self._lidar2img,
            "ego_status": status_tensor(ego["velocity"], ego["acceleration"], ego["command"]),
        }

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["front_prev"], inputs["front_cur"],
                       inputs["img_shape"], inputs["lidar2img"], inputs["ego_status"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        cam = bev_tensor([grad] * len(CAMS))
        fr = _front(grad)[None]
        status = status_tensor([6.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        traj, extra = forward(self.model, cam, fr, fr, self._img_shape, self._lidar2img, status)
        return {
            "state": "loaded",
            **self.info,
            "input": "gradient 1920x1080 x4 cameras (front x2 history), straight command, 6 m/s",
            "poses": int(traj.shape[1]),
            "first_pose": [round(float(x), 4) for x in traj[0, 0]],
            "last_pose": [round(float(x), 4) for x in traj[0, -1]],
            **extra,
            "command": legacy_single_command(traj),
        }
