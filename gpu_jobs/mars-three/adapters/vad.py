"""VAD (Vectorized Scene Representation for Efficient Autonomous Driving; Jiang, Chen et al., ICCV 2023), the official
nuScenes VAD-Base: config projects/configs/VAD/VAD_base_stage_2.py from hustvl/VAD (Apache-2.0) @1688c4b1, checkpoint
VAD_base.pth from the README's Google Drive link (707,221,363 bytes, sha256 4086547b...; README: R50, avg L2 0.72 m,
collision 0.22 %). 1062/1062 tensors, 58.4M parameters. CPU/GPU FP32.

Runtime library. hustvl/VAD needs mmcv-full 1.4 / mmdet 2.14 / mmdet3d 0.17.1 (compiled CUDA ops, no build for this
torch). Bench2DriveZoo (Thinklab-SJTU, branch uniad/vad @498c1f79, CC BY-NC-ND 4.0) merged those libraries into one
pure-Python `mmcv` package that runs on current torch, and ported VAD into it. Its VAD_head.py, VAD_transformer.py and
spatial_cross_attention.py are line-identical to hustvl/VAD's (imports aside); temporal_self_attention.py and
encoder.py differ only in comments / passing img_metas explicitly; detectors/VAD.py adds a prev_frame_num option (0
here, the hustvl behaviour) and guards the GT-metric block with `gt_attr_labels is not None`. Only its mmcv/ folder is
checked out (sparse). Nothing is compiled:
  - mmcv._ext and the other compiled extension modules are empty stubs (none is used on this inference path);
  - every multi-scale deformable attention call uses mmcv's own pure-PyTorch multi_scale_deformable_attn_pytorch
    (the CPU path of the same modules); on CUDA the compiled kernel is replaced by it too (same maths, FP32); it is
    run over the queries in chunks (identical numbers, bounded memory: unchunked it needs ~6 GB on the BEV encoder);
  - training / dataset / evaluation-only third-party imports that are not installed (nuscenes, pycocotools, numba,
    ...) resolve to empty stubs, only when imported from inside that library; addict.Dict gets a 30-line stand-in
    if absent (mmcv's ConfigDict base). The list is logged in the adapter info.

Official test path (VADCustomNuScenesDataset test pipeline + VAD.forward_test, video_test_mode=True) -> this adapter:
  images  6 cameras CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT (1600x900),
          NormalizeMultiviewImage (mean 123.675, 116.28, 103.53, std 58.395, 57.12, 57.375, to RGB),
          RandomScaleImageMultiViewImage 0.8 (1280x720; lidar2img = diag(0.8, 0.8, 1, 1) @ K @ lidar2cam),
          PadMultiViewImage size_divisor 32 (1280x736, zeros at the bottom)
  can_bus 18 values per frame: ego2global translation (3), ego2global rotation quaternion (4), CAN pose accel (3),
          rotation_rate (3), vel (3), patch angle (rad), patch angle (deg); forward_test turns translation and the
          last value into deltas against the previous frame (zeros on the first frame of a scene) and the BEV
          encoder shifts / rotates the previous BEV by them; the 18 values also go through can_bus_mlp
  command ego_fut_cmd one-hot (Right, Left, Straight); it does not enter the network: the planning head outputs one
          3 s trajectory per command (ego_fut_preds, 3 x 6 x 2 offsets) and the command picks one
  output  ego_fut_preds[cmd].cumsum(-2): 6 positions 0.5 s apart in the current LiDAR frame (x right, y forward)
          (the compute_planner_metric_stp3 convention)
GT inputs of the test pipeline (gt_bboxes_3d, ego_fut_trajs, gt_attr_labels: metrics only) are not passed;
ego_his_trajs and ego_lcf_feat are unused by this config (ego_his_encoder None, ego_lcf_feat_idx None).

Mapping of our inputs (each choice written down here and in registry.py / infer.py):
  - cameras: rendered at the real nuScenes rig (registry.NUSCENES_RIG, one n015 calibration) directly at 1280x720 with
    K x 0.8, so the official lidar2img for that rig is exact for our pixels. Rendering at the final size replaces the
    resize of a 1600x900 image (no resampling blur; same geometry). lidar2img = K' @ inv(cam2ego) @ lidar2ego with
    cam2ego built from the rendered pose (yaw, pitch, offsets; roll 0 as rendered) and the sample's real lidar2ego.
  - temporal BEV: one call = a fresh 4-keyframe "scene": the 3 previous frames (0.5 s apart, the training
    queue_length 4) then the current one, each through VAD.forward_test in order (prev_bev / deltas exactly as the
    official test loop builds them inside a scene). The model state is reset before every call, so a call never
    depends on an earlier call and replays are deterministic.
  - can_bus: from ego["can_bus_frames"] (infer.EgoTrack.can_frame: the rover's own simulated pose and motion only).
    Translation = world (x, -z, height); quaternion = yaw (world, left+) * pitch * roll of the body; accel = body
    acceleration (x forward, y left) plus the world's gravity seen in the body frame (nuScenes CAN pose accel includes
    gravity, z ~ 9.8 there; Mars g here, as an accelerometer on the rover would read); rotation_rate = (0, 0, yaw
    rate); vel = (vx, vy, 0); patch angle = world yaw in [0, 360) deg (quaternion_yaw, as the dataset does). The
    world frame is arbitrary, like a nuScenes map frame.
  - command: our NAVSIM one-hot (left, straight, right, unknown) -> VAD (Right, Left, Straight): right -> Right,
    left -> Left, straight / unknown -> Straight. VAD labels its training command from the 3 s future (|x| >= 2 m at
    3 s), a NAVSIM-like rule. ROUTE_CMD=turn's RIGHT segments become Right.
  - plan: LiDAR frame -> NAVSIM ego frame with the sample's lidar2ego; the points are future positions of the LiDAR
    origin, so each is moved back to the rear-axle origin by the lever arm (0.944 m forward of it) along the path
    heading. VAD outputs no heading: heading_source "derived_tangent" from the LiDAR path (tangent_heading: a
    segment under 0.25 m keeps the previous heading, so near standstill the shift stays straight back).
Not modelled: the nuScenes car's own body in the back / side cameras (the rover renders none).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import math
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch

import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("vad")
REPO = SPEC.repo  # hustvl/VAD: config + reference code
REPO_SHA = SPEC.repo_sha
CONFIG_FILE = Path("projects") / "configs" / "VAD" / "VAD_base_stage_2.py"
LIB_REPO = "https://github.com/Thinklab-SJTU/Bench2DriveZoo.git"
LIB_BRANCH = "uniad/vad"
LIB_SHA = "498c1f799dd90faf840dedb3f0d3234ec2e567db"
LIB_MARKER = Path("mmcv") / "models" / "dense_heads" / "VAD_head.py"
CKPT_FILE = SPEC.weights[0].files[0]  # VAD_base.pth
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 1062
CHANNELS = tuple(registry.NUSCENES_RIG)  # VAD's camera order
CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2")
IMG_W, IMG_H = 1280, 720  # 1600x900 x RandomScale 0.8
PAD_H = 736  # PadMultiViewImage size_divisor 32
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 6, 0.5
QUEUE = SPEC.history_frames  # 4
LIDAR2EGO = np.array(registry.NUSCENES_LIDAR2EGO, dtype=np.float64)
VAD_RIGHT, VAD_LEFT, VAD_STRAIGHT = 0, 1, 2
VAD_NAMES = ("Right", "Left", "Straight")
NAVSIM_TO_VAD = {"left": VAD_LEFT, "straight": VAD_STRAIGHT, "right": VAD_RIGHT, "unknown": VAD_STRAIGHT}


# ---------------------------------------------------------------- repos and weights
def _git_sha(dest: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()


def ensure_repo(dest: Path) -> Path:
    """hustvl/VAD at the pinned commit (shallow clone, then fetch of the SHA): the official config."""
    if not (dest / CONFIG_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    if _git_sha(dest) != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
    if _git_sha(dest) != REPO_SHA:
        raise SystemExit(f"VAD HEAD {_git_sha(dest)} is not {REPO_SHA}")
    return dest


def ensure_lib(dest: Path) -> Path:
    """Bench2DriveZoo uniad/vad at the pinned commit, sparse: only mmcv/ (about 6 MB; the branch is 374 MB)."""
    if not (dest / LIB_MARKER).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", LIB_BRANCH, LIB_REPO,
             str(dest)])
        run(["git", "sparse-checkout", "set", "mmcv"], cwd=dest)
    if _git_sha(dest) != LIB_SHA:
        run(["git", "fetch", "--depth", "1", "--filter=blob:none", "origin", LIB_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", LIB_SHA], cwd=dest)
    if _git_sha(dest) != LIB_SHA:
        raise SystemExit(f"Bench2DriveZoo HEAD {_git_sha(dest)} is not {LIB_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/vad/VAD_base.pth from `ROVER=vad bash download_weights.sh`. Never fetched here."""
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        raise FileNotFoundError(f"VAD weight missing: {path}. Run ROVER=vad bash gpu_jobs/mars-three/download_weights.sh "
                                "first. No command invented.")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- import shim for the merged library
class _Stub(types.ModuleType):
    """An empty module: any attribute is another stub; calling or subclassing one is allowed (import time only)."""
    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _Stub(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value

    def __call__(self, *args, **kwargs):
        return _Stub(f"{self.__name__}()")

    def __mro_entries__(self, bases):
        return (object,)


class _LibFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stubs a module only if (a) nothing else can import it and (b) the import comes from the merged library."""

    def __init__(self, lib_root: Path) -> None:
        self.root = str(lib_root.resolve()) + "/"
        self.stubbed: list[str] = []

    def _from_lib(self) -> bool:
        f = sys._getframe(2)
        while f is not None:
            name = f.f_code.co_filename
            if name.startswith(self.root):
                return True
            if "importlib" not in name and not name.startswith("<frozen"):
                return False
            f = f.f_back
        return False

    def find_spec(self, name, path, target=None):
        if name == "mmcv._ext":
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        if not self._from_lib():
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                if finder.find_spec(name, path, target) is not None:
                    return None
            except Exception:  # noqa: BLE001 - a finder that cannot answer is not a match
                continue
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        if spec.name != "mmcv._ext":
            self.stubbed.append(spec.name)
        return _Stub(spec.name)

    def exec_module(self, module) -> None:
        pass


def _addict_standin() -> types.ModuleType:
    mod = types.ModuleType("addict")

    class Dict(dict):
        """addict.Dict essentials for mmcv's ConfigDict: attribute access, nested dicts converted on the way in."""

        def __init__(self, *args, **kwargs):
            super().__init__()
            for k, v in dict(*args, **kwargs).items():
                dict.__setitem__(self, k, self._hook(v))

        @classmethod
        def _hook(cls, item):
            if isinstance(item, dict) and not isinstance(item, Dict):
                return cls(item)
            if isinstance(item, (list, tuple)):
                return type(item)(cls._hook(e) for e in item)
            return item

        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError:
                raise AttributeError(k) from None

        def __setattr__(self, k, v):
            self[k] = v

        def __setitem__(self, k, v):
            dict.__setitem__(self, k, self._hook(v))

        def __delattr__(self, k):
            del self[k]

        def to_dict(self):
            return {k: (v.to_dict() if isinstance(v, Dict) else v) for k, v in self.items()}

        def copy(self):
            return type(self)(self.to_dict())

        def __deepcopy__(self, memo):
            return type(self)(copy.deepcopy(self.to_dict(), memo))

        def update(self, *args, **kwargs):
            for k, v in dict(*args, **kwargs).items():
                self[k] = v

    mod.Dict = Dict
    return mod


MSDA_CHUNK = 2048  # queries per call of the PyTorch deformable attention (memory only; every query is independent)


def cuda_kernel_layout(spatial_shapes, sampling_locations, attention_weights):
    """What the compiled CUDA kernel actually reads when the module has more levels than the value has feature maps.
    The kernel takes num_levels from spatial_shapes.size(0) and walks the flat sampling_loc / attn_weight arrays
    from (b, q, head) * num_levels * num_point, so a tensor laid out for L' > L levels (UniAD's segmentation head:
    num_levels 4 on the single-level BEV map) is read as its first N*L*P values reshaped to L levels; query-head pair s
    gets the level s % L' of pair s // L'. mmcv's pure-PyTorch fallback instead raises a shape error. The released
    weights were trained and evaluated under the kernel's behaviour, so it is reproduced exactly. A no-op when the
    level counts agree (every VAD / BEVFormer / tracking attention)."""
    levels = int(spatial_shapes.shape[0])
    if sampling_locations.shape[3] == levels:
        return sampling_locations, attention_weights
    bs, nq, heads, _, points, _ = sampling_locations.shape
    n = bs * nq * heads * levels * points
    loc = sampling_locations.contiguous().reshape(-1)[: n * 2].reshape(bs, nq, heads, levels, points, 2)
    weight = attention_weights.contiguous().reshape(-1)[:n].reshape(bs, nq, heads, levels, points)
    return loc, weight


class _TorchMSDA:
    """Drop-in for the compiled MultiScaleDeformableAttnFunction_fp32/_fp16 and for the modules' own CPU fallback:
    mmcv's pure-PyTorch multi_scale_deformable_attn_pytorch, run over the queries in chunks of MSDA_CHUNK. Each query
    samples the value maps independently, so chunking gives the same numbers; it only caps the grid_sample buffers
    (the 200 x 200 BEV queries x 6 cameras of the spatial cross-attention need about 6 GB in one piece)."""
    impl = None

    @staticmethod
    def kernel_layout_impl(value, spatial_shapes, sampling_locations, attention_weights):
        loc, weight = cuda_kernel_layout(spatial_shapes, sampling_locations, attention_weights)
        return _TorchMSDA.impl(value, spatial_shapes, loc, weight)

    @staticmethod
    def chunked(value, spatial_shapes, sampling_locations, attention_weights):
        sampling_locations, attention_weights = cuda_kernel_layout(spatial_shapes, sampling_locations, attention_weights)
        n = sampling_locations.shape[1]
        if n <= MSDA_CHUNK:
            return _TorchMSDA.impl(value, spatial_shapes, sampling_locations, attention_weights)
        return torch.cat([_TorchMSDA.impl(value, spatial_shapes, sampling_locations[:, i:i + MSDA_CHUNK],
                                          attention_weights[:, i:i + MSDA_CHUNK]) for i in range(0, n, MSDA_CHUNK)], 1)

    @staticmethod
    def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        return _TorchMSDA.chunked(value.float(), spatial_shapes, sampling_locations.float(), attention_weights.float())


_IMPORT_INFO: dict = {}


def import_official(lib: Path) -> dict:
    """Import the merged library from the pinned checkout (once per process) and return the shim record."""
    lib = Path(lib).resolve()
    if _IMPORT_INFO.get("lib") == str(lib):
        return _IMPORT_INFO
    try:
        import cv2  # noqa: F401  (mmcv.image needs it; adapters/tcp.ensure_deps provides it if missing)
    except ImportError:
        from adapters.tcp import ensure_deps

        ensure_deps(lib.parent)
    for name in [m for m in sys.modules if m == "mmcv" or m.startswith("mmcv.")]:
        if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(lib)):
            del sys.modules[name]
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    addict_source = "builtin"  # a string: it goes into adapter_info (JSON), so the module must not take this name
    try:
        import addict as _addict  # noqa: F401
    except ImportError:
        sys.modules["addict"] = _addict_standin()
        addict_source = "standin"
    finder = _LibFinder(lib)
    sys.meta_path.append(finder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mmcv = importlib.import_module("mmcv")
        models = importlib.import_module("mmcv.models")
        structures = importlib.import_module("mmcv.core.bbox.structures.lidar_box3d")
        msda = importlib.import_module("mmcv.ops.multi_scale_deform_attn")
    if not str(mmcv.__file__).startswith(str(lib)):
        raise RuntimeError(f"mmcv imported from {mmcv.__file__}, not {lib}")
    _TorchMSDA.impl = msda.multi_scale_deformable_attn_pytorch
    # the module's own CPU branch (value not on CUDA) calls this name: give it the kernel's layout too (a no-op for
    # matching level counts, so VAD / BEVFormer / tracking attention is untouched)
    msda.multi_scale_deformable_attn_pytorch = _TorchMSDA.kernel_layout_impl
    patched = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith("mmcv.") or not isinstance(mod, types.ModuleType) or isinstance(mod, _Stub):
            continue
        for attr in ("MultiScaleDeformableAttnFunction_fp32", "MultiScaleDeformableAttnFunction_fp16",
                     "MultiScaleDeformableAttnFunction", "multi_scale_deformable_attn_pytorch"):
            if attr in vars(mod) and not (name == msda.__name__ and attr == "multi_scale_deformable_attn_pytorch"):
                setattr(mod, attr, _TorchMSDA.chunked if attr.islower() else _TorchMSDA)
                patched.append(f"{name}.{attr}")
    _IMPORT_INFO.clear()
    _IMPORT_INFO.update({"lib": str(lib), "build_model": models.build_model, "Config": mmcv.utils.Config,
                         "LiDARInstance3DBoxes": structures.LiDARInstance3DBoxes,
                         "stubbed_modules": sorted({s if s.startswith("mmcv") else s.split(".")[0] for s in finder.stubbed}),
                         "msda_patched": len(patched), "addict": addict_source})
    return _IMPORT_INFO


def model_config(repo: Path) -> dict:
    """The `model` dict of the official config file (plain Python; its _base_ files hold dataset / runtime settings
    only). pretrained=None: no ImageNet download, every tensor comes from the checkpoint."""
    ns: dict = {}
    exec(compile((Path(repo) / CONFIG_FILE).read_text(), str(CONFIG_FILE), "exec"), ns)
    cfg = copy.deepcopy(ns["model"])
    cfg["pretrained"] = None
    return cfg


def load_model(repo: Path, lib: Path, ckpt_path: Path, check_sha: bool = True) -> tuple[torch.nn.Module, dict]:
    if check_sha and sha256_file(ckpt_path) != CKPT_SHA256:
        raise RuntimeError(f"{ckpt_path} sha256 is not {CKPT_SHA256}")
    imp = import_official(lib)
    cfg = model_config(repo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = imp["build_model"](imp["Config"](dict(model=cfg)).model, train_cfg=None, test_cfg=None)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"]
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"VAD checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    head = model.pts_bbox_head
    if (head.fut_ts, head.ego_fut_mode) != (NUM_POSES, 3) or head.ego_his_encoder is not None \
            or head.ego_lcf_feat_idx is not None or not model.video_test_mode:
        raise RuntimeError("unexpected VAD config (fut_ts / ego_fut_mode / ego status inputs / video_test_mode)")
    meta = blob.get("meta", {}) or {}
    info = {"weights_matched": f"{len(state)}/{len(own)}", "params": int(sum(p.numel() for p in model.parameters())),
            "config": str(CONFIG_FILE), "ckpt_epoch": meta.get("epoch"), "ckpt_iter": meta.get("iter"),
            "ckpt_mmdet3d": meta.get("mmdet3d_version"), "stubbed_modules": imp["stubbed_modules"],
            "msda": f"mmcv multi_scale_deformable_attn_pytorch in {MSDA_CHUNK}-query chunks ({imp['msda_patched']} "
                    "entry points)",
            "addict": imp["addict"]}
    return model, info


# ---------------------------------------------------------------- inputs
def cam2ego(c: registry.CamSpec) -> np.ndarray:
    """The rendered camera pose (mars_scene.cam_frame: yaw left+, then pitch down+; offsets forward / left / up on the
    body) as an OpenCV camera (x right, y down, z forward) -> ego (x forward, y left, z up) matrix."""
    a, p = math.radians(c.yaw_deg), math.radians(c.pitch_deg)
    f = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)])
    left = np.array([-math.sin(a), math.cos(a), 0.0])
    up = np.array([math.cos(a) * math.sin(p), math.sin(a) * math.sin(p), math.cos(p)])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = -left, -up, f
    m[:3, 3] = (c.forward, c.left, c.up)
    return m


def lidar2img_all() -> list[np.ndarray]:
    """K' (the rendered intrinsics, = nuScenes K x 0.8) @ inv(cam2ego) @ lidar2ego, in VAD's camera order."""
    out = []
    for c in SPEC.cams:
        fx, fy, cx, cy = c.intrinsics
        k = np.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = fx, fy, cx, cy
        out.append(k @ np.linalg.inv(cam2ego(c)) @ LIDAR2EGO)
    return out


def quaternion_wxyz(yaw: float, pitch_up: float, roll: float) -> np.ndarray:
    """Body -> world rotation R = Rz(yaw) Ry(-pitch_up) Rx(roll) as (w, x, y, z) (nose-up pitch is a negative rotation
    about the left axis)."""
    def q_axis(axis, ang):
        s = math.sin(ang / 2)
        return np.array([math.cos(ang / 2), *(s * np.asarray(axis, dtype=float))])

    def mul(q, r):
        w1, x1, y1, z1 = q
        w2, x2, y2, z2 = r
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    return mul(mul(q_axis((0, 0, 1), yaw), q_axis((0, 1, 0), -pitch_up)), q_axis((1, 0, 0), roll))


def rot_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def can_bus_vector(f: dict, gravity: float) -> np.ndarray:
    """One nuScenes-style 18-value can_bus (before forward_test's deltas) from an EgoTrack.can_frame snapshot."""
    q = quaternion_wxyz(f["yaw"], f["pitch"], f["roll"])
    r = rot_matrix(q)
    up_body = r.T @ np.array([0.0, 0.0, 1.0])
    accel = np.array([f["acc"][0], f["acc"][1], 0.0]) + gravity * up_body  # specific force, as an IMU reads it
    x_axis = r[:, 0]
    patch = math.degrees(math.atan2(x_axis[1], x_axis[0]))  # nuscenes quaternion_yaw
    if patch < 0:
        patch += 360.0
    return np.array([*f["pos"], *q, *accel, 0.0, 0.0, f["yaw_rate"], f["vel"][0], f["vel"][1], 0.0,
                     math.radians(patch), patch], dtype=np.float64)


def image_tensor(frame: dict) -> torch.Tensor:
    """6 rendered RGB uint8 1280x720 images -> (1, 6, 3, 736, 1280): Normalize (RGB mean / std), pad the bottom."""
    out = torch.zeros(len(CAMS), 3, PAD_H, IMG_W, dtype=torch.float32)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    for i, name in enumerate(CAMS):
        img = frame[name]
        if img.shape != (IMG_H, IMG_W, 3) or img.dtype != np.uint8:
            raise ValueError(f"VAD {name} is {img.shape} {img.dtype}, expected ({IMG_H}, {IMG_W}, 3) uint8")
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        out[i, :, :IMG_H] = (t - mean) / std
    return out[None]


def vad_command(navsim_cmd: list[float]) -> int:
    name = ("left", "straight", "right", "unknown")[max(range(4), key=lambda k: navsim_cmd[k])]
    return NAVSIM_TO_VAD[name]


def command_tensor(idx: int) -> torch.Tensor:
    one_hot = torch.zeros(1, 1, 1, 3)
    one_hot[..., idx] = 1.0
    return one_hot


HEADING_MIN_STEP = 0.25  # m: a shorter plan segment keeps the previous heading (start: 0, the current heading)


def tangent_heading(xy: list[list[float]], min_step: float = HEADING_MIN_STEP) -> list[float]:
    """Heading of each plan point from the path tangent (segment from the previous point, from the origin for the
    first). Segments shorter than min_step keep the previous heading: at walking pace the 0.5 s steps are a few cm and
    their direction is noise, which the lever-arm shift below would turn into metres of error."""
    out, px, py, prev = [], 0.0, 0.0, 0.0
    for x, y in xy:
        if math.hypot(x - px, y - py) >= min_step:
            prev = math.atan2(y - py, x - px)
        out.append(prev)
        px, py = x, y
    return out


def lidar_to_plan(raw: torch.Tensor) -> torch.Tensor:
    """(1, 6, 2) future positions of the LiDAR origin in the current LiDAR frame (VAD's ego_fut_trajs are built from
    the LIDAR_TOP global poses: vad_nuscenes_converter.get_global_sensor_pose) -> (1, 6, 3) NAVSIM ego (rear axle;
    x forward, y left, heading left+): rotate / translate by lidar2ego, then move each point back from the LiDAR mount
    to the rear axle (0.944 m) along its heading (tangent_heading). heading_source "derived_tangent"."""
    if raw.shape != (1, NUM_POSES, 2):
        raise RuntimeError(f"VAD plan {tuple(raw.shape)}, expected (1, {NUM_POSES}, 2)")
    r, t = LIDAR2EGO[:3, :3], LIDAR2EGO[:3, 3]
    origin = t[:2]
    lidar_ego = [(r @ np.array([x, y, 0.0]) + t)[:2] for x, y in raw[0].double().tolist()]  # LiDAR mount, ego frame
    heads = tangent_heading([[float(p[0] - origin[0]), float(p[1] - origin[1])] for p in lidar_ego])
    out = [[float(p[0] - math.cos(h) * origin[0] + math.sin(h) * origin[1]),
            float(p[1] - math.sin(h) * origin[0] - math.cos(h) * origin[1]), h] for p, h in zip(lidar_ego, heads)]
    return torch.tensor([out], dtype=torch.float32)


def metas_for(can_bus: np.ndarray, token: str, box_type) -> dict:
    l2i = lidar2img_all()
    return {"lidar2img": l2i, "img_shape": [(IMG_H, IMG_W, 3)] * len(CAMS), "pad_shape": [(PAD_H, IMG_W, 3)] * len(CAMS),
            "ori_shape": [(900, 1600, 3)] * len(CAMS), "scale_factor": 1.0, "can_bus": can_bus.copy(),
            "scene_token": token, "box_type_3d": box_type, "lidar2ego": LIDAR2EGO.copy()}


def forward(model, box_type, images: list[torch.Tensor], can_buses: list[np.ndarray], cmd: int) -> tuple[torch.Tensor, dict]:
    """The official test loop over one 4-keyframe scene (oldest first); the current frame's plan for `cmd`."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    ego_cmd = command_tensor(cmd).to(device)
    result = None
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for img, cb in zip(images, can_buses):
            metas = metas_for(cb, "mars-call", box_type)
            # a fresh copy: VAD.extract_img_feat squeezes its input in place
            result = model.forward_test(img_metas=[[metas]], img=[img.to(device, copy=True)], ego_fut_cmd=[ego_cmd])
    model.prev_frame_info = {"prev_bev": None, "scene_token": None, "prev_pos": 0, "prev_angle": 0}
    pts = result[0]["pts_bbox"]
    preds = pts["ego_fut_preds"].detach().float().cpu()  # (3, 6, 2) offsets
    if preds.shape != (3, NUM_POSES, 2) or not torch.isfinite(preds).all():
        raise RuntimeError(f"VAD ego_fut_preds {tuple(preds.shape)} or non-finite")
    paths = preds.cumsum(dim=-2)
    extra = {"vad_command": VAD_NAMES[cmd],
             "branch_end_lidar_xy": {VAD_NAMES[i]: [round(float(v), 3) for v in paths[i, -1]] for i in range(3)},
             "agents_above_0.5": int((pts["scores_3d"] > 0.5).sum()) if "scores_3d" in pts else None,
             "map_vectors_above_0.5": int((pts["map_scores_3d"] > 0.5).sum()) if "map_scores_3d" in pts else None}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return paths[cmd][None], extra


class VadAdapter(Adapter):
    def prepare_preprocess(self) -> None:
        """preprocess() is pure numpy / torch (rig, can_bus, normalisation); nothing to fetch."""

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "vad")
        self.lib = ensure_lib(self.cache / "bench2drivezoo-vad")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.lib, self.ckpt)
        self.box_type = import_official(self.lib)["LiDARInstance3DBoxes"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "lib_repo": LIB_REPO, "lib_sha": LIB_SHA,
                     "device": f"{self.device} fp32", "queue": QUEUE,
                     "plan": "ego_fut_preds[command].cumsum (planning head only); heading derived_tangent",
                     "command_map": "navsim right->Right, left->Left, straight/unknown->Straight"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        if len(frames) != QUEUE or len(ego["can_bus_frames"]) < QUEUE:
            raise ValueError(f"VAD needs {QUEUE} frames and CAN-bus snapshots, got {len(frames)} / "
                             f"{len(ego['can_bus_frames'])}")
        snaps = ego["can_bus_frames"][-QUEUE:]
        cmd = vad_command(ego["command"])
        return {"images": [image_tensor(fr) for fr in frames],
                "can_bus": torch.tensor(np.stack([can_bus_vector(f, ego["gravity"]) for f in snaps])),
                "lidar2img": torch.tensor(np.stack(lidar2img_all())),
                "vad_command": torch.tensor([cmd])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        can = [row.numpy().astype(np.float64) for row in inputs["can_bus"]]
        return forward(self.model, self.box_type, inputs["images"], can, int(inputs["vad_command"][0]))

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=lidar_to_plan(raw), dt=DT, frame="navsim_ego", heading_source="derived_tangent")

    def single(self) -> dict:
        """MODE=single: one forward on four identical gradient frames, Straight, at rest (CAN bus all zero motion)."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        frame = {n: grad.astype(np.uint8) for n in CAMS}
        snap = {"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "vel": [0.0, 0.0], "acc": [0.0, 0.0],
                "yaw_rate": 0.0}
        can = [can_bus_vector(snap, 9.81)] * QUEUE
        raw, extra = forward(self.model, self.box_type, [image_tensor(frame)] * QUEUE, can, VAD_STRAIGHT)
        trajectory = lidar_to_plan(raw)
        return {"state": "loaded", **self.info, "input": "gradient 1280x720 images x 6 cameras x 4 frames, Straight, "
                "at rest", "poses": int(trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
