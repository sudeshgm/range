"""BevAD-M (Bench2Drive, CVPR 2026 challenge lineage), streaming BEV + disentangled diffusion planner.

Official code: dmholtz/bevad @9cd597f1f143cb0bcd973e9cc39b3d9d0f153c89 (vendored external/mb-mmcv, bevad-sim).
Official weights: Hugging Face dmhol/BevAD model.ckpt (1,213,223,664 B, sha256 19c94adb...).
Config: bevad/configs/cvpr/scaling_diffusion.py (RADIO c-radio_v3-b backbone, 448x800, model 5 Hz).

Official closed-loop agent (bevad/agent/bevad_agent.py) -> this adapter:
  images    6 Bench2Drive cameras in order CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT, CAM_FRONT, CAM_FRONT_LEFT,
            CAM_FRONT_RIGHT, rendered at the Bench2Drive rig (bevad/b2d_agent.json, 1600x900, fov 90) and resized
            to 448x800 (bilinear); RADIO backbone: no normalisation, pixels / 255.
  geometry  img_tf_lidar = K(fx, fy, cx, cy scaled /2) @ cam_T_vehicle(OpenCV optical) @ ego_tf_lidar, ego_tf_lidar =
            [[0,1,0],[-1,0,0],[0,0,1]] (the agent's lidar2ego). Vehicle frame ISO 8855 (x forward, y left).
  ego       dynamics (1, 9) = [speed, 0, 0, ax, ay, 0, 0, 0, yaw_rate]; localization zeros (1, 8);
            current_speed = speed; command = CARLA RoadOption - 1 from the NAVSIM turn command
            (left -> LEFT 0, right -> RIGHT 1, straight/unknown -> LANEFOLLOW 3, as adapters/tcp.py).
  memory    streaming BEV memory kept across calls; frame_id +1 per call with model_frequency 5.
  output    planning.pred_trajectory (1, 15, 2) cumulative positions at 5 Hz (0.2 .. 3.0 s) in the vehicle frame
            (x forward, y left, origin at the bounding-box centre), the same axes as NAVSIM ego; no sign change.
            BEVAD negates y only for CARLA's left-handed controller (bevad/agent/pid_controller.py). The model returns
            no heading, so it is derived from a chord over neighbouring points.

Deviations (none changes a weight):
  1. mb-mmcv compiled ops are not built; the pure-PyTorch multi-scale deformable attention is used on CUDA too.
  2. RADIO is built from a pinned local clone of NVlabs/RADIO with the public C-RADIOv3-B checkpoint as the init
     file (torch.hub would otherwise ask for interactive trust); the BevAD checkpoint then overwrites all of it.
  3. FP32 (official agent uses CUDA FP16 autocast).
  4. Deps in cache/pydeps/bevad_m, never touching torch.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
import registry
from adapters.base import Adapter, legacy_single_command
from adapters.system_torch import remove_local_torch, use_system_torch
from adapters.distutils_compat import prepare_distutils_for_mmcv

REPO = "https://github.com/dmholtz/bevad.git"
REPO_SHA = "9cd597f1f143cb0bcd973e9cc39b3d9d0f153c89"
RADIO_REPO = "https://github.com/NVlabs/RADIO.git"
RADIO_SHA = "22e6bdf89b6e62400d048cefe9f738b9174b6f79"
CKPT = "model.ckpt"
CKPT_BYTES = 1213223664
RADIO_CKPT = "c-radio_v3-b_half.pth.tar"
RADIO_BYTES = 546632054
CONFIG = "bevad/bevad/configs/cvpr/scaling_diffusion.py"
IMG_H, IMG_W = 448, 800
NATIVE_W, NATIVE_H = 1600, 900
FX = NATIVE_W / 2.0  # fov 90 deg
# Bench2Drive rig, bevad/b2d_agent.json: CARLA coords (x forward, y right, z up), pitch/yaw in CARLA degrees.
B2D_CAMS = {
    "CAM_BACK": ("cam_b0", -2.0, 0.0, 1.60, -5.0, 180.0),
    "CAM_BACK_LEFT": ("cam_l2", -0.32, -0.55, 1.60, -5.0, -110.0),
    "CAM_BACK_RIGHT": ("cam_r2", -0.32, 0.55, 1.60, -5.0, 110.0),
    "CAM_FRONT": ("cam_f0", 0.6, 0.0, 1.60, 5.0, 0.0),
    "CAM_FRONT_LEFT": ("cam_l0", 0.27, -0.55, 1.60, 0.0, -55.0),
    "CAM_FRONT_RIGHT": ("cam_r0", 0.27, 0.55, 1.60, 0.0, 55.0),
}
CAM_ORDER = ("CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
EGO_TF_LIDAR = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
CAM_ALIGN = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
NAVSIM_TO_CARLA = {"left": 0, "right": 1, "straight": 3, "unknown": 3}
DEPS = ("peft", "diffusers==0.33.1", "transformers~=4.57.6", "accelerate", "lightning", "addict", "scikit-image",
        "networkx", "yapf", "platformdirs", "six", "polars", "polars-runtime-32", "shapely", "scikit-learn", "gymnasium", "zstandard", "huggingface_hub>=0.34.0,<1.0",
        "regex>=2025.10.22", "safetensors>=0.8.0", "tokenizers>=0.22.0,<=0.23.0", "timm", "einops", "scipy",
        "opencv-python-headless", "matplotlib", "python-dateutil", "pyparsing", "cycler", "kiwisolver", "fonttools", "contourpy", "certifi", "requests", "urllib3", "idna", "tqdm", "joblib", "cloudpickle", "threadpoolctl", "narwhals", "httpx2", "httpcore2", "truststore", "h11", "pyyaml", "packaging", "pillow")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_radio_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, RADIO_REPO, RADIO_SHA)


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    for name, size in ((CKPT, CKPT_BYTES), (RADIO_CKPT, RADIO_BYTES)):
        p = folder / name
        if not (p.is_file() and p.stat().st_size == size):
            raise FileNotFoundError(f"BevAD-M weight missing or not {size} bytes: {p}. "
                                    "Run ROVER=bevad_m bash gpu_jobs/mars-three/download_weights.sh first.")
    return folder / CKPT, folder / RADIO_CKPT


@use_system_torch
def ensure_deps(deps_dir: Path, repo: Path) -> str:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        base = ([sys.executable, "-m", "pip"] if importlib.util.find_spec("pip") is not None
                else ["uv", "pip"])
        subprocess.run([*base, "install", "--python", sys.executable, "--no-deps", "--quiet", "--target", str(deps_dir), *DEPS] if base == ["uv", "pip"] else [*base, "install", "--no-deps", "--quiet", "--target", str(deps_dir), *DEPS], check=True)
        extra = ["--python", sys.executable] if base == ["uv", "pip"] else []
        subprocess.run([*base, "install", *extra, "--no-deps", "--quiet", "--target", str(deps_dir),
                        str(Path(repo) / "bevad-sim")], check=True)
        marker.write_text("ok")
    return str(deps_dir)


def _pip_fallback(deps_dir: Path) -> None:
    pass


def _stub_ext() -> None:
    if "mmcv._ext" not in sys.modules:
        fake = types.ModuleType("mmcv._ext")
        fake.__spec__ = importlib.util.spec_from_loader("mmcv._ext", loader=None)
        fake.__file__ = "<stub mmcv._ext>"

        def __getattr__(name):
            def f(*a, **k):
                raise RuntimeError("compiled mmcv op " + name + " unavailable")
            return f
        fake.__getattr__ = __getattr__
        sys.modules["mmcv._ext"] = fake
    name = "mmcv.ops.roiaware_pool3d.roiaware_pool3d_ext"
    if name not in sys.modules:
        r = types.ModuleType(name)
        r.__spec__ = importlib.util.spec_from_loader(name, loader=None)
        sys.modules[name] = r


def _use_paths(deps_dir: Path, repo: Path) -> None:
    remove_local_torch(deps_dir)
    for p in (str(Path(repo) / "bevad"), str(Path(repo) / "external" / "mb-mmcv"), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _ms_deform_attn_forward(value, value_spatial_shapes, value_level_start_index,
                            sampling_locations, attention_weights, im2col_step=64):
    """Drop-in pure-torch replacement for mb-mmcv's compiled ms_deform_attn_forward."""
    from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
    return multi_scale_deformable_attn_pytorch(
        value, value_spatial_shapes, sampling_locations, attention_weights)


class _PytorchMSDA:
    @staticmethod
    def apply(value, value_spatial_shapes, value_level_start_index,
              sampling_locations, attention_weights, im2col_step=64):
        return _ms_deform_attn_forward(
            value, value_spatial_shapes, value_level_start_index,
            sampling_locations, attention_weights, im2col_step)


def _mmcv_ext_missing() -> bool:
    try:
        ext = importlib.import_module("mmcv._ext")
    except Exception:
        return True
    # _stub_ext returns a raising function for every attribute, so hasattr alone is not enough.
    if vars(ext).get("__file__") == "<stub mmcv._ext>":
        return True
    return not hasattr(ext, "ms_deform_attn_forward")


def _is_stub_msda(v) -> bool:
    if not isinstance(v, types.FunctionType) or v.__code__.co_freevars != ("name",):
        return False
    if v.__closure__ is None or v.__closure__[0].cell_contents != "ms_deform_attn_forward":
        return False
    return any(isinstance(c, str) and c.startswith("compiled mmcv op ") for c in v.__code__.co_consts)


def _force_pytorch_msda(repo: Path | None = None) -> None:
    """Route BEVAD-M and mb-mmcv deformable attention to pure torch when _ext is unavailable."""
    if not _mmcv_ext_missing():
        return
    importlib.import_module("mmcv.models.modules.multi_scale_deformable_attn_function")
    importlib.import_module("mmcv.ops.multi_scale_deform_attn")
    names = {
        "MultiScaleDeformableAttnFunction",
        "MultiScaleDeformableAttnFunction_fp32",
        "MultiScaleDeformableAttnFunction_fp16",
        "MultiScaleDeformableAttnFunction_bf16",
        "MSDeformAttnFunction",
    }
    ext = sys.modules["mmcv._ext"]
    # All existing modules share this extension module, and later imports get it too.
    ext.ms_deform_attn_forward = _ms_deform_attn_forward

    root = Path(repo).resolve() if repo is not None else None
    modules = []
    seen = set()
    for name, mod in list(sys.modules.items()):
        if not isinstance(mod, types.ModuleType) or id(mod) in seen:
            continue
        seen.add(id(mod))
        d = vars(mod)
        relevant = name.split(".")[0] in ("bevad", "mmcv")
        f = d.get("__file__")
        if not relevant and root is not None and isinstance(f, str) and Path(f).is_absolute():
            relevant = str(Path(f).resolve()).startswith(str(root) + "/")
        modules.append((name, mod, d, relevant))

    originals = {}
    for _, _, d, relevant in modules:
        if not relevant:
            continue
        for k in names:
            v = d.get(k)
            if isinstance(v, type) and v is not _PytorchMSDA:
                originals[id(v)] = v

    # Replace every alias of these functions, including modules that imported them by name.
    for name, mod, d, relevant in modules:
        for k, v in list(d.items()):
            if id(v) in originals:
                setattr(mod, k, _PytorchMSDA)
            elif k == "ms_deform_attn_forward" and _is_stub_msda(v):
                setattr(mod, k, _ms_deform_attn_forward)
        if relevant and name in (
                "mmcv.models.modules.multi_scale_deformable_attn_function",
                "mmcv.ops.multi_scale_deform_attn"):
            mod.ms_deform_attn_forward = _ms_deform_attn_forward


def _rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def cam_tf_vehicle(x, y_carla, z, pitch_carla, yaw_carla) -> np.ndarray:
    """= bevad_sim CameraBase calibration: cam_align @ inverse(sensor pose), CARLA -> ISO 8855 (y flipped)."""
    pos = np.array([x, -y_carla, z], dtype=np.float64)
    rot = _rot_rpy(0.0, math.radians(-pitch_carla), math.radians(-yaw_carla))
    tf = np.eye(4)
    tf[:3, :3] = rot
    tf[:3, 3] = pos
    return CAM_ALIGN @ np.linalg.inv(tf)


def img_tf_lidar_all() -> np.ndarray:
    k = np.eye(4)
    k[0, 0] = k[1, 1] = FX
    k[0, 2] = NATIVE_W / 2.0
    k[1, 2] = NATIVE_H / 2.0
    k[:2, :3] /= 2.0  # official resize: scale fx, fy, cx, cy only; keep the depth row unchanged
    out = []
    for name in CAM_ORDER:
        _, x, y, z, pitch, yaw = B2D_CAMS[name]
        out.append(k @ cam_tf_vehicle(x, y, z, pitch, yaw) @ EGO_TF_LIDAR.astype(np.float64))
    return np.stack(out).astype(np.float32)[None]


def derive_heading(xy: list[list[float]]) -> list[list[float]]:
    """Add headings from a wider baseline (two points before and after, up to 0.8 s); positions are unchanged.

    Widen the baseline when the chord is short or reverses relative to the previous heading. A small backward
    excursion of the Bezier rollout then does not flip the heading; a stationary plan keeps the previous heading.
    """
    points = [[0.0, 0.0]] + xy
    n = len(xy)
    out, prev = [], 0.0
    for i, (x, y) in enumerate(xy, start=1):
        h = prev
        for radius in range(2, max(2, n) + 1):
            a = points[max(0, i - radius)]
            b = points[min(n, i + radius)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            if math.hypot(dx, dy) >= 0.5:
                candidate = math.atan2(dy, dx)
                if abs(math.remainder(candidate - prev, 2.0 * math.pi)) <= math.pi / 2:
                    h = candidate
                    break
            if i - radius <= 0 and i + radius >= n:
                break
        out.append([x, y, h])
        prev = h
    return out


def carla_command(navsim_cmd) -> int:
    c = list(navsim_cmd or [0.0, 1.0, 0.0, 0.0])[:4]
    name = ("left", "straight", "right", "unknown")[max(range(len(c)), key=lambda i: c[i])]
    return NAVSIM_TO_CARLA[name]


def load_model(repo: Path, radio_repo: Path, ckpt: Path, radio_ckpt: Path):
    _stub_ext()
    prepare_distutils_for_mmcv()
    import bevad.modules  # noqa: F401  registers heads
    from mmcv import Config
    from mmcv.models import build_model

    orig_hub = torch.hub.load

    def hub(repo_or_dir, entry, *a, **k):
        if repo_or_dir == "NVlabs/RADIO":
            k.pop("trust_repo", None)
            k["version"] = str(radio_ckpt)
            return orig_hub(str(radio_repo), entry, *a, source="local", **k)
        return orig_hub(repo_or_dir, entry, *a, **k)

    if not torch.cuda.is_available():
        # CPU check only: the encoder builds its reference points with device="cuda" defaults.
        from bevad.modules.bev import bevformer_encoder as bfe
        for n in ("get_reference_points_3d", "get_reference_points_2d"):
            f = getattr(bfe.MyBEVFormerEncoder, n, None)
            if f is not None and f.__defaults__:
                f.__defaults__ = tuple("cpu" if d == "cuda" else d for d in f.__defaults__)
    _force_pytorch_msda(Path(repo))

    torch.hub.load = hub
    try:
        cfg = Config.fromfile(str(Path(repo) / CONFIG))
        model = build_model(cfg.model)
    finally:
        torch.hub.load = orig_hub

    # pure-PyTorch deformable attention on CUDA as well (no compiled mb-mmcv ops)
    _force_pytorch_msda(Path(repo))
    import bevad.modules.util.deformable_attention as da
    da.torch = types.SimpleNamespace(**{n: getattr(torch, n) for n in dir(torch) if not n.startswith("__")})
    da.torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval().float()
    info = {"params": int(sum(p.numel() for p in model.parameters())), "missing_keys": len(missing),
            "unexpected_keys": len(unexpected), "missing_sample": list(missing)[:5],
            "unexpected_sample": list(unexpected)[:5]}
    return model, info


def images_tensor(frame: dict) -> torch.Tensor:
    from PIL import Image
    ims = []
    for name in CAM_ORDER:
        key = B2D_CAMS[name][0]
        a = np.asarray(frame[key])
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        im = Image.fromarray(a[..., :3], mode="RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
        ims.append(torch.from_numpy(np.asarray(im, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0)
    return torch.stack(ims)[None]


class BevADMAdapter(Adapter):
    rover_key = "bevad_m"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "bevad")
        self.radio_repo = ensure_radio_repo(self.cache / "repos" / "RADIO")
        self.deps = ensure_deps(self.cache / "pydeps" / "bevad_m", self.repo)
        if isinstance(self.deps, (str, Path)):
            _use_paths(Path(self.deps), Path(self.repo))
        self.ckpt, self.radio_ckpt = ensure_weights(self.cache / "weights" / "bevad_m")

    def load(self) -> None:
        if isinstance(self.deps, (str, Path)):
            _use_paths(Path(self.deps), Path(self.repo))
        self.model, info = load_model(self.repo, self.radio_repo, self.ckpt, self.radio_ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}
        self.frame_id = 0

    def reset(self) -> None:
        self.frame_id = 0
        mem = getattr(self.model, "memory", None)
        if mem is not None:
            mem.clear_memory()

    def _ego_dyn(self, ego: dict):
        vel = list(ego.get("velocity", (0.0, 0.0)))
        acc = list(ego.get("acceleration", (0.0, 0.0)))
        speed = float(math.hypot(vel[0], vel[1]))
        yaw_rate = 0.0
        cbf = ego.get("can_bus_frames")
        if cbf:
            yaw_rate = float(cbf[-1].get("yaw_rate", 0.0))
            speed = float(math.hypot(*cbf[-1].get("vel", vel)))
        dyn = np.zeros((1, 9), dtype=np.float32)
        dyn[0, 0] = speed
        dyn[0, 3] = float(acc[0])
        dyn[0, 4] = float(acc[1])
        dyn[0, 8] = yaw_rate
        return dyn, speed

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        dyn, speed = self._ego_dyn(ego)
        return {"img": images_tensor(frames[-1]), "dynamics": torch.from_numpy(dyn), "speed": speed,
                "command": carla_command(ego.get("command"))}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dev = self.device
        self.frame_id += 1
        out, _ = self.model(
            img=inputs["img"].to(dev), img_tf_lidar=torch.from_numpy(img_tf_lidar_all()).to(dev),
            localization=torch.zeros(1, 8, device=dev), dynamics=inputs["dynamics"].to(dev),
            command=torch.tensor([[inputs["command"]]], dtype=torch.int64, device=dev),
            current_speed=torch.tensor([inputs["speed"]], dtype=torch.float32, device=dev),
            model_frequency=5, episode_id=["mars"],
            frame_id=torch.tensor([self.frame_id], dtype=torch.int64, device=dev))
        traj = out["planning"]["pred_trajectory"][0, :, :2].float().cpu().numpy()
        xy = [[float(p[0]), float(p[1])] for p in traj]
        poses = derive_heading(xy)
        return torch.tensor([poses], dtype=torch.float32), {"carla_command": inputs["command"]}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.2, heading_source="derived_tangent")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, NATIVE_W, dtype=np.float64)[None, :, None].repeat(NATIVE_H, 0).repeat(3, 2)
        frame = {v[0]: g.astype(np.uint8) for v in B2D_CAMS.values()}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
        traj, extra = self.forward(self.preprocess([frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1600x900 x6 Bench2Drive cameras, LANEFOLLOW command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]], **extra,
                "command": legacy_single_command(traj)}
