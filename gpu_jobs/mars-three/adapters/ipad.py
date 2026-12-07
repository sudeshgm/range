"""iPad (Kguo-cs/iPad) PadModel: cam_b0/f0/l0/r0 at 768x432 (0.4 x 1920x1080, padded to 448), CPU FP32.

The functions below are moved unchanged from infer.py (2026-12-07); IpadAdapter wires them to the Adapter contract.
The camera rig (ipad_rig) is the real NAVSIM rig (registry.NAVSIM_RIG, medians of the official OpenScene metadata):
the same yaw, pitch and translation per camera that mars_scene renders, expressed in the NAVSIM lidar/ego frame (origin
at the rear-axle centre, registry.NAVSIM_EGO_ORIGIN_HEIGHT above the ground). Before 2026-12-07 (step 3) every camera
sat at the lidar origin with yaw only (180/0/55/-55); that rig is kept as rig="legacy" for sanity.py comparisons.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import torch

import navsim_path
import os
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("ipad")
IPAD_REPO = SPEC.repo
IPAD_SHA = SPEC.repo_sha
IPAD_CKPT_NAME = SPEC.weights[0].files[0]  # only file in Drive folder 1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu
IPAD_CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_b0", "cam_f0", "cam_l0", "cam_r0"), official PadFeatureBuilder order
IPAD_CAM_YAW_DEG = tuple(c.yaw_deg for c in SPEC.cams)  # NAVSIM medians (179.79, -0.02, 54.90, -55.46)
IPAD_LEGACY_CAM_YAW_DEG = (180.0, 0.0, 55.0, -55.0)  # the pre-step-3 rig (translation 0, no pitch)
IPAD_W, IPAD_H = 1024, 256
# Official mmcv 1.7.2 source, used without compiled ops (mmcv-lite). iPad pins mmcv_full==1.7.2, mmdet==2.28.2.
MMCV_URL = "https://files.pythonhosted.org/packages/88/ef/862b968b07ae49c21e4d71984e5e9da887d24ab117e40980405b8e228d1d/mmcv-1.7.2.tar.gz"
MMCV_SHA256 = "2116a1609f9d3f59824074774366fd8b9410437bc95a24d535669b35d55352be"
MMDET_PIN = "mmdet==2.28.2"


def ensure_ipad_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "pad" / "pad_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", IPAD_REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != IPAD_SHA:
        run(["git", "fetch", "--depth", "1", "origin", IPAD_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", IPAD_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != IPAD_SHA:
        raise SystemExit(f"iPad HEAD {sha} is not {IPAD_SHA}")
    return dest


def ipad_weights(folder: Path) -> Path:
    """navsim.ckpt from download_weights.sh (gdown --folder ... -O cache/weights/ipad). Never downloaded here."""
    hits = sorted(folder.rglob(IPAD_CKPT_NAME)) if folder.exists() else []
    if not hits:
        raise FileNotFoundError(
            f"iPad weight missing: expected {folder / IPAD_CKPT_NAME} (any depth under {folder}). "
            "Run bash gpu_jobs/mars-three/download_weights.sh first. No command invented."
        )
    if len(hits) > 1:
        raise FileNotFoundError(f"iPad weight ambiguous: {[str(h) for h in hits]}")
    size = hits[0].stat().st_size
    if size < 1_000_000:
        raise FileNotFoundError(f"iPad weight {hits[0]} is only {size} bytes (gdown quota page?). No command invented.")
    return hits[0]


def ensure_ipad_deps(cache: Path) -> dict:
    """mmcv 1.7.2 (pure Python, no compiled ops) + mmdet 2.28.2 + timm. Never touches torch."""
    torch_before = torch.__version__
    pins = cache / "pip_constraints.txt"
    pins.parent.mkdir(parents=True, exist_ok=True)
    import numpy

    pins.write_text(f"torch=={torch_before}\nnumpy=={numpy.__version__}\n")
    import importlib.util

    need = []
    for mod, req in (("addict", "addict"), ("yapf", "yapf"), ("terminaltables", "terminaltables"),
                     ("pycocotools", "pycocotools"), ("six", "six"), ("timm", "timm"), ("mmdet", MMDET_PIN)):
        if importlib.util.find_spec(mod) is None:
            need.append(req)
    if need:
        run([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), *need])
    try:
        import mmcv  # noqa: F401

        if not mmcv.__version__.startswith("1."):
            raise ImportError(f"mmcv {mmcv.__version__} is not 1.x")
    except Exception:  # noqa: BLE001 - absent, 2.x, or a broken install: use the pinned 1.7.2 source
        src = cache / "pydeps" / "mmcv-1.7.2"
        if not (src / "mmcv" / "__init__.py").exists():
            tar = cache / "pydeps" / "mmcv-1.7.2.tar.gz"
            tar.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MMCV_URL, tar)
            digest = hashlib.sha256(tar.read_bytes()).hexdigest()
            if digest != MMCV_SHA256:
                raise RuntimeError(f"mmcv-1.7.2.tar.gz sha256 {digest} != {MMCV_SHA256}")
            with tarfile.open(tar) as handle:
                try:
                    handle.extractall(tar.parent, filter="data")
                except TypeError:
                    handle.extractall(tar.parent)
        sys.path.insert(0, str(src))
        for name in [m for m in sys.modules if m == "mmcv" or m.startswith("mmcv.")]:
            del sys.modules[name]
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import mmcv
    import mmcv.utils.ext_loader as ext_loader

    real_load_ext = ext_loader.load_ext

    class MissingExt:
        def __init__(self, name: str) -> None:
            self._name = name

        def __getattr__(self, attr: str):
            raise RuntimeError(f"compiled mmcv op {self._name}.{attr} is not built; iPad must run on the CPU path")

    def load_ext(name, funcs):
        try:
            return real_load_ext(name, funcs)
        except (ImportError, AssertionError):
            return MissingExt(name)

    ext_loader.load_ext = load_ext
    import mmdet

    return {"torch": torch.__version__, "mmcv": mmcv.__version__, "mmdet": mmdet.__version__}


def pad_config_from_ckpt(config, state: dict) -> None:
    """Read the head layout from the checkpoint itself so the strict load matches the published model."""
    keys = list(state)
    config.double_score = any(k.startswith("scorer.pred_score2.") for k in keys)
    config.agent_pred = any(k.startswith("scorer.pred_col_agent.") for k in keys)
    config.area_pred = any(k.startswith("scorer.pred_area.") for k in keys)
    config.bev_map = any(k.startswith("scorer.map_head.") for k in keys)
    config.bev_agent = any(k.startswith("scorer._agent_head.") for k in keys)
    heads = {k.split(".")[1] for k in keys if k.startswith("_trajectory_head.")}
    if heads:
        config.ref_num = len(heads)
    config.traj_bev = any(".Bev_refiner." in k for k in keys if k.startswith("_trajectory_head."))
    if "init_feature.weight" in state:
        config.proposal_num = int(state["init_feature.weight"].shape[0]) // int(config.num_poses)


def load_ipad(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    os.environ.setdefault("MPLBACKEND", "Agg")
    from navsim.agents.pad.navsim_config import PadConfig
    from navsim.agents.pad.pad_model import PadModel

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {}
    for key, value in raw.items():
        name = key.replace("agent._pad_model.", "", 1) if key.startswith("agent._pad_model.") else key
        if name.startswith("_pad_model."):
            name = name[len("_pad_model.") :]
        state[name] = value
    config = PadConfig()  # navsim_agent.yaml: defaults, latent False, 4 s at 0.5 s
    config.b2d = False
    config.latent = False
    pad_config_from_ckpt(config, state)
    model = PadModel(config)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"iPad checkpoint does not match PadModel: missing {len(result.missing_keys)} "
            f"{result.missing_keys[:8]}, unexpected {len(result.unexpected_keys)} {result.unexpected_keys[:8]}"
        )
    own_count = len(model.state_dict())
    if len(state) != own_count:
        raise RuntimeError(f"iPad checkpoint has {len(state)} tensors, PadModel has {own_count}")
    info = {
        "ref_num": config.ref_num,
        "proposal_num": config.proposal_num,
        "double_score": config.double_score,
        "tensors": len(state),
        "weights_matched": f"{own_count}/{own_count}",
    }
    return model, info


def ipad_cam_poses(rig: str = "navsim", ego_origin_height: float | None = None
                   ) -> list[tuple[float, float, tuple[float, float, float]]]:
    """(yaw_deg left+, pitch_deg down+, sensor2lidar translation (x fwd, y left, z up)) per camera, b0 f0 l0 r0.
    navsim: the registry cams (= what mars_scene renders), translation measured from the lidar/ego origin, i.e. the
    rendered height minus registry.NAVSIM_EGO_ORIGIN_HEIGHT (or `ego_origin_height`, sanity.py only).
    legacy: the pre-step-3 rig (yaw only, translation 0)."""
    if rig == "legacy":
        return [(y, 0.0, (0.0, 0.0, 0.0)) for y in IPAD_LEGACY_CAM_YAW_DEG]
    if rig != "navsim":
        raise ValueError(rig)
    h0 = registry.NAVSIM_EGO_ORIGIN_HEIGHT if ego_origin_height is None else ego_origin_height
    return [(c.yaw_deg, c.pitch_deg, (c.forward, c.left, round(c.up - h0, 6))) for c in SPEC.cams]


def ipad_rig(width: int = IPAD_W, height: int = IPAD_H, shape: tuple[int, int] | None = None,
             translation: tuple[float, float, float] | None = None,
             rig: str = "navsim", ego_origin_height: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinhole rig in the NAVSIM lidar frame (x fwd, y left, z up), cams b0 f0 l0 r0, f=1545 px at 1920x1080,
    resized to width x height. lidar2img = K @ inv(sensor2lidar), as in the official LoadMultiViewImageFromFiles
    (then scaled like RandomScaleImageMultiViewImage). shape = padded (H, W) reported as img_shape.
    rig: "navsim" (default, the real NAVSIM rig, see ipad_cam_poses) or "legacy". `translation`, if given, overrides
    every camera's sensor2lidar offset (sanity.py only, to measure how much the plan depends on it)."""
    sx, sy = width / 1920.0, height / 1080.0
    k = torch.tensor([[1545.0 * sx, 0.0, 960.0 * sx, 0.0],
                      [0.0, 1545.0 * sy, 560.0 * sy, 0.0],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    mats = []
    for yaw_deg, pitch_deg, tr in ipad_cam_poses(rig, ego_origin_height):
        yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
        fwd = torch.tensor([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)],
                           dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.linalg.cross(fwd, right)
        s2l = torch.eye(4, dtype=torch.float64)
        s2l[:3, 0], s2l[:3, 1], s2l[:3, 2] = right, down, fwd
        s2l[:3, 3] = torch.tensor(list(tr if translation is None else translation), dtype=torch.float64)
        mats.append(k @ torch.linalg.inv(s2l))
    lidar2img = torch.stack(mats).float()[None]
    img_h, img_w = shape or (height, width)
    img_shape = torch.tensor([[img_h, img_w, 3]] * len(IPAD_CAMS), dtype=torch.float32)[None]
    return lidar2img, img_shape


IPAD_MEAN = (123.675, 116.28, 103.53)  # official NormalizeMultiviewImage(mean, std, to_rgb=True)
IPAD_STD = (58.395, 57.12, 57.375)


def ipad_camera_feature(images: list) -> torch.Tensor:
    """Official _get_bev_feature on rendered RGB uint8 frames (b0 f0 l0 r0, each 768x432 = 0.4 x 1920x1080):
    mmcv.imnormalize with to_rgb=True swaps the channel order of NAVSIM's RGB arrays, then (x - mean) / std,
    then PadMultiViewImage(size_divisor=32, pad_val=0) pads the bottom to 448 rows."""
    mean = torch.tensor(IPAD_MEAN).view(3, 1, 1)
    std = torch.tensor(IPAD_STD).view(3, 1, 1)
    out = []
    for img in images:
        t = torch.from_numpy(img.copy()).float().permute(2, 0, 1).flip(0)  # to_rgb on an RGB array -> BGR order
        t = (t - mean) / std
        h, w = t.shape[1:]
        ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
        t = torch.nn.functional.pad(t, (0, pw - w, 0, ph - h), value=0.0)
        out.append(t)
    return torch.stack(out)[None].contiguous()


def ipad_forward(model: torch.nn.Module, camera: torch.Tensor | None = None, ego: torch.Tensor | None = None,
                 rig: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict]:
    # mmcv's compiled deformable-attention kernel is not available, so run FP32 on CPU, where the official
    # layers take mmcv's multi_scale_deformable_attn_pytorch path. Same weights, same math.
    device = torch.device("cpu")
    model.to(device).eval()
    if camera is None:
        gray = torch.linspace(0.2 * 255, 0.8 * 255, IPAD_H * IPAD_W, device=device).reshape(1, IPAD_H, IPAD_W)
        mean = torch.tensor(IPAD_MEAN).view(3, 1, 1)
        std = torch.tensor(IPAD_STD).view(3, 1, 1)
        image = (gray.repeat(3, 1, 1) - mean) / std
        camera = image[None, None].repeat(1, len(IPAD_CAMS), 1, 1, 1).contiguous()
    lidar2img, img_shape = rig or ipad_rig()
    # ego_status = pose(3), velocity(2), acceleration(2), driving_command one-hot (left, straight, right, unknown)
    if ego is None:
        ego = torch.tensor([[[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]]], dtype=torch.float32)
    features = {"camera_feature": camera, "ego_status": ego, "lidar2img": lidar2img, "img_shape": img_shape}
    with torch.no_grad():
        out = model(features)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape[-2:] != (8, 3):
        raise RuntimeError(f"iPad trajectory shape {tuple(trajectory.shape)} is not (B, 8, 3)")
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("iPad trajectory has non-finite values")
    score = out["pdm_score"].detach().float().cpu()
    best = int(torch.argmax(score[0]).item())
    return trajectory, {
        "proposal": best,
        "proposals": int(score.shape[1]),
        "pdm_score": round(float(score[0, best].item()), 4),
    }



class IpadAdapter(Adapter):
    def setup(self) -> None:
        self.ckpt = ipad_weights(self.cache / "weights" / "ipad")
        self.versions = ensure_ipad_deps(self.cache)
        self.repo = ensure_ipad_repo(self.cache / "iPad")

    def load(self) -> None:
        self.model, cfg = load_ipad(self.repo, self.ckpt)
        self.prepare_preprocess()
        self.info = {"checkpoint": IPAD_CKPT_NAME, "repo_sha": IPAD_SHA, "weights_matched": cfg["weights_matched"],
                     "device": "cpu fp32", "deps": self.versions, "config": cfg}
        self.device = "cpu"

    def prepare_preprocess(self) -> None:
        # official pipeline size: 1920x1080 * RandomScale 0.4 = 768x432, padded to 448 rows
        self.rig = ipad_rig(768, 432, shape=(448, 768))

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        camera = ipad_camera_feature([frames[-1][n] for n in IPAD_CAMS])
        ego_t = torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]  # pose(3) of the current frame = 0
        return {"camera_feature": camera, "ego_status": ego_t, "lidar2img": self.rig[0], "img_shape": self.rig[1]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return ipad_forward(self.model, inputs["camera_feature"], inputs["ego_status"],
                            (inputs["lidar2img"], inputs["img_shape"]))

    def single(self) -> dict:
        """MODE=single: the original run_ipad (gradient image, default 1024x256 rig)."""
        return run_ipad(self.cache)


def run_ipad(cache: Path) -> dict:
    ckpt = ipad_weights(cache / "weights" / "ipad")
    versions = ensure_ipad_deps(cache)
    repo = ensure_ipad_repo(cache / "iPad")
    model, info = load_ipad(repo, ckpt)
    trajectory, pick = ipad_forward(model)
    cmd = legacy_single_command(trajectory)
    return {
        "state": "loaded",
        "checkpoint": IPAD_CKPT_NAME,
        "repo_sha": IPAD_SHA,
        "weights_matched": info["weights_matched"],
        "device": "cpu fp32",
        "deps": versions,
        "config": info,
        "input": f"gradient {IPAD_W}x{IPAD_H} x4 cams (b0 f0 l0 r0), synthetic pinhole rig, straight command, zero speed",
        "poses": int(trajectory.shape[1]),
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        **pick,
        "command": cmd,
    }

