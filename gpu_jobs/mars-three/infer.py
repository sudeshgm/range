#!/usr/bin/env python3
"""One real forward per rover (ROVER=djepa or ROVER=ipad). Does not invent commands."""

from __future__ import annotations

import json
import os
import hashlib
import math
import subprocess
import sys
import tarfile
import traceback
import types
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent
REPO = "https://github.com/linhanwang/Drive-JEPA.git"
REPO_SHA = "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e"
HF_REPO = "LinhanWang/Drive-JEPA"
CKPT_NAME = "drive_jepa_perception_free_agent_vitl.ckpt"
VITL_NAME = "vitl_merge_3dataset_e50.pt"


def gpu_text() -> str:
    try:
        return subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.check_call(cmd, cwd=cwd)


def ensure_repo(dest: Path) -> Path:
    nav = dest / "navsim_v1"
    if not (nav / "vjepa2").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if not sha.startswith(REPO_SHA[:12]):
        raise SystemExit(f"Drive-JEPA HEAD {sha} is not {REPO_SHA}")
    return nav


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (CKPT_NAME, VITL_NAME):
        path = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=name, local_dir=folder)
        paths.append(Path(path))
    return paths[0], paths[1]


def stub_nuplan() -> None:
    name = "nuplan.planning.simulation.trajectory.trajectory_sampling"
    if name in sys.modules and hasattr(sys.modules[name], "TrajectorySampling"):
        return
    parts = name.split(".")
    for i in range(len(parts)):
        mod = ".".join(parts[: i + 1])
        sys.modules.setdefault(mod, types.ModuleType(mod))

    class TrajectorySampling:
        def __init__(self, time_horizon: float = 4.0, interval_length: float = 0.5, **_: object) -> None:
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = int(round(time_horizon / interval_length))

    sys.modules[name].TrajectorySampling = TrajectorySampling


def stub_enums() -> None:
    """Python 3.13 rejects @classmethod stacked on @property, which is how Drive-JEPA exposes HEADING."""
    for mod in ("navsim", "navsim.common", "navsim.common.enums"):
        sys.modules.setdefault(mod, types.ModuleType(mod))

    class StateSE2Index:
        _X = 0
        _Y = 1
        _HEADING = 2
        X = 0
        Y = 1
        HEADING = 2
        POINT = slice(0, 2)
        STATE_SE2 = slice(0, 3)

        @staticmethod
        def size() -> int:
            return 3

    sys.modules["navsim.common.enums"].StateSE2Index = StateSE2Index


def load_model(nav: Path, vit_path: Path, ckpt_path: Path) -> torch.nn.Module:
    sys.path.insert(0, str(nav))
    stub_nuplan()
    stub_enums()
    os.chdir(nav)
    from navsim.agents.drive_jepa_perception_free.drive_jepa_model import DriveJEPAModel
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    model = DriveJEPAModel(
        TrajectorySampling(time_horizon=4.0, interval_length=0.5),
        str(vit_path),
        image_architecture="vit_large",
        num_keyval=129,
        front_only=True,
        freeze_encoder=True,
        double_image=True,
        tf_dropout=0.0,
    )
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    own = model.state_dict()
    cleaned = {}
    for key, value in raw.items():
        name = key[6:] if key.startswith("agent.") else key
        if name.startswith("_model."):
            name = name[len("_model.") :]
        if name in own and tuple(own[name].shape) == tuple(value.shape):
            cleaned[name] = value
    missing = [key for key in own if key not in cleaned]
    if len(cleaned) < int(0.9 * len(own)):
        raise RuntimeError(f"checkpoint matched {len(cleaned)}/{len(own)} tensors, missing {len(missing)}")
    model.load_state_dict(cleaned, strict=False)
    return model


def forward(model: torch.nn.Module) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    image = torch.linspace(0.2, 0.8, 256 * 512, device=device).reshape(1, 1, 1, 256, 512)
    image = image.repeat(1, 3, 2, 1, 1)
    status = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(image, status)
    trajectory = out["trajectory"].detach().float().cpu()
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("trajectory has non-finite values")
    return trajectory


def command(trajectory: torch.Tensor) -> list[float]:
    pose = trajectory[0, 0]
    steer = float(max(-1.0, min(1.0, pose[2].item() / 0.4)))
    speed = float(torch.linalg.norm(pose[:2]).item() / 0.5)
    if speed < 0.4:
        return [round(steer, 3), 0.0, 1.0]
    throttle = float(max(0.0, min(1.0, speed / 6.0)))
    return [round(steer, 3), round(throttle, 3), 0.0]

# ---------------------------------------------------------------- iPad (Kguo-cs/iPad PadModel)

IPAD_REPO = "https://github.com/Kguo-cs/iPad.git"
IPAD_SHA = "78f990a20cf07d4eebe301399c1161ce7fdb4b59"
IPAD_CKPT_NAME = "navsim.ckpt"  # only file in Drive folder 1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu
IPAD_CAMS = ("cam_b0", "cam_f0", "cam_l0", "cam_r0")  # order used by the official PadFeatureBuilder
IPAD_CAM_YAW_DEG = (180.0, 0.0, 55.0, -55.0)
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


def stub_nuplan_for_pad() -> None:
    """PadConfig imports three nuplan names only for type defaults. nuplan-devkit is not installed on Kaggle."""
    stub_nuplan()
    from enum import Enum

    mods = {
        "nuplan.common.actor_state.tracked_objects_types": (
            "TrackedObjectType",
            ["VEHICLE", "PEDESTRIAN", "BICYCLE", "TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT", "EGO"],
        ),
        "nuplan.common.maps.abstract_map": (
            "SemanticMapLayer",
            ["LANE", "INTERSECTION", "STOP_LINE", "TURN_STOP", "CROSSWALK", "DRIVABLE_AREA", "YIELD",
             "TRAFFIC_LIGHT", "STOP_SIGN", "EXTENDED_PUDO", "SPEED_BUMP", "LANE_CONNECTOR", "BASELINE_PATHS",
             "BOUNDARIES", "WALKWAYS", "CARPARK_AREA", "PUDO", "ROADBLOCK", "ROADBLOCK_CONNECTOR"],
        ),
    }
    for name, (cls, members) in mods.items():
        parts = name.split(".")
        for i in range(len(parts)):
            sys.modules.setdefault(".".join(parts[: i + 1]), types.ModuleType(".".join(parts[: i + 1])))
        if not hasattr(sys.modules[name], cls):
            setattr(sys.modules[name], cls, Enum(cls, {m: i for i, m in enumerate(members)}))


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
    stub_nuplan_for_pad()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(repo))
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
    info = {
        "ref_num": config.ref_num,
        "proposal_num": config.proposal_num,
        "double_score": config.double_score,
        "tensors": len(state),
    }
    return model, info


def ipad_rig() -> tuple[torch.Tensor, torch.Tensor]:
    """Pinhole rig in the NAVSIM lidar frame (x fwd, y left, z up), cams b0 f0 l0 r0, f=1545 px at 1920x1080,
    resized to 1024x256. lidar2img = K @ inv(sensor2lidar), as in the official LoadMultiViewImageFromFiles."""
    sx, sy = IPAD_W / 1920.0, IPAD_H / 1080.0
    k = torch.tensor([[1545.0 * sx, 0.0, 960.0 * sx, 0.0],
                      [0.0, 1545.0 * sy, 560.0 * sy, 0.0],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    mats = []
    for yaw_deg in IPAD_CAM_YAW_DEG:
        yaw = math.radians(yaw_deg)
        fwd = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        s2l = torch.eye(4, dtype=torch.float64)
        s2l[:3, 0], s2l[:3, 1], s2l[:3, 2] = right, down, fwd
        s2l[:3, 3] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        mats.append(k @ torch.linalg.inv(s2l))
    lidar2img = torch.stack(mats).float()[None]
    img_shape = torch.tensor([[IPAD_H, IPAD_W, 3]] * len(IPAD_CAMS), dtype=torch.float32)[None]
    return lidar2img, img_shape


def ipad_forward(model: torch.nn.Module) -> tuple[torch.Tensor, dict]:
    # mmcv's compiled deformable-attention kernel is not available, so run FP32 on CPU, where the official
    # layers take mmcv's multi_scale_deformable_attn_pytorch path. Same weights, same math.
    device = torch.device("cpu")
    model.to(device).eval()
    gray = torch.linspace(0.2 * 255, 0.8 * 255, IPAD_H * IPAD_W, device=device).reshape(1, IPAD_H, IPAD_W)
    mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)  # official NormalizeMultiviewImage
    std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
    image = (gray.repeat(3, 1, 1) - mean) / std
    camera = image[None, None].repeat(1, len(IPAD_CAMS), 1, 1, 1).contiguous()
    lidar2img, img_shape = ipad_rig()
    # ego_status = pose(3), velocity(2), acceleration(2), driving_command one-hot (left, straight, right, unknown)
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


def run_ipad(cache: Path) -> dict:
    ckpt = ipad_weights(cache / "weights" / "ipad")
    versions = ensure_ipad_deps(cache)
    repo = ensure_ipad_repo(cache / "iPad")
    model, info = load_ipad(repo, ckpt)
    trajectory, pick = ipad_forward(model)
    cmd = command(trajectory)
    return {
        "state": "loaded",
        "checkpoint": IPAD_CKPT_NAME,
        "repo_sha": IPAD_SHA,
        "device": "cpu fp32",
        "deps": versions,
        "config": info,
        "input": f"gradient {IPAD_W}x{IPAD_H} x4 cams (b0 f0 l0 r0), synthetic pinhole rig, straight command, zero speed",
        "poses": int(trajectory.shape[1]),
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        **pick,
        "command": cmd,
    }


# ---------------------------------------------------------------- main

DEFAULT_ROVERS = {
    "djepa": {"state": "blocked", "why": "not started"},
    "ipad": {"state": "blocked", "why": "not started"},
    "sgdrive": {
        "state": "blocked",
        "why": "SII-Whaleice/SGDrive uses custom class InternVLChatModel_WM. No command invented.",
    },
}


def read_json(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def run_djepa(cache: Path) -> dict:
    nav = ensure_repo(cache / "Drive-JEPA")
    ckpt, vit = ensure_weights(cache / "weights")
    model = load_model(nav, vit, ckpt)
    trajectory = forward(model)
    cmd = command(trajectory)
    return {
        "state": "loaded",
        "checkpoint": CKPT_NAME,
        "encoder": VITL_NAME,
        "poses": 8,
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        "command": cmd,
    }


def main() -> None:
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    cache = JOB / "cache"
    rover = os.environ.get("ROVER", "djepa")
    if rover not in DEFAULT_ROVERS:
        raise SystemExit(f"unknown ROVER={rover}; use djepa, ipad or sgdrive")
    # Keep the other rovers' results; only this rover's entry is rewritten.
    manifest = read_json(out / "manifest.json", {})
    manifest.setdefault("input", "gradient 512x256, two identical frames, straight command, zero speed")
    manifest.update({"paid": 0, "smoke": False, "rover": rover})
    rovers = manifest.setdefault("rovers", {})
    for name, entry in DEFAULT_ROVERS.items():
        rovers.setdefault(name, dict(entry))
    sha = REPO_SHA
    if rover == "sgdrive":
        rovers["sgdrive"] = dict(DEFAULT_ROVERS["sgdrive"])
    else:
        try:
            rovers[rover] = run_djepa(cache) if rover == "djepa" else run_ipad(cache)
            sha = REPO_SHA if rover == "djepa" else IPAD_SHA
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - SystemExit from sha checks too
            traceback.print_exc()
            rovers[rover] = {"state": "blocked", "why": f"{type(exc).__name__}: {exc}"}
    if rovers[rover].get("state") == "loaded":
        trace = read_json(out / "trace.json", {"world": "hellas", "dt": 0.5, "cars": {}})
        trace.setdefault("cars", {})[rover] = [rovers[rover]["command"]]
        (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "run_meta.txt").write_text(f"paid=0\nrover={rover}\nsha={sha}\n\n{gpu_text()}\n")
    print(json.dumps({rover: rovers[rover]}, indent=2))
    if rovers[rover].get("state") != "loaded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
