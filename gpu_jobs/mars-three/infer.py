#!/usr/bin/env python3
"""One real forward per rover (ROVER=djepa, ipad or sgdrive). Does not invent commands."""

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


# ---------------------------------------------------------------- SGDrive (LogosIntelligenceLab/SGDrive)

SG_REPO = "https://github.com/LogosIntelligenceLab/SGDrive.git"
SG_SHA = "d25cdce3f12e2dc8828d5db6a6add2f5dcad87f8"
SG_STAGE1_FILES = ("model.safetensors", "config.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "added_tokens.json", "special_tokens_map.json", "generation_config.json")
SG_PLANNER_CKPT = "stage3_rl.ckpt"  # SGDrive-RL, the final stage (NAVSIM v1 PDMS 91.1)
# Pins from internvl_chat/internvl_chat.txt + pyproject.toml (transformers 4.37.2, timm 0.9.12, peft 0.10.0,
# accelerate<1). Installed with --no-deps into a private dir, so Kaggle's torch is never touched.
SG_PIP = ("transformers==4.37.2", "tokenizers==0.15.2", "huggingface_hub==0.24.7", "accelerate==0.34.2",
          "peft==0.10.0", "timm==0.9.12", "diffusers==0.30.3", "omegaconf==2.3.0",
          "antlr4-python3-runtime==4.9.3", "einops")
# Same values as scripts/evaluation/run_sgdrive_agent_pdm_score_evaluation.sh
SG_ENV = {"use_world_token": "True", "OCC_TOKEN_NUMBER": "625", "AGENT_TOKEN_NUMBER": "50", "GP_TOKEN_NUMBER": "1",
          "dream_world": "True", "_CHECK_PEFT": "0", "SGDRIVE_SYSTEM_PROMPT": "pdm",
          "SGDRIVE_ATTN_IMPLEMENTATION": "sdpa", "SGDRIVE_CACHE_MAX_LENGTH": "5000",
          "SGDRIVE_CACHE_ATTENTION_MASK": "world", "SGDRIVE_HISTORY_PROMPT_FORMAT": "legacy"}


def ensure_sg_repo(dest: Path) -> Path:
    if not (dest / "navsim" / "agents" / "sgdrive" / "sgdrive_backbone.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", SG_REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SG_SHA:
        run(["git", "fetch", "--depth", "1", "origin", SG_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", SG_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SG_SHA:
        raise SystemExit(f"SGDrive HEAD {sha} is not {SG_SHA}")
    return dest


def sg_weights(folder: Path) -> tuple[Path, Path]:
    """Files from `ROVER=sgdrive bash download_weights.sh`. Never downloaded here."""
    need = [folder / "stage1" / name for name in SG_STAGE1_FILES] + [folder / SG_PLANNER_CKPT]
    missing = [str(p) for p in need if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            f"SGDrive weight missing: {missing}. Run ROVER=sgdrive bash gpu_jobs/mars-three/download_weights.sh "
            "first. No command invented."
        )
    return folder / "stage1", folder / SG_PLANNER_CKPT


def ensure_sg_deps(cache: Path) -> dict:
    torch_before = torch.__version__
    target = cache / "sgdeps"
    stamp = target / ".range_sgdeps"
    if not stamp.exists() or stamp.read_text() != "\n".join(SG_PIP):
        if target.exists():
            subprocess.check_call(["rm", "-rf", str(target)])
        target.mkdir(parents=True)
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *SG_PIP])
        stamp.write_text("\n".join(SG_PIP))
    for name in [m for m in sys.modules if m.split(".")[0] in
                 {"transformers", "tokenizers", "huggingface_hub", "accelerate", "peft", "timm", "diffusers"}]:
        del sys.modules[name]
    sys.path.insert(0, str(target))
    try:
        import decord  # noqa: F401
    except Exception:  # noqa: BLE001 - internvl_preprocess imports decord for video only; images never use it
        mod = types.ModuleType("decord")

        def _no_video(*_a, **_k):
            raise RuntimeError("decord is not installed; SGDrive image path does not need it")

        mod.VideoReader, mod.cpu = _no_video, _no_video
        sys.modules["decord"] = mod
    import transformers

    if transformers.__version__ != "4.37.2":
        raise RuntimeError(f"transformers {transformers.__version__} loaded from {transformers.__file__}, need 4.37.2")
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    import diffusers
    import peft
    import timm

    return {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "timm": timm.__version__, "diffusers": diffusers.__version__}


def stub_navsim_for_sg() -> None:
    """The planner module imports NAVSIM/nuplan scoring only for GRPO training rewards. Inference never calls them."""
    stub_nuplan()

    class _Unused:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    def _unused_fn(*_a, **_k):
        raise RuntimeError("NAVSIM PDM scoring is training-only and not available here")

    names = {
        "navsim.common.dataclasses": {"Trajectory": _Unused},
        "navsim.common.dataloader": {"MetricCacheLoader": _Unused},
        "navsim.evaluate.pdm_score": {"pdm_score": _unused_fn},
        "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer": {"PDMScorer": _Unused,
                                                                              "PDMScorerConfig": _Unused},
        "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator": {"PDMSimulator": _Unused},
    }
    for name, attrs in names.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod


def sg_backbone_constants(repo: Path) -> dict:
    """Read the official system prompt and token strings straight from sgdrive_backbone.py (no copy drift)."""
    import ast

    tree = ast.parse((repo / "navsim" / "agents" / "sgdrive" / "sgdrive_backbone.py").read_text())
    want = {"IMG_CONTEXT_TOKEN", "IMG_START_TOKEN", "IMG_END_TOKEN", "WORLD_TOKEN", "WORLD_START_TOKEN",
            "WORLD_END_TOKEN", "DREAM_TOKEN", "DREAM_START_TOKEN", "DREAM_END_TOKEN", "PDM_SYSTEM_MESSAGE"}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in want:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    if set(found) != want:
        raise RuntimeError(f"sgdrive_backbone.py constants missing: {sorted(want - set(found))}")
    return found


def sg_dtype() -> torch.dtype:
    choice = os.environ.get("SGDRIVE_DTYPE", "fp32").lower()
    if choice not in {"fp32", "fp16"}:
        raise SystemExit("SGDRIVE_DTYPE must be fp32 or fp16 (no bf16 on a T4)")
    return torch.float32 if choice == "fp32" else torch.float16


def load_sg_vlm(repo: Path, stage1: Path, dtype: torch.dtype, device: str):
    """SGDriveBackbone(model_type='internvl_wm') loading, with bf16 replaced by fp32/fp16 and a strict key check."""
    from internvl.model.internvl_chat import InternVLChatConfig_WM, InternVLChatModel_WM
    from transformers import AutoTokenizer

    consts = sg_backbone_constants(repo)
    config = InternVLChatConfig_WM.from_pretrained(str(stage1))
    config.output_hidden_states = True
    config.system_message = consts["PDM_SYSTEM_MESSAGE"]
    attn = os.environ["SGDRIVE_ATTN_IMPLEMENTATION"]
    config.llm_config._attn_implementation = attn
    config.llm_config._attn_implementation_internal = attn
    config.occ_token_number = int(os.environ["OCC_TOKEN_NUMBER"])
    config.agent_token_number = int(os.environ["AGENT_TOKEN_NUMBER"])
    config.gp_token_number = int(os.environ["GP_TOKEN_NUMBER"])
    model, info = InternVLChatModel_WM.from_pretrained(
        str(stage1), config=config, torch_dtype=dtype, device_map=device, output_loading_info=True
    )
    if info.get("missing_keys") or info.get("unexpected_keys") or info.get("mismatched_keys"):
        raise RuntimeError(
            f"stage1/model.safetensors does not match InternVLChatModel_WM: missing {info.get('missing_keys')[:8]}, "
            f"unexpected {info.get('unexpected_keys')[:8]}, mismatched {info.get('mismatched_keys')[:8]}"
        )
    model.config.llm_config._attn_implementation = attn
    model.config.llm_config.attn_implementation = attn
    model.language_model.config._attn_implementation = attn
    model.language_model.config.attn_implementation = attn
    model.eval()
    if os.environ.get("SGDRIVE_KEEP_LM_HEAD", "0") != "1":
        # cache_forward returns logits=None and SGDrive only reads hidden_states[-1]. Skipping the vocab projection
        # (5000 x 151688 fp32 = 3 GB) keeps the T4 under 16 GB. Hidden states are unchanged.
        class NoLogits(torch.nn.Module):
            def forward(self, hidden):
                return hidden[..., :0]

        model.language_model.lm_head = NoLogits()
        torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(stage1), trust_remote_code=True)
    model.system_message = consts["PDM_SYSTEM_MESSAGE"]
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(consts["IMG_CONTEXT_TOKEN"])
    model.world_token_id = tokenizer.convert_tokens_to_ids(consts["WORLD_TOKEN"])
    model.dream_token_id = tokenizer.convert_tokens_to_ids(consts["DREAM_TOKEN"])
    for name in ("img_context_token_id", "world_token_id", "dream_token_id"):
        if getattr(model, name) in (None, tokenizer.unk_token_id):
            raise RuntimeError(f"tokenizer has no id for {name}")
    return model, tokenizer, consts


def load_sg_planner(ckpt_path: Path, device: str):
    """SGDriveAgent(dit_type='small', vlm_size='small', sampling_method='ddim', grpo=False).action_head."""
    from navsim.agents.sgdrive.sgdrive_diffusion_planner import (
        SGDriveDiffusionPlanner,
        SGDriveDiffusionPlannerConfig,
    )

    # make_sgdrive_config('small', action_dim=3, action_horizon=8, input_embedding_dim=384, sampling_method='ddim')
    dit = {"num_heads": 8, "head_dim": 48, "num_layers": 16, "output_dim": 512,
           "dropout": 0.0, "attention_bias": True, "norm_eps": 1e-5, "interleave_attention": True}
    cfg = SGDriveDiffusionPlannerConfig(diffusion_model_cfg=dit, action_dim=3, action_horizon=8,
                                        input_embedding_dim=384, sampling_method="ddim", num_inference_steps=5,
                                        grpo=False, model_dtype="float16")
    cfg.vlm_size = "small"
    planner = SGDriveDiffusionPlanner(cfg)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    prefix = "agent.action_head."
    state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
    own = planner.state_dict()
    missing = [k for k in own if k not in state]
    mismatched = [k for k in own if k in state and tuple(state[k].shape) != tuple(own[k].shape)]
    # stage3_rl.ckpt also stores the frozen GRPO reference policy (old_policy.*), which inference does not build.
    unexpected = [k for k in state if k not in own and not k.startswith("old_policy.")]
    other = [k for k in raw if not k.startswith(prefix)]
    if missing or mismatched or unexpected or other:
        raise RuntimeError(
            f"{ckpt_path.name} does not match SGDriveDiffusionPlanner: missing {missing[:8]}, "
            f"mismatched {mismatched[:8]}, unexpected {unexpected[:8]}, non-planner {other[:8]}"
        )
    planner.load_state_dict({k: state[k] for k in own}, strict=True)
    planner.to(device).eval()
    return planner, {"tensors": len(own), "skipped_old_policy": sum(k.startswith("old_policy.") for k in state)}


def sg_forward(repo: Path, model, tokenizer, consts: dict, planner, cache: Path, dtype, device: str):
    from navsim.agents.sgdrive.utils.conversation import get_conv_template
    from navsim.agents.sgdrive.utils.internvl_preprocess import load_image
    from navsim.agents.sgdrive.utils.utils import format_history_context, format_number, get_navigation_command
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature

    # Input: 4 identical front-camera frames (1920x1080 NAVSIM size), vertical gray gradient, zero motion, straight.
    frame = cache / "sgdrive_input" / "gradient_1920x1080.png"
    frame.parent.mkdir(parents=True, exist_ok=True)
    column = torch.linspace(0.2 * 255, 0.8 * 255, 1080).round().to(torch.uint8)
    pixels = column[:, None, None].expand(1080, 1920, 3).contiguous().numpy()
    Image.fromarray(pixels, "RGB").save(frame)

    command_one_hot = torch.tensor([0.0, 1.0, 0.0, 0.0])  # NAVSIM: left, straight, right, unknown
    velocity = torch.zeros(2)
    acceleration = torch.zeros(2)
    pose = torch.zeros(3)
    history_trajectory = torch.zeros(4, 3)  # ego_pose of the 4 history frames, current last

    # sgdrive_features.SGDriveFeatureBuilder (cache_hidden_state=True, "our methods" branch)
    pixel_values_list = [load_image(str(frame), max_num=4).to(dtype) for _ in range(4)]
    pixel_values = torch.cat(pixel_values_list, dim=0)
    num_patches_list = [pv.size(0) for pv in pixel_values_list]
    command_str = get_navigation_command(command_one_hot)
    history_str = format_history_context(history_trajectory)
    prompt = f"<image><image><image><image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n1. Visual perception from front camera view (last 4 timesteps)\n2. Historical motion context (last 4 timesteps):{history_str}\n3. Active navigation command: [{command_str.upper()}]"
    output_requirements = "\nOutput requirements:\n- Predict 8 future trajectory points\n- Each point format: (x:float, y:float, heading:float)\n- Use [PT, ...] to encapsulate the trajectory\n- Maintain numerical precision to 2 decimal places"
    question = f"{prompt}{output_requirements}"

    # sgdrive_backbone.SGDriveBackbone.forward, model_type == "internvl_wm"
    question = question + "\n<world>" + "\n<dream>"
    template = get_conv_template("internvl2_5")
    template.system_message = consts["PDM_SYSTEM_MESSAGE"]
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    for num_patches in num_patches_list:
        image_tokens = consts["IMG_START_TOKEN"] + consts["IMG_CONTEXT_TOKEN"] * 256 * num_patches + consts["IMG_END_TOKEN"]
        query = query.replace("<image>", image_tokens, 1)
    occ_n, agent_n, gp_n = (int(os.environ[k]) for k in ("OCC_TOKEN_NUMBER", "AGENT_TOKEN_NUMBER", "GP_TOKEN_NUMBER"))
    query = query.replace("<world>", consts["WORLD_START_TOKEN"] + consts["WORLD_TOKEN"] * (occ_n + agent_n + gp_n)
                          + consts["WORLD_END_TOKEN"], 1)
    query = query.replace("<dream>", consts["DREAM_START_TOKEN"] + consts["DREAM_TOKEN"] * (occ_n + agent_n)
                          + consts["DREAM_END_TOKEN"], 1)
    tokenizer.padding_side = "left"
    max_len = int(os.environ["SGDRIVE_CACHE_MAX_LENGTH"])
    model_inputs = tokenizer(query, padding="max_length", max_length=max_len, return_tensors="pt")
    input_ids = model_inputs["input_ids"].to(device)
    attention_mask = model_inputs["attention_mask"].to(device)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    image_flags = torch.tensor([1] * pixel_values.size(0), dtype=torch.long)
    # preprocess_ego_status_hist_traj: [command(4), acceleration(2), pose(3), velocity(2)] and rounded history
    ego_status = torch.cat([command_one_hot, acceleration, pose, velocity]).unsqueeze(0)
    hist_traj = torch.tensor([[float(format_number(float(v))) for v in row] for row in history_trajectory]).unsqueeze(0)

    with torch.inference_mode():
        outputs = model.cache_forward(
            pixel_values=pixel_values.to(device),
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_flags=image_flags.squeeze(-1),
            output_hidden_states=True,
            ego_status=ego_status,
            hist_traj=hist_traj,
            return_dict=True,
        )
    last = outputs.hidden_states[-1]
    B, N, C = last.shape
    flat_ids = input_ids.reshape(B * N)
    world = last.view(-1, C)[flat_ids == model.world_token_id].view(B, -1, C)
    dream = last.view(-1, C)[flat_ids == model.dream_token_id].view(B, -1, C)
    feats = {
        "occ": world[:, :occ_n], "agent": world[:, occ_n:occ_n + agent_n],
        "gp": world[:, occ_n + agent_n:occ_n + agent_n + gp_n],
        "dream_occ": dream[:, :occ_n], "dream_agent": dream[:, occ_n:occ_n + agent_n],
    }
    shapes = {k: tuple(v.shape) for k, v in feats.items()}
    if shapes["occ"][1] != occ_n or shapes["agent"][1] != agent_n or shapes["gp"][1] != gp_n \
            or shapes["dream_occ"][1] != occ_n or shapes["dream_agent"][1] != agent_n:
        raise RuntimeError(f"world/dream token slices have the wrong size: {shapes}")
    bad = [k for k, v in feats.items() if not torch.isfinite(v).all()]
    if bad:
        raise FloatingPointError(f"non-finite SGDrive hidden states: {bad} (try SGDRIVE_DTYPE=fp32)")
    del outputs, last

    # SGDriveAgent.forward, eval branch -> action_head.get_action
    planner_dtype = next(planner.parameters()).dtype
    vl = [feats[k].float().to(device).to(planner_dtype) for k in ("occ", "agent", "gp", "dream_occ", "dream_agent")]
    status_feature = torch.cat([command_one_hot, velocity, acceleration]).unsqueeze(0).to(device)
    his = history_trajectory.unsqueeze(0).to(device).view(1, -1)
    action_inputs = BatchFeature({
        "state": torch.cat([status_feature, his], dim=1).to(planner_dtype),
        "his_traj": his.to(planner_dtype),
        "status_feature": status_feature.to(planner_dtype),
    })
    torch.manual_seed(0)
    with torch.no_grad():
        pred = planner.get_action(vl, action_inputs)
    trajectory = pred["pred_traj"].detach().float().cpu()
    if tuple(trajectory.shape) != (1, 8, 3):
        raise RuntimeError(f"SGDrive pred_traj shape {tuple(trajectory.shape)} is not (1, 8, 3)")
    if not torch.isfinite(trajectory).all():
        raise RuntimeError("SGDrive trajectory has non-finite values")
    return trajectory, {"prompt_tokens": int(attention_mask.sum().item()), "sequence": int(N), "patches": num_patches_list,
                        "hidden": {k: list(v) for k, v in shapes.items()}}


def run_sgdrive(cache: Path) -> dict:
    stage1, planner_ckpt = sg_weights(cache / "weights" / "sgdrive")
    for key, value in SG_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if not torch.cuda.is_available():
        raise RuntimeError("SGDrive needs the T4 (about 9.5 GB in fp32); no CUDA device")
    torch.backends.cuda.enable_flash_sdp(False)  # T4 has no FlashAttention; SDPA uses mem-efficient/math
    versions = ensure_sg_deps(cache)
    repo = ensure_sg_repo(cache / "SGDrive")
    stub_navsim_for_sg()
    sys.path.insert(0, str(repo / "internvl_chat"))
    sys.path.insert(0, str(repo))
    dtype = sg_dtype()
    device = "cuda"
    model, tokenizer, consts = load_sg_vlm(repo, stage1, dtype, device)
    planner, pinfo = load_sg_planner(planner_ckpt, device)
    trajectory, info = sg_forward(repo, model, tokenizer, consts, planner, cache, dtype, device)
    cmd = command(trajectory)
    return {
        "state": "loaded",
        "vlm": "stage1/model.safetensors (InternVLChatModel_WM)",
        "checkpoint": SG_PLANNER_CKPT,
        "repo_sha": SG_SHA,
        "device": f"cuda {str(dtype).replace('torch.', '')}, sdpa (flash off)",
        "deps": versions,
        "planner": {"dit": "small", "sampling": "ddim 5 steps", "seed": 0, **pinfo},
        "input": "gradient 1920x1080 front cam, 4 identical frames, straight command, zero speed, PDM system prompt",
        **info,
        "poses": int(trajectory.shape[1]),
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        "command": cmd,
    }


# ---------------------------------------------------------------- main

DEFAULT_ROVERS = {
    "djepa": {"state": "blocked", "why": "not started"},
    "ipad": {"state": "blocked", "why": "not started"},
    "sgdrive": {"state": "blocked", "why": "not started"},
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
    runners = {"djepa": (run_djepa, REPO_SHA), "ipad": (run_ipad, IPAD_SHA), "sgdrive": (run_sgdrive, SG_SHA)}
    runner, sha = runners[rover]
    try:
        rovers[rover] = runner(cache)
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
