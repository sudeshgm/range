#!/usr/bin/env python3
"""Real forwards for the three Mars rovers (ROVER=djepa, ipad or sgdrive). Does not invent commands.

MODE=single (default): one forward on a synthetic gradient image (the original load check).
MODE=mars STEPS=20: closed loop in the repo's Hellas scene, NAVSIM style (Option A), for a fixed number of 0.5 s rows.
MODE=mars STEPS=finish: the same loop, but it runs until the rover crosses the viewer's finish line (plant.ts
updateProgress: traveled >= need, the posts at s = 48 m), or until a safety cap (MAX_STEPS, default = 2x the route
length at 1.5 m/s) or an early stop (stuck: < 0.5 m of along-track progress over 30 s; or off-road that long).
The model is called every PLAN_HOLD rows (default 8 = its full 4 s plan) on frames rendered from the viewer's terrain
(mars_scene.py) with ego status from the simulated state. The plan is held, anchored in the world, and every 0.5 s
row drives the viewer's plant (inverted, re-anchored to the rover's actual pose) to the plan's pose for that row's
end time. Commands still come only from that inverted plan; nothing invents steer, throttle or brake. Rows go to
out/trace.json under cars.<rover> (other rovers' rows are kept); calls, raw plans and per-row details to
out/mars_<rover>.json. Frames are saved for the first model call, every FRAME_EVERY-th call (default 1 for a fixed
STEPS, 8 for STEPS=finish) and the last pose. SAME_START=1 starts every rover on the centreline 16 m before the
finish posts (SGDrive's slot), same heading and need; unset keeps today's per-rover slots. The manifest and
mars_<rover>.json record same_start, the spawn pose and s, and the call-0 route command. The manifest also
records matched weight tensors; under 100% the run fails.
"""

from __future__ import annotations

import json
import os
import hashlib
import importlib.machinery
import math
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import types
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))
import navsim_path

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
    """cache/weights/djepa/, where `ROVER=djepa bash download_weights.sh` puts them; fetched here only if absent."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (CKPT_NAME, VITL_NAME):
        path = folder / name
        if not (path.is_file() and path.stat().st_size > 0):
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=name, local_dir=folder,
                                        token=os.environ.get("HF_TOKEN") or None))
        paths.append(path)
    return paths[0], paths[1]


# navsim / nuplan imports are set up per rover in navsim_path (never stub the navsim package itself).


def load_model(nav: Path, vit_path: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(nav)
    navsim_path.stub_nuplan()
    # DriveJEPAModel opens ./vjepa2/configs/... relative to navsim_v1; restore cwd after construction.
    prev = os.getcwd()
    os.chdir(nav)
    try:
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
        # Every model tensor must come from the checkpoint with the right shape, and nothing may be left over.
        # (Checked against the Kaggle file: 396 model tensors, 396 checkpoint tensors, no shape mismatch.)
        mapped = {}
        for key in raw:
            name = key[6:] if key.startswith("agent.") else key
            mapped[name[len("_model.") :] if name.startswith("_model.") else name] = key
        missing = [key for key in own if key not in cleaned]
        unexpected = [name for name in mapped if name not in own]
        mismatched = [name for name in mapped if name in own and name not in cleaned]
        if missing or unexpected or mismatched:
            raise RuntimeError(
                f"Drive-JEPA checkpoint matched {len(cleaned)}/{len(own)} tensors: missing {len(missing)} "
                f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(mismatched)} "
                f"{mismatched[:6]}"
            )
        model.load_state_dict(cleaned, strict=True)
        return model, {"weights_matched": f"{len(cleaned)}/{len(own)}", "checkpoint_tensors": len(raw)}
    finally:
        os.chdir(prev)


def forward(model: torch.nn.Module, image: torch.Tensor | None = None, status: torch.Tensor | None = None) -> torch.Tensor:
    """image (1, 3, 2, 256, 512) in [0, 1], S=0 previous frame, S=1 current (DriveJEPAAgent.forward order);
    status (1, 8) = driving_command(4), ego_velocity(2), ego_acceleration(2) (DriveJEPAFeatureDIBuilder)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if image is None:
        image = torch.linspace(0.2, 0.8, 256 * 512, device=device).reshape(1, 1, 1, 256, 512)
        image = image.repeat(1, 3, 2, 1, 1)
    if status is None:
        status = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    image, status = image.to(device), status.to(device)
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


def ipad_rig(width: int = IPAD_W, height: int = IPAD_H, shape: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinhole rig in the NAVSIM lidar frame (x fwd, y left, z up), cams b0 f0 l0 r0, f=1545 px at 1920x1080,
    resized to width x height. lidar2img = K @ inv(sensor2lidar), as in the official LoadMultiViewImageFromFiles
    (then scaled like RandomScaleImageMultiViewImage). shape = padded (H, W) reported as img_shape."""
    sx, sy = width / 1920.0, height / 1080.0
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
        mod.__spec__ = importlib.machinery.ModuleSpec("decord", None)  # importlib.util.find_spec needs a real spec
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
    vlm_total = len(model.state_dict())
    model.range_weights_matched = f"{vlm_total - len(info.get('missing_keys') or [])}/{vlm_total}"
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


def sg_compile_mode() -> str:
    """sgdrive_dit.py decorates two `modulate` helpers with @torch.compile. Inductor needs a C compiler; without one
    (or with SGDRIVE_EAGER=1) the decorator is made an identity while the module is imported, i.e. plain eager."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc and os.environ.get("SGDRIVE_EAGER", "0") != "1":
        import torch._dynamo

        torch._dynamo.config.suppress_errors = True  # a failing compile falls back to eager instead of raising
        return f"torch.compile ({Path(cc).name}), eager on compile error"
    return "eager (no C compiler)" if not cc else "eager (SGDRIVE_EAGER=1)"


def load_sg_planner(ckpt_path: Path, device: str):
    """SGDriveAgent(dit_type='small', vlm_size='small', sampling_method='ddim', grpo=False).action_head."""
    mode = sg_compile_mode()
    compile_fn = torch.compile
    if mode.startswith("eager"):
        torch.compile = lambda model=None, **_kw: model if model is not None else (lambda fn: fn)
    try:
        from navsim.agents.sgdrive.sgdrive_diffusion_planner import (
            SGDriveDiffusionPlanner,
            SGDriveDiffusionPlannerConfig,
        )
    finally:
        torch.compile = compile_fn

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
    return planner, {"tensors": len(own), "skipped_old_policy": sum(k.startswith("old_policy.") for k in state),
                     "compile": mode, "weights_matched": f"{len(own)}/{len(own)}"}


def sg_forward(repo: Path, model, tokenizer, consts: dict, planner, cache: Path, dtype, device: str,
               frames: list[Path] | None = None, ego: dict | None = None):
    """frames: 4 cam_f0 image files, oldest first (cameras[0..3]); ego: command(4), velocity(2), acceleration(2),
    history (4, 3) ego poses in the current frame. Defaults are the original gray-gradient load check."""
    from navsim.agents.sgdrive.utils.conversation import get_conv_template
    from navsim.agents.sgdrive.utils.internvl_preprocess import load_image
    from navsim.agents.sgdrive.utils.utils import format_history_context, format_number, get_navigation_command
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature

    if frames is None:
        # Input: 4 identical front-camera frames (1920x1080 NAVSIM size), vertical gray gradient.
        frame = cache / "sgdrive_input" / "gradient_1920x1080.png"
        frame.parent.mkdir(parents=True, exist_ok=True)
        column = torch.linspace(0.2 * 255, 0.8 * 255, 1080).round().to(torch.uint8)
        pixels = column[:, None, None].expand(1080, 1920, 3).contiguous().numpy()
        Image.fromarray(pixels, "RGB").save(frame)
        frames = [frame] * 4
    if len(frames) != 4:
        raise ValueError("SGDrive takes 4 cam_f0 frames")

    if ego is None:
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
    command_one_hot = torch.tensor(ego["command"], dtype=torch.float32)  # NAVSIM: left, straight, right, unknown
    velocity = torch.tensor(ego["velocity"], dtype=torch.float32)
    acceleration = torch.tensor(ego["acceleration"], dtype=torch.float32)
    pose = torch.zeros(3)  # current ego pose in its own frame
    history_trajectory = torch.tensor(ego["history"], dtype=torch.float32)  # 4 history ego poses, current last

    # sgdrive_features.SGDriveFeatureBuilder (cache_hidden_state=True, "our methods" branch)
    pixel_values_list = [load_image(str(f), max_num=4).to(dtype) for f in frames]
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


def sg_setup(cache: Path) -> dict:
    stage1, planner_ckpt = sg_weights(cache / "weights" / "sgdrive")
    for key, value in SG_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if not torch.cuda.is_available():
        raise RuntimeError("SGDrive needs the T4 (about 9.5 GB in fp32); no CUDA device")
    torch.backends.cuda.enable_flash_sdp(False)  # T4 has no FlashAttention; SDPA uses mem-efficient/math
    versions = ensure_sg_deps(cache)
    repo = ensure_sg_repo(cache / "SGDrive")
    navsim_path.use_navsim(repo)
    navsim_path.stub_navsim_for_sg()
    sys.path.insert(0, str(repo / "internvl_chat"))
    dtype = sg_dtype()
    device = "cuda"
    model, tokenizer, consts = load_sg_vlm(repo, stage1, dtype, device)
    planner, pinfo = load_sg_planner(planner_ckpt, device)
    matched = {"vlm": model.range_weights_matched, "planner": pinfo["weights_matched"]}
    for part, text in matched.items():
        have, total = (int(v) for v in text.split("/"))
        if have != total:
            raise RuntimeError(f"SGDrive {part} weights matched {text}; need every tensor")
    return {"repo": repo, "model": model, "tokenizer": tokenizer, "consts": consts, "planner": planner,
            "dtype": dtype, "device": device, "versions": versions, "pinfo": pinfo, "matched": matched}


def run_sgdrive(cache: Path) -> dict:
    sg = sg_setup(cache)
    versions, pinfo, dtype = sg["versions"], sg["pinfo"], sg["dtype"]
    trajectory, info = sg_forward(sg["repo"], sg["model"], sg["tokenizer"], sg["consts"], sg["planner"], cache,
                                  dtype, sg["device"])
    cmd = command(trajectory)
    return {
        "state": "loaded",
        "vlm": "stage1/model.safetensors (InternVLChatModel_WM)",
        "checkpoint": SG_PLANNER_CKPT,
        "repo_sha": SG_SHA,
        "weights_matched": sg["matched"],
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
    ckpt, vit = ensure_weights(cache / "weights" / "djepa")
    model, match = load_model(nav, vit, ckpt)
    trajectory = forward(model)
    cmd = command(trajectory)
    return {
        "state": "loaded",
        **match,
        "checkpoint": CKPT_NAME,
        "encoder": VITL_NAME,
        "poses": 8,
        "first_pose": [round(float(x), 4) for x in trajectory[0, 0].tolist()],
        "command": cmd,
    }


# ---------------------------------------------------------------- MODE=mars: closed loop in the Hellas scene

MARS_STEPS_DEFAULT = 20  # 20 x dt 0.5 s = 10 s of driving per rover
NAVSIM_DT = 0.5  # the three planners predict 8 poses at 0.5 s
# STEPS=finish cap: 2x the baked route length at 1.5 m/s, in 0.5 s rows (Hellas: 2481).
FINISH_CAP_SPEED = 1.5
FINISH_CAP_MARGIN = 2.0
STUCK_PROGRESS_M = 0.5
STUCK_S = 30.0
OFF_ROAD_S = 30.0


NAVSIM_COMMAND_LATERAL_M = 2.0  # NAVSIM: left / right when the centreline point 20 m ahead is more than 2 m to that side
NAVSIM_COMMAND_AHEAD_SAMPLES = 10  # samples are 2 m apart (worlds.ts resample step) -> 20 m along the centreline


def mars_route_command(world, car) -> list[float]:
    """NAVSIM driving_command one-hot (left, straight, right, unknown) from the course route, not from any model.
    NAVSIM's own definition (paper supplement, "Navigation Goal"): interpolate the route centreline s = 20 m ahead of
    the ego, express that point in the ego frame, and call it LEFT / RIGHT when its lateral offset exceeds +-2 m,
    otherwise STRAIGHT. (Until 2026-12-06 this used a bearing > 0.35 rad, about 7 m of lateral offset at 20 m, which
    kept saying STRAIGHT long after the rover had left the lane centre.)"""
    i = world.project_index(car.x, car.z)
    j = (i + NAVSIM_COMMAND_AHEAD_SAMPLES) % world.n
    lx, lz = -math.cos(car.yaw), math.sin(car.yaw)  # ego left (plant frame)
    lateral = (world.sx[j] - car.x) * lx + (world.sz[j] - car.z) * lz  # + = point is to the ego's left
    if lateral > NAVSIM_COMMAND_LATERAL_M:
        return [1.0, 0.0, 0.0, 0.0]
    if lateral < -NAVSIM_COMMAND_LATERAL_M:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 1.0, 0.0, 0.0]


class EgoTrack:
    """Ego status from the simulated plant: body-frame velocity (last tick), acceleration over the last step, and
    poses at the previous NAVSIM frames (0.5 s apart) in the current ego frame (x forward, y left, heading left+)."""

    def __init__(self, car) -> None:
        self.poses = [(car.x, car.z, car.yaw)] * 4  # parked at spawn before t=0
        self.vel = (0.0, 0.0)
        self.vel_prev_step = (0.0, 0.0)
        self.yaw_rate = 0.0

    def tick(self, before: tuple[float, float, float], car, dt: float) -> None:
        fx, fz, lx, lz = -math.sin(car.yaw), -math.cos(car.yaw), -math.cos(car.yaw), math.sin(car.yaw)
        vx, vz = (car.x - before[0]) / dt, (car.z - before[1]) / dt
        self.vel = (vx * fx + vz * fz, vx * lx + vz * lz)
        self.yaw_rate = (car.yaw - before[2]) / dt

    def end_step(self, car, step_dt: float) -> None:
        self.acc = ((self.vel[0] - self.vel_prev_step[0]) / step_dt, self.vel[0] * self.yaw_rate)
        self.vel_prev_step = self.vel
        self.poses = self.poses[1:] + [(car.x, car.z, car.yaw)]

    def status(self, world, car) -> dict:
        fx, fz, lx, lz = -math.sin(car.yaw), -math.cos(car.yaw), -math.cos(car.yaw), math.sin(car.yaw)
        hist = []
        for x, z, yaw in self.poses:
            dx, dz = x - car.x, z - car.z
            hist.append([dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(yaw - car.yaw, 2 * math.pi)])
        acc = getattr(self, "acc", (0.0, 0.0))
        return {"command": mars_route_command(world, car), "velocity": [self.vel[0], self.vel[1]],
                "acceleration": [acc[0], acc[1]], "history": hist}


def pose_at(trajectory: torch.Tensor, t: float) -> list[float]:
    """Linear interpolation of the predicted ego-frame trajectory (poses at 0.5, 1.0, ... s) at time t."""
    traj = trajectory[0].double().tolist()
    times = [0.0] + [NAVSIM_DT * (k + 1) for k in range(len(traj))]
    poses = [[0.0, 0.0, 0.0]] + traj
    t = min(max(t, 0.0), times[-1])
    for k in range(1, len(times)):
        if t <= times[k] + 1e-9:
            u = (t - times[k - 1]) / (times[k] - times[k - 1])
            return [a + (b - a) * u for a, b in zip(poses[k - 1], poses[k])]
    return poses[-1]


def _basis(yaw: float) -> tuple[float, float, float, float]:
    """Plant frame: forward = (-sin yaw, -cos yaw), left = (-cos yaw, sin yaw); yaw grows when turning left."""
    return -math.sin(yaw), -math.cos(yaw), -math.cos(yaw), math.sin(yaw)


def ego_to_world(anchor: tuple[float, float, float], pose: list[float]) -> list[float]:
    """Ego-frame pose (x forward, y left, heading) of the anchor frame -> world (x, z, yaw)."""
    fx, fz, lx, lz = _basis(anchor[2])
    return [anchor[0] + pose[0] * fx + pose[1] * lx, anchor[1] + pose[0] * fz + pose[1] * lz,
            anchor[2] + pose[2]]


def world_to_ego(car, target: list[float]) -> list[float]:
    """World (x, z, yaw) -> pose in the rover's current ego frame."""
    fx, fz, lx, lz = _basis(car.yaw)
    dx, dz = target[0] - car.x, target[1] - car.z
    return [dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(target[2] - car.yaw, 2 * math.pi)]


def plant_action(target: list[float], world, car, dt: float) -> dict:
    """Invert the viewer's plant (plant.ts stepCar, as replayed from trace.json) so that, from the rover's CURRENT
    state, it reaches `target` (ego-frame pose now, taken from the held model plan) after dt seconds.

    Longitudinal: the arc length to the target s (chord d, chord angle th -> s = d th / sin th) must equal
    v dt + a dt^2 / 2, so the mean acceleration is a = 2 (s - v dt) / dt^2. The plant's own terms (slope, drag,
    rolling 0.05, off-road 1.35) are added back, and the result is divided by the plant's throttle / brake gains
    (0.45 a_max, 1.2 a_max). The plant's first-order lag (tau 0.14 s) is inverted too: over dt the lagged input
    averages u (1 - eta) + u_now eta with eta = tau / dt (1 - exp(-dt / tau)), where u_now is the plant's current
    throttle / brake / wheel state; so the command is (needed - u_now eta) / (1 - eta).
    Lateral: the arc tangent to the current heading through the target has curvature 2 y / (x^2 + y^2); the wheel
    is atan(kappa L) (lag-inverted the same way) and steer = wheel / maxWheel(v).
    There are no gains here: everything comes from the plant equations. Raw values are kept; trace.json gets them
    limited to the plant's own input range ([-1, 1], [0, 1]), which is exactly what stepCar applies."""
    import mars_scene as ms

    x, y, heading = target
    d = math.hypot(x, y)
    theta = math.atan2(y, x) if x >= 0 else 0.0
    arc = d * theta / math.sin(theta) if abs(theta) > 1e-6 else d
    q = world.project(car.x, car.z)
    h0 = world.height(car.x, car.z)
    mu, on_road = ms.mu_here(world, q["dist"], h0, q["roadH"], q["ground"])
    a_max = max(0.45, mu * world.g)
    slope = ms.slope_along(world, car.x, car.z, car.yaw)
    signed = arc if x >= 0 else -d  # the plant cannot reverse; a target behind means stop
    a_need = 2.0 * (signed - car.v * dt) / (dt * dt)
    ax = a_need - slope + 0.011 * car.v * abs(car.v) + 0.05 + (0.0 if on_road else 1.35)
    eta = (0.14 / dt) * (1 - math.exp(-dt / 0.14))
    held = eta * (car.throttle * 0.45 * a_max - car.brake * 1.2 * a_max)  # what the lagging inputs still give
    cmd_ax = (ax - held) / (1 - eta)  # = 0.45 a_max u_throttle - 1.2 a_max u_brake
    throttle = cmd_ax / (0.45 * a_max) if cmd_ax > 0 else 0.0
    brake = -cmd_ax / (1.2 * a_max) if cmd_ax < 0 else 0.0
    if d < 0.2 or x < 0:
        steer_from = "none"  # target closer than 0.2 m (or behind): curvature undefined; no effect at v = 0
        steer = 0.0
    else:
        steer_from = "target pose"
        kappa = 2.0 * y / (x * x + y * y)
        wheel_now = math.atan(kappa * ms.WHEELBASE)
        wheel_cmd = (wheel_now - car.wheel * eta) / (1 - eta)
        steer = wheel_cmd / ms.max_wheel(car.v)
    raw = [steer, throttle, brake]
    applied = [min(1.0, max(-1.0, steer)), min(1.0, max(0.0, throttle)), min(1.0, max(0.0, brake))]
    return {"raw": [round(v, 4) for v in raw], "applied": [round(v, 4) for v in applied],
            "saturated": [abs(a - b) > 1e-9 for a, b in zip(raw, applied)],
            "target_now": [round(v, 4) for v in (x, y, heading)], "arc_m": round(signed, 4),
            "a_need": round(a_need, 4), "steer_from": steer_from}


class MarsRover:
    """Model loading and one forward per step, fed with rendered frames and simulated ego status."""

    def __init__(self, rover: str, cache: Path) -> None:
        self.rover = rover
        self.cache = cache
        self.info: dict = {}
        if rover == "djepa":
            nav = ensure_repo(cache / "Drive-JEPA")
            ckpt, vit = ensure_weights(cache / "weights" / "djepa")
            self.model, match = load_model(nav, vit, ckpt)
            self.info = {**match, "checkpoint": CKPT_NAME, "encoder": VITL_NAME, "repo_sha": REPO_SHA}
        elif rover == "ipad":
            ckpt = ipad_weights(cache / "weights" / "ipad")
            versions = ensure_ipad_deps(cache)
            repo = ensure_ipad_repo(cache / "iPad")
            self.model, cfg = load_ipad(repo, ckpt)
            # official pipeline size: 1920x1080 * RandomScale 0.4 = 768x432, padded to 448 rows
            self.rig = ipad_rig(768, 432, shape=(448, 768))
            self.info = {"checkpoint": IPAD_CKPT_NAME, "repo_sha": IPAD_SHA, "weights_matched": cfg["weights_matched"],
                         "device": "cpu fp32", "deps": versions, "config": cfg}
        elif rover == "sgdrive":
            self.sg = sg_setup(cache)
            self.info = {"vlm": "stage1/model.safetensors (InternVLChatModel_WM)", "checkpoint": SG_PLANNER_CKPT,
                         "repo_sha": SG_SHA, "weights_matched": self.sg["matched"], "device": f"cuda {str(self.sg['dtype']).replace('torch.', '')}, sdpa (flash off)",
                         "deps": self.sg["versions"],
                         "planner": {"dit": "small", "sampling": "ddim 5 steps", "seed": 0, **self.sg["pinfo"]}}
        else:
            raise SystemExit(f"unknown ROVER={rover}")

    def forward(self, frames: list[dict], ego: dict) -> tuple[torch.Tensor, dict]:
        """frames: per NAVSIM frame (oldest first, current last) a dict camera name -> RGB uint8 array."""
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        if self.rover == "djepa":
            prev = torch.from_numpy(frames[-2]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0  # ToTensor
            cur = torch.from_numpy(frames[-1]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
            image = torch.stack([prev, cur], dim=1)[None]  # B C S H W, S=0 cameras[-2], S=1 cameras[-1]
            status = torch.cat([cmd, vel, acc])[None]
            return forward(self.model, image, status), {}
        if self.rover == "ipad":
            camera = ipad_camera_feature([frames[-1][n] for n in IPAD_CAMS])
            ego_t = torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]  # pose(3) of the current frame = 0
            return ipad_forward(self.model, camera, ego_t, self.rig)
        from PIL import Image

        paths = []
        folder = self.cache / "mars" / "sgdrive_frames"
        folder.mkdir(parents=True, exist_ok=True)
        for k, fr in enumerate(frames[-4:]):
            path = folder / f"cam_f0_{k}.png"
            Image.fromarray(fr["cam_f0"]).resize((1920, 1080), Image.BICUBIC).save(path)  # NAVSIM cam_f0 size
            paths.append(path)
        sg = self.sg
        traj, info = sg_forward(sg["repo"], sg["model"], sg["tokenizer"], sg["consts"], sg["planner"], self.cache,
                                sg["dtype"], sg["device"], frames=paths, ego=ego)
        return traj, {"prompt_tokens": info["prompt_tokens"], "patches": info["patches"]}


HISTORY_FRAMES = {"djepa": 2, "ipad": 1, "sgdrive": 4}  # NAVSIM frames each model reads (0.5 s apart, current last)


def default_max_steps(route_length_m: float, dt: float) -> int:
    """Safety cap for STEPS=finish: 2x the route length at 1.5 m/s, in whole dt rows."""
    if dt <= 0:
        raise SystemExit(f"dt={dt}: must be positive")
    return math.ceil((route_length_m / FINISH_CAP_SPEED) * FINISH_CAP_MARGIN / dt)


def mars_step_limit(route_length_m: float, dt: float) -> tuple[int, bool]:
    """Parse STEPS: a positive integer keeps a fixed length; 'finish' runs until the line, capped by MAX_STEPS."""
    raw = os.environ.get("STEPS", str(MARS_STEPS_DEFAULT)).strip()
    if raw.lower() == "finish":
        cap_raw = os.environ.get("MAX_STEPS", "").strip()
        cap = int(cap_raw) if cap_raw else default_max_steps(route_length_m, dt)
        if cap < 1:
            raise SystemExit(f"MAX_STEPS={cap}: must be >= 1")
        return cap, True
    try:
        steps = int(raw)
    except ValueError as exc:
        raise SystemExit(f"STEPS={raw!r}: use a positive integer or 'finish'") from exc
    if steps < 1:
        raise SystemExit(f"STEPS={steps}: must be >= 1")
    return steps, False


def frame_every(until_finish: bool) -> int:
    raw = os.environ.get("FRAME_EVERY", "").strip()
    n = int(raw) if raw else (8 if until_finish else 1)
    if n < 1:
        raise SystemExit(f"FRAME_EVERY={n}: must be >= 1")
    return n


def should_save_call(call_index: int, every: int) -> bool:
    return call_index == 0 or call_index % every == 0


def plan_hold_rows(dt: float) -> int:
    """Rows executed from one model call: PLAN_HOLD plan poses (default 8 = the full 4 s plan, NAVSIM style)."""
    poses = int(os.environ.get("PLAN_HOLD", "8"))
    if not 1 <= poses <= 8:
        raise SystemExit(f"PLAN_HOLD={poses}: must be 1..8 (poses of the 8 x 0.5 s plan)")
    rows = int(round(poses * NAVSIM_DT / dt))
    if rows < 1 or abs(rows * dt - poses * NAVSIM_DT) > 1e-6:
        raise SystemExit(f"PLAN_HOLD={poses} poses ({poses * NAVSIM_DT} s) is not a whole number of dt={dt} rows")
    return rows


def run_mars(rover: str, cache: Path, out: Path, *, planner=None, renderer=None) -> dict:
    """Option A (NAVSIM style): the model is called at rows 0, H, 2H ... from the simulated state at that moment; its
    full 4 s plan is held (anchored in the world at that moment) and every row until the next call drives the plant
    to the held plan's pose for that row's end time, re-anchored to where the rover actually is.

    STEPS=N stops after N rows (or sooner if the rover finishes). STEPS=finish runs until traveled >= need, the same
    test as the Hellas viewer, with MAX_STEPS / stuck / off-road stops. `planner` and `renderer` are for local loop
    tests only; production leaves them unset so the official model and the torch ray-march renderer are used."""
    import copy

    sys.path.insert(0, str(JOB))
    import mars_scene as ms

    trace = read_json(out / "trace.json", {"world": "hellas", "dt": 0.5, "cars": {}})
    if trace.get("world") != "hellas":
        raise SystemExit(f"out/trace.json is for world {trace.get('world')!r}, not hellas")
    dt = float(trace.get("dt", 0.5))
    hold = plan_hold_rows(dt)
    world = ms.World()
    limit, until_finish = mars_step_limit(world.length, dt)
    every = frame_every(until_finish)
    stuck_s = float(os.environ.get("STUCK_S", STUCK_S))
    off_road_s = float(os.environ.get("OFF_ROAD_S", OFF_ROAD_S))
    stuck_m = float(os.environ.get("STUCK_PROGRESS_M", STUCK_PROGRESS_M))
    port = ms.check_port(world)
    if renderer is None:
        renderer = ms.Renderer(world, cache / "mars")
    cams = ms.rover_cams(rover)
    car = ms.Car.spawn(world, rover)
    same_start = ms.same_start()
    spawn = {"x": car.x, "z": car.z, "yaw": car.yaw, "h": car.h, "s": car.prevS}
    call0_command = mars_route_command(world, car)
    start_x, start_z = car.x, car.z
    track = EgoTrack(car)
    t0 = time.time()
    if planner is None:
        model = MarsRover(rover, cache)
        load_s = time.time() - t0
    else:
        # Local tests only: a callable (world, car, ego) -> (trajectory, extra), or an object with .forward.
        model = planner
        load_s = 0.0

    def call_planner(history, ego):
        if hasattr(model, "forward"):
            return model.forward(history, ego)
        return model(world, car, ego)

    model_info = getattr(model, "info", {"plan_source": "standin"})
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob(f"{rover}_step*.png"):
        old.unlink()
    need = HISTORY_FRAMES[rover]
    snaps: dict[int, object] = {}   # car state at the start of each row = the NAVSIM frame of that row
    frame_cache: dict[int, dict] = {}
    rows, log, calls = [], [], []
    plan = None                     # the held plan of the latest call
    sim_time = 0.0
    render_s = forward_s = 0.0
    errors: list[float] = []
    progress_at = [car.traveled]    # along-track travelled before step 0
    off_road_from: int | None = None
    stop_reason = "steps"
    saved_steps: set[int] = set()
    k = 0
    while k < limit:
        snaps[k] = copy.copy(car)
        if k % hold == 0:           # model call from the simulated state now
            t1 = time.time()
            history = []
            for j in range(k - need + 1, k + 1):
                j = max(j, 0)       # before t = 0 the rover was parked at its spawn
                if j not in frame_cache:
                    frame_cache[j] = {cam.name: renderer.render(snaps[j], cam) for cam in cams}
                history.append(frame_cache[j])
            render_s += time.time() - t1
            saved = []
            if should_save_call(len(calls), every):
                for name, img in frame_cache[k].items():
                    dest = frames_dir / f"{rover}_step{k:02d}_{name}.png"
                    ms.save_png(img, dest, width=384)
                    saved.append(dest.name)
                saved_steps.add(k)
            ego = track.status(world, car)
            t2 = time.time()
            trajectory, extra = call_planner(history, ego)
            forward_s += time.time() - t2
            if trajectory.shape[-2:] != (8, 3) or not torch.isfinite(trajectory).all():
                raise RuntimeError(f"{rover} trajectory {tuple(trajectory.shape)} is not finite (B, 8, 3)")
            anchor = (car.x, car.z, car.yaw)
            plan = {"call": len(calls), "step": k, "trajectory": trajectory, "anchor": anchor}
            calls.append({
                "call": len(calls), "step": k, "t": round(k * dt, 3),
                "pose": [round(v, 3) for v in anchor], "v": round(car.v, 3),
                "ego": {"command": ego["command"], "velocity": [round(v, 3) for v in ego["velocity"]],
                            "acceleration": [round(v, 3) for v in ego["acceleration"]]},
                "raw_plan": [[round(v, 4) for v in pose] for pose in trajectory[0].tolist()],
                "world_plan": [[round(v, 3) for v in ego_to_world(anchor, pose)] for pose in trajectory[0].tolist()],
                "rows": [], "frames": saved, **extra,
            })
        m = k - plan["step"]       # row inside the held plan
        t_plan = (m + 1) * dt      # the plan pose this row must reach by its end
        target_ego_call = pose_at(plan["trajectory"], t_plan)
        target_world = ego_to_world(plan["anchor"], target_ego_call)
        target_now = world_to_ego(car, target_world)   # re-anchored to where the rover actually is
        act = plant_action(target_now, world, car, dt)
        steer, throttle, brake = act["applied"]
        start = (car.x, car.z, car.yaw, car.v)
        # Replay exactly like simulate.ts tick(): the row index is floor(time / dt) on the accumulated 1/60 clock.
        # updateProgress is called with the time at the start of each 1/60 tick, before time advances.
        ticks = 0
        while math.floor(sim_time / dt) <= k:
            before = (car.x, car.z, car.yaw)
            ms.step_car(car, world, steer, throttle, brake, ms.TICK)
            ms.resolve_solids(car, world)
            ms.update_progress(car, world, sim_time)
            track.tick(before, car, ms.TICK)
            sim_time += ms.TICK
            ticks += 1
        track.end_step(car, dt)
        err = math.hypot(car.x - target_world[0], car.z - target_world[1])
        errors.append(err)
        rows.append(act["applied"])
        calls[plan["call"]]["rows"].append(k)
        log.append({
            "step": k, "t": round(k * dt, 3), "call": plan["call"], "plan_index": m, "plan_time": round(t_plan, 3),
            "pose": [round(v, 3) for v in start[:3]], "v": round(start[3], 3),
            "target_at_call": [round(v, 4) for v in target_ego_call],
            "target_world": [round(v, 3) for v in target_world],
            **act, "ticks": ticks,
            "after": {"x": round(car.x, 3), "z": round(car.z, 3), "yaw": round(car.yaw, 4), "v": round(car.v, 3),
                      "on_road": car.onRoad, "traveled": round(car.traveled, 3),
                      "finished": None if car.finished is None else round(car.finished, 3)},
            "tracking_error_m": round(err, 3),
            "pose_in_plan_frame": [round(v, 3) for v in world_to_ego(
                type("A", (), {"x": plan["anchor"][0], "z": plan["anchor"][1], "yaw": plan["anchor"][2]})(),
                [car.x, car.z, car.yaw])],
        })
        cap_note = f"finish cap {limit}" if until_finish else str(limit)
        print(f"[mars] {rover} step {k + 1}/{cap_note} call {plan['call']} plan row {m} pose ({car.x:.2f}, {car.z:.2f}) "
              f"v {car.v:.2f} m/s traveled {car.traveled:.2f}/{car.need:.1f} m err {err:.2f} m "
              f"cmd {act['applied']} raw {act['raw']}", flush=True)

        progress_at.append(car.traveled)
        if car.finished is not None:
            stop_reason = "finished"
            break
        window = int(round(stuck_s / dt))
        if window >= 1 and len(progress_at) > window and progress_at[-1] - progress_at[-(window + 1)] < stuck_m:
            stop_reason = "stuck"
            break
        if not car.onRoad:
            if off_road_from is None:
                off_road_from = k
            if (k - off_road_from + 1) * dt >= off_road_s:
                stop_reason = "off_road"
                break
        else:
            off_road_from = None
        k += 1
    else:
        stop_reason = "max_steps" if until_finish else "steps"

    last_k = len(rows) - 1
    if last_k >= 0 and last_k not in saved_steps:
        t1 = time.time()
        last_frames = {cam.name: renderer.render(car, cam) for cam in cams}
        render_s += time.time() - t1
        for name, img in last_frames.items():
            dest = frames_dir / f"{rover}_step{last_k:02d}_{name}.png"
            ms.save_png(img, dest, width=384)
        saved_steps.add(last_k)

    (out / f"mars_{rover}.json").write_text(json.dumps({
        "rover": rover, "same_start": same_start, "spawn": spawn, "call0_command": call0_command,
        "dt": dt, "plan_hold_rows": hold, "model_call_steps": [c["step"] for c in calls],
        "finished": car.finished is not None, "stop_reason": stop_reason,
        "route_length_m": world.length, "need_m": car.need, "progress_m": car.traveled,
        "lap_time_s": car.finished, "calls": calls, "steps": log}, indent=1) + "\n")
    trace = read_json(out / "trace.json", {"world": "hellas", "dt": dt, "cars": {}})  # re-read: keep other rovers
    trace.setdefault("cars", {})[rover] = rows
    trace["world"], trace["dt"] = "hellas", dt
    (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    cam_text = ", ".join(f"{c.name} {c.width}x{c.height}" for c in cams)
    moved = math.hypot(car.x - start_x, car.z - start_z)
    return {
        "state": "loaded", "mode": "mars", **model_info,
        "same_start": same_start, "spawn": spawn, "call0_command": call0_command,
        "input": f"rendered Hellas frames ({cam_text}), ego status from the simulated plant, route command",
        "control": f"hold the model's 4 s plan, track it per {dt} s row through the inverted plant, "
                   f"call again every {hold} rows",
        "steps": len(rows), "dt": dt, "plan_hold_rows": hold, "model_calls": len(calls),
        "model_call_steps": [c["step"] for c in calls], "world_json": world.digest, "port_check": port,
        "renderer": f"torch ray-march on {getattr(renderer, 'device', 'cpu')}",
        "look": getattr(renderer, "look", ms.LOOK),  # MARS_LOOK: "nasa" (Navcam ground / sky) or "classic"
        "seconds": {"load": round(load_s, 1), "render": round(render_s, 1), "forward": round(forward_s, 1)},
        "distance_m": round(moved, 2), "final_v": round(car.v, 3), "on_road": car.onRoad,
        "tracking_error_m": {"mean": round(sum(errors) / len(errors), 3) if errors else 0.0,
                             "max": round(max(errors), 3) if errors else 0.0},
        "plan_end_first_call": calls[0]["raw_plan"][-1] if calls else None, "command": rows[0] if rows else None,
        "commands": len(rows),
        "finished": car.finished is not None, "stop_reason": stop_reason,
        "route_length_m": round(world.length, 3), "need_m": round(car.need, 3),
        "progress_m": round(car.traveled, 3),
        "lap_time_s": None if car.finished is None else round(car.finished, 3),
        "frames": sorted(str(p.relative_to(out)) for p in frames_dir.glob(f"{rover}_step*.png")),
    }


def main() -> None:
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    cache = JOB / "cache"
    rover = os.environ.get("ROVER", "djepa")
    mode = os.environ.get("MODE", "single")
    if rover not in DEFAULT_ROVERS:
        raise SystemExit(f"unknown ROVER={rover}; use djepa, ipad or sgdrive")
    if mode not in {"single", "mars"}:
        raise SystemExit(f"unknown MODE={mode}; use single or mars")
    # Keep the other rovers' results; only this rover's entry is rewritten.
    manifest = read_json(out / "manifest.json", {})
    manifest.setdefault("input", "gradient 512x256, two identical frames, straight command, zero speed")
    manifest.update({"paid": 0, "smoke": False, "rover": rover, "mode": mode})
    rovers = manifest.setdefault("rovers", {})
    for name, entry in DEFAULT_ROVERS.items():
        rovers.setdefault(name, dict(entry))
    runners = {"djepa": (run_djepa, REPO_SHA), "ipad": (run_ipad, IPAD_SHA), "sgdrive": (run_sgdrive, SG_SHA)}
    runner, sha = runners[rover]
    if mode == "mars":
        runner = lambda c: run_mars(rover, c, out)  # noqa: E731
    try:
        rovers[rover] = runner(cache)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - SystemExit from sha checks too
        traceback.print_exc()
        rovers[rover] = {"state": "blocked", "mode": mode, "why": f"{type(exc).__name__}: {exc}"}
    if mode == "single" and rovers[rover].get("state") == "loaded":
        trace = read_json(out / "trace.json", {"world": "hellas", "dt": 0.5, "cars": {}})
        trace.setdefault("cars", {})[rover] = [rovers[rover]["command"]]
        (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "run_meta.txt").write_text(f"paid=0\nrover={rover}\nmode={mode}\nsha={sha}\n\n{gpu_text()}\n")
    print(json.dumps({rover: rovers[rover]}, indent=2))
    if rovers[rover].get("state") != "loaded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
