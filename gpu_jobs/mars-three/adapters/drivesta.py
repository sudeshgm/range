"""DriveSTA base (Rtwotwo/DriveSTA @1bddf45b, arXiv 2611.27515), camera only, NAVSIM.

Checkpoint weights/Checkpoints/base_s2.ckpt (HF Rtwotwo/DriveSTA, 5,693,037,489 B, sha256 f2a82752...; Lightning file
with optimizer state). Loaded through the official DriveSTAAgent.initialize (strict).

Official inference (DriveSTAFeatureBuilder + compute_trajectory):
  image      cameras[-1] cam_f0, cam_b0, cam_l0, cam_r0, PIL resize to [1148, 672], /255, ImageNet mean/std.
  jepa_clip  previous + current cam_f0, crop rows [28:-28], cv2 resize (512, 256), /255, ImageNet mean/std
             -> (3, 2, 256, 512). The JEPA video encoder is inside the checkpoint.
  ego_status (4, 11) = ego_pose(3), velocity(2), acceleration(2), driving_command(4) for the 4 history frames,
             poses in the current ego frame.
  scenario_token seeds the DDIM noise. A closed-loop call has no NAVSIM token, so the fixed token "range" is used.
  output     trajectory (8, 3) x, y, heading, 0.5 s, NAVSIM ego frame.
Fairness: cameras (current 4 + previous front) + own pose / velocity / acceleration history + turn command.
No LiDAR (lidar_pc: []), no VLM (student disables VLM inputs), no goal / route / target point.

Deviations (none changes a weight):
  - Historical driving commands are not recorded by the rover; the current turn command is repeated for the 4 frames.
  - The four cameras are rendered at native NAVSIM 1920x1080 and resized in preprocess, as the builder resizes files.
  - Extra deps go into cache/pydeps/drivesta; torch is never touched. FP32.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/Rtwotwo/DriveSTA.git"
REPO_SHA = "1bddf45b6e9f9d445717269bdfc762ba27065dd1"
CKPT = "weights/Checkpoints/base_s2.ckpt"
CKPT_BYTES = 5693037489
CONFIG = "navsim/planning/script/config/checkpoints/base.yaml"
CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
IMG_W, IMG_H = 1148, 672
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TOKEN = "range"
DEPS = ("hydra-core==1.3.8", "omegaconf==2.4.0", "antlr4-python3-runtime==4.9.3", "pytorch-lightning==2.6.6",
        "lightning-utilities", "torchmetrics", "pyquaternion", "timm==1.0.15", "einops", "diffusers==0.41.0",
        "safetensors", "huggingface_hub", "pillow", "opencv-python-headless", "pyyaml", "tqdm", "scipy",
        "requests", "urllib3", "idna", "certifi", "h11", "anyio", "httpx2", "httpcore2", "truststore",
        "typing_extensions", "filelock", "fsspec", "packaging", "regex")
NUPLAN_DEPS = ("geopandas", "pandas", "python-dateutil", "pytz", "shapely", "pyogrio", "rasterio", "matplotlib",
               "scipy", "retry", "aioboto3", "boto3", "sqlalchemy")

# Required by the packages above; each package is installed with --no-deps.
TRANSITIVE_DEPS = ("attrs", "affine", "click", "cligj", "click-plugins", "charset-normalizer", "six", "tzdata",
                   "pyproj", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing", "decorator", "py",
                   "greenlet", "importlib-metadata", "zipp", "exceptiongroup", "tomli", "hf-xet",
                   "aiobotocore==2.25.1", "aiofiles", "aiohttp", "aiohappyeyeballs", "aiosignal", "aioitertools",
                   "async-timeout", "frozenlist", "multidict<7", "propcache", "wrapt<2", "yarl", "botocore",
                   "jmespath", "s3transfer", "pytest", "iniconfig", "pluggy", "pygments")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_weights(folder: Path) -> Path:
    p = Path(folder) / CKPT
    if not (p.is_file() and p.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"DriveSTA weight missing or not {CKPT_BYTES} bytes: {p}. "
                                "Run ROVER=drivesta bash gpu_jobs/mars-three/download_weights.sh first.")
    return p


def _install(deps_dir: Path, pkgs) -> None:
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("neither pip nor uv available")
    subprocess.run([*cmd, "--quiet", "--no-deps", "--target", str(deps_dir), *pkgs], check=True)


def ensure_deps(deps_dir: Path) -> dict:
    deps_dir = Path(deps_dir)
    marker = deps_dir / ".ok"
    if not marker.is_file():
        deps_dir.mkdir(parents=True, exist_ok=True)
        # Install separately so one unavailable package does not prevent the others from installing.
        failed = []
        for pkg in dict.fromkeys((*DEPS, *NUPLAN_DEPS, *TRANSITIVE_DEPS)):
            try:
                _install(deps_dir, [pkg])
            except subprocess.CalledProcessError as exc:
                failed.append(f"{pkg} (exit {exc.returncode})")
        if failed:
            raise RuntimeError("drivesta dependency install failed: " + ", ".join(failed))
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir, repo) -> None:
    repo = Path(repo)
    for p in (str(repo / "nuplan-devkit"), str(repo), str(deps_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def load_model(repo: Path, ckpt: Path):
    import os
    os.environ.setdefault("DRIVESTA_ROOT", str(repo))
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg = OmegaConf.load(str(Path(repo) / CONFIG))
    cfg.agent.checkpoint_path = str(ckpt)
    cfg.agent.checkpoint_strict_load = True
    agent = instantiate(cfg.agent)
    agent.initialize()
    agent.eval().float()
    model = agent._drivesta_model
    if list(cfg.agent.config.lidar_pc) != []:
        raise RuntimeError("DriveSTA config is not camera-only")
    return model, {"params": int(sum(p.numel() for p in agent.parameters())),
                   "num_lidar": int(model.num_lidar), "num_cams": int(model.num_cams)}


def image_tensor(images) -> torch.Tensor:
    from PIL import Image
    arrs = []
    for im in images:
        im = Image.fromarray(np.asarray(im)[..., :3].astype(np.uint8)).resize((IMG_W, IMG_H))
        a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
        arrs.append(a.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arrs).astype(np.float32))[None]


def jepa_clip(prev, cur) -> torch.Tensor:
    try:
        import cv2
    except ImportError:
        cv2 = None
    from PIL import Image
    frames = []
    for x in (prev, cur):
        x = np.asarray(x)[..., :3].astype(np.uint8)[28:-28]
        if cv2 is not None:
            frames.append(cv2.resize(x, (512, 256), interpolation=cv2.INTER_LINEAR))
        else:
            frames.append(np.asarray(Image.fromarray(x).resize((512, 256), Image.BILINEAR)))
    x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float() / 255.0
    x = (x - x.new_tensor(MEAN)[:, None, None, None]) / x.new_tensor(STD)[:, None, None, None]
    return x[None]


def status_tensor(history, cbf, velocity, acceleration, command) -> torch.Tensor:
    rows = []
    for i in range(4):
        pose = [float(v) for v in history[i]]
        if cbf is not None and len(cbf) >= 4:
            vel = [float(v) for v in cbf[-4:][i]["vel"]]
            acc = [float(v) for v in cbf[-4:][i]["acc"]]
        else:
            vel = [float(v) for v in velocity]
            acc = [float(v) for v in acceleration]
        rows.append(pose + vel + acc + [float(c) for c in command])
    return torch.tensor(rows, dtype=torch.float32)[None]


class DriveSTAAdapter(Adapter):
    rover_key = "drivesta"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "DriveSTA")
        self.deps = ensure_deps(self.cache / "pydeps" / "drivesta")
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "drivesta", self.repo)
        self.ckpt = ensure_weights(self.cache / "weights" / "drivesta")

    def load(self) -> None:
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "drivesta", self.repo)
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": self.device}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cur = frames[-1]
        prev = frames[-2] if len(frames) >= 2 else frames[-1]
        hist = ego.get("history") or [[0.0, 0.0, 0.0]] * 4
        cmd = list(ego.get("command") or [0.0, 1.0, 0.0, 0.0])
        return {"image": image_tensor([cur[n] for n in CAMS]),
                "jepa_clip": jepa_clip(prev["cam_f0"], cur["cam_f0"]),
                "ego_status": status_tensor(hist, ego.get("can_bus_frames"), ego.get("velocity", (0.0, 0.0)),
                                            ego.get("acceleration", (0.0, 0.0)), cmd)}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        feats = {k: v.to(self.device) for k, v in inputs.items()}
        feats["scenario_token"] = [TOKEN]
        out = self.model(feats)
        return out["trajectory"].float().cpu(), {}

    def to_plan(self, raw: torch.Tensor) -> plan_mod.Plan:
        return plan_mod.Plan(trajectory=raw, dt=0.5, heading_source="model")

    def single(self) -> dict:
        self.open()
        g = np.linspace(40, 210, 1920)[None, :, None].repeat(1080, 0).repeat(3, 2).astype(np.uint8)
        frame = {k: g for k in CAMS}
        ego = {"velocity": (0.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0],
               "history": [[0.0, 0.0, 0.0]] * 4}
        traj, _ = self.forward(self.preprocess([frame, frame], ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x4 NAVSIM cameras, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "command": legacy_single_command(traj)}
