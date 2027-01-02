"""ScaleDrive navtrain policy (TabGuigui/ScaleDrive @949f7ae4, ICLR 2027, arXiv 2611.02853), camera only, NAVSIM.

Checkpoints (HF tabguigui/ScaleDrive): scaledrive_navtrain85k.ckpt (policy, Lightning file) and scaledrive_encoder.pt
(frozen ScaleDrive V-JEPA 2 ViT-L video encoder, key target_encoder). The policy is loaded with the official
ScaleDriveAgent.initialize remap (agent._scaledrive_model -> _scaledrive_model).

Official inference (scaledrive.yaml + ScaleDriveFeatureBuilder, input_mode video_front, use_vjepa_surround true):
  video      cam_f0 of the 4 history frames (0.5 s apart), PIL resize to [256, 256], /255, ImageNet mean/std.
  image      current cam_b0, cam_l0, cam_r0, same 256x256 preprocessing (surround encoded by the video encoder).
  ego_status (4, 11) pose(3), velocity(2), acceleration(2), driving_command(4); full_history_status false, last frame.
  output     trajectory (8, 3) x, y, heading, 0.5 s, NAVSIM ego frame.
Fairness: cameras + own pose / velocity / acceleration history + turn command. No LiDAR (lidar_pc: []), no goal,
route or target point.

Deviations (none changes a weight):
  - Historical driving commands are not recorded by the rover; the current turn command is repeated for the 4 frames.
  - timm DINOv2 pretrained download skipped when the image backbone is built (the policy checkpoint holds it).
  - nuplan-devkit: ScaleDrive's own copy if present, otherwise the pinned official motional/nuplan-devkit checkout
    (cache/repos/nuplan-devkit), as ScaleDrive's README installs it. An existing DriveSTA vendored copy is reused.
  - Extra deps in cache/pydeps/scaledrive; torch is never touched. FP32.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import os

import types

import numpy as np
import torch

import pinned_fetch
import plan as plan_mod
from adapters.base import Adapter, legacy_single_command

REPO = "https://github.com/TabGuigui/ScaleDrive.git"
REPO_SHA = "949f7ae4706c6233b9e6bd3e978a983289fdcd60"
POLICY = "scaledrive_navtrain85k.ckpt"
ENCODER = "scaledrive_encoder.pt"
NUPLAN_REPO = "https://github.com/motional/nuplan-devkit.git"
NUPLAN_SHA = "e9241677997dd86bfc0bcd44817ab04fe631405b"
CONFIG = "navsim/planning/script/config/common/agent/scaledrive.yaml"
CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
SURROUND = ("cam_b0", "cam_l0", "cam_r0")
SIZE = (256, 256)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEPS = ("hydra-core==1.3.8", "omegaconf==2.4.0", "antlr4-python3-runtime==4.9.3", "pytorch-lightning==2.6.6",
        "lightning-utilities", "torchmetrics", "pyquaternion", "timm==1.0.15", "einops", "safetensors", "diffusers==0.30.3",
        "huggingface_hub", "pillow", "opencv-python-headless", "pyyaml", "tqdm", "scipy", "aiofiles", "ray",
        "requests", "urllib3", "idna", "certifi", "typing_extensions", "filelock", "fsspec", "packaging", "regex")
NUPLAN_DEPS = ("geopandas", "pandas", "python-dateutil", "pytz", "shapely", "pyogrio", "rasterio", "matplotlib",
               "scipy", "retry", "aioboto3", "boto3", "sqlalchemy")


# The --no-deps install does not pull these in; same set as drivesta (rasterio and nuPlan).
TRANSITIVE_DEPS = ("attrs", "affine", "click", "cligj", "click-plugins", "charset-normalizer", "six", "tzdata",
                   "pyproj", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing", "decorator", "py",
                   "greenlet", "importlib-metadata", "zipp", "exceptiongroup", "tomli", "hf-xet",
                   "aiobotocore==2.25.1", "aiofiles", "aiohttp", "aiohappyeyeballs", "aiosignal", "aioitertools",
                   "async-timeout", "frozenlist", "multidict<7", "propcache", "wrapt<2", "yarl", "botocore",
                   "jmespath", "s3transfer", "pytest", "iniconfig", "pluggy", "pygments")


def ensure_repo(dest: Path) -> Path:
    return pinned_fetch.ensure_repo(dest, REPO, REPO_SHA)


def ensure_nuplan(repo: Path, cache: Path) -> Path:
    """Provide the real nuplan package; ScaleDrive's navsim code imports several of its modules."""
    repo, cache = Path(repo), Path(cache)
    if (repo / "nuplan-devkit" / "nuplan").is_dir():
        return repo / "nuplan-devkit"
    own = cache / "repos" / "nuplan-devkit"
    vendored = cache / "repos" / "DriveSTA" / "nuplan-devkit"
    if not (own / "nuplan").is_dir() and (vendored / "nuplan").is_dir():
        return vendored

    def git(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(own) if own.is_dir() else None, text=True,
                              capture_output=True)

    if (own / ".git").exists():
        head = git(["rev-parse", "HEAD"])
        if head.returncode == 0 and head.stdout.strip() == NUPLAN_SHA and (own / "nuplan").is_dir():
            return own
    else:
        if own.exists() and any(own.iterdir()):
            raise RuntimeError(f"{own} exists but is not a git checkout")
        own.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--quiet", str(own)], check=True)
        subprocess.run(["git", "remote", "add", "origin", NUPLAN_REPO], cwd=str(own), check=True)
    for args in (["sparse-checkout", "set", "nuplan"],
                 ["fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", NUPLAN_SHA],
                 ["-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", NUPLAN_SHA]):
        r = git(args)
        if r.returncode != 0:
            raise RuntimeError(f"nuplan-devkit git {args[0]} failed: {r.stderr.strip()}")
    head = git(["rev-parse", "HEAD"])
    if head.returncode != 0 or head.stdout.strip() != NUPLAN_SHA or not (own / "nuplan").is_dir():
        raise RuntimeError(f"nuplan-devkit under {own} is not at {NUPLAN_SHA}")
    return own


def ensure_weights(folder: Path) -> tuple[Path, Path]:
    folder = Path(folder)
    pol, enc = folder / POLICY, folder / ENCODER
    missing = [p.name for p in (pol, enc) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"ScaleDrive weights missing under {folder}: {missing}. "
                                "Run ROVER=scaledrive bash gpu_jobs/mars-three/download_weights.sh first.")
    return pol, enc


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
        _install(deps_dir, list(dict.fromkeys((*DEPS, *NUPLAN_DEPS, *TRANSITIVE_DEPS))))
        marker.write_text("ok\n")
    return {}


def _use_paths(deps_dir, repo, cache=None) -> None:
    repo = Path(repo)
    paths = [str(repo), str(deps_dir)]
    if (repo / "nuplan-devkit").is_dir():
        paths.insert(0, str(repo / "nuplan-devkit"))
    elif cache is not None and (Path(cache) / "repos" / "nuplan-devkit" / "nuplan").is_dir():
        paths.insert(0, str(Path(cache) / "repos" / "nuplan-devkit"))
    elif cache is not None and (Path(cache) / "repos" / "DriveSTA" / "nuplan-devkit").is_dir():
        paths.insert(0, str(Path(cache) / "repos" / "DriveSTA" / "nuplan-devkit"))
    for p in paths:
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def load_model(repo: Path, policy: Path, encoder: Path):
    import timm
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg = OmegaConf.load(str(Path(repo) / CONFIG))
    cfg = OmegaConf.create({"agent": cfg})
    OmegaConf.set_struct(cfg, False)
    cfg.dataloader = {"params": {"batch_size": 1}}
    cfg.agent.batch_size = 1
    cfg.agent.scheduler_args.num_epochs = 1
    # The agent builds training-only PDM metric-cache loaders (and a Ray worker) at construction. Point the cache
    # root at an empty local folder with an empty metadata CSV; nothing is read from it at inference.
    root = Path(policy).parent / "metric_cache_root"
    (root / "navtrain_metric_cache" / "metadata").mkdir(parents=True, exist_ok=True)
    meta = root / "navtrain_metric_cache" / "metadata" / "empty.csv"
    if not meta.is_file():
        meta.write_text("file_name\n")
    os.environ["NAVSIM_METRIC_CACHE_ROOT"] = str(root)
    cfg.agent.config.wm_backbone.checkpoint_path = str(encoder)
    real = timm.create_model

    def no_download(*a, **k):
        k["pretrained"] = False
        k.pop("pretrained_cfg_overlay", None)
        return real(*a, **k)

    # The agent hard-codes self.ray = True and starts a Ray cluster for training-time PDM scoring only. Build the
    # agent from a source copy with that flag off; inference does not score proposals.
    import navsim.agents.scaledrive.scaledrive_agent as sd_agent
    src = Path(sd_agent.__file__).read_text()
    if "self.ray=True" in src:
        patched = types.ModuleType(sd_agent.__name__ + "_noray")
        patched.__file__ = sd_agent.__file__
        patched.__package__ = sd_agent.__package__
        exec(compile(src.replace("self.ray=True", "self.ray=False"), sd_agent.__file__, "exec"), patched.__dict__)
        sys.modules[patched.__name__] = patched
        cfg.agent._target_ = patched.__name__ + ".ScaleDriveAgent"
    timm.create_model = no_download
    try:
        agent = instantiate(cfg.agent)
    finally:
        timm.create_model = real
    blob = torch.load(str(policy), map_location="cpu", weights_only=False)
    sd = {k.replace("agent._scaledrive_model", "_scaledrive_model"): v for k, v in blob["state_dict"].items()}
    res = agent.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"ScaleDrive checkpoint mismatch: missing {res.missing_keys[:6]}, "
                           f"unexpected {res.unexpected_keys[:6]}")
    matched = len(sd)
    del blob, sd
    agent.float().eval()
    if list(cfg.agent.config.lidar_pc) != []:
        raise RuntimeError("ScaleDrive config is not camera-only")
    return agent._scaledrive_model, {"params": int(sum(p.numel() for p in agent.parameters())),
                                     "weights_matched": f"{matched}/{len(agent.state_dict())}"}


def _prep(im) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(np.asarray(im)[..., :3].astype(np.uint8)).resize(SIZE)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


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


class ScaleDriveAdapter(Adapter):
    rover_key = "scaledrive"

    def setup(self) -> None:
        self.repo = ensure_repo(self.cache / "repos" / "ScaleDrive")
        self.deps = ensure_deps(self.cache / "pydeps" / "scaledrive")
        if Path(self.repo).exists():
            ensure_nuplan(self.repo, self.cache)
        if Path(self.repo).exists():
            _use_paths(self.cache / "pydeps" / "scaledrive", self.repo, self.cache)
        self.policy, self.encoder = ensure_weights(self.cache / "weights" / "scaledrive")

    def load(self) -> None:
        if Path(self.repo).exists():
            ensure_nuplan(self.repo, self.cache)
            _use_paths(self.cache / "pydeps" / "scaledrive", self.repo, self.cache)
        self.model, info = load_model(self.repo, self.policy, self.encoder)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        fr = list(frames[-4:])
        while len(fr) < 4:
            fr.insert(0, fr[0])
        cur = fr[-1]
        hist = ego.get("history") or [[0.0, 0.0, 0.0]] * 4
        cmd = list(ego.get("command") or [0.0, 1.0, 0.0, 0.0])
        video = torch.from_numpy(np.stack([_prep(f["cam_f0"]) for f in fr]).astype(np.float32))[None]
        image = torch.from_numpy(np.stack([_prep(cur[n]) for n in SURROUND]).astype(np.float32))[None]
        return {"video": video, "image": image,
                "ego_status": status_tensor(hist, ego.get("can_bus_frames"), ego.get("velocity", (0.0, 0.0)),
                                            ego.get("acceleration", (0.0, 0.0)), cmd)}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        feats = {k: v.to(self.device) for k, v in inputs.items()}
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
        traj, _ = self.forward(self.preprocess([frame] * 4, ego))
        return {"state": "loaded", **self.info,
                "input": "gradient 1920x1080 x4 NAVSIM cameras x4 history frames, straight command, zero speed",
                "poses": int(traj.shape[1]),
                "first_pose": [round(float(x), 4) for x in traj[0, 0]],
                "last_pose": [round(float(x), 4) for x in traj[0, -1]],
                "command": legacy_single_command(traj)}
