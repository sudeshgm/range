"""DiffusionDrive (hustvl/DiffusionDrive, CVPR 2025): TransFuser backbone (camera + LiDAR, latent=False) and a
truncated-diffusion trajectory head (20 anchors, 2 DDIM steps), NAVSIM navtest PDMS 88.1 (README). Checkpoint
diffusiondrive_navsim_88p1_PDMS from HF hustvl/DiffusionDrive. CPU/GPU FP32.

Official inference path (AbstractAgent.compute_trajectory with agent=diffusiondrive_agent, TransfuserConfig
defaults + latent=False):
  TransfuserFeatureBuilder.compute_features (navsim/agents/diffusiondrive/transfuser_features.py) -> preprocess():
    camera_feature (1, 3, 256, 1024)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched, cv2.resize
                                      (1024, 256), transforms.ToTensor (RGB in [0, 1]); the LTF cameras exactly
    lidar_feature  (1, 1, 256, 256)   _get_lidar_feature on the current lidar_pc: points with z < 100 and
                                      z > 0.2 m (ego frame; use_ground_plane=False, so only the "above" channel),
                                      2D histogram over x, y in [-32, 32] m at 4 px/m, capped at 5, divided by 5
    status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
  TransfuserModel (transfuser_model_v2) forward, eval branch: TrajectoryHead.forward_test (anchors + truncated
    noise at t=8, DDIM steps 10 and 0, argmax over the 20 modes) -> trajectory (1, 8, 3) x, y, heading in the
    NAVSIM ego frame, 0.5 s apart.
LiDAR: the checkpoint has a real LiDAR encoder (no lidar_latent), so the LiDAR is required. The cloud comes from
lidar.py: the five NAVSIM LiDARs (fitted on a real NAVSIM frame) ray-cast into the same Mars world the cameras see,
then the official histogram. It is never zeros (sanity.py's lidar_zero test runs an empty cloud as info only).
Deviations (none changes the weights):
  - timm's ImageNet download for the image encoder is skipped; config.plan_anchor_path (a path on the authors'
    machine) gets a zero placeholder. Every tensor, the 20 plan anchors included, then comes from the checkpoint
    (strict 763/763 load).
  - torch.manual_seed(0) before each forward (the truncated-diffusion noise; the official eval does not seed), as
    for SGDrive and ReCogDrive, so the sanity determinism test can pass.
  - diffusers (DDIMScheduler) pinned to 0.30.3 with huggingface_hub 0.24.7, installed --no-deps into cache/dddeps
    (the repo does not pin diffusers). Trained with AMP (the checkpoint has a MixedPrecision scaler); the official
    NAVSIM eval runs FP32, as here.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import lidar
import mars_scene as ms
import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("diffusiondrive")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
HF_REPO = SPEC.weights[0].repo
CKPT_FILE = SPEC.weights[0].files[0]  # diffusiondrive_navsim_88p1_PDMS
CAMS = tuple(c.name for c in SPEC.cams)  # ("cam_l0", "cam_f0", "cam_r0")
CAM_W, CAM_H = 1024, 256
AGENT_DIR = Path("navsim") / "agents" / "diffusiondrive"
FEATURES_FILE = AGENT_DIR / "transfuser_features.py"
MODEL_FILE = AGENT_DIR / "transfuser_model_v2.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "diffusiondrive_agent.yaml"
CKPT_PREFIX = "agent._transfuser_model."
WEIGHTS_EXPECTED = 763
ANCHOR_SHAPE = (20, 8, 2)
SEED = 0
DD_PIP = ("diffusers==0.30.3", "huggingface_hub==0.24.7")  # einops==0.8.1 added only if missing
# TransfuserConfig defaults used by _get_lidar_feature (checked against the pinned source in test_diffusiondrive.py)
LIDAR_MIN, LIDAR_MAX, PIXELS_PER_METER, HIST_MAX, SPLIT_HEIGHT, MAX_HEIGHT = -32, 32, 4.0, 5, 0.2, 100.0


def ensure_repo(dest: Path) -> Path:
    """hustvl/DiffusionDrive at the pinned main commit (shallow clone, then fetch of the SHA)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"DiffusionDrive HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    """cache/weights/diffusiondrive/diffusiondrive_navsim_88p1_PDMS from download_weights.sh. Never fetched here."""
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size > 1_000_000):
        raise FileNotFoundError(f"DiffusionDrive weight missing: {path}. Run ROVER=diffusiondrive bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def ensure_deps(cache: Path) -> dict:
    torch_before = torch.__version__
    pins = list(DD_PIP)
    try:
        import einops  # noqa: F401
    except ImportError:
        pins.append("einops==0.8.1")
    target = cache / "dddeps"
    stamp = target / ".range_dddeps"
    if not stamp.exists() or stamp.read_text() != "\n".join(pins):
        if target.exists():
            subprocess.check_call(["rm", "-rf", str(target)])
        target.mkdir(parents=True)
        run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), *pins])
        stamp.write_text("\n".join(pins))
    for name in [m for m in sys.modules if m.split(".")[0] in {"diffusers", "huggingface_hub"}]:
        del sys.modules[name]
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    import diffusers
    import einops
    import timm

    if diffusers.__version__ != "0.30.3":
        raise RuntimeError(f"diffusers {diffusers.__version__} loaded from {diffusers.__file__}, need 0.30.3")
    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "diffusers": diffusers.__version__, "einops": einops.__version__,
            "timm": timm.__version__}


def anchor_placeholder(cache: Path) -> Path:
    """TrajectoryHead np.loads config.plan_anchor_path while building; the real anchors are in the checkpoint."""
    path = cache / "diffusiondrive_anchor_placeholder.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.zeros(ANCHOR_SHAPE, np.float32))
    return path


def load_model(repo: Path, ckpt_path: Path, cache: Path) -> tuple[torch.nn.Module, dict]:
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()  # TransfuserConfig imports SemanticMapLayer / TrackedObjectType for defaults
    ltf.install_features_module(repo, FEATURES_FILE)
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
    from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel

    config = TransfuserConfig()
    config.latent = False  # diffusiondrive_agent.yaml
    config.plan_anchor_path = str(anchor_placeholder(cache))
    with ltf.no_pretrained_download():
        model = V2TransfuserModel(config)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"DiffusionDrive checkpoint matched badly: {len(state)} tensors, missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} "
                           f"{wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    anchors = model._trajectory_head.plan_anchor
    if tuple(anchors.shape) != ANCHOR_SHAPE or not bool(anchors.abs().sum() > 0):
        raise RuntimeError("plan anchors missing from the checkpoint")
    if getattr(model._backbone, "lidar_latent", None) is not None or config.latent:
        raise RuntimeError("expected the camera + LiDAR model (latent=False)")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "latent": config.latent,
            "lidar_input": "ray-cast NAVSIM merged LiDAR (lidar.py), official _get_lidar_feature histogram",
            "lidar_source": lidar.SOURCE, "num_poses": int(config.trajectory_sampling.num_poses),
            "anchors": list(ANCHOR_SHAPE), "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version"), "seed_per_call": SEED}
    return model, info


def camera_feature(images: list[np.ndarray]) -> torch.Tensor:
    """l0, f0, r0 RGB uint8 at 272x256, 480x256, 272x256 (cropped, 4x down) -> (1, 3, 256, 1024) in [0, 1]."""
    stitched = np.concatenate(images, axis=1)
    if stitched.shape != (CAM_H, CAM_W, 3) or stitched.dtype != np.uint8:
        raise ValueError(f"stitch is {stitched.shape} {stitched.dtype}, expected ({CAM_H}, {CAM_W}, 3) uint8")
    return (torch.from_numpy(stitched.copy()).float().permute(2, 0, 1) / 255.0)[None]


def lidar_feature(points: np.ndarray) -> torch.Tensor:
    """TransfuserFeatureBuilder._get_lidar_feature (use_ground_plane=False) on an (N, 3) ego-frame cloud ->
    (1, 1, 256, 256)."""
    pc = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    pc = pc[pc[..., 2] < MAX_HEIGHT]
    above = pc[pc[..., 2] > SPLIT_HEIGHT]
    bins = np.linspace(LIDAR_MIN, LIDAR_MAX, (LIDAR_MAX - LIDAR_MIN) * int(PIXELS_PER_METER) + 1)
    hist = np.histogramdd(above[:, :2], bins=(bins, bins))[0]
    hist[hist > HIST_MAX] = HIST_MAX
    feat = np.stack([hist / HIST_MAX], axis=-1)
    return torch.tensor(np.transpose(feat, (2, 0, 1)).astype(np.float32))[None]


def forward(model: torch.nn.Module, camera: torch.Tensor, lidar_bev: torch.Tensor,
            status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {"camera_feature": camera.to(device), "lidar_feature": lidar_bev.to(device), "status_feature": status.to(device)}
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, 8, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"DiffusionDrive trajectory {tuple(trajectory.shape)} or non-finite")
    labels = out["agent_labels"].detach().float().cpu()
    return trajectory, {"agents_above_0.5": int((labels.sigmoid() > 0.5).sum()),
                        "lidar_bev_cells": int((lidar_bev > 0).sum()), "lidar_bev_sum": round(float(lidar_bev.sum()), 3)}


class DiffusiondriveAdapter(Adapter):
    def setup(self) -> None:
        self.deps = ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "DiffusionDrive")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt, self.cache)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        frame = frames[-1]
        if ms.LIDAR_KEY not in frame:
            raise KeyError("DiffusionDrive needs the frame's LiDAR cloud (registry lidar='navsim_merged')")
        cloud = np.asarray(frame[ms.LIDAR_KEY], dtype=np.float32).reshape(-1, 3)
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": camera_feature([frame[n] for n in CAMS]), "lidar_pc": cloud,
                "lidar_feature": lidar_feature(cloud), "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        trajectory, extra = forward(self.model, inputs["camera_feature"], inputs["lidar_feature"],
                                    inputs["status_feature"])
        return trajectory, {"lidar_points": int(len(inputs["lidar_pc"])), **extra}

    def single(self) -> dict:
        """MODE=single: one forward on a gradient stitch, an empty BEV, straight command, zero speed (load check only;
        the empty BEV is never used for a lap)."""
        self.open()
        grad = np.linspace(50, 200, CAM_W, dtype=np.float64)[None, :, None].repeat(CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, lidar_feature(np.zeros((0, 3), np.float32)), status)
        return {"state": "loaded", **self.info, "input": "gradient 1024x256 stitch, empty LiDAR BEV, straight, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
