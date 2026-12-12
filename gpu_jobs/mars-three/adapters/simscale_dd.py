"""SimScale DiffusionDrive, camera only (Tian, Yang, Li et al., "SimScale: Learning to Drive via Real-World Simulation
at Scale", OpenDriveLab/SimScale @07c3305c, Apache-2.0): hustvl's DiffusionDrive (TransFuser backbone + truncated-
diffusion head, 20 anchors, 2 DDIM steps) re-trained by the SimScale authors on NAVSIM navtrain + their simulated
(pseudo-expert) scenes, camera only (latent=True: the LiDAR branch reads a learned constant, lidar_latent; there is no
LiDAR input). Checkpoint diffusiondrive_sim_navtest.ckpt from HF dataset OpenDriveLab/SimScale SimScale_ckpts/
DiffusionDrive/ (linked from the README, 243,596,717 B, sha256 c8cdb6c5...; README EPDMS 85.9 NAVSIM v2 navtest).

Official inference path (SimScale navsim/agents/diffusiondrive, diffusiondrive_agent.yaml: latent=True, 8 x 0.5 s):
  TransfuserFeatureBuilder.compute_features (SimScale's transfuser_features.py) -> preprocess():
    camera_feature (1, 3, 512, 2048)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched, cv2.resize
                                      (2048, 512) ("NOTE change size" in SimScale; hustvl uses 1024x256), ToTensor;
                                      = hydra_mdp's stitch and rig exactly
    status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
    (no lidar_feature: SimScale comments it out; the backbone uses lidar_latent repeated per batch)
  V2TransfuserModel.forward (SimScale transfuser_model_v2) eval branch -> trajectory (1, 8, 3) x, y, heading, NAVSIM
  ego frame, 0.5 s apart.
Deviations (none changes a weight): timm's ImageNet / bkb_path load for the image encoder is skipped and
plan_anchor_path is SimScale's own traj_final/kmeans_navsim_traj_20.npy; every tensor (anchors and lidar_latent
included) then comes from the checkpoint (strict 764/764). torch.manual_seed(0) before each forward (diffusion noise),
as the diffusiondrive adapter does. diffusers 0.30.3 from cache/dddeps (adapters.diffusiondrive.ensure_deps).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import diffusiondrive as DD
from adapters import hydra_mdp as H
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("simscale_dd")
CKPT_REL = SPEC.weights[0].files[0]  # SimScale_ckpts/DiffusionDrive/diffusiondrive_sim_navtest.ckpt
CKPT_FILE = Path(CKPT_REL).name
CKPT_BYTES = 243_596_717
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_REL]
AGENT_DIR = Path("navsim") / "agents" / "diffusiondrive"
FEATURES_FILE = AGENT_DIR / "transfuser_features.py"
MODEL_FILE = AGENT_DIR / "transfuser_model_v2.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "diffusiondrive_agent.yaml"
ANCHOR_FILE = Path("traj_final") / "kmeans_navsim_traj_20.npy"
CKPT_PREFIX = "agent._transfuser_model."
WEIGHTS_EXPECTED = 764
ANCHOR_SHAPE = (20, 8, 2)
NUM_POSES = 8
SEED = 0


def ensure_repo(dest: Path) -> Path:
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", SPEC.repo, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        run(["git", "fetch", "--depth", "1", "origin", SPEC.repo_sha], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"SimScale HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def build_model(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo, FEATURES_FILE)
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
    from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel

    config = TransfuserConfig()  # SimScale defaults: latent=True; yaml: time_horizon 4, interval 0.5 (the default)
    config.latent = True
    config.plan_anchor_path = str(repo / ANCHOR_FILE)
    with ltf.no_pretrained_download():
        model = V2TransfuserModel(config)
    return model, config


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"SimScale DiffusionDrive checkpoint matched badly: {len(state)} tensors (model {len(own)}), "
                           f"missing {missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    anchors = model._trajectory_head.plan_anchor
    if tuple(anchors.shape) != ANCHOR_SHAPE or not bool(anchors.abs().sum() > 0):
        raise RuntimeError("plan anchors missing from the checkpoint")
    if getattr(model._backbone, "lidar_latent", None) is None or not config.latent:
        raise RuntimeError("expected the camera-only model (latent=True, lidar_latent in the checkpoint)")
    file_anchor = torch.from_numpy(np.load(repo / ANCHOR_FILE)).float()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "latent": True, "lidar_input": "none (lidar_latent)",
            "anchors_equal_file": bool(torch.equal(anchors.detach().float().cpu(), file_anchor)),
            "num_poses": int(config.trajectory_sampling.num_poses),
            "interval_length": float(config.trajectory_sampling.interval_length),
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"), "seed_per_call": SEED}
    if info["num_poses"] != NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    feats = {"camera_feature": camera.to(device), "status_feature": status.to(device)}
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"SimScale DiffusionDrive trajectory {tuple(trajectory.shape)} or non-finite")
    labels = out["agent_labels"].detach().float().cpu()
    return trajectory, {"agents_above_0.5": int((labels.sigmoid() > 0.5).sum())}


class SimscaleDdAdapter(Adapter):
    def setup(self) -> None:
        self.deps = DD.ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "simscale-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_REL
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"SimScale DiffusionDrive weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=simscale_dd bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": H.camera_feature([frames[-1][n] for n in H.CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, H.CAM_W, dtype=np.float64)[None, :, None].repeat(H.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
