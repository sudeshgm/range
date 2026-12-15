"""ViRA-Diffusion (OpenDriveLab/ViRA @1b8eb654, Apache-2.0; "Do better visual representations always lead to better
end-to-end autonomous driving?", arXiv 2610.09695), camera only: ROVER=vira.

ViRA-Diffusion is DiffusionDrive (TransFuser image backbone, truncated-diffusion head, 20 anchors, 2 DDIM steps)
trained with a DINOv3 representation alignment loss ("spatial forcing") and without auxiliary perception supervision.
The alignment is training-only: ViRA's navsim/agents/diffusiondrive/*.py (config, features, backbone, model_v2) are
byte-identical to SimScale's, which adapters/simscale_dd.py already runs (diffed 2026-12-16). Same inputs:
  camera_feature (1, 3, 512, 2048)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched, resized 2048x512
  status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
  no LiDAR (latent=True: the LiDAR branch reads the learned constant lidar_latent), no goal point, no route, no text.
Plan: 8 poses 0.5 s apart (x, y, heading, NAVSIM ego frame).
Checkpoint ViRA_Diffusion.ckpt (HF OpenDriveLab-org/ViRA, Apache-2.0, not gated, 819,889,356 B, epoch 99, step 44400):
962 tensors = the 764 of V2TransfuserModel (names and shapes equal; read from the checkpoint header with HTTP range
requests, 0.5 MB) + 198 training-only _backbone.spatial_forcing.teacher.* tensors (the frozen DINOv3 teacher of the
alignment loss). The adapter drops exactly those 198 and loads the 764 strictly. Resnet34.bin (the timm ImageNet
init the official eval script passes as bkb_path) is not needed: every backbone tensor comes from the checkpoint.
The anchors live at navsim/traj_final/kmeans_navsim_traj_20.npy in this repo (SimScale: traj_final/).
Trained on NAVSIM navtrain only (the README says planners are trained only on NAVSIM; HUGSIM is zero-shot).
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
from adapters import simscale_dd as S
from adapters.base import run

SPEC = registry.get("vira")
CKPT_FILE = SPEC.weights[0].files[0]
CKPT_BYTES = 819_889_356
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
ANCHOR_FILE = Path("navsim") / "traj_final" / "kmeans_navsim_traj_20.npy"
TEACHER_PREFIX = "_backbone.spatial_forcing."  # training-only DINOv3 teacher (198 tensors), not part of the model
TEACHER_TENSORS = 198
CKPT_TENSORS = 962


def ensure_repo(dest: Path) -> Path:
    if not (dest / S.MODEL_FILE).exists():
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
        raise SystemExit(f"ViRA HEAD {sha} is not {SPEC.repo_sha}")
    return dest


def build_model(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo, S.FEATURES_FILE)
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
    from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel

    config = TransfuserConfig()  # latent=True, 4 s at 0.5 s: the official defaults
    config.latent = True
    config.plan_anchor_path = str(repo / ANCHOR_FILE)
    with ltf.no_pretrained_download():
        model = V2TransfuserModel(config)
    return model, config


def split_state(raw: dict) -> tuple[dict, list[str]]:
    """The model tensors (prefix agent._transfuser_model. removed) and the names of the dropped training-only ones."""
    state, dropped = {}, []
    for k, v in raw.items():
        if not k.startswith(S.CKPT_PREFIX):
            dropped.append(k)
            continue
        name = k[len(S.CKPT_PREFIX):]
        if name.startswith(TEACHER_PREFIX):
            dropped.append(k)
        else:
            state[name] = v
    return state, dropped


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state, dropped = split_state(raw)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if (missing or unexpected or wrong or len(state) != S.WEIGHTS_EXPECTED or len(own) != S.WEIGHTS_EXPECTED
            or len(dropped) != TEACHER_TENSORS or len(raw) != CKPT_TENSORS):
        raise RuntimeError(f"ViRA checkpoint matched badly: {len(state)} model tensors (model {len(own)}), dropped "
                           f"{len(dropped)}, missing {missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    anchors = model._trajectory_head.plan_anchor
    if tuple(anchors.shape) != S.ANCHOR_SHAPE or not bool(anchors.abs().sum() > 0):
        raise RuntimeError("plan anchors missing from the checkpoint")
    if getattr(model._backbone, "lidar_latent", None) is None or not config.latent:
        raise RuntimeError("expected the camera-only model (latent=True, lidar_latent in the checkpoint)")
    file_anchor = torch.from_numpy(np.load(repo / ANCHOR_FILE)).float()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "dropped_training_only_tensors": len(dropped), "params": int(sum(p.numel() for p in model.parameters())),
            "latent": True, "lidar_input": "none (lidar_latent)",
            "anchors_equal_file": bool(torch.equal(anchors.detach().float().cpu(), file_anchor)),
            "num_poses": int(config.trajectory_sampling.num_poses), "ckpt_epoch": blob.get("epoch"),
            "ckpt_global_step": blob.get("global_step"), "seed_per_call": S.SEED}
    if info["num_poses"] != S.NUM_POSES:
        raise RuntimeError(f"unexpected poses {info['num_poses']}")
    return model, info


class ViraAdapter(S.SimscaleDdAdapter):
    """simscale_dd's preprocess / forward / single (same code, same inputs); ViRA's repo, checkpoint and loader."""

    def setup(self) -> None:
        self.deps = DD.ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "vira-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"ViRA weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=vira bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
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
