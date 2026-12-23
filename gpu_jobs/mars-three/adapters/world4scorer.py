"""World4Scorer (World4Scorer/World4Scorer @1014600, Apache-2.0; arXiv 2609.36438), camera only, NAVSIM v1/v2.
ROVER=world4scorer.

Checkpoint w4s_navsim_ep23.ckpt (HF pei2333/World4Scorer, 242,341,096 B, sha256 22604f83...71a44 = the README's published
digest): the NAVSIM planner, seed 3, epoch 23 (README: 94.0 PDMS NAVSIM-v1, 91.4 EPDMS / 93.0 with inertial re-ranking on
NAVSIM-v2). 431 tensors, all `agent._drivor_model.*`, loaded strictly (431/431), as the official agent does.

Built on DrivoR (commit f026654 per the README) and keeps its module names: a DINOv2 ViT-S/14-reg4 with LoRA (rank 32)
per camera compresses each 1148x672 image into 16 learned register tokens (4 cameras), a transformer decoder turns 64
learned queries into 64 trajectory proposals (8 poses, 0.5 s apart, x y heading, NAVSIM ego frame) using only its last
layer's trajectory head, and the World4Scorer scorer -- one shared future predictor (shared_future_predictor.py) that
gives every candidate a predicted state, read by the PDM sub-score heads -- ranks them; the plan is the argmax proposal.
35.52 M parameters (README 35.5M; backbone 23.73 M). Camera only (drivoR.yaml: cam_f0/l0/r0/b0 [3], lidar_pc: []).
The realized-future bank and the CLOVER candidate bank are training-only losses (realized_future_loss, training flag).
The inertial re-ranking is a NAVSIM-v2 offline post-process over a scene's consecutive frames
(tools/inertial_reranking); the NAVSIM-v1 evaluation (scripts/evaluation/run_world4scorer_navtest.sh) does not use it,
and neither does this adapter (plain per-frame zero-shot inference, no wrapper).

Official inference inputs (DrivoRFeatureBuilder): cameras in the order cam_f0, cam_b0, cam_l0, cam_r0, each resized to
[1148, 672] and ImageNet-normalised -> (1, 4, 3, 672, 1148); ego_status = pose(3), velocity(2), acceleration(2),
driving_command(4), last frame only (full_history_status false), pose 0, 0, 0.
Fairness: cameras + own velocity / acceleration + the NAVSIM 4-way turn command. No LiDAR, no target / goal / route
point (the route-point input exists only in the separate Bench2Drive checkpoint, not used here), no map.

Deviations (none changes a weight): as adapters/drivor.py -- the DINOv2 pretrained file load is skipped
(pretrained=False; the checkpoint holds the whole ViT), pytorch_lightning stubbed when missing, config read with PyYAML.
Deterministic, fp32.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

import registry
from adapters import drivor
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("world4scorer")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_FILE = SPEC.weights[0].files[0]  # weights/w4s_navsim_ep23.ckpt (kept with its repo path under the subdir)
CKPT_BYTES = 242_341_096
CAMS = tuple(c.name for c in SPEC.cams)  # cam_f0, cam_b0, cam_l0, cam_r0
IMG_W, IMG_H = drivor.IMG_W, drivor.IMG_H
MEAN, STD = drivor.MEAN, drivor.STD
AGENT_DIR = Path("navsim") / "agents" / "drivoR"
MODEL_FILE = AGENT_DIR / "drivor_model.py"
FEATURES_FILE = AGENT_DIR / "drivor_features.py"
CONFIG_FILE = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "drivoR.yaml"
CKPT_PREFIX = "agent._drivor_model."
WEIGHTS_EXPECTED = 431
STATUS_DIM = 11
PROPOSALS = 64
POSES = 8

AttrDict = drivor.AttrDict
ensure_deps = drivor.ensure_deps
no_pretrained_download = drivor.no_pretrained_download
image_tensor = drivor.image_tensor
status_tensor = drivor.status_tensor
forward = drivor.forward


def read_config(repo: Path) -> AttrDict:
    import yaml

    return AttrDict(yaml.safe_load((repo / CONFIG_FILE).read_text())["config"])


def ensure_repo(dest: Path) -> Path:
    """World4Scorer/World4Scorer at the pinned commit; only `navsim/` is checked out (nuplan-devkit is not needed)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(dest)])
        run(["git", "sparse-checkout", "set", "navsim"], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"World4Scorer HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"World4Scorer weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=world4scorer "
                                "bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def build_model(repo: Path) -> tuple[torch.nn.Module, AttrDict]:
    import navsim_path

    navsim_path.use_navsim(repo)
    config = read_config(repo)
    from navsim.agents.drivoR.drivor_model import DrivoRModel

    with no_pretrained_download():
        model = DrivoRModel(config)
    return model, config


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    if list(config.lidar_pc) != []:
        raise RuntimeError(f"World4Scorer config is not camera-only: lidar_pc {config.lidar_pc}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"World4Scorer checkpoint matched badly: {len(state)} tensors, missing {len(missing)} "
                           f"{missing[:6]}, unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())),
            "backbone_params": int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("image_backbone"))),
            "future_predictor_tensors": sum(k.startswith("future_predictor.") for k in own),
            "num_cams": int(model.num_cams), "num_lidar": int(model.num_lidar), "num_poses": int(config.num_poses),
            "proposals": int(config.proposal_num), "num_scene_tokens": int(config.num_scene_tokens),
            "image_size": list(config.image_size), "full_history_status": bool(config.full_history_status),
            "ego_status_dim": int(config.get("ego_status_dim", 11)),
            "lidar_input": "none (lidar_pc: [], no lidar backbone tensor in the checkpoint)",
            "inertial_reranking": "not used (NAVSIM-v2 offline post-process only)",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if model.num_cams != 4 or model.num_lidar != 0 or int(config.num_poses) != POSES or info["ego_status_dim"] != STATUS_DIM:
        raise RuntimeError(f"World4Scorer config is not the camera-only 4-camera NAVSIM model: {info}")
    return model, info


class World4ScorerAdapter(Adapter):
    def setup(self) -> None:
        self.deps = ensure_deps()
        self.repo = ensure_repo(self.cache / "World4Scorer")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        frame = frames[-1]
        return {"image": image_tensor([frame[n] for n in CAMS]),
                "ego_status": status_tensor(ego["velocity"], ego["acceleration"], ego["command"])}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["image"], inputs["ego_status"])

    def single(self) -> dict:
        """MODE=single: one forward on four gradient images, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, IMG_W, dtype=np.float64)[None, :, None].repeat(IMG_H, 0).repeat(3, 2).astype(np.uint8)
        trajectory, extra = forward(self.model, image_tensor([grad] * len(CAMS)),
                                    status_tensor([0.0, 0.0], [0.0, 0.0], [0.0, 1.0, 0.0, 0.0]))
        return {"state": "loaded", **self.info, "input": "gradient 1148x672 x4 cameras, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
