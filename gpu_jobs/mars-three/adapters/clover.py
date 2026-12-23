"""CLOVER (WilliamXuanYu/CLOVER @6aba8b7, Apache-2.0; arXiv 2605.15120), camera only, NAVSIM v1/v2. ROVER=clover.

Checkpoint stage2.ckpt (GitHub release `ckpt`, 420,452,435 B, sha256 eb9469d4...076b0a): the stage-2 (closed-loop
self-distillation) model, epoch 21. 934 tensors = the student `agent._drivor_model.*` (467) + the training-only EMA
teacher `agent._teacher_model.*` (467). Only the student is loaded, strictly (467/467); the official DrivoRAgent.initialize
also keeps only `agent._drivor_model.*` keys and evaluates with the `clover` agent config (scripts/eval_multi_expert_navtest.sh:
agent=clover, proposal_num 64, ref_num 4; long_trajectory_additional_poses=2 only changes the training target builder).

Architecture = DrivoR ("Driving on Registers"): a DINOv2 ViT-S/14-reg4 with LoRA (rank 32) per camera compresses each
1148x672 image into 16 learned register tokens (4 cameras x 16 = 64 scene tokens), a transformer decoder (ref_num 4)
turns 64 learned queries into 64 trajectory proposals (8 poses, 0.5 s apart, x y heading, NAVSIM ego frame), a scorer
attention + PDM sub-score head ranks them and the plan is the argmax proposal. 40.79 M parameters (backbone 23.73 M).
Camera only (clover.yaml: cam_f0/l0/r0/b0 [3], lidar_pc: []); no BEV; the refinement head, the region-consistency
corridor input and external scene features are off in the released config (no tensor for them in the checkpoint).

Official inference inputs (DrivoRFeatureBuilder): cameras in the order cam_f0, cam_b0, cam_l0, cam_r0, each resized to
[1148, 672] and ImageNet-normalised -> (1, 4, 3, 672, 1148); ego_status (1, 4, 11) = pose(3), velocity(2),
acceleration(2), driving_command(4), of which only the last frame is read (full_history_status false), whose pose is
0, 0, 0. cam_K / world_2_cam are returned by the builder but never read by the model.
Fairness: cameras + own velocity / acceleration + the NAVSIM 4-way turn command. No LiDAR, no target / goal / route
point, no map, no corridor. Training used evaluator-filtered pseudo-expert trajectories and PDM sub-scores (training
only; nothing of it is an inference input).

Deviations (none changes a weight): as adapters/drivor.py -- timm's pretrained load of the DINOv2 file is skipped
(pretrained=False; the checkpoint holds the whole ViT), pytorch_lightning is stubbed when missing (pylogger needs only
rank_zero_only), the config is the `config:` section of clover.yaml read with PyYAML. Deterministic, fp32.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

import registry
from adapters import drivor
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("clover")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_FILE = SPEC.weights[0].files[0]  # stage2.ckpt
CKPT_BYTES = 420_452_435
CAMS = tuple(c.name for c in SPEC.cams)  # cam_f0, cam_b0, cam_l0, cam_r0 (the model's camera order)
IMG_W, IMG_H = drivor.IMG_W, drivor.IMG_H
MEAN, STD = drivor.MEAN, drivor.STD
AGENT_DIR = Path("navsim") / "agents" / "clover"
MODEL_FILE = AGENT_DIR / "drivor_model.py"
FEATURES_FILE = AGENT_DIR / "drivor_features.py"
CONFIG_FILE = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "clover.yaml"
CKPT_PREFIX = "agent._drivor_model."
TEACHER_PREFIX = "agent._teacher_model."  # training-only EMA teacher, not used at inference
WEIGHTS_EXPECTED = 467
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
    """WilliamXuanYu/CLOVER at the pinned commit; only `navsim/` is checked out (nuplan-devkit is not needed)."""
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
        raise SystemExit(f"CLOVER HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"CLOVER weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=clover bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def build_model(repo: Path) -> tuple[torch.nn.Module, AttrDict]:
    import navsim_path

    navsim_path.use_navsim(repo)
    config = read_config(repo)
    from navsim.agents.clover.drivor_model import DrivoRModel

    with no_pretrained_download():
        model = DrivoRModel(config)
    return model, config


def split_checkpoint(raw: dict) -> tuple[dict, int]:
    """Student tensors (prefix stripped) and the number of teacher tensors; any other key is an error."""
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    teacher = sum(k.startswith(TEACHER_PREFIX) for k in raw)
    other = [k for k in raw if not k.startswith((CKPT_PREFIX, TEACHER_PREFIX))]
    if other:
        raise RuntimeError(f"CLOVER checkpoint has unexpected keys {other[:6]}")
    return state, teacher


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    if list(config.lidar_pc) != []:
        raise RuntimeError(f"CLOVER config is not camera-only: lidar_pc {config.lidar_pc}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state, teacher = split_checkpoint(raw)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"CLOVER checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "teacher_tensors_skipped": teacher,
            "params": int(sum(p.numel() for p in model.parameters())),
            "backbone_params": int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("image_backbone"))),
            "num_cams": int(model.num_cams), "num_lidar": int(model.num_lidar), "num_poses": int(config.num_poses),
            "proposals": int(config.proposal_num), "num_scene_tokens": int(config.num_scene_tokens),
            "image_size": list(config.image_size), "full_history_status": bool(config.full_history_status),
            "lidar_input": "none (lidar_pc: [], no lidar backbone tensor in the checkpoint)",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version")}
    if model.num_cams != 4 or model.num_lidar != 0 or int(config.num_poses) != POSES:
        raise RuntimeError(f"CLOVER config is not the camera-only 4-camera model: {info}")
    if any(getattr(model, f, False) for f in ("use_refinement_head", "use_region_consistency", "use_external_scene_features",
                                              "use_refinement_cache")):
        raise RuntimeError("CLOVER model built with a refinement / corridor / external-feature / cache path enabled")
    return model, info


class CloverAdapter(Adapter):
    def setup(self) -> None:
        self.deps = ensure_deps()
        self.repo = ensure_repo(self.cache / "CLOVER")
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
