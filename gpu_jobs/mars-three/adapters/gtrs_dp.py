"""GTRS-DP (NVlabs/GTRS navsim/agents/dp, config gtrs_diffusion_policy.yaml), camera only. Checkpoint gtrs_dp.ckpt (HF
Zzxxxxxxxx/gtrs revision ee629749, 1,390,685,430 bytes incl. optimizer state, sha256 c24aadb0...): a conditional
diffusion policy over 8-pose x 0.5 s trajectories. README / docs: standalone, "from the N generated trajectories, one is
randomly selected" (navhard EPDMS 25.6); in the full GTRS pipeline a scorer (GTRS-Dense / Aug) ranks the proposals.

Model (DPModel, 777 tensors, all `agent.model.*`, loaded strictly; checked over HTTP Range on the zip index,
ckpt_shapes/gtrs_dp.json): HydraBackboneBEV (V2-99-eSE; 16 x 64 image tokens from the FRONT stitch and 16 x 64 from the
REAR stitch -> 3-layer fusion encoder with 8 x 8 learned BEV queries -> BEV semantic head, training aux only) ->
keyval = 64 BEV tokens + the status encoding -> DPHead: a 5-layer transformer decoder denoising 100 proposals
x (8 poses x [dx, dy, sin, cos]) for 100 DDPM steps (squaredcos_cap_v2, epsilon prediction, clip 1.0), cumulative-sum
decoded to (x, y, heading) in the NAVSIM ego frame. Single frame (use_temporal_bev_kv false; seq_len 2 is only a feature
buffer, forward reads [-1]).

Inputs (HydraFeatureBuilder, use_back_view true):
  camera_feature       front stitch l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416], resize 2048x512, ToTensor
                       (hydra_mdp's stitch, same rendered rig)
  camera_feature_back  rear stitch  l2[28:-28, 416:-416] | b0[28:-28] | r2[28:-28, 416:-416], resize 2048x512, ToTensor
                       (back-left / back-right rendered at the real NAVSIM rig poses, registry.NAVSIM_RIG cam_l2 / cam_r2)
  status_feature       driving command(4) + velocity(2) + acceleration(2)
No LiDAR (SensorConfig lidar_pc=[]), no target / goal / route point, nothing from the centreline offset.

Output / selection: `dp_pred` (1, 100, 8, 3). Official standalone selection = proposals[0] (agent_lightning_module.py
predict_step_dp: "randomly choose a dp proposal"; the 100 are i.i.d. noise draws), the default here
(GTRS_DP_SELECT=first). GTRS_DP_SELECT=medoid picks the proposal with the smallest summed L2 distance to the others (a
consensus choice, NOT the official one, off by default). The noise is seeded: torch.manual_seed(GTRS_DP_SEED + forward
index), so a lap is reproducible, but every call is a fresh draw, like the official unseeded sampling;
GTRS_DP_SEED_FIXED=1 reuses one noise realisation for every call. Proposal spread (end-point std over the 100) is logged.
Never invented: nothing here turns a plan into steer / throttle / brake.

Deviations (none changes weights or what the model sees): VoVNet.init_weights (dd3d_det_final.pth) is skipped while
building (the checkpoint overwrites it); the official builder returns None for an all-black cam_l0 (here passed through);
`diffusers` (DDPMScheduler) is installed --no-deps into cache/dpdeps when missing (0.35.2, tested import-clean with
torch 2.x on Python 3.13); FP32.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters.base import run

SPEC = registry.get("gtrs_dp")
CKPT_FILE = SPEC.weights[0].files[0]  # gtrs_dp.ckpt
CKPT_BYTES = 1_390_685_430
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
WEIGHTS_EXPECTED = 777
CKPT_PREFIX = "agent.model."
NUM_PROPOSALS, HORIZON = 100, 8
NUM_POSES, DT = SPEC.plan.poses, SPEC.plan.dt  # 8, 0.5
FRONT = tuple(c.name for c in SPEC.cams[:3])  # l0, f0, r0
BACK = tuple(c.name for c in SPEC.cams[3:])  # l2, b0, r2
DIFFUSERS_PIN = "diffusers==0.35.2"
SHAPES_JSON = Path(__file__).resolve().parent.parent / "ckpt_shapes" / "gtrs_dp.json"
MODEL_FILE = Path("navsim") / "agents" / "dp" / "dp_model.py"
CONFIG_YAML = Path("navsim") / "planning" / "script" / "config" / "common" / "agent" / "gtrs_diffusion_policy.yaml"


def select_mode() -> str:
    mode = os.environ.get("GTRS_DP_SELECT", "first")
    if mode not in ("first", "medoid"):
        raise SystemExit(f"GTRS_DP_SELECT={mode!r}: expected first (official) or medoid")
    return mode


def ensure_dp_deps(cache: Path) -> dict:
    """H.ensure_deps (einops, timm) + diffusers (DDPMScheduler). --no-deps into cache/dpdeps only when missing."""
    deps = H.ensure_deps(cache)
    torch_before = torch.__version__
    try:
        import diffusers  # noqa: F401
    except ImportError:
        target = cache / "dpdeps"
        if not (target / "diffusers").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), DIFFUSERS_PIN])
        sys.path.insert(0, str(target))
    import diffusers

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {**deps, "diffusers": diffusers.__version__}


def import_official(repo: Path):
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo)
    from navsim.agents.dp.dp_config import DPConfig
    from navsim.agents.dp.dp_model import DPModel

    return DPConfig, DPModel


def build_config(DPConfig):
    """gtrs_diffusion_policy.yaml (vov_ckpt / ckpt_path are training-only)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    return DPConfig(seq_len=2, lidar_seq_len=4, sigma=0.5, trajectory_imi_weight=1.0, num_proposals=NUM_PROPOSALS,
                    use_back_view=True, fusion_layers=3, progress_weight=2.0, normalize_vocab_pos=True,
                    camera_width=H.CAM_W, camera_height=H.CAM_H, img_vert_anchors=16, img_horz_anchors=64,
                    backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0,
                    trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5))


def build_model(repo: Path):
    DPConfig, DPModel = import_official(repo)
    config = build_config(DPConfig)
    with H.no_dd3d_init():
        model = DPModel(config)
    return model, config


def expected_shapes() -> dict[str, tuple]:
    return {k: tuple(v) for k, v in json.load(open(SHAPES_JSON))["shapes"].items()}


def match_report(own: dict[str, tuple], other: dict[str, tuple]) -> dict:
    return {"missing": [k for k in other if k not in own], "unexpected": [k for k in own if k not in other],
            "wrong_shape": [k for k in own if k in other and tuple(own[k]) != tuple(other[k])]}


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    stray = [k for k in raw if not k.startswith(CKPT_PREFIX)]
    own = model.state_dict()
    rep = match_report({k: v.shape for k, v in state.items()}, {k: v.shape for k, v in own.items()})
    if rep["missing"] or rep["unexpected"] or rep["wrong_shape"] or stray or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"GTRS-DP checkpoint matched badly: {len(state)} tensors, missing {rep['missing'][:6]}, "
                           f"unexpected {rep['unexpected'][:6]}, wrong shape {rep['wrong_shape'][:6]}, stray {stray[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "backbone": "vov V-99-eSE",
            "use_back_view": bool(config.use_back_view), "num_proposals": int(config.num_proposals),
            "denoising_timesteps": int(config.denoising_timesteps), "dp_layers": int(config.dp_layers),
            "num_poses": HORIZON, "interval_length": float(config.trajectory_sampling.interval_length),
            "ckpt_epoch": blob.get("epoch") if isinstance(blob, dict) else None,
            "ckpt_global_step": blob.get("global_step") if isinstance(blob, dict) else None,
            "pytorch_lightning_version": blob.get("pytorch-lightning_version") if isinstance(blob, dict) else None}
    if not config.use_back_view or info["num_proposals"] != NUM_PROPOSALS or config.use_temporal_bev_kv:
        raise RuntimeError(f"unexpected DP config {info}")
    return model, info


def pick(proposals: torch.Tensor, mode: str) -> tuple[torch.Tensor, int]:
    """(N, 8, 3) -> ((1, 8, 3), index). first = the official standalone choice; medoid = least summed L2 to the rest."""
    if mode == "first":
        return proposals[:1].clone(), 0
    flat = proposals[..., :2].reshape(proposals.shape[0], -1)
    idx = int(torch.cdist(flat, flat).sum(1).argmin())
    return proposals[idx:idx + 1].clone(), idx


def forward(model: torch.nn.Module, front: torch.Tensor, back: torch.Tensor, status: torch.Tensor, mode: str,
            seed: int | None) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if seed is not None:
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed_all(seed)
    feats = {"camera_feature": [front.to(device)], "camera_feature_back": [back.to(device)],
             "status_feature": [status.to(device)]}
    with torch.no_grad():
        out = model(feats)
    props = out["dp_pred"].detach().float().cpu()
    if props.shape != (1, NUM_PROPOSALS, HORIZON, 3) or not torch.isfinite(props).all():
        raise RuntimeError(f"GTRS-DP dp_pred {tuple(props.shape)} or non-finite")
    plan, idx = pick(props[0], mode)
    end = props[0, :, -1, :2]
    extra = {"select": mode, "selected_proposal": idx, "seed": seed, "num_proposals": NUM_PROPOSALS,
             "proposal_end_std_xy_m": [round(float(v), 3) for v in end.std(0)],
             "proposal_end_mean_xy_m": [round(float(v), 3) for v in end.mean(0)],
             "selected_end_xy_m": [round(float(v), 3) for v in plan[0, -1, :2]]}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return plan, extra


class GtrsDpAdapter(H.HydraMdpAdapter):
    def setup(self) -> None:
        self.deps = ensure_dp_deps(self.cache)
        self.repo = H.ensure_repo(self.cache / "gtrs-hydra")  # the same pinned NVlabs/GTRS checkout
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"GTRS-DP weight {path}: size {got}, expected {CKPT_BYTES}. Run ROVER=gtrs_dp "
                                    "bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        print(f"gtrs_dp checkpoint {CKPT_FILE}: {CKPT_BYTES} bytes, sha256 {self.sha} (matches the HF LFS oid)",
              file=sys.stderr, flush=True)
        self.ckpt = path

    def load(self) -> None:
        torch.backends.cuda.enable_flash_sdp(False)
        self.mode = select_mode()
        self.seed0 = int(os.environ.get("GTRS_DP_SEED", "0"))
        self.seed_fixed = os.environ.get("GTRS_DP_SEED_FIXED", "") == "1"
        self.model, info = load_model(self.repo, self.ckpt)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "checkpoint_sha256": self.sha, "repo_sha": SPEC.repo_sha, "select": self.mode,
                     "seed": self.seed0, "seed_fixed": self.seed_fixed, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": H.camera_feature([frames[-1][n] for n in FRONT]),
                "camera_feature_back": H.camera_feature([frames[-1][n] for n in BACK]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        seed = self.seed0 if self.seed_fixed else self.seed0 + self.forwards
        return forward(self.model, inputs["camera_feature"], inputs["camera_feature_back"], inputs["status_feature"],
                       self.mode, seed)

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, H.CAM_W, dtype=np.float64)[None, :, None].repeat(H.CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        plan, extra = forward(self.model, camera, camera, status, self.mode, self.seed0)
        return {"state": "loaded", **self.info, "input": "gradient 2048x512 front and rear stitch, straight command, "
                "zero speed", "poses": int(plan.shape[1]), "first_pose": [round(float(x), 4) for x in plan[0, 0]],
                "last_pose": [round(float(x), 4) for x in plan[0, -1]], **extra,
                "command": H.legacy_single_command(plan)}
