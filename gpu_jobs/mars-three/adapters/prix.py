"""PRIX (KTH-RPL/prix, branch `prix` @7e71545, MIT; Wozniak et al., "Plan from Raw Pixels", RA-L 2026), camera only.

Checkpoint shared512.ckpt from HF maciejw94/prix512 (revision 4adf1dc7, 448,338,133 B, MIT card), the README's PRIX-512
model: ResNet-34 image encoder, a shared Context-aware Recalibration Transformer (CaRT, dim 512) over four feature
levels, and the DiffusionDrive truncated-diffusion head (20 plan anchors, 2 DDIM steps, noise at t=8) -> 8 poses 0.5 s
apart (x, y, heading), NAVSIM ego frame. NAVSIM-v1 PDMS 87.8 (README). CPU/GPU FP32.

Official inference path (AbstractAgent.compute_trajectory with agent=prix, `navsim/agents/prix`):
  TransfuserFeatureBuilder.compute_features -> preprocess():
    camera_feature (1, 3, 256, 1024)  l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched, cv2.resize
                                      (1024, 256), ToTensor (RGB in [0, 1]); identical to LTF / DiffusionDrive
    status_feature (1, 8)             driving_command(4), ego_velocity(2), ego_acceleration(2)
    lidar_feature  (1, 1, 256, 256)   the builder computes it, V2TransfuserModel.forward hands it to the backbone, and
                                      TransfuserBackboneShared.forward(self, img, *_) discards it. The checkpoint has no
                                      LiDAR tensor. Here it is an all-zero placeholder the model never reads, and
                                      test_prix.py proves the output does not change when it is replaced by noise.
Fairness: cameras + own velocity / acceleration + the turn command; no LiDAR, target / goal / route point.

Deviations (none changes the weights):
  - timm's ImageNet download for the encoder is skipped (pretrained=False; every tensor comes from the checkpoint,
    strict 442/442 load); config.plan_anchor_path (a path on the authors' cluster) gets a zero placeholder, the 20 real
    anchors are in the checkpoint (`_trajectory_head.plan_anchor`).
  - torch.manual_seed(0) before each forward (the truncated-diffusion noise; official eval does not seed), as for
    DiffusionDrive. diffusers 0.30.3 (DDIMScheduler) from cache/dddeps, as DiffusionDrive.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import diffusiondrive as dd
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("prix")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CKPT_FILE = SPEC.weights[0].files[0]  # shared512.ckpt
CKPT_BYTES = 448_338_133
CAMS = tuple(c.name for c in SPEC.cams)
CAM_W, CAM_H = 1024, 256
AGENT_DIR = Path("navsim") / "agents" / "prix"
FEATURES_FILE = AGENT_DIR / "transfuser_features.py"
MODEL_FILE = AGENT_DIR / "transfuser_model_v2.py"
CKPT_PREFIX = "agent._transfuser_model."
WEIGHTS_EXPECTED = 442
SEED = 0


def ensure_repo(dest: Path) -> Path:
    """KTH-RPL/prix branch `prix` at the pinned commit; only `navsim/` is checked out (the README, assets and the
    training scripts are not needed)."""
    if not (dest / MODEL_FILE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--depth", "1", "--branch", "prix", "--filter=blob:none", "--sparse", REPO, str(dest)])
        run(["git", "sparse-checkout", "set", "navsim"], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"PRIX HEAD {sha} is not {REPO_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"PRIX weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=prix bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def build_model(repo: Path, cache: Path) -> tuple[torch.nn.Module, object]:
    import adapters.ltf as ltf

    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    ltf.install_features_module(repo, FEATURES_FILE)
    from navsim.agents.prix.transfuser_config import TransfuserConfig
    from navsim.agents.prix.transfuser_model_v2 import V2TransfuserModel

    config = TransfuserConfig()
    config.latent = False  # prix.yaml
    config.plan_anchor_path = str(dd.anchor_placeholder(cache))
    with ltf.no_pretrained_download():
        model = V2TransfuserModel(config)
    return model, config


def load_model(repo: Path, ckpt_path: Path, cache: Path) -> tuple[torch.nn.Module, dict]:
    model, config = build_model(repo, cache)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(CKPT_PREFIX)}
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"PRIX checkpoint matched badly: {len(state)} tensors, missing {len(missing)} {missing[:6]}, "
                           f"unexpected {len(unexpected)} {unexpected[:6]}, wrong shape {len(wrong)} {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    anchors = model._trajectory_head.plan_anchor
    if tuple(anchors.shape) != dd.ANCHOR_SHAPE or not bool(anchors.abs().sum() > 0):
        raise RuntimeError("plan anchors missing from the checkpoint")
    info = {"weights_matched": f"{len(state)}/{len(own)}", "checkpoint_tensors": len(raw),
            "params": int(sum(p.numel() for p in model.parameters())), "cart_dim": int(model._backbone.shared_cart.pos_emb.shape[-1]),
            "num_poses": int(config.trajectory_sampling.num_poses), "anchors": list(dd.ANCHOR_SHAPE),
            "lidar_input": "none (backbone.forward(img, *_) discards lidar_feature; a zero placeholder is passed)",
            "ckpt_epoch": blob.get("epoch"), "ckpt_global_step": blob.get("global_step"),
            "pytorch_lightning_version": blob.get("pytorch-lightning_version"), "seed_per_call": SEED}
    return model, info


LIDAR_PLACEHOLDER_SHAPE = (1, 1, 256, 256)


def forward(model: torch.nn.Module, camera: torch.Tensor, status: torch.Tensor,
            lidar_placeholder: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    lidar = torch.zeros(LIDAR_PLACEHOLDER_SHAPE) if lidar_placeholder is None else lidar_placeholder
    feats = {"camera_feature": camera.to(device), "lidar_feature": lidar.to(device), "status_feature": status.to(device)}
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, 8, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"PRIX trajectory {tuple(trajectory.shape)} or non-finite")
    labels = out["agent_labels"].detach().float().cpu()
    extra = {"agents_above_0.5": int((labels.sigmoid() > 0.5).sum())}
    if cuda:
        extra["cuda_max_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    return trajectory, extra


class PrixAdapter(Adapter):
    def setup(self) -> None:
        self.deps = dd.ensure_deps(self.cache)
        self.repo = ensure_repo(self.cache / "prix")
        self.ckpt = ensure_weights(self.cache / "weights" / SPEC.weights[0].subdir)

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt, self.cache)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.info = {**info, **self.deps, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES,
                     "repo_sha": REPO_SHA, "device": f"{self.device} fp32"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        frame = frames[-1]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": dd.camera_feature([frame[n] for n in CAMS]),
                "status_feature": torch.cat([cmd, vel, acc])[None]}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs["camera_feature"], inputs["status_feature"])

    def single(self) -> dict:
        """MODE=single: one forward on a gradient stitch, straight command, zero speed."""
        self.open()
        grad = np.linspace(50, 200, CAM_W, dtype=np.float64)[None, :, None].repeat(CAM_H, 0).repeat(3, 2)
        camera = (torch.from_numpy(grad.astype(np.uint8)).float().permute(2, 0, 1) / 255.0)[None]
        status = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
        trajectory, extra = forward(self.model, camera, status)
        return {"state": "loaded", **self.info, "input": "gradient 1024x256 stitch, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
