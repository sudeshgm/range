"""R1.2 TOAD (valeoai/TOAD @cfa88e0, Apache-2.0; arXiv 2606.07170): test-time CEM refinement of a scoring planner's own
candidates with the DrivoR scorer, TOAD's portable bundle drivor_cem_portable/ (no NAVSIM / nuplan / hydra dependency).

Switch: TOAD=1 (round1.py), SETUP=v3, ROVER=hydra_mdp or gtrs_dense. Per replan:
  1. The planner runs exactly as in SETUP=v3 (3-camera 2048x512 stitch + command / velocity / acceleration). Its 16384
     vocabulary scores (the official combined score of HydraTrajHead.forward, recomputed in adapters/hydra_mdp.py and
     checked to give the same argmax) give the top TOPK = 64 candidates (DrivoR's cem_seed_topk) and the argmax plan.
  2. The DrivoR scorer's cameras are rendered at the same pose: cam_f0, cam_b0, cam_l0, cam_r0 at the NAVSIM rig
     (registry "drivor" cams, 1148x672; rendered at TOAD_RENDER_SCALE x that size, default 0.5, then PIL-bicubic
     resized to 1148x672, as sgdrive's frames are), ImageNet-normalised (adapters/drivor.image_tensor).
     Ego status (1, 2, 11) = [pose, velocity, acceleration, command] for the previous NAVSIM frame and now (DrivoR layout,
     pose in the current ego frame, current = 0 0 0). DrivoR reads only the last row (full_history_status false); CEM
     reads the last row's speed / acceleration and the heading change from the previous row (past yaw rate). The
     previous row carries the current velocity / acceleration (EgoTrack keeps no older ones; nothing reads them).
  3. drivor_cem_standalone.cem_refine_with_drivor: proposals = the 64 candidates, anchor = the argmax plan, both
     subsampled to DrivoR's 8 poses at 0.5 s (indices 4, 9, .. 39 of the 40 poses at 0.1 s); TOAD's defaults:
     5 iterations x 64 samples, 8 elites, comfort 0.05, anchor 0.5, vote=True (the CEM mean is used only where its
     combined score beats the anchor's). The CEM RNG is re-seeded with TOAD's seed 2 at every call (deterministic).
  4. The plan tracked is the refined 8-pose / 0.5 s trajectory when TOAD chose it, else the planner's own 40-pose plan,
     unchanged. Both are model outputs; steer / throttle / brake still come only from the tracker.
Inputs: cameras, ego status (own pose history, velocity, acceleration) and the turn command. No LiDAR (drivoR.yaml
lidar_pc: [], num_lidar 0 checked at load), no target / goal / route point, no centreline.
Weights: DrivoR release "Scaling" nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth (TOAD's default NAVSIM-v2
scorer, EPDMS 54.6; 305,583,881 B, sha256 fecabf4c...), 467/467 tensors loaded strictly (the DINOv2 ViT is inside the
checkpoint; timm's download is skipped as in adapters/drivor.py). Score weights: TOAD's DEFAULT_DRIVOR_OVERRIDES.
Code licence Apache-2.0 (TOAD and DrivoR repos); the checkpoint's own licence is not stated (UNKNOWN).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry

TOAD_REPO = "https://github.com/valeoai/TOAD.git"
TOAD_SHA = "cfa88e008080d0799b2859b5935c257048ec0adf"
PORTABLE = Path("drivor_cem_portable")
STANDALONE = PORTABLE / "navsim" / "agents" / "utils" / "drivor_cem_standalone.py"
CKPT_FILE = "nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth"
CKPT_BYTES = 305_583_881
CKPT_SHA256 = "fecabf4cecae5dee09387f242f139280b13facfea51ab3697af9dd07ae3a1b71"
CKPT_URL = f"https://github.com/valeoai/DrivoR/releases/download/Scaling/{CKPT_FILE}"
WEIGHTS_SUBDIR = "toad"
WEIGHTS_EXPECTED = 467
TOPK = 64
SUBSAMPLE = tuple(range(4, 40, 5))  # 0.5 .. 4.0 s of a 40-pose 0.1 s plan
SCORER_DT = 0.5
SEED = 2
SCORER_CAMS = tuple(c.name for c in registry.get("drivor").cams)  # cam_f0, cam_b0, cam_l0, cam_r0
DEPS_PIP = ("omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3")


def render_scale() -> float:
    raw = os.environ.get("TOAD_RENDER_SCALE", "").strip()
    try:
        v = float(raw) if raw else 0.5
    except ValueError:
        raise SystemExit(f"TOAD_RENDER_SCALE={raw!r}: use 0.25, 0.5 or 1") from None
    if v not in (0.25, 0.5, 1.0):
        raise SystemExit(f"TOAD_RENDER_SCALE={v:g}: use 0.25, 0.5 or 1")
    return v


def ensure_repo(dest: Path) -> Path:
    """valeoai/TOAD at the pinned commit, only drivor_cem_portable/ checked out."""
    if not (dest / STANDALONE).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        subprocess.check_call(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", TOAD_REPO, str(dest)])
        subprocess.check_call(["git", "sparse-checkout", "set", str(PORTABLE)], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != TOAD_SHA:
        subprocess.check_call(["git", "fetch", "--depth", "1", "origin", TOAD_SHA], cwd=dest)
        subprocess.check_call(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", TOAD_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != TOAD_SHA:
        raise SystemExit(f"TOAD HEAD {sha} is not {TOAD_SHA}")
    return dest


def ensure_weights(folder: Path) -> Path:
    path = folder / CKPT_FILE
    if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
        raise FileNotFoundError(f"TOAD scorer weight missing or not {CKPT_BYTES} bytes: {path}. Run ROVER=toad bash "
                                "gpu_jobs/mars-three/download_weights.sh first. No command invented.")
    return path


def ensure_deps(cache: Path) -> dict:
    """adapters/drivor.ensure_deps (timm, einops, safetensors, PyYAML; pytorch_lightning stubbed) + omegaconf (TOAD's
    loader reads drivoR.yaml with OmegaConf), installed --no-deps into cache/toaddeps only when missing."""
    from adapters import drivor

    torch_before = torch.__version__
    deps = drivor.ensure_deps()
    try:
        import omegaconf  # noqa: F401
    except ImportError:
        target = cache / "toaddeps"
        if not (target / "omegaconf").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target",
                                   str(target), *DEPS_PIP])
        sys.path.insert(0, str(target))
    import omegaconf

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {**deps, "omegaconf": omegaconf.__version__}


def load_scorer(repo: Path, ckpt: Path, device: str):
    """TOAD's DrivoR scorer (drivor_cem_standalone defaults: drivoR.yaml + DEFAULT_DRIVOR_OVERRIDES), strict load."""
    from adapters.drivor import no_pretrained_download

    # TOAD's minimal navsim subset (no navsim.common, so not navsim_path.use_navsim): the planner's navsim modules are
    # dropped from sys.modules (its model is already built; its code imports nothing lazily) and this tree goes first.
    root = str((repo / PORTABLE).resolve())
    navsim_path.drop_modules("navsim")
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    from navsim.agents.utils import drivor_cem_standalone as dcs

    torch.manual_seed(SEED)
    cfg = OmegaConf.merge(OmegaConf.load(dcs.DEFAULT_DRIVOR_CONFIG_PATH).config,
                          OmegaConf.create(dict(dcs.DEFAULT_DRIVOR_OVERRIDES)))
    with no_pretrained_download():
        model = DrivoRModel(cfg)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw = blob["state_dict"]
    state = {}
    for k, v in raw.items():
        for p in ("agent._drivor_model.", "_drivor_model."):
            if k.startswith(p):
                k = k[len(p):]
                break
        state[k] = v
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"TOAD DrivoR scorer matched badly: {len(state)} tensors, missing {missing[:6]}, "
                           f"unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.num_cams != 4 or model.num_lidar != 0 or int(model.poses_num) != 8:
        raise RuntimeError(f"TOAD scorer is not the 4-camera, LiDAR-free, 8-pose DrivoR: cams {model.num_cams} "
                           f"lidar {model.num_lidar} poses {model.poses_num}")
    model.to(device)
    info = {"toad_repo_sha": TOAD_SHA, "toad_checkpoint": CKPT_FILE, "toad_weights_matched": f"{len(state)}/{len(own)}",
            "toad_num_cams": int(model.num_cams), "toad_num_lidar": int(model.num_lidar),
            "toad_ckpt_epoch": blob.get("epoch"), "toad_render_scale": render_scale(),
            "toad_overrides": {k: (dict(v) if isinstance(v, dict) else v)
                               for k, v in dcs.DEFAULT_DRIVOR_OVERRIDES.items()}}
    return model, dcs, info


def scorer_cams(ms) -> list:
    """The DrivoR rig (registry 'drivor' cams), scaled by TOAD_RENDER_SCALE."""
    s = render_scale()
    return [ms.navsim_cam(c.name, int(round(c.width * s)), int(round(c.height * s)), yaw_deg=c.yaw_deg,
                          forward=c.forward, up=c.up, pitch_deg=c.pitch_deg, left=c.left)
            for c in registry.get("drivor").cams]


def scorer_images(frame: dict) -> list[np.ndarray]:
    from PIL import Image

    from adapters.drivor import IMG_H, IMG_W

    out = []
    for name in SCORER_CAMS:
        im = frame[name]
        if im.shape[:2] != (IMG_H, IMG_W):
            im = np.asarray(Image.fromarray(im).resize((IMG_W, IMG_H), Image.BICUBIC))
        out.append(im)
    return out


def ego_status(ego: dict) -> torch.Tensor:
    """(1, 2, 11) DrivoR ego status: the previous frame's pose in the current ego frame, then the current 0 0 0."""
    prev = ego["history"][-2]
    tail = [*ego["velocity"], *ego["acceleration"], *ego["command"]]
    rows = [[float(prev[0]), float(prev[1]), float(prev[2]), *tail], [0.0, 0.0, 0.0, *tail]]
    t = torch.tensor(rows, dtype=torch.float32)[None]
    if t.shape != (1, 2, 11):
        raise ValueError(f"ego status {tuple(t.shape)}")
    return t


def subsample(traj: torch.Tensor) -> torch.Tensor:
    """(..., 40, 3) at 0.1 s -> (..., 8, 3) at 0.5 s."""
    if traj.shape[-2] != 40:
        raise ValueError(f"expected 40 poses, got {tuple(traj.shape)}")
    return traj[..., list(SUBSAMPLE), :]


class Toad:
    """Wraps infer.run_mars's call_planner. 'topk_of()' returns the planner's last top-K export {indices, trajectories
    (1, K, 40, 3), scores}; 'render_scorer()' returns the DrivoR-rig frame at the current pose."""

    def __init__(self, call, topk_of, render_scorer, scorer, dcs, device: str) -> None:
        self.call, self.topk_of, self.render_scorer = call, topk_of, render_scorer
        self.scorer, self.dcs, self.device = scorer, dcs, device
        self.calls = 0
        self.render_s = 0.0
        self.refine_s = 0.0

    def __call__(self, history, ego: dict):
        from adapters.drivor import image_tensor

        trajectory, dt, extra, prov = self.call(history, ego)
        top = self.topk_of()
        if top is None or "trajectories" not in top:
            raise RuntimeError("TOAD=1: the planner exported no top-K candidates")
        t0 = time.time()
        frame = self.render_scorer()
        self.render_s += time.time() - t0
        t1 = time.time()
        feats = {"drivor_image": image_tensor(scorer_images(frame)).to(self.device),
                 "drivor_ego_status": ego_status(ego).to(self.device)}
        proposals = subsample(top["trajectories"].float()).to(self.device)        # (1, K, 8, 3)
        anchor = subsample(trajectory.float()).to(self.device)                     # (1, 8, 3)
        devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(SEED)
            out = self.dcs.cem_refine_with_drivor(self.scorer, feats, proposals=proposals, best_traj=anchor)
        self.refine_s += time.time() - t1
        use = bool(out["use_cem"][0])
        refined = out["trajectory"].detach().float().cpu()
        cem = out["cem_trajectory"].detach().float().cpu()
        if not torch.isfinite(refined).all():
            raise RuntimeError("TOAD trajectory is not finite")
        a_cpu = anchor.cpu()
        shift = (cem[0, :, :2] - a_cpu[0, :, :2]).norm(dim=-1)
        rec = {"use_cem": use, "cem_score": round(float(out["cem_score"][0]), 4),
               "anchor_score": round(float(out["anchor_score"][0]), 4), "topk": int(proposals.shape[1]),
               "topk_indices_head": [int(i) for i in top["indices"][:8]],
               "anchor_0p5s": [[round(v, 4) for v in p] for p in a_cpu[0].tolist()],
               "cem_0p5s": [[round(v, 4) for v in p] for p in cem[0].tolist()],
               "cem_shift_m": {"mean": round(float(shift.mean()), 4), "max": round(float(shift.max()), 4),
                               "lat_at_4s": round(float(cem[0, -1, 1] - a_cpu[0, -1, 1]), 4)},
               "plan_used": "toad_cem_8x0.5s" if use else "planner_40x0.1s"}
        self.calls += 1
        if use:
            return refined, SCORER_DT, {**extra, "toad": rec}, prov
        return trajectory, dt, {**extra, "toad": rec}, prov
