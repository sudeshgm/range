"""LaGym (OpenDriveLab/LaGym @bf65a35) as a Range rover: ROVER=lagym. Plain zero-shot inference of the released
NAVSIM planner, no adaptation.

Model (scripts/submission/run_submission.sh, navsim/agents/lagym): DINOv2 ViT-B/14 with 4 registers encodes 3 cameras
(cam_l0, cam_f0, cam_r0) x 4 context frames, each cv2.resize to 448x224 INTER_CUBIC and ImageNet-normalised ->
latent world model memory -> diffusion planning head (8 denoising steps, seed 0). The default NAVSIM submission
enables reward-guided search (ENABLE_SEARCH=true): 5 x 3 candidates with lateral guidance, scored by the world
model + reward model (lagym_wm_reward.ckpt is loaded through agent.config.reward.checkpoint_path =
${agent.checkpoint_path}, i.e. the planner checkpoint must carry the reward weights, or the separate file is used
if the loader resolves it). This adapter keeps the default (search on).
Ego status: 4 frames of velocity (2) + acceleration (2) + NAVSIM driving command (4); the planning head reads the
current frame only (ego_status[:, -1]). Search also reads camera intrinsics (scaled to 448x224) and
camera-to-ego transforms. NO goal, NO route, NO map, NO LiDAR.
Plan: 8 poses at 0.5 s, x, y, heading.

Weights: https://huggingface.co/BobXie/LaGym-ckpts is GATED (automatic approval after accepting the terms). On
2 Jan 2027 the box had no Hugging Face login and the download returned HTTP 401, so the planner weights could not be
fetched or matched. Access must be requested by Sudesh; this adapter does not request it. Expected files:
lagym_planner_avgpool.ckpt (322 326 027 B, the NAVSIM submission default), lagym_wm_reward.ckpt (352 123 893 B).
DINOv2 backbone: https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth, sha256
73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71 (public), placed at <repo>/ckpts/ as the code reads
"./ckpts/dinov2_vitb14_reg4_pretrain.pth".
Calibration: search uses each scene's NAVSIM intrinsics and sensor2lidar. Range renders the NAVSIM rig, so the
adapter uses one real OpenScene private_test_e2e frame's calibration (frame 100) for l0, f0, r0, scaled to 448x224.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("lagym")
REPO = SPEC.repo
REPO_SHA = SPEC.repo_sha
CAMS = ("cam_l0", "cam_f0", "cam_r0")
HISTORY = 4
IMG_H, IMG_W = 224, 448
DINO_NAME = "dinov2_vitb14_reg4_pretrain.pth"
DINO_SHA256 = "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71"
PLANNER = "lagym_planner_avgpool.ckpt"
NUPLAN_CANDIDATES = ("/tmp/nonexistent/repos/wam_flow/nuplan-devkit", "/workspace/range-adapters-src/iPad/nuplan-devkit")

# OpenScene private_test_e2e frame 100: K (3x3), sensor2lidar rotation (3x3), translation (3), cameras l0, f0, r0.
CALIB = {
    "cam_l0": ([1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0],
               [0.818201279381714, -0.008586828042568963, 0.5748677524459819, -0.5748187322255959,
                -0.03205399732460145, 0.8176527174406467, 0.0114057661157011, -0.9994492521582488,
                -0.031162491229555615],
               [1.671347816863085, 0.14817593532432552, 1.5659265123602493]),
    "cam_f0": ([1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0],
               [-0.003956691641335189, -0.039694429471429434, 0.9992040316472875, -0.9997149629613722,
                -0.02336898277951116, -0.004887072231260841, 0.023544371352789105, -0.9989385581269696,
                -0.03959065122997264],
               [1.6643303530442424, -0.0013237961817527174, 1.5719019964545937]),
    "cam_r0": ([1545.0, 0.0, 960.0, 0.0, 1545.0, 560.0, 0.0, 0.0, 1.0],
               [-0.823884768195253, 0.0012449948528927089, 0.5667559781102183, -0.5665246702445769,
                0.026842322888344178, -0.823607484003291, -0.016238434041721834, -0.999638904649961,
                -0.02140966067219436],
               [1.6501422728171913, -0.15405895761294897, 1.5644483273542655]),
}


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_repo(cache: Path) -> Path:
    dest = cache / "LaGym"
    if not (dest / "navsim" / "agents" / "lagym" / "lagym_agent.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--quiet", REPO, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        run(["git", "fetch", "--quiet", "--depth", "1", "origin", REPO_SHA], cwd=dest)
        run(["git", "checkout", "--quiet", REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != REPO_SHA:
        raise SystemExit(f"LaGym HEAD {sha} is not {REPO_SHA}")
    return dest


def build_agent(repo: Path, planner: Path, device: str):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    real = "nuplan" in sys.modules and sys.modules["nuplan"].__file__ is not None
    if not real:
        import importlib.util

        real = importlib.util.find_spec("nuplan") is not None
    if not real:
        for cand in NUPLAN_CANDIDATES:
            if (Path(cand) / "nuplan" / "common" / "actor_state" / "state_representation.py").exists():
                sys.path.append(str(cand))
                break
        try:
            import nuplan  # noqa: F401
            real = True
        except ImportError:
            real = False
    if not real:
        navsim_path.stub_nuplan_for_pad()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(repo / "navsim/planning/script/config/common/agent/lagym_agent.yaml")
    # scripts/submission/run_submission.sh defaults: search enabled, reward checkpoint = planner checkpoint
    cfg.config.reward.enabled = True
    cfg.config.planning.search.navsim.enabled = True
    cfg.config.reward.checkpoint_path = str(planner) if planner else ""
    dino_src = None
    for w in SPEC.weights:
        p = None
        if DINO_NAME in w.files:
            p = w
    prev = os.getcwd()
    os.chdir(repo)
    try:
        agent = instantiate(cfg, checkpoint_path=str(planner) if planner else None, device=device)
        agent.initialize()
    finally:
        os.chdir(prev)
    agent.eval()
    return agent


def image_tensor(img: np.ndarray) -> torch.Tensor:
    import cv2

    resized = cv2.resize(np.asarray(img, dtype=np.uint8), (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC)
    t = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (t - mean) / std


def calibration_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    ks, ts = [], []
    for c in CAMS:
        k, r, t = CALIB[c]
        k = np.asarray(k, dtype=np.float32).reshape(3, 3).copy()
        k[0, :] *= IMG_W / 1920.0
        k[1, :] *= IMG_H / 1080.0
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = np.asarray(r, dtype=np.float32).reshape(3, 3)
        m[:3, 3] = np.asarray(t, dtype=np.float32)
        ks.append(torch.from_numpy(k))
        ts.append(torch.from_numpy(m))
    return torch.stack(ks), torch.stack(ts)


class LaGymAdapter(Adapter):
    def weight_paths(self) -> tuple[Path, Path]:
        root = self.cache / "weights"
        planner = root / "lagym" / PLANNER
        dino = None
        for w in SPEC.weights:
            for f in w.files:
                if f.endswith(DINO_NAME):
                    dino = root / w.subdir / f
        if not planner.exists():
            raise FileNotFoundError(f"LaGym planner weight missing: expected {planner}. BobXie/LaGym-ckpts is gated; "
                                    "access must be requested by the account owner. No command invented.")
        if dino is None or not dino.exists():
            raise FileNotFoundError(f"LaGym DINOv2 weight missing: expected {dino}.")
        return planner, dino

    def setup(self) -> None:
        self.planner, self.dino = self.weight_paths()
        self.repo = ensure_repo(self.cache)
        if _sha256(self.dino) != DINO_SHA256:
            raise RuntimeError("LaGym DINOv2 weights sha256 mismatch")
        dst = self.repo / "ckpts" / DINO_NAME
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(self.dino, dst)

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_agent(self.repo, self.planner, self.device)
        n = sum(p.numel() for p in self.model.parameters())
        self.info = {"checkpoint": self.planner.name, "repo_sha": REPO_SHA, "device": f"{self.device} fp32",
                     "params_m": round(n / 1e6, 1), "search": "NAVSIM reward-guided search on (submission default)"}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        hist = list(frames)[-HISTORY:]
        hist = [hist[0]] * (HISTORY - len(hist)) + hist
        imgs = torch.stack([torch.stack([image_tensor(fr[c]) for c in CAMS]) for fr in hist])
        k, t = calibration_tensors()
        status = torch.cat([torch.tensor(ego["velocity"], dtype=torch.float32).ravel()[:2],
                            torch.tensor(ego["acceleration"], dtype=torch.float32).ravel()[:2],
                            torch.tensor(ego["command"], dtype=torch.float32).ravel()[:4]])
        return {"lagym_context_images": imgs[None],
                "lagym_context_intrinsics": k[None, None].repeat(1, HISTORY, 1, 1, 1),
                "lagym_context_camera_to_ego": t[None, None].repeat(1, HISTORY, 1, 1, 1),
                "lagym_ego_status": status[None, None].repeat(1, HISTORY, 1)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        feats = {k: v.to(self.device) for k, v in inputs.items()}
        rt = self.model
        with torch.no_grad():
            context = rt.observation_encoder(feats["lagym_context_images"].float())
            ego_status = feats["lagym_ego_status"].float()
            if rt._config.planning.search.navsim.enabled:
                _, _, traj = rt.navsim_search.search_candidates(
                    context=context, ego_status=ego_status,
                    spatial_calibration=rt._spatial_calibration(feats))
            else:
                _, _, traj = rt._closed_loop_predict(context=context, ego_status=ego_status, trajectory_target=None)
        traj = traj[:, : rt.num_eval_poses].detach().float().cpu()
        if tuple(traj.shape[-2:]) != (8, 3) or not torch.isfinite(traj).all():
            raise RuntimeError(f"LaGym trajectory {tuple(traj.shape)} is not finite (B, 8, 3)")
        return traj, {}

    def single(self) -> dict:
        self.open()
        gray = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        frames = [{c: gray for c in CAMS}] * HISTORY
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        plan, extra, _rec = self.step(frames, ego)
        return {"state": "loaded", "command": legacy_single_command(plan.trajectory), **self.info,
                "input": "uniform grey 1920x1080 x3 cams (l0 f0 r0) x4 frames, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
