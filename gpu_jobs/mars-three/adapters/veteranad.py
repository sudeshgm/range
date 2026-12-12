"""VeteranAD+ (Zhang et al., "Perception in Plan: Coupled Perception and Planning for End-to-End Autonomous Driving",
AAAI 2026, arXiv 2508.11488; the 2025-12 "+" release built on iPad's code; LogosIntelligenceLab/VeteranAD @5f4efb5d, navsim/agents/pad). iPad's PadModel (ResNet-34 image
encoder on b0 | f0 | l0 | r0, 4 iterative proposal refiners, 20 proposals x 8 poses, a PDM-score scorer) plus
VeteranAD's lift-splat BEV (the encoder's own ResNet-34 stride-8/16 features of f0, l0, r0 lifted through the camera
intrinsics / extrinsics, 0.25 m grid, 32 m ahead, +-32 m) and its autoregressive perceive-plan decoder, which refines the
20 proposals; the plan is the refined proposal with the highest predicted PDM score. Camera only, NAVSIM navtrain.

Official inference path (pad_features.PadFeatureBuilder.compute_features + pad_model.PadModel.forward):
  camera_feature   iPad's _get_bev_feature: b0, f0, l0, r0 at 0.4 x 1920x1080 = 768x432, mmcv imnormalize to_rgb,
                   pad to 448 rows (adapters/ipad.py ipad_camera_feature, unchanged)
  lidar2img/img_shape  iPad's rig for the image encoder (adapters/ipad.py ipad_rig 768x432, padded 448)
  ego_status       iPad's: pose(3) of the current frame (0, 0, 0) + velocity(2) + acceleration(2) + command(4)
  status_feature   command(4) + velocity(2) + acceleration(2)
  intrinsics       f0, l0, r0: K (f = 1545 px, c = 960, 560 at 1920x1080, as ipad_rig) x 0.4, crop (0, 0)
  extrinsics       f0, l0, r0 sensor2lidar (camera x right, y down, z forward -> NAVSIM lidar frame), the rig cams
  future_egomotion get_future_egomotion with one history frame: the identity -> zeros(6) (official, one frame)
Deviations (none changes a weight): ImgEncoder's torch.load("ckpts/resnet34-333f7ec4.pth") ImageNet init is skipped;
every tensor then comes from the checkpoint (strict 771/771). CPU fp32 like the ipad adapter (mmcv's compiled
deformable-attention kernel is not built; the pure-PyTorch path is the same math).
"""

from __future__ import annotations

import math
import os
import subprocess
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import navsim_path
import registry
from adapters import hydra_mdp as H
from adapters import ipad as I
from adapters.base import Adapter, legacy_single_command, run

SPEC = registry.get("veteranad")
CKPT_FILE = SPEC.weights[0].files[0]  # VeteranAD.ckpt
CKPT_BYTES = 502_575_236
CKPT_SHA256 = dict(SPEC.weights[0].known_sha256)[CKPT_FILE]
CAMS = tuple(c.name for c in SPEC.cams)  # b0, f0, l0, r0 (iPad's order); LSS uses f0, l0, r0
LSS_CAMS = ("cam_f0", "cam_l0", "cam_r0")
WEIGHTS_EXPECTED = 771
SCALE = 0.4
NUM_POSES = 8


def ensure_repo(dest: Path) -> Path:
    """Sparse, blob-filtered clone of navsim/ only (the repo also carries Bench2Drive, nuplan-devkit, ~0.5 GB)."""
    if not (dest / "navsim" / "agents" / "pad" / "pad_model.py").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            subprocess.check_call(["rm", "-rf", str(dest)])
        run(["git", "clone", "--filter=blob:none", "--no-checkout", SPEC.repo, str(dest)])
        run(["git", "sparse-checkout", "set", "--no-cone", "/navsim/"], cwd=dest)
        run(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", SPEC.repo_sha], cwd=dest)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != SPEC.repo_sha:
        raise SystemExit(f"VeteranAD HEAD {sha} is not {SPEC.repo_sha}")
    return dest


@contextmanager
def skip_resnet_init():
    """ImgEncoder loads ckpts/resnet34-333f7ec4.pth (ImageNet) with strict=False before the checkpoint overwrites it."""
    real = torch.load

    def fake(f, *a, **k):
        if isinstance(f, str) and f.endswith("resnet34-333f7ec4.pth"):
            return {}
        return real(f, *a, **k)

    torch.load = fake
    try:
        yield
    finally:
        torch.load = real


def install_bbox_index(repo: Path) -> types.ModuleType:
    """decoder.py imports BoundingBox2DIndex from transfuser_features, which also imports nuplan maps and shapely
    (training targets only). VeteranAD's class is a plain IntEnum with POINT() / STATE_SE2() classmethods: load just
    that official class body (ltf._official_source) into the module."""
    import ast
    import sys
    from enum import IntEnum

    import adapters.ltf as ltf

    rel = Path("navsim/agents/transfuser/transfuser_features.py")
    name = "navsim.agents.transfuser.transfuser_features"
    mod = types.ModuleType(name)
    mod.__file__ = str(repo / rel)
    mod.__dict__["IntEnum"] = IntEnum
    exec(compile(ast.unparse(ltf._official_source(repo, ("BoundingBox2DIndex",), rel)), mod.__file__, "exec"),
         mod.__dict__)  # noqa: S102 - the official class body
    idx = mod.BoundingBox2DIndex
    if (idx.POINT(), int(idx.HEADING), idx.size()) != (slice(0, 2), 2, 5):
        raise RuntimeError("VeteranAD BoundingBox2DIndex unexpected")
    sys.modules[name] = mod
    return mod


def load_model(repo: Path, ckpt_path: Path) -> tuple[torch.nn.Module, dict]:
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    os.environ.setdefault("MPLBACKEND", "Agg")
    install_bbox_index(repo)  # decoder.py imports BoundingBox2DIndex from transfuser_features
    from navsim.agents.pad.navsim_config import PadConfig
    from navsim.agents.pad.pad_model import PadModel

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    raw = blob["state_dict"]
    state = {k[len("agent._pad_model."):]: v for k, v in raw.items() if k.startswith("agent._pad_model.")}
    config = PadConfig()  # navsim_agent.yaml: defaults, latent False, 4 s at 0.5 s
    config.b2d = False
    config.latent = False
    I.pad_config_from_ckpt(config, state)
    with skip_resnet_init():
        model = PadModel(config)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith("agent._pad_model.")] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != WEIGHTS_EXPECTED or len(own) != WEIGHTS_EXPECTED:
        raise RuntimeError(f"VeteranAD checkpoint matched badly: {len(state)} tensors (model {len(own)}), missing "
                           f"{missing[:6]}, unexpected {unexpected[:6]}, wrong shape {wrong[:6]}")
    model.load_state_dict(state, strict=True)
    model.float().eval()
    info = {"weights_matched": f"{len(state)}/{len(own)}", "params": int(sum(p.numel() for p in model.parameters())),
            "proposal_num": int(config.proposal_num), "ref_num": int(config.ref_num),
            "lift_x_bound": list(config.LIFT_X_BOUND), "ckpt_epoch": blob.get("epoch"),
            "ckpt_global_step": blob.get("global_step")}
    return model, info


def lss_rig() -> tuple[torch.Tensor, torch.Tensor]:
    """intrinsics (1, 1, 3, 3, 3) and extrinsics (1, 1, 3, 4, 4) for f0, l0, r0, built like pad_features
    _get_intrinsics_feature / _get_extrinsics_feature from the rig the cameras are rendered at."""
    poses = dict(zip(I.IPAD_CAMS, I.ipad_cam_poses("navsim")))
    ks, es = [], []
    for name in LSS_CAMS:
        yaw_deg, pitch_deg, tr = poses[name]
        k = torch.tensor([[1545.0, 0.0, 960.0], [0.0, 1545.0, 560.0], [0.0, 0.0, 1.0]])
        k[0, 0] *= SCALE; k[0, 2] *= SCALE; k[1, 1] *= SCALE; k[1, 2] *= SCALE  # update_intrinsics, crop 0, 0
        yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
        fwd = torch.tensor([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)],
                           dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.linalg.cross(fwd, right)
        e = torch.eye(4, dtype=torch.float64)
        e[:3, 0], e[:3, 1], e[:3, 2] = right, down, fwd
        e[:3, 3] = torch.tensor(tr, dtype=torch.float64)
        ks.append(k)
        es.append(e.float())
    return torch.stack(ks)[None, None], torch.stack(es)[None, None]


def forward(model: torch.nn.Module, inputs: dict) -> tuple[torch.Tensor, dict]:
    feats = {k: v for k, v in inputs.items()}
    with torch.no_grad():
        out = model(feats)
    trajectory = out["trajectory"].detach().float().cpu()
    if trajectory.shape != (1, NUM_POSES, 3) or not torch.isfinite(trajectory).all():
        raise RuntimeError(f"VeteranAD trajectory {tuple(trajectory.shape)} or non-finite")
    score = out["pdm_score"].detach().float().cpu()
    best = int(torch.argmax(score[0]).item())
    return trajectory, {"proposal": best, "proposals": int(score.shape[1]),
                        "pdm_score": round(float(score[0, best]), 4)}


class VeteranadAdapter(Adapter):
    def setup(self) -> None:
        self.versions = I.ensure_ipad_deps(self.cache)
        self.repo = ensure_repo(self.cache / "veteranad-repo")
        path = self.cache / "weights" / SPEC.weights[0].subdir / CKPT_FILE
        if not (path.is_file() and path.stat().st_size == CKPT_BYTES):
            got = path.stat().st_size if path.is_file() else "missing"
            raise FileNotFoundError(f"VeteranAD weight {path}: size {got}, expected {CKPT_BYTES}. Run "
                                    "ROVER=veteranad bash gpu_jobs/mars-three/download_weights.sh first. No command invented.")
        self.sha = H.sha256_file(path)
        if self.sha != CKPT_SHA256:
            raise RuntimeError(f"{path} sha256 {self.sha} != {CKPT_SHA256}")
        self.ckpt = path

    def load(self) -> None:
        self.model, info = load_model(self.repo, self.ckpt)
        self.prepare_preprocess()
        self.device = "cpu"
        self.info = {**info, "checkpoint": CKPT_FILE, "checkpoint_bytes": CKPT_BYTES, "checkpoint_sha256": self.sha,
                     "repo_sha": SPEC.repo_sha, "device": "cpu fp32", "deps": self.versions}

    def prepare_preprocess(self) -> None:
        self.rig = I.ipad_rig(768, 432, shape=(448, 768))
        self.lss = lss_rig()

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"camera_feature": I.ipad_camera_feature([frames[-1][n] for n in CAMS]),
                "ego_status": torch.cat([torch.zeros(3), vel, acc, cmd])[None, None],
                "status_feature": torch.cat([cmd, vel, acc])[None],
                "lidar2img": self.rig[0], "img_shape": self.rig[1],
                "intrinsics": self.lss[0], "extrinsics": self.lss[1],
                "future_egomotion": torch.zeros(1, 1, 1, 6)}

    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        return forward(self.model, inputs)

    def single(self) -> dict:
        """MODE=single: one forward on a gradient 768x432 frame per camera, straight command, zero speed."""
        if getattr(self, "model", None) is None:  # mmcv registries refuse a second import of the official modules
            self.open()
        grad = np.linspace(50, 200, 768)[None, :, None].repeat(432, 0).repeat(3, 2).astype(np.uint8)
        frames = [{n: grad for n in CAMS}]
        ego = {"command": [0, 1, 0, 0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        trajectory, extra = self.forward(self.preprocess(frames, ego))
        return {"state": "loaded", **self.info, "input": "gradient 768x432 per camera, straight command, zero speed",
                "poses": int(trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in trajectory[0, 0]],
                "last_pose": [round(float(x), 4) for x in trajectory[0, -1]], **extra,
                "command": legacy_single_command(trajectory)}
