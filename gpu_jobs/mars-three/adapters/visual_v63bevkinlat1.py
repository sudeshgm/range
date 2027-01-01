"""V63-BEV-KIN v1.1 adapter (r33b, ROVER=visual_v63bevkinlat1).

Spec copy: Idea Creator's range_iter/r33b_v63_bev_kin_v1_1_20270101.md (base r33_v63_bev_kin_v1_20260101.md).
r33b = r33 + r31 456-param command-odd heading bias dpsi_bias(cmd, vx) + SCR/CNCB offset off*smoothstep(t/2 s).
Frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 patch tokens) + exact deploy vehicle-camera-calibrated ELR ground-plane
lift (ELR.SAMPLE_GRID, 33x25 ego ground grid X in [0..32] m, Y in [-12..12] m, 0 learnable lift params) +
BEV tokeniser (99 tokens + analytic metric coords) + command-neutral mirror-tied 2-layer cross-attention decoder
(d=128, 4 heads, status vx/vy only) -> unicycle (ds, kap, ramp) + r31 command-odd heading bias + SCR offset off*smoothstep(t/2 s); w=1.

Uses the exact same deploy camera calibration and 256x1024 camera stitch as ELR (cam_l0 272x256, cam_f0 480x256,
cam_r0 272x256, zoom 1.00). Strictly FP32 on CPU and CUDA. Stateless.
Checkpoint: cache/weights/visual_v63bevkinlat1/head.pt (or VISUAL_V63BEVKINLAT1_HEAD). Private; no download.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent.parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mirror_tied_model as MT
import provenance as H
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_v63bevkin11_model as BEVKIN
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


class VisualV63BevKinLat1Adapter(Adapter):
    """V63-BEV-KIN v1.1 adapter: 3 deploy-calibrated cameras (256x1024 stitch) + ego status -> (1, 8, 3) plan (FP32)."""

    head_format = BEVKIN.HEAD_FORMAT
    head_arm = BEVKIN.ARM
    head_env = "VISUAL_V63BEVKINLAT1_HEAD"
    rover_name = "visual_v63bevkinlat1"

    def head_path(self) -> Path:
        env = os.environ.get(self.head_env, "").strip()
        if env:
            p = Path(env)
            return p if p.is_absolute() else self.cache / "weights" / self.rover_name / env
        return self.cache / "weights" / self.rover_name / "head.pt"

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained V63-BEV-KIN v1.1 checkpoint (head_V63BEVKINv1_1.pt) is not in place. "
                f"It has no download source; copy it there or set {self.head_env}. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess

            pins = self.cache / "pip_constraints_visual_v63bevkinlat1.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm==1.0.32"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        head_file = self.head_path()
        ck = torch.load(head_file, map_location="cpu", weights_only=True)
        if ck.get("format") != self.head_format:
            raise RuntimeError(f"{head_file}: format {ck.get('format')!r}, expected {self.head_format!r}")
        if ck.get("arm") != self.head_arm:
            raise RuntimeError(f"{head_file}: arm {ck.get('arm')!r}, expected {self.head_arm!r}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{head_file}: symmetric {ck.get('symmetric')!r}, V63-BEV-KIN v1.1 is always mirror-tied")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{head_file}: no trunk_state_dict (V63-BEV-KIN v1.1 carries its frozen v6.3 trunk)")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("V63-BEV-KIN v1.1 trunk was initialised from different public weights than pinned DINOv2")
        if "input_zoom" not in ck or abs(float(ck["input_zoom"]) - BEVKIN.INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: input_zoom {ck.get('input_zoom')!r}, expected {BEVKIN.INPUT_ZOOM}")
        if "train_zoom" not in ck or abs(float(ck["train_zoom"]) - BEVKIN.TRAIN_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: train_zoom {ck.get('train_zoom')!r}, expected {BEVKIN.TRAIN_ZOOM}")
        if ck.get("shrinkage") is not False:
            raise RuntimeError(f"{head_file}: shrinkage {ck.get('shrinkage')!r}, expected False")
        if ck.get("distillation") is not False or ck.get("teacher") is not None:
            raise RuntimeError(f"{head_file}: distillation/teacher not allowed in V63-BEV-KIN v1.1")
        self.input_zoom = float(ck["input_zoom"])
        self.train_zoom = float(ck["train_zoom"])
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{head_file}: mask_accel must be True")

        head = BEVKIN.V63BevKin11Head()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.model = BEVKIN.VisualV63BevKin11(trunk, head, mask_accel=self.mask_accel).eval().to(self.device).float()
        self.prepare_preprocess()

        sha = H.sha256_file(head_file)
        self.info = {
            "head": head_file.name,
            "head_sha256": sha,
            "weights_sha256": sha,
            "format": self.head_format,
            "arm": self.head_arm,
            "symmetric": True,
            "trunk": TRUNK_MODEL_ID,
            "trunk_revision": TRUNK_REVISION,
            "trunk_init_sha256": TRUNK_SHA256,
            "trunk_unfrozen_in_training": tmeta.get("unfrozen", ""),
            "trunk_source": "trunk_state_dict inside the checkpoint (frozen v6.3 trunk)",
            "device": self.device,
            "dtype": "fp32",
            "memory": "none",
            "train_zoom": self.train_zoom,
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "shrinkage": False,
            "calibration_source": BEVKIN.CALIBRATION_SOURCE,
            "grid_visible_frac": float(ELR.GRID_VISIBLE_FRAC),
            "n_head_params": sum(p.numel() for p in head.parameters()),
            "torch_version": ck.get("torch_version"),
        }

    def prepare_preprocess(self) -> None:
        self.prep_ready = True

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        f = frames[-1]
        stitch = np.concatenate([f["cam_l0"], f["cam_f0"], f["cam_r0"]], axis=1)
        if stitch.shape != (LTF.CAM_H, LTF.CAM_W, 3):
            raise RuntimeError(f"visual_v63bevkinlat1 stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device, dtype=torch.float32)
        x = MT.stitch_to_trunk_input(st).float()
        u = inputs["status"].to(self.device, dtype=torch.float32)
        plan = self.model(x, u).float().cpu()
        extra = {"mirror_tied": True, "visual_v63bevkinlat1": {"memory": "none", "format": self.head_format}}
        if os.environ.get("VISUAL_V63BEVKIN11_CHECK") == "1" or os.environ.get("VISUAL_SCR_CNCB_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_v63bevkinlat1 plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        self.reset()
        plan, extra, _rec = self.step(frames, ego)
        return {
            "command": legacy_single_command(plan.trajectory),
            "state": "loaded",
            **self.info,
            "input": "gradient stitch, straight command, zero speed",
            "poses": int(plan.trajectory.shape[1]),
            "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()],
            **extra,
        }


class VisualV63BevKinLat1S40Adapter(VisualV63BevKinLat1Adapter):
    """Seed-40 replicate of the unchanged V63-BEV-KIN-LAT v1 adapter."""

    head_env = "VISUAL_V63BEVKINLAT1S40_HEAD"
    rover_name = "visual_v63bevkinlat1s40"
