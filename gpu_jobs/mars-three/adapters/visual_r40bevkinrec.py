"""Adapter for r40 BEV-KIN-REC v1 (Branch A, rover visual_r40bevkinrec).

Frozen B2 v6.3 DINOv2 ViT-S/14 trunk + R40BevKinRecHead (two-query metric-BEV decoder +
differentiable cubic Hermite lateral recovery). 256x1024 NAVSIM 3-camera stitch, zoom 1.00,
mask_accel = True, exact fp32 mirror-tied forward. Stateless.
Checkpoint: cache/weights/visual_r40bevkinrec/head.pt (or VISUAL_R40BEVKINREC_HEAD). Private; no download.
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
import visual_r40bevkinrec_model as R40
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


class VisualR40BevKinRecAdapter(Adapter):
    """r40 BEV-KIN-REC v1 adapter: 3 deploy-calibrated cameras (256x1024) + ego status -> (1, 8, 3) plan (FP32)."""

    head_format = R40.HEAD_FORMAT
    head_arm = R40.ARM
    head_env = "VISUAL_R40BEVKINREC_HEAD"
    rover_name = "visual_r40bevkinrec"
    mask_accel = True

    def head_path(self) -> Path:
        env = os.environ.get(self.head_env, "").strip()
        if env:
            p = Path(env)
            return p if p.is_absolute() else self.cache / "weights" / self.rover_name / env
        return self.cache / "weights" / self.rover_name / "head.pt"

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained r40 BEV-KIN-REC v1 checkpoint (head_R40BEVKINREC.pt) "
                f"is not in place. Set {self.head_env} or copy it there. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess

            pins = self.cache / "pip_constraints_visual_r40bevkinrec.txt"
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
            raise RuntimeError(f"{head_file}: symmetric must be True")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{head_file}: missing trunk_state_dict")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("r40 trunk was initialised from different public weights than pinned DINOv2")
        if "input_zoom" not in ck or abs(float(ck["input_zoom"]) - R40.INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: input_zoom {ck.get('input_zoom')!r}, expected {R40.INPUT_ZOOM}")
        if "train_zoom" not in ck or abs(float(ck["train_zoom"]) - R40.TRAIN_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: train_zoom {ck.get('train_zoom')!r}, expected {R40.TRAIN_ZOOM}")
        if ck.get("distillation") is not False or ck.get("teacher") is not None:
            raise RuntimeError(f"{head_file}: distillation/teacher not allowed in r40")
        self.input_zoom = float(ck["input_zoom"])
        self.train_zoom = float(ck["train_zoom"])
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{head_file}: mask_accel must be True")

        head = R40.R40BevKinRecHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.model = R40.VisualR40BevKinRec(trunk, head, mask_accel=self.mask_accel).eval().to(self.device).float()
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
            "device": self.device,
            "dtype": "fp32",
            "memory": "none",
            "train_zoom": self.train_zoom,
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "n_head_params": sum(p.numel() for p in head.parameters()),
            "torch_version": ck.get("torch_version"),
        }

    def prepare_preprocess(self) -> None:
        self.prep_ready = True

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        f = frames[-1]
        stitch = np.concatenate([f["cam_l0"], f["cam_f0"], f["cam_r0"]], axis=1)
        if stitch.shape != (LTF.CAM_H, LTF.CAM_W, 3):
            raise RuntimeError(f"{self.rover_name} stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.zeros(2, dtype=torch.float32) if self.mask_accel else torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device, dtype=torch.float32)
        x = MT.stitch_to_trunk_input(st).float()
        u = inputs["status"].to(self.device, dtype=torch.float32)
        plan = self.model(x, u).float().cpu()
        extra = {"mirror_tied": True, "visual_r40bevkinrec": {"memory": "none", "format": self.head_format}}
        if os.environ.get("VISUAL_R40BEVKINREC_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"{self.rover_name} plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def command_for(self, hint: str | None) -> list[float]:
        return legacy_single_command(hint)
