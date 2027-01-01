"""CNX-BEV-KIN v1 adapter (r35, ROVER=visual_cnxbevkin).

Spec: Idea Creator's range_iter/r35_cnx_bev_kin_v1_20270101.md.
End-to-end trained local ConvNeXt-Tiny (timm convnext_tiny.fb_in22k_ft_in1k, MIT) stages 0-1 encoder (stride 8, 192 ch,
32x128 on the 256x1024 stitch, no resize) + exact deploy vehicle-camera-calibrated ELR ground-plane
lift (ELR.SAMPLE_GRID, 33x25 ego ground grid X in [0..32] m, Y in [-12..12] m, 0 learnable lift params) +
BEV tokeniser (99 tokens + analytic metric coords) + command-neutral mirror-tied 2-layer cross-attention decoder
(d=128, 4 heads, status vx/vy only) -> unicycle (ds, kap, ramp) + r31 command-odd heading bias + SCR offset off*smoothstep(t/2 s); w=1.

Uses the exact same deploy camera calibration and 256x1024 camera stitch as ELR (cam_l0 272x256, cam_f0 480x256,
cam_r0 272x256, zoom 1.00). Strictly FP32 on CPU and CUDA. Stateless.
Checkpoint: cache/weights/visual_cnxbevkin/head.pt (or VISUAL_CNXBEVKIN_HEAD). Private; no download.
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
import visual_elr_model as ELR
import visual_cnxbevkin_model as CNX
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

ENCODER_MODEL_ID = CNX.HF_REPO
ENCODER_PRETRAINED_SHA256 = CNX.ENCODER_SHA256


class VisualCnxBevKinAdapter(Adapter):
    """CNX-BEV-KIN v1 adapter: 3 deploy-calibrated cameras (256x1024 stitch) + ego status -> (1, 8, 3) plan (FP32)."""

    head_format = CNX.HEAD_FORMAT
    head_arm = CNX.ARM
    head_env = "VISUAL_CNXBEVKIN_HEAD"
    rover_name = "visual_cnxbevkin"

    def head_path(self) -> Path:
        env = os.environ.get(self.head_env, "").strip()
        if env:
            p = Path(env)
            return p if p.is_absolute() else self.cache / "weights" / self.rover_name / env
        return self.cache / "weights" / self.rover_name / "head.pt"

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained CNX-BEV-KIN v1 checkpoint (head_CNXBEVKINv1.pt) is not in place. "
                f"It has no download source; copy it there or set {self.head_env}. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess

            pins = self.cache / "pip_constraints_visual_cnxbevkin.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        head_file = self.head_path()
        ck = torch.load(head_file, map_location="cpu", weights_only=True)
        if ck.get("format") != self.head_format:
            raise RuntimeError(f"{head_file}: format {ck.get('format')!r}, expected {self.head_format!r}")
        if ck.get("arm") != self.head_arm:
            raise RuntimeError(f"{head_file}: arm {ck.get('arm')!r}, expected {self.head_arm!r}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{head_file}: symmetric {ck.get('symmetric')!r}, CNX-BEV-KIN v1 is always mirror-tied")
        if "encoder_state_dict" not in ck:
            raise RuntimeError(f"{head_file}: no encoder_state_dict (CNX-BEV-KIN v1 carries its trained ConvNeXt stages 0-1)")
        emeta = ck.get("encoder", {})
        if emeta.get("pretrained_sha256", ENCODER_PRETRAINED_SHA256) != ENCODER_PRETRAINED_SHA256:
            raise RuntimeError("CNX-BEV-KIN v1 encoder was initialised from different public weights than pinned ConvNeXt-Tiny")
        self.input_zoom = float(ck["input_zoom"])
        self.train_zoom = float(ck["train_zoom"])
        if self.input_zoom != 1.0 or self.train_zoom != 1.0:
            raise RuntimeError(f"{head_file}: train_zoom/input_zoom must be 1.00 for CNX-BEV-KIN v1")
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{head_file}: mask_accel must be True")

        head = CNX.make_head()
        head.load_state_dict(ck["state_dict"], strict=True)
        encoder = CNX.build_encoder(None, pretrained=False)
        encoder.load_state_dict(ck["encoder_state_dict"], strict=True)
        self.model = CNX.VisualCnxBevKin(encoder, head, mask_accel=self.mask_accel).eval().to(self.device).float()
        self.prepare_preprocess()

        sha = H.sha256_file(head_file)
        self.info = {
            "head": head_file.name,
            "head_sha256": sha,
            "weights_sha256": sha,
            "format": self.head_format,
            "arm": self.head_arm,
            "symmetric": True,
            "encoder": ENCODER_MODEL_ID,
            "encoder_pretrained_sha256": ENCODER_PRETRAINED_SHA256,
            "encoder_trained_end_to_end": True,
            "encoder_source": "encoder_state_dict inside the checkpoint (trained ConvNeXt-Tiny stages 0-1)",
            "device": self.device,
            "dtype": "fp32",
            "memory": "none",
            "train_zoom": self.train_zoom,
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "shrinkage": False,
            "calibration_source": CNX.CALIBRATION_SOURCE,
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
            raise RuntimeError(f"visual_cnxbevkin stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device, dtype=torch.float32)
        x = CNX.stitch_to_cnx_input(st).float()
        u = inputs["status"].to(self.device, dtype=torch.float32)
        plan = self.model(x, u).float().cpu()
        extra = {"mirror_tied": True, "visual_cnxbevkin": {"memory": "none", "format": self.head_format}}
        if os.environ.get("VISUAL_CNXBEVKIN_CHECK") == "1" or os.environ.get("VISUAL_SCR_CNCB_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_cnxbevkin plan {tuple(plan.shape)} or non-finite")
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
