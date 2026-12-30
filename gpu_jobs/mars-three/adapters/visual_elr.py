"""Ego-Lifted ResNet Planner (ELR) v1 adapter for Range Mars rover lap.

Spec: Idea Creator's range_iter/r23_ego_lifted_resnet_planner_v1_20261230.md.
End-to-end timm resnet34.a1_in1k (stride 8) lifted onto a 32 m x 24 m ego ground grid at 1 m using camera geometry,
curve-only readout (ds, kap, ramp; no correction offset), scene-independent odd command curvature bias on kap, exact
mirror tie. Stateless. Inputs: 3 cameras (256 x 1024 stitch, zoom 1.00), ego velocity, turn command.

Checkpoint: cache/weights/visual_elr/head.pt (or VISUAL_ELR_HEAD, relative to cache/weights/visual_elr/ or absolute).
Trained head stays private (cc-by-nc-sa-4.0); no download.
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
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

HEAD_FORMAT = ELR.HEAD_FORMAT
ARM = ELR.ARM
INPUT_ZOOM = ELR.INPUT_ZOOM


class VisualElrAdapter(Adapter):
    """Ego-Lifted ResNet v1 adapter: 3 cameras (256x1024 stitch) + ego status + turn command -> (1, 8, 3) plan."""

    head_format = HEAD_FORMAT
    head_arm = ARM
    head_env = "VISUAL_ELR_HEAD"
    rover_name = "visual_elr"

    def head_path(self) -> Path:
        env = os.environ.get(self.head_env, "").strip()
        if env:
            p = Path(env)
            return p if p.is_absolute() else self.cache / "weights" / self.rover_name / env
        return self.cache / "weights" / self.rover_name / "head.pt"

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained ELR v1 checkpoint (head_ELRv1.pt) is not in place. "
                "It has no download source; copy it there or set {self.head_env}. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess

            pins = self.cache / "pip_constraints_visual_elr.txt"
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
            raise RuntimeError(f"{head_file}: symmetric {ck.get('symmetric')!r}, ELR v1 is always mirror-tied")
        if "input_zoom" not in ck:
            raise RuntimeError(f"{head_file}: {self.head_format} checkpoint has no input_zoom")
        self.input_zoom = float(ck["input_zoom"])
        if abs(self.input_zoom - INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: input_zoom {self.input_zoom}, {self.head_format} expects {INPUT_ZOOM}")
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{head_file}: visual_elr requires mask_accel=True")
        if ck.get("teacher") is not None or ck.get("distillation") not in (None, False):
            raise RuntimeError(f"{head_file}: visual_elr checkpoint must have teacher=None and distillation=False")

        self.model = ELR.VisualElr(pretrained=False, mask_accel=self.mask_accel, symmetric=True)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.prepare_preprocess()

        sha = H.sha256_file(head_file)
        self.info = {
            "head": head_file.name,
            "head_sha256": sha,
            "weights_sha256": sha,
            "format": self.head_format,
            "arm": ck["arm"],
            "encoder_model": ck.get("encoder_model", ELR.ENCODER_MODEL),
            "symmetric": True,
            "device": self.device,
            "dtype": "fp16_amp_enc+fp32_plan" if self.device == "cuda" else "fp32",
            "memory": "none",
            "input_zoom": self.input_zoom,
            "train_zoom": float(ck.get("train_zoom", INPUT_ZOOM)),
            "mask_accel": self.mask_accel,
            "param_count": sum(p.numel() for p in self.model.parameters()),
            "torch_version_ckpt": ck.get("torch_version"),
            "k_scale": ELR.K_SCALE,
            "bias_max_rad_per_m": ELR.BIAS_MAX,
        }

    def prepare_preprocess(self) -> None:
        self.prep_ready = True

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        f = frames[-1]
        stitch = np.concatenate([f["cam_l0"], f["cam_f0"], f["cam_r0"]], axis=1)
        if stitch.shape != (LTF.CAM_H, LTF.CAM_W, 3):
            raise RuntimeError(f"visual_elr stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device)
        u = inputs["status"].to(self.device)
        x = ELR.stitch_to_elr_input(st)
        if self.device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                b_a = self.model.bev_vec(x)
                b_b = self.model.bev_vec(torch.flip(x, dims=[-1]))
            with torch.amp.autocast("cuda", enabled=False):
                ds, kap, ramp = self.model.parts_from_bev(b_a.float(), b_b.float(), u.float())
                plan = ELR.plan(ds, kap, ramp).float().cpu()
        else:
            plan = self.model(x, u).float().cpu()
        extra = {"mirror_tied": True, "visual_elr": {"memory": "none", "format": self.head_format}}
        if os.environ.get("VISUAL_ELR_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(u)).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_elr plan {tuple(plan.shape)} or non-finite")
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


class VisualElrTwAdapter(VisualElrAdapter):
    """r24 ELR-TW: identical architecture and inference; accepts only visual_elr_tw-v1 / ELRTWv1 heads."""

    head_format = "visual_elr_tw-v1"
    head_arm = "ELRTWv1"
    head_env = "VISUAL_ELR_TW_HEAD"
    rover_name = "visual_elr_tw"


class VisualDelsAdapter(VisualElrAdapter):
    """r25 DEL-S: frozen DINOv2 ego-lift, spatial readout. Accepts only visual_dels-v1 / DELSv1 heads.
    The model takes the [0, 1] stitch and resizes to the DINOv2 252 x 1008 input itself."""

    head_format = "visual_dels-v1"
    head_arm = "DELSv1"
    head_env = "VISUAL_DELS_HEAD"
    rover_name = "visual_dels"

    def load(self) -> None:
        import visual_dels_model as DELS

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        head_file = self.head_path()
        ck = torch.load(head_file, map_location="cpu", weights_only=True)
        if ck.get("format") != self.head_format:
            raise RuntimeError(f"{head_file}: format {ck.get('format')!r}, expected {self.head_format!r}")
        if ck.get("arm") != self.head_arm:
            raise RuntimeError(f"{head_file}: arm {ck.get('arm')!r}, expected {self.head_arm!r}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{head_file}: symmetric {ck.get('symmetric')!r}, DEL-S is always mirror-tied")
        if "input_zoom" not in ck:
            raise RuntimeError(f"{head_file}: {self.head_format} checkpoint has no input_zoom")
        self.input_zoom = float(ck["input_zoom"])
        if abs(self.input_zoom - INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{head_file}: input_zoom {self.input_zoom}, {self.head_format} expects {INPUT_ZOOM}")
        self.mask_accel = bool(ck.get("mask_accel", True))
        if not self.mask_accel:
            raise RuntimeError(f"{head_file}: visual_dels requires mask_accel=True")
        if ck.get("teacher") is not None or ck.get("distillation") not in (None, False):
            raise RuntimeError(f"{head_file}: visual_dels checkpoint must have teacher=None and distillation=False")
        if ck.get("encoder_model") not in (None, DELS.ENCODER_MODEL):
            raise RuntimeError(f"{head_file}: encoder_model {ck.get('encoder_model')!r}, expected {DELS.ENCODER_MODEL!r}")

        # Backbone weights come from the checkpoint; do not download pretrained weights at inference.
        self.model = DELS.VisualDels(pretrained=False, mask_accel=self.mask_accel)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.to(self.device).eval()
        DELS.disable_flash_attention()
        self.prepare_preprocess()

        sha = H.sha256_file(head_file)
        self.info = {
            "head": head_file.name,
            "head_sha256": sha,
            "weights_sha256": sha,
            "format": self.head_format,
            "arm": ck["arm"],
            "encoder_model": ck.get("encoder_model", DELS.ENCODER_MODEL),
            "symmetric": True,
            "device": self.device,
            "dtype": "fp16_amp_enc+fp32_plan" if self.device == "cuda" else "fp32",
            "memory": "none",
            "input_zoom": self.input_zoom,
            "train_zoom": float(ck.get("train_zoom", INPUT_ZOOM)),
            "mask_accel": self.mask_accel,
            "param_count": sum(p.numel() for p in self.model.parameters()),
            "trainable_param_count": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "torch_version_ckpt": ck.get("torch_version"),
            "k_scale": ELR.K_SCALE,
            "bias_max_rad_per_m": ELR.BIAS_MAX,
        }

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        import visual_dels_model as DELS

        st = inputs["stitch"].to(self.device)
        u = inputs["status"].to(self.device)
        if self.device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                b_a = self.model.bev_vec(st)
                b_b = self.model.bev_vec(torch.flip(st, dims=[-1]))
            with torch.amp.autocast("cuda", enabled=False):
                ds, kap, ramp = self.model.parts_from_bev(b_a.float(), b_b.float(), u.float())
                plan = DELS.plan(ds, kap, ramp).float().cpu()
        else:
            plan = self.model(st, u).float().cpu()
        extra = {"mirror_tied": True, "visual_dels": {"memory": "none", "format": self.head_format}}
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_dels plan {tuple(plan.shape)} or non-finite")
        return plan, extra


class VisualDels11Adapter(VisualDelsAdapter):
    """r26 DEL-S v1.1: same architecture as DEL-S v1. Accepts only visual_dels11-v1 / DELSv1_1 heads."""

    head_format = "visual_dels11-v1"
    head_arm = "DELSv1_1"
    head_env = "VISUAL_DELS11_HEAD"
    rover_name = "visual_dels11"
