"""Azimuth-Field Planner (AFP) v1.1 (Idea Creator's range_iter/r19b_azimuth_field_planner_v1_1_20261229.md), ROVER=visual_afp.

Memory-free mirror-tied visual planner: unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk + 140-bin (1 deg uniform,
-69.5..+69.5 deg) full-attention relative-bias azimuth-field decoder with zero-init ego-frame command prior + coupled
weighted-quadratic polar readout, trained on public OpenScene trainval (8 smallest camera shards, human labels only,
no teacher / no distillation, train_zoom = input_zoom = 1.00, mask_accel True).
The checkpoint head_AFPv1_1.pt (format visual_afp-v1.1, arm AFPv1.1, symmetric true) holds the head state_dict AND the
full frozen trunk_state_dict, placed at cache/weights/visual_afp/head.pt (or the path / filename in VISUAL_AFP_HEAD).
Stateless: inherits Adapter.reset() no-op.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import provenance as H
import visual_afp_model as AFP
import visual_b2_model as B2
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

HEAD_FORMAT = AFP.HEAD_FORMAT
ARM = AFP.ARM
INPUT_ZOOM = AFP.INPUT_ZOOM
TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"


class VisualAfpAdapter(Adapter):
    def head_path(self) -> Path:
        return self.cache / "weights" / "visual_afp" / os.environ.get("VISUAL_AFP_HEAD", "head.pt")

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(
                f"{self.head_path()}: the trained AFP v1.1 checkpoint (head_AFPv1_1.pt) is not in place. "
                "It has no download source; copy it there or set VISUAL_AFP_HEAD. No model is substituted."
            )
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_visual_afp.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        fmt = ck.get("format")
        if fmt != HEAD_FORMAT:
            raise RuntimeError(f"{self.head_path()}: format {fmt!r}, expected {HEAD_FORMAT}")
        if ck.get("arm") != ARM:
            raise RuntimeError(f"{self.head_path()}: arm {ck.get('arm')!r}, expected {ARM}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{self.head_path()}: symmetric {ck.get('symmetric')!r}, AFP v1.1 is always mirror-tied")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{self.head_path()}: no trunk_state_dict (AFP v1.1 carries its frozen v6.3 trunk)")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("the AFP v1.1 trunk was initialised from different public weights than the pinned DINOv2 revision")
        if "input_zoom" not in ck:
            raise RuntimeError(f"{self.head_path()}: {HEAD_FORMAT} checkpoint has no input_zoom")
        self.input_zoom = float(ck["input_zoom"])
        if abs(self.input_zoom - INPUT_ZOOM) > 1e-9:
            raise RuntimeError(f"{self.head_path()}: input_zoom {self.input_zoom}, {HEAD_FORMAT} expects {INPUT_ZOOM}")
        head = AFP.AzimuthFieldHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.mask_accel = bool(ck.get("mask_accel", True))
        self.model = AFP.VisualAfp(trunk, head, mask_accel=self.mask_accel).eval().to(self.device)
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {
            "head": self.head_path().name,
            "head_sha256": H.sha256_file(self.head_path()),
            "format": HEAD_FORMAT,
            "arm": ck["arm"],
            "symmetric": True,
            "trunk": TRUNK_MODEL_ID,
            "trunk_revision": TRUNK_REVISION,
            "trunk_init_sha256": TRUNK_SHA256,
            "trunk_unfrozen_in_training": tmeta.get("unfrozen", ""),
            "trunk_source": "trunk_state_dict inside the checkpoint (frozen v6.3 trunk)",
            "weights_sha256": H.sha256_file(self.head_path()),
            "device": self.device,
            "dtype": "fp16 trunk + fp32/fp64 head" if self.device == "cuda" else "fp32/fp64",
            "memory": "none",
            "input_zoom": self.input_zoom,
            "mask_accel": self.mask_accel,
            "n_bins": AFP.N_BINS,
            "rel_bias_max": AFP.REL_BIAS_MAX,
            "readout": "coupled_quadratic_v1_1",
            "readout_half_win": AFP.READOUT_HALF_WIN,
        }

    def prepare_preprocess(self) -> None:
        self.prep_ready = True

    def preprocess(self, frames: list[dict[str, np.ndarray]], ego: dict) -> dict:
        f = frames[-1]
        stitch = np.concatenate([f["cam_l0"], f["cam_f0"], f["cam_r0"]], axis=1)
        if stitch.shape != (LTF.CAM_H, LTF.CAM_W, 3):
            raise RuntimeError(f"visual_afp stitch {stitch.shape}, expected {(LTF.CAM_H, LTF.CAM_W, 3)}")
        stitch = torch.from_numpy(np.ascontiguousarray(stitch)).permute(2, 0, 1).float().div_(255.0)[None]
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device)
        x = MT.stitch_to_trunk_input(st)
        if self.device == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(self.device)).float().cpu()
        extra = {"mirror_tied": True, "visual_afp": {"memory": "none", "format": HEAD_FORMAT}}
        if os.environ.get("VISUAL_AFP_CHECK") == "1":
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(inputs["status"].to(self.device))).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_afp plan {tuple(plan.shape)} or non-finite")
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
