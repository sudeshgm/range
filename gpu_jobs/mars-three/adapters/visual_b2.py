"""Visual-First B2 planner (Idea Creator's range_iter/r7_visual_b2_20261219.md), ROVER=visual_b2.

Memory-free mirror-tied planner: DINOv2 ViT-S/14 trunk with the top K blocks + final LayerNorm trained on public OpenScene trainval
(8 smallest camera shards, 49 logs) by kaggle_b2/train_b2.py, plus the B1 head, symmetrised inside forward():
P(S, u) = 1/2 [g(T(S), u) + M g(T(F S), M u)]. No MIRROR_AVG wrapper, no memory, no route / goal / centreline input.
The checkpoint head_B2.pt (format visual_b2-v1, arm B2, symmetric true) holds the head state_dict AND the FULL trained trunk
state_dict, so no separate trunk download is needed. It is placed by hand at cache/weights/visual_b2/head.pt (or the file named by
VISUAL_B2_HEAD); there is no download source. Stateless: reset() is a no-op, so probe_grid (PROBE_MEM_MODE unset or zero) works.
cc-by-nc-sa-4.0 training data, research only.

B2 v3 (range_iter/r7_visual_b2_v3_20261219.md): a checkpoint with format visual_b2-v3 (arm B2v3, head_B2v3.pt) loads the kinematic
unicycle head (KinematicHead + VisualB2Kinematic) and applies the centred zoom recorded in the checkpoint ("input_zoom", 1.60) to
every camera crop of the stitch before the trunk resize. A visual_b2-v1 checkpoint (head_B2.pt) takes exactly the v2 code path
(MT.Head, VisualB2, no zoom).

B2 v4 (range_iter/r7_visual_b2_v4_20261219.md): a checkpoint with format visual_b2-v4 (arm B2v4, head_B2v4.pt) uses the same
kinematic head as v3 and the centred zoom read from the checkpoint ("input_zoom"), which must be present and equal to 1.30.

B2 v5 (range_iter/r7_visual_b2_v5_20261220.md): a checkpoint with format visual_b2-v5 (arm B2v5, head_B2v5.pt) uses the same
kinematic head and centred zoom 1.30 as v4, and sets mask_accel on the model (status (ax, ay) zeroed inside the model before the head
and mirror_status) from the checkpoint ("mask_accel", default True for visual_b2-v5). v1, v3 and v4 checkpoints always run with
mask_accel False (their status is passed unchanged).

B2 v6 (range_iter/r9_visual_b2_v6_20261220.md): a checkpoint with format visual_b2-v6 (arm B2v6, head_B2v6.pt) is an alias of the
visual_b2-v5 path: same kinematic head, input_zoom must be present and 1.30, mask_accel from the checkpoint (default True).

B2 v7 (range_iter/r10_visual_b2_v7_20261221.md): a checkpoint with format visual_b2-v7 (arm B2v7, head_B2v7.pt) uses the same
kinematic head and mask_accel rule as visual_b2-v5 / visual_b2-v6, but the centred zoom must be present and equal to 1.15
(INPUT_ZOOM_V7). v1 / v3 / v4 / v5 / v6 checkpoints take exactly their previous code paths (v4 / v5 / v6 at 1.30).

B2 v6.7 (range_iter/r13_visual_b2_v6_7_20261227.md): a visual_b2-v6 checkpoint with arm B2v6 may also carry input_zoom 1.00
(INPUT_ZOOM_V67, head_B2v6_7.pt: the head_B2v6_6.pt weights with only the input_zoom metadata changed). It loads through the
unchanged visual_b2-v6 path and forward() applies no zoom (identical to centered_zoom_stitch at 1.00). Every other format keeps
its previous zoom rule, and visual_b2-v6 still accepts 1.30 and refuses any other zoom.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import provenance as H
import visual_b2_model as B2
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

HEAD_FORMAT = B2.HEAD_FORMAT
HEAD_FORMAT_V3 = B2.HEAD_FORMAT_V3
HEAD_FORMAT_V4 = "visual_b2-v4"
ARM_V4 = "B2v4"
INPUT_ZOOM_V4 = 1.30
HEAD_FORMAT_V5 = "visual_b2-v5"
ARM_V5 = "B2v5"
HEAD_FORMAT_V6 = "visual_b2-v6"  # B2 v6: alias of the visual_b2-v5 path
ARM_V6 = "B2v6"
INPUT_ZOOM_V5 = 1.30
HEAD_FORMAT_V7 = "visual_b2-v7"  # B2 v7: v5 path with centred zoom 1.15
ARM_V7 = "B2v7"
INPUT_ZOOM_V7 = 1.15
INPUT_ZOOM_V67 = 1.00  # B2 v6.7: visual_b2-v6 / B2v6 deployed without the centred zoom
ARM_V3 = B2.ARM_V3
ARM = B2.ARM
TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"  # the public initial weights B2 started from


class VisualB2Adapter(Adapter):
    def head_path(self) -> Path:
        return self.cache / "weights" / "visual_b2" / os.environ.get("VISUAL_B2_HEAD", "head.pt")

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(f"{self.head_path()}: the trained B2 checkpoint (kaggle_b2 output head_B2.pt) is not in place. "
                                    "It has no download source; copy it there by hand. No model is substituted.")
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_visual_b2.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def reset(self) -> None:
        """Stateless (memory-free): nothing to clear. probe_grid calls it before every probe point."""
        return None

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        fmt = ck.get("format")
        if fmt not in (HEAD_FORMAT, HEAD_FORMAT_V3, HEAD_FORMAT_V4, HEAD_FORMAT_V5, HEAD_FORMAT_V6, HEAD_FORMAT_V7):
            raise RuntimeError(f"{self.head_path()}: format {fmt!r}, expected {HEAD_FORMAT}, {HEAD_FORMAT_V3}, {HEAD_FORMAT_V4}, {HEAD_FORMAT_V5}, {HEAD_FORMAT_V6} or {HEAD_FORMAT_V7}")
        want_arm = {HEAD_FORMAT: ARM, HEAD_FORMAT_V3: ARM_V3, HEAD_FORMAT_V4: ARM_V4, HEAD_FORMAT_V5: ARM_V5, HEAD_FORMAT_V6: ARM_V6,
                    HEAD_FORMAT_V7: ARM_V7}[fmt]
        if ck.get("arm") != want_arm:
            raise RuntimeError(f"{self.head_path()}: arm {ck.get('arm')!r}, expected {want_arm}")
        if ck.get("symmetric") is not True:
            raise RuntimeError(f"{self.head_path()}: symmetric {ck.get('symmetric')!r}, B2 is always mirror-tied")
        if "trunk_state_dict" not in ck:
            raise RuntimeError(f"{self.head_path()}: no trunk_state_dict (B2 carries its trained trunk)")
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("the B2 trunk was initialised from different public weights than the pinned DINOv2 revision")
        self.input_zoom = 1.0
        if fmt == HEAD_FORMAT:
            head = MT.Head()
        else:
            head = B2.KinematicHead()
            if fmt in (HEAD_FORMAT_V4, HEAD_FORMAT_V5, HEAD_FORMAT_V6, HEAD_FORMAT_V7):
                if "input_zoom" not in ck:
                    raise RuntimeError(f"{self.head_path()}: {fmt} checkpoint has no input_zoom")
                self.input_zoom = float(ck["input_zoom"])
                want_zoom = INPUT_ZOOM_V7 if fmt == HEAD_FORMAT_V7 else INPUT_ZOOM_V4
                # B2 v6.7 (range_iter/r13_visual_b2_v6_7_20261227.md): a visual_b2-v6 / B2v6 checkpoint may also carry
                # input_zoom 1.00 (head_B2v6_7.pt = head_B2v6_6.pt weights with only this metadata changed). At 1.00 forward()
                # leaves the stitch unchanged, which is exactly centered_zoom_stitch(stitch, 1.00). No other format or zoom.
                v67_zoom = (fmt == HEAD_FORMAT_V6 and ck.get("arm") == ARM_V6
                            and abs(self.input_zoom - INPUT_ZOOM_V67) <= 1e-9)
                if abs(self.input_zoom - want_zoom) > 1e-9 and not v67_zoom:
                    raise RuntimeError(f"{self.head_path()}: input_zoom {self.input_zoom}, {fmt} expects {want_zoom}")
            else:
                self.input_zoom = float(ck.get("input_zoom", B2.INPUT_ZOOM_V3))
                if not self.input_zoom >= 1.0:
                    raise RuntimeError(f"{self.head_path()}: input_zoom {self.input_zoom} < 1")
        cls = B2.VisualB2 if fmt == HEAD_FORMAT else B2.VisualB2Kinematic
        # B2 v6.10 (range_iter/r16_visual_b2_v6_10_20261228.md): opt in only when the checkpoint carries
        # speed_retime == "path_retime_v1". Absent key: unchanged. Any other value raises.
        speed_retime = None
        if "speed_retime" in ck:
            if ck["speed_retime"] != "path_retime_v1":
                raise RuntimeError(f"{self.head_path()}: speed_retime {ck['speed_retime']!r}, expected 'path_retime_v1'")
            if fmt != HEAD_FORMAT_V6 or ck.get("arm") != ARM_V6 or abs(float(ck.get("input_zoom", -1)) - 1.00) > 1e-9:
                raise RuntimeError(f"{self.head_path()}: speed_retime requires format visual_b2-v6, arm B2v6, input_zoom 1.00")
            import visual_b2_speed_model as SM
            head = SM.SpeedKinematicHead()
            cls = SM.VisualB2Speed
            speed_retime = SM.SPEED_RETIME
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = B2.TrainableTrunk(None, k=0)
        trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
        self.mask_accel = bool(ck.get("mask_accel", True)) if fmt in (HEAD_FORMAT_V5, HEAD_FORMAT_V6, HEAD_FORMAT_V7) else False
        if fmt in (HEAD_FORMAT_V5, HEAD_FORMAT_V6, HEAD_FORMAT_V7):
            self.model = cls(trunk, head, mask_accel=self.mask_accel).eval().to(self.device)
        else:
            self.model = cls(trunk, head).eval().to(self.device)  # v1 / v3 / v4: unchanged construction, mask_accel False
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {"head": self.head_path().name, "head_sha256": H.sha256_file(self.head_path()), "arm": ck["arm"],
                     "symmetric": True, "trunk": TRUNK_MODEL_ID, "trunk_revision": TRUNK_REVISION,
                     "trunk_init_sha256": TRUNK_SHA256, "trunk_unfrozen_in_training": tmeta.get("unfrozen", ""),
                     "trunk_source": "trunk_state_dict inside the checkpoint (full trained trunk)",
                     "device": f"{self.device} trunk {'fp16' if self.device == 'cuda' else 'fp32'}, head fp32",
                     "head_parameters": sum(p.numel() for p in head.parameters()),
                     "weights_matched": "head + trunk: strict load_state_dict", "memory": "none (memory-free)"}
        if fmt in (HEAD_FORMAT_V3, HEAD_FORMAT_V4):
            self.info.update({"format": fmt, "input_zoom": self.input_zoom, "head_type": "kinematic_unicycle"})
        if fmt in (HEAD_FORMAT_V5, HEAD_FORMAT_V6, HEAD_FORMAT_V7):
            self.info.update({"format": fmt, "input_zoom": self.input_zoom, "head_type": "kinematic_unicycle",
                              "mask_accel": self.mask_accel})
        if speed_retime is not None:
            self.info["speed_retime"] = speed_retime

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        stitch = LTF.camera_feature([frames[-1][n] for n in LTF.CAMS])  # (1, 3, 256, 1024) in [0, 1]: byte-identical to ltfv7's
        cmd = torch.tensor(ego["command"], dtype=torch.float32)
        vel = torch.tensor(ego["velocity"], dtype=torch.float32)
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        return {"stitch": stitch, "status": torch.cat([cmd, vel, acc])[None]}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        st = inputs["stitch"].to(self.device)
        if getattr(self, "input_zoom", 1.0) != 1.0:  # B2 v3 only: centred zoom per camera crop, as in training
            st = B2.centered_zoom_stitch(st, self.input_zoom)
        x = MT.stitch_to_trunk_input(st)
        if self.device == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(self.device)).float().cpu()
        extra = {"mirror_tied": True, "visual_b2": {"memory": "none"}}
        if os.environ.get("VISUAL_B2_CHECK") == "1":  # the oddness residual (one extra forward)
            pm = self.model(torch.flip(x, dims=[-1]), MT.mirror_status(inputs["status"].to(self.device))).float().cpu()
            extra["oddness_residual"] = float((pm - MT.mirror_plan(plan)).abs().max())
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_b2 plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        self.reset()
        plan, extra, _rec = self.step(frames, ego)
        return {"command": legacy_single_command(plan.trajectory), "state": "loaded", **self.info,
                "input": "gradient stitch, straight command, zero speed", "poses": int(plan.trajectory.shape[1]),
                "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
