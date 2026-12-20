"""Stage 3 planner (Idea Creator's range_iter/r8_b2v5_film_stage3_20261220.md), ROVER=visual_b2_mem.

Visual-First B2 v5 seeing trunk (frozen, carried inside the checkpoint) + B2 v5 kinematic unicycle head with D1 v4's FiLM memory
(heading_mem_v31_model.HeadingMemoryV31, unchanged v3.1 parameters, 7-D token). Plumbing = a copy of adapters/heading_mem_v31.py
(memory update, reset, probe injection) + adapters/visual_b2.py (centred zoom 1.30 read from the checkpoint, mask_accel, trunk from
trunk_state_dict). Inputs: the three ltfv7 cameras, command, velocity, acceleration, and the ego yaw change from ego["history"].

Yaw-rate fix (spec 2.3): ALWAYS yaw_rate = -ego["history"][-2][2] / 0.5 (left +), never ego["can_bus_frames"]. infer.py stores
history[k][2] = remainder(yaw_k - yaw_now), so -history[-2][2] = wrap(yaw_now - yaw_prev), the training replay convention
(train_d1v4.log_memory). adapters/heading_mem_v31.py itself is NOT changed (D1 v4 keeps its behaviour).

Checkpoint head_B2v5_mem.pt (format visual_b2_mem-v1, arm B2v5mem), placed by hand at cache/weights/visual_b2_mem/head.pt (or the file
named by VISUAL_B2_MEM_HEAD); no download source. cc-by-nc-sa-4.0, research only.
probe_grid: reset() clears the memory (fresh onset); inject_memory(dyaw, dlat) (PROBE_MEM_MODE=injected) moves the next call's onset
memory by dyaw rad LEFT and dlat m LEFT through perturb_raw.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

import heading_mem_v31_model as V31
import mirror_tied_model as MT
import provenance as H
import visual_b2_mem_model as BM
import visual_b2_model as B2
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

HEAD_FORMAT = BM.HEAD_FORMAT
ARM = BM.ARM
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"  # public DINOv2 weights B2 started from


def yaw_rate_from_history(ego: dict) -> float:
    """Yaw change over the last 0.5 s, left + (spec 2.3). 0.0 if fewer than 2 history poses."""
    hist = ego.get("history", [])
    return -float(hist[-2][2]) / V31.DT_CALL if len(hist) >= 2 else 0.0


class VisualB2MemAdapter(Adapter):
    def __init__(self, spec, cache):
        super().__init__(spec, cache)
        self.mem = V31.HeadingMemoryV31()
        self.probe_inject: tuple[float, float] | None = None

    def reset(self) -> None:
        """probe_grid per-point reset: a fresh memory (cmd None), so the next call is a command onset at the probe pose."""
        self.mem = V31.HeadingMemoryV31()
        self.probe_inject = None

    def inject_memory(self, dyaw: float, dlat: float) -> None:
        self.probe_inject = (float(dyaw), float(dlat))

    def head_path(self) -> Path:
        return self.cache / "weights" / "visual_b2_mem" / os.environ.get("VISUAL_B2_MEM_HEAD", "head.pt")

    def setup(self) -> None:
        if not self.head_path().is_file():
            raise FileNotFoundError(f"{self.head_path()}: the trained Stage 3 checkpoint (head_B2v5_mem.pt) is not in place. "
                                    "It has no download source; copy it there by hand. No model is substituted.")
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_visual_b2_mem.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, ck = BM.load_checkpoint(self.head_path(), self.device)
        tmeta = ck.get("trunk", {})
        if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
            raise RuntimeError("the B2 v5 trunk was initialised from different public weights than the pinned DINOv2 revision")
        self.input_zoom = float(ck["input_zoom"])
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {"head": self.head_path().name, "head_sha256": H.sha256_file(self.head_path()), "arm": ck["arm"],
                     "format": HEAD_FORMAT, "symmetric": True, "input_zoom": self.input_zoom,
                     "head_type": ck.get("head_type", BM.HEAD_TYPE), "mask_accel": bool(self.model.mask_accel),
                     "trunk_init_sha256": TRUNK_SHA256, "trunk_source": "trunk_state_dict inside the checkpoint (frozen B2 v5 trunk)",
                     "device": f"{self.device} trunk {'fp16' if self.device == 'cuda' else 'fp32'}, head fp32",
                     "head_parameters": sum(p.numel() for p in self.model.head.parameters()),
                     "memory": "heading_mem_v31 (D1 v4 FiLM memory), yaw rate from ego history",
                     "source_head": ck.get("source_head", {})}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        stitch = LTF.camera_feature([frames[-1][n] for n in LTF.CAMS])
        cmd = [float(v) for v in ego["command"]]
        vel = [float(v) for v in ego["velocity"]]
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        yaw_rate = yaw_rate_from_history(ego)
        reset = self.mem.update(cmd, yaw_rate, vel[0], V31.DT_CALL)
        injected = None
        if self.probe_inject is not None:  # probe_grid PROBE_MEM_MODE=injected only
            dyaw, dlat = self.probe_inject
            self.probe_inject = None
            pr = V31.perturb_raw(torch.tensor([self.mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                 torch.tensor([dlat], dtype=torch.float64))[0].tolist()
            self.mem.dpsi, self.mem.lat = pr[0], pr[2]
            injected = {"dyaw_deg": math.degrees(dyaw), "dlat_m": dlat}
        status = torch.cat([torch.tensor(cmd), torch.tensor(vel), acc])[None]
        log = {"reset": reset, "yaw_rate": yaw_rate, "yaw_rate_source": "history_dyaw", "speed": vel[0],
               **self.mem.state(vel[0])}
        if injected is not None:
            log["probe_injected"] = injected
        return {"stitch": stitch, "status": status, "mem_raw": torch.tensor([self.mem.raw()], dtype=torch.float32),
                "mem_t": torch.tensor([self.mem.t], dtype=torch.float32),
                "mem_speed": torch.tensor([vel[0]], dtype=torch.float32), "_log": log}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dev = self.device
        st = inputs["stitch"].to(dev)
        if self.input_zoom != 1.0:
            st = B2.centered_zoom_stitch(st, self.input_zoom)
        x = MT.stitch_to_trunk_input(st)
        if dev == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(dev), inputs["mem_raw"].to(dev), inputs["mem_t"].to(dev),
                          inputs["mem_speed"].to(dev)).float().cpu()
        extra = {"mirror_tied": True, "heading_mem": inputs["_log"]}
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"visual_b2_mem plan {tuple(plan.shape)} or non-finite")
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
