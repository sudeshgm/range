"""D1 v2 heading-memory planner (Idea Creator's range_iter/r5_designs_20261216.md, D1 + REVISION v2), ROVER=heading_mem_d1.

B1's frozen DINOv2 ViT-S/14 trunk on the ltfv7 stitch [l0 | f0 | r0] and its flip, plus ONE trainable head that also reads a
heading-memory token; the mirror combination P = 1/2 [g(a, u, m) + M g(b, M u, M m)] happens inside the model's forward
(heading_mem_model.py). No wrapper in the Range loop.
Inputs: the three ltfv7 cameras, the turn-level command, velocity, acceleration, and the ego yaw rate as the 0.5 s finite
difference of ego["history"] (left +), as in training (can_bus_frames, the instantaneous tick rate, is not read). Nothing else: no route, goal, target, centreline or LiDAR.
The heading memory is a recurrent state kept by this adapter across calls: it integrates yaw rate and speed since the last command
change, resets when the command changes, and its bounded turn prior (open-loop part capped at 45 deg) is logged per call in the trace
(extra["heading_mem"]).
The head (format heading_mem_d1-v1) is trained by kaggle_d1/train_d1.py on public OpenScene mini only and placed by hand at
cache/weights/heading_mem_d1/head.pt (or the file named by HEADING_MEM_HEAD); there is no download source. cc-by-nc-sa-4.0, research only.
The trunk is the same pinned file as mirror_tied (cache/weights/mirror_tied/, download with ROVER=mirror_tied bash download_weights.sh).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

import heading_mem_model as HM
import mirror_tied_model as MT
import provenance as H
import registry
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

SPEC = registry.get("heading_mem_d1")
TRUNK_SPEC = registry.get("mirror_tied").weights[0]
TRUNK_FILE = TRUNK_SPEC.files[0]
TRUNK_SHA256 = dict(TRUNK_SPEC.known_sha256)[TRUNK_FILE]
TRUNK_BYTES = 88_240_510
HEAD_FORMAT = "heading_mem_d1-v1"


def yaw_rate_from_history(ego: dict) -> float:
    """Yaw change over the last 0.5 s, left + (the training replay convention). 0.0 if fewer than 2 history poses."""
    hist = ego.get("history", [])
    return -float(hist[-2][2]) / HM.DT_CALL if len(hist) >= 2 else 0.0


class HeadingMemAdapter(Adapter):
    def __init__(self, spec, cache):
        super().__init__(spec, cache)
        self.mem = HM.HeadingMemory()
        self.probe_inject: tuple[float, float] | None = None

    def reset(self) -> None:
        """Forget the heading memory: a new HeadingMemory, as after construction. Its first update() is the first call of a new
        sequence (cmd None -> reset, state 0, t = 0), so the memory is that of the current command just starting at the current pose.
        probe_grid.py calls this before every probe point; the driving loop never does (there the memory runs on across calls and
        resets only on a command change)."""
        self.mem = HM.HeadingMemory()  # fresh: cmd None, so the next update() is a command onset (state 0, t = 0)
        self.probe_inject = None

    def inject_memory(self, dyaw: float, dlat: float) -> None:
        """Probe only (PROBE_MEM_MODE=injected): after the reset, the next call's onset memory is moved dyaw rad LEFT and dlat m
        LEFT (B1 / perturb_raw convention, left +), i.e. the memory of a rover that reached the probe pose with that heading error
        and lateral offset. Applied once, right after the onset update() of the next call."""
        self.probe_inject = (float(dyaw), float(dlat))

    def head_path(self) -> Path:
        return self.cache / "weights" / "heading_mem_d1" / os.environ.get("HEADING_MEM_HEAD", "head.pt")

    def trunk_path(self) -> Path:
        own = self.cache / "weights" / "heading_mem_d1" / TRUNK_FILE
        return own if own.is_file() else self.cache / "weights" / TRUNK_SPEC.subdir / TRUNK_FILE

    def setup(self) -> None:
        trunk = self.trunk_path()
        if not trunk.is_file() or trunk.stat().st_size != TRUNK_BYTES:
            raise FileNotFoundError(f"{trunk}: run ROVER=mirror_tied bash gpu_jobs/mars-three/download_weights.sh first")
        if H.sha256_file(trunk) != TRUNK_SHA256:
            raise RuntimeError(f"{trunk} sha256 does not match registry.py")
        if not self.head_path().is_file():
            raise FileNotFoundError(f"{self.head_path()}: the trained head (kaggle_d1/train_d1.py output head_D1.pt) is not in place. "
                                    "It has no download source; copy it there by hand. No model is substituted.")
        self.trunk_file = trunk
        import importlib.util

        if importlib.util.find_spec("timm") is None:
            import subprocess
            import sys

            pins = self.cache / "pip_constraints_mirror_tied.txt"
            pins.parent.mkdir(parents=True, exist_ok=True)
            pins.write_text(f"torch=={torch.__version__}\nnumpy=={np.__version__}\n")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0", "safetensors"])

    def load(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.head_path(), map_location="cpu", weights_only=True)
        if ck.get("format") != HEAD_FORMAT:
            raise RuntimeError(f"{self.head_path()}: format {ck.get('format')!r}, expected {HEAD_FORMAT}")
        if ck["trunk"]["sha256"] != TRUNK_SHA256:
            raise RuntimeError("the head was trained on a different trunk than registry.py pins")
        mem = ck.get("memory", {})
        for k, v in (("prior_rate_rad_s", HM.PRIOR_RATE), ("prior_cap_rad", HM.PRIOR_CAP), ("prior_follow", HM.PRIOR_FOLLOW)):
            if k in mem and abs(float(mem[k]) - v) > 1e-9:
                raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
        head = HM.HMHead()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = MT.Dinov2Trunk(str(self.trunk_file))
        self.model = HM.HeadingMemTied(trunk, head, symmetric=bool(ck["symmetric"])).eval().to(self.device)
        if self.device == "cuda":
            self.model.trunk.half()
        self.prepare_preprocess()
        self.info = {"head": self.head_path().name, "head_sha256": H.sha256_file(self.head_path()), "arm": ck.get("arm", ""),
                     "symmetric": bool(ck["symmetric"]), "trunk_sha256": TRUNK_SHA256, "device": self.device,
                     "head_parameters": sum(p.numel() for p in head.parameters()), "trained_on": ck.get("train", {}).get("data", "")}

    def preprocess(self, frames: list[dict], ego: dict) -> dict:
        stitch = LTF.camera_feature([frames[-1][n] for n in LTF.CAMS])
        cmd = [float(v) for v in ego["command"]]
        vel = [float(v) for v in ego["velocity"]]
        acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
        # Yaw-rate fix: ALWAYS the 0.5 s finite difference yaw_rate = -ego["history"][-2][2] / 0.5 (left +), never the
        # instantaneous can_bus yaw rate (last 1/60 s plant tick). Training replayed the memory from logged poses as
        # wrap(h_k - h_(k-1)) / DT over consecutive 0.5 s frames (kaggle_d1/train_d1.py
        # log_memory); infer.py stores history[k][2] = remainder(yaw_k - yaw_now), so -history[-2][2] = wrap(yaw_now - yaw_prev).
        # Same rule as adapters/visual_b2_mem.py.
        yaw_rate = yaw_rate_from_history(ego)
        src = "history_dyaw"
        reset = self.mem.update(cmd, yaw_rate, vel[0], HM.DT_CALL)
        injected = None
        if self.probe_inject is not None:  # probe_grid PROBE_MEM_MODE=injected only; never set in the driving loop
            dyaw, dlat = self.probe_inject
            self.probe_inject = None
            pr = HM.perturb_raw(torch.tensor([self.mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                torch.tensor([dlat], dtype=torch.float64))[0].tolist()
            self.mem.dpsi, self.mem.xa, self.mem.ya = pr[0], pr[1], pr[2]
            injected = {"dyaw_deg": math.degrees(dyaw), "dlat_m": dlat}
        status = torch.cat([torch.tensor(cmd), torch.tensor(vel), acc])[None]
        log = {"reset": reset, "yaw_rate": yaw_rate, "yaw_rate_source": src, "speed": vel[0], **self.mem.state(vel[0])}
        if injected is not None:
            log["probe_injected"] = injected
        return {"stitch": stitch, "status": status, "mem_raw": torch.tensor([self.mem.raw()], dtype=torch.float32),
                "mem_t": torch.tensor([self.mem.t], dtype=torch.float32), "mem_speed": torch.tensor([vel[0]], dtype=torch.float32),
                "_log": log}

    @torch.no_grad()
    def forward(self, inputs: dict) -> tuple[torch.Tensor, dict]:
        dev = self.device
        x = MT.stitch_to_trunk_input(inputs["stitch"].to(dev))
        if dev == "cuda":
            x = x.half()
        plan = self.model(x, inputs["status"].to(dev), inputs["mem_raw"].to(dev), inputs["mem_t"].to(dev), inputs["mem_speed"].to(dev)).float().cpu()
        extra = {"mirror_tied": bool(self.model.symmetric), "heading_mem": inputs["_log"]}
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"heading_mem_d1 plan {tuple(plan.shape)} or non-finite")
        return plan, extra

    def single(self) -> dict:
        self.open()
        grad = np.linspace(50, 200, LTF.CAM_W, dtype=np.float64)[None, :, None].repeat(LTF.CAM_H, 0).repeat(3, 2).astype(np.uint8)
        frames = [{"cam_l0": grad[:, :272], "cam_f0": grad[:, 272:752], "cam_r0": grad[:, 752:]}]
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [0.0, 0.0], "acceleration": [0.0, 0.0]}
        self.mem = HM.HeadingMemory()
        plan, extra, _rec = self.step(frames, ego)
        return {"command": legacy_single_command(plan.trajectory),  # MODE=single contract of infer.py (as mirror_tied lacks it)
                "state": "loaded", **self.info, "input": "gradient stitch, straight command, zero speed",
                "poses": int(plan.trajectory.shape[1]), "first_pose": [round(float(x), 4) for x in plan.trajectory[0, 0].tolist()], **extra}
