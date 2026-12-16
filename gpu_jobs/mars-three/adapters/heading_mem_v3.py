"""D1 v3 heading-memory planner (Idea Creator's range_iter/r6_d1_v3_20261217.md), ROVER=heading_mem_d1v3.

Same inputs and plumbing as heading_mem_d1 (adapters/heading_mem.py): the three ltfv7 cameras, the turn command, velocity,
acceleration and the ego yaw rate from ego["can_bus_frames"]. The model is heading_mem_v3_model.py: FiLM memory on the 8 pose queries
(no memory key) and the bounded v3 reference (ref, lat) instead of v2's follow / cap / wrap.
The head (format heading_mem_d1v3-v1) is trained by kaggle_d1v3/train_d1v3.py on public OpenScene mini only and placed by hand at
cache/weights/heading_mem_d1v3/head.pt (or HEADING_MEM_V3_HEAD); no download source. cc-by-nc-sa-4.0, research only.
probe_grid: reset() clears the memory (fresh onset, cmd None); inject_memory(dyaw, dlat) (PROBE_MEM_MODE=injected) moves the next
call's onset memory by dyaw rad LEFT and dlat m LEFT through the v3 perturb_raw (dpsi += dyaw, lat += dlat, ref unchanged).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

import heading_mem_v3_model as V3
import mirror_tied_model as MT
import provenance as H
import registry
from adapters import ltf as LTF
from adapters.base import Adapter, legacy_single_command

SPEC = registry.get("heading_mem_d1v3")
TRUNK_SPEC = registry.get("mirror_tied").weights[0]
TRUNK_FILE = TRUNK_SPEC.files[0]
TRUNK_SHA256 = dict(TRUNK_SPEC.known_sha256)[TRUNK_FILE]
TRUNK_BYTES = 88_240_510
HEAD_FORMAT = V3.HEAD_FORMAT


class HeadingMemV3Adapter(Adapter):
    def __init__(self, spec, cache):
        super().__init__(spec, cache)
        self.mem = V3.HeadingMemoryV3()
        self.probe_inject: tuple[float, float] | None = None

    def reset(self) -> None:
        """probe_grid per-point reset: a fresh memory (cmd None), so the next call is a command onset at the probe pose."""
        self.mem = V3.HeadingMemoryV3()
        self.probe_inject = None

    def inject_memory(self, dyaw: float, dlat: float) -> None:
        self.probe_inject = (float(dyaw), float(dlat))

    def head_path(self) -> Path:
        return self.cache / "weights" / "heading_mem_d1v3" / os.environ.get("HEADING_MEM_V3_HEAD", "head.pt")

    def trunk_path(self) -> Path:
        own = self.cache / "weights" / "heading_mem_d1v3" / TRUNK_FILE
        return own if own.is_file() else self.cache / "weights" / TRUNK_SPEC.subdir / TRUNK_FILE

    def setup(self) -> None:
        trunk = self.trunk_path()
        if not trunk.is_file() or trunk.stat().st_size != TRUNK_BYTES:
            raise FileNotFoundError(f"{trunk}: run ROVER=mirror_tied bash gpu_jobs/mars-three/download_weights.sh first")
        if H.sha256_file(trunk) != TRUNK_SHA256:
            raise RuntimeError(f"{trunk} sha256 does not match registry.py")
        if not self.head_path().is_file():
            raise FileNotFoundError(f"{self.head_path()}: the trained head (kaggle_d1v3 output head_D1v3.pt) is not in place. "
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
        for k, v in V3.memory_params().items():
            if k in mem and isinstance(v, float) and abs(float(mem[k]) - v) > 1e-9:
                raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
        head = V3.HMHeadV3()
        head.load_state_dict(ck["state_dict"], strict=True)
        trunk = MT.Dinov2Trunk(str(self.trunk_file))
        self.model = V3.HeadingMemV3Tied(trunk, head, symmetric=bool(ck["symmetric"])).eval().to(self.device)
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
        can = ego.get("can_bus_frames")
        if can:
            yaw_rate = float(can[-1]["yaw_rate"])
            src = "can_bus"
        else:
            yaw_rate = -float(ego["history"][-2][2]) / V3.DT_CALL if len(ego.get("history", [])) >= 2 else 0.0
            src = "history"
        reset = self.mem.update(cmd, yaw_rate, vel[0], V3.DT_CALL)
        injected = None
        if self.probe_inject is not None:  # probe_grid PROBE_MEM_MODE=injected only
            dyaw, dlat = self.probe_inject
            self.probe_inject = None
            pr = V3.perturb_raw(torch.tensor([self.mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                torch.tensor([dlat], dtype=torch.float64))[0].tolist()
            self.mem.dpsi, self.mem.lat = pr[0], pr[2]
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
        plan = self.model(x, inputs["status"].to(dev), inputs["mem_raw"].to(dev), inputs["mem_t"].to(dev),
                          inputs["mem_speed"].to(dev)).float().cpu()
        extra = {"mirror_tied": bool(self.model.symmetric), "heading_mem": inputs["_log"]}
        if plan.shape != (1, 8, 3) or not torch.isfinite(plan).all():
            raise RuntimeError(f"heading_mem_d1v3 plan {tuple(plan.shape)} or non-finite")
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
