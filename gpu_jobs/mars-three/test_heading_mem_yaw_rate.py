#!/usr/bin/env python3
"""CPU checks for the heading_mem_d1 / heading_mem_d1v31 yaw-rate fix (adapters/heading_mem.py, adapters/heading_mem_v31.py).

Both heads were trained with the memory replayed from logged poses as wrap(h_k - h_(k-1)) / DT over consecutive 0.5 s
frames (kaggle_d1/train_d1.py and kaggle_d1v31/train_d1v31.py, log_memory). The adapters must feed that 0.5 s finite
difference, -ego["history"][-2][2] / 0.5, and ignore the instantaneous can_bus yaw rate. No weights needed: preprocess only.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import heading_mem_model as HM  # noqa: E402
import heading_mem_v31_model as V31  # noqa: E402
from adapters import heading_mem as A1  # noqa: E402
from adapters import heading_mem_v31 as A31  # noqa: E402

S = [0.0, 1.0, 0.0, 0.0]
FRAMES = [{"cam_l0": np.zeros((256, 272, 3), np.uint8), "cam_f0": np.zeros((256, 480, 3), np.uint8),
           "cam_r0": np.zeros((256, 272, 3), np.uint8)}]
CASES = (("heading_mem_d1", A1, HM.HeadingMemory, HM.DT_CALL),
         ("heading_mem_d1v31", A31, V31.HeadingMemoryV31, V31.DT_CALL))


def wrap(x: float) -> float:
    return math.remainder(x, 2 * math.pi)


def ego(prev_minus_now: float, can: float | None) -> dict:
    e = {"command": S, "velocity": [5.0, 0.0], "acceleration": [0.0, 0.0],
         "history": [[0.0, 0.0, 0.0]] * 2 + [[-2.5, 0.0, prev_minus_now], [0.0, 0.0, 0.0]]}
    if can is not None:
        e["can_bus_frames"] = [{"yaw_rate": can}] * 4
    return e


def test_training_replay_uses_half_second_difference():
    for f in ("kaggle_d1/train_d1.py", "kaggle_d1v31/train_d1v31.py"):
        src = (JOB / f).read_text()
        body = src[src.index("def log_memory("):]
        body = body[:body.index("\n\n\n")]
        assert "rates.append(0.0 if prev_h is None else B1.wrap(h - prev_h) / DT)" in body, f
        assert "mem.update(cmds[k], rates[k], speeds[k], DT)" in body, f
    assert HM.DT_CALL == V31.DT_CALL == 0.5
    print("  training: log_memory feeds wrap(h_k - h_(k-1)) / 0.5 s for D1 and D1 v3.1")


def test_adapters_use_history_and_ignore_can_bus():
    rng = np.random.default_rng(0)
    steps = rng.uniform(-0.08, 0.08, 30)
    for name, mod, mem_cls, dt in CASES:
        for can in (None, 7.0, -3.0):
            ad = mod.__dict__["HeadingMemAdapter" if name == "heading_mem_d1" else "HeadingMemV31Adapter"].__new__(
                mod.__dict__["HeadingMemAdapter" if name == "heading_mem_d1" else "HeadingMemV31Adapter"])
            ad.mem = mem_cls()
            ad.probe_inject = None
            yaw, cum = 0.0, 0.0
            for k in range(31):
                prev = yaw
                if k > 0:
                    yaw = yaw + float(steps[k - 1])
                inp = ad.preprocess(FRAMES, ego(wrap(prev - yaw), can))
                log = inp["_log"]
                assert log["yaw_rate_source"] == "history_dyaw", (name, log)
                if k > 0:
                    cum += wrap(yaw - prev)
                    assert abs(log["yaw_rate"] - wrap(yaw - prev) / dt) < 1e-9, (name, k)
                assert abs(ad.mem.dpsi - cum) < 1e-6, (name, k, ad.mem.dpsi, cum)
        # sign: turning LEFT (yaw increases) -> positive rate; the can_bus value does not leak in
        assert mod.yaw_rate_from_history(ego(wrap(-0.05), 9.0)) > 0
        assert mod.yaw_rate_from_history(ego(wrap(+0.05), -9.0)) < 0
        assert mod.yaw_rate_from_history({"history": [[0, 0, 0]]}) == 0.0
        print(f"  {name}: yaw rate = 0.5 s history finite difference, memory dpsi == summed wrapped yaw change, can_bus ignored")


def main():
    for t in (test_training_replay_uses_half_second_difference, test_adapters_use_history_and_ignore_can_bus):
        t()
        print("OK", t.__name__)
    print("OK 2 tests")


if __name__ == "__main__":
    main()
