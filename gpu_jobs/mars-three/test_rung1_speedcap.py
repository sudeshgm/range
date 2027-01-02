#!/usr/bin/env python3
"""CPU checks for the rung-1 speed cap (swap_hooks.py, SPEED_CAP=pub_alat). Stand-in planner only, no GPU.

  python gpu_jobs/mars-three/test_rung1_speedcap.py [--baseline 26827fe]

Checks: default lap byte-identical to the prereg commit with SPEED_CAP unset; the flag acts only when set;
mirror symmetry of the retiming; no scene constants in the hook; raw and capped plan speeds recorded per call.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import torch  # noqa: E402

import numpy as np  # noqa: E402
import infer  # noqa: E402
import route  # noqa: E402
import swap_hooks  # noqa: E402
import tracking  # noqa: E402
from test_mars_finish import env  # noqa: E402


def centreline_plan(speed: float):
    """Stand-in planner (test only): 8 poses along the continuous centreline at speed, from the ego's projection."""
    def plan(world, car, ego):  # noqa: ARG001
        s0 = route.centreline_projection(world, car.x, car.z)[0]
        fx, fz, lx, lz = infer._basis(car.yaw)
        poses = []
        for k in range(1, 9):
            x, z = route.centreline_point(world, s0 + speed * 0.5 * k)
            dx, dz = x - car.x, z - car.z
            poses.append([dx * fx + dz * fz, dx * lx + dz * lz, 0.0])
        return torch.tensor([poses], dtype=torch.float32), {}
    return plan


class RecordingRenderer:
    """Blank frames; remembers the car pose of every render."""
    device = "cpu"

    def __init__(self):
        self.poses = []

    def render(self, car, cam):
        self.poses.append((round(car.x, 6), round(car.z, 6), round(car.yaw, 6)))
        return np.zeros((cam.height, cam.width, 3), np.uint8)

ROVER = "visual_v63bevkinlat1"
CLEAR = dict(START_LAT_M=None, START_YAW_DEG=None, LAP_TAG=None, ROUTE_CMD="openscene", PLAN_HOLD=None,
             START_V=None, WARMUP_S=None, MAX_STEPS=None, SPEED_CAP=None)


def load_baseline(ref: str):
    src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:gpu_jobs/mars-three/infer.py"])
    saved = sys.modules.get("infer")
    try:
        mod = types.ModuleType("infer")
        mod.__file__ = str(JOB / "infer.py")
        sys.modules["infer"] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    finally:
        if saved is not None:
            sys.modules["infer"] = saved
    return mod


def run(out: Path, module=infer, setup="v3", steps=30, planner=None, **kwargs):
    out.mkdir(parents=True, exist_ok=True)
    renderer = RecordingRenderer()
    settings = {**CLEAR, "SETUP": setup, "STEPS": str(steps), "SAME_START": "1", **kwargs}
    with env(**settings), contextlib.redirect_stdout(io.StringIO()):
        res = module.run_mars(ROVER, cache=JOB / "cache", out=out, planner=planner or centreline_plan(9.0),
                              renderer=renderer)
        tag = res.get("output_tag", module.route.output_tag(ROVER, module.route.resolve_mode("route", ROVER)))
    path = out / f"mars_{tag}.json"
    return path, json.loads(path.read_text())


def files(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def curved_plan(speed=8.0, kappa=-0.05, n=8, dt=0.5):
    """Constant-speed arc in the ego frame (forward +x, left +y)."""
    poses = []
    for k in range(1, n + 1):
        s = speed * dt * k
        th = kappa * s
        if abs(kappa) < 1e-12:
            x, y = s, 0.0
        else:
            x, y = math.sin(th) / kappa, (1.0 - math.cos(th)) / kappa
        poses.append([x, y, th])
    return torch.tensor([poses], dtype=torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="26827fe")
    a = ap.parse_args()
    base = load_baseline(a.baseline)

    with tempfile.TemporaryDirectory(prefix="rung1-") as tmp:
        root = Path(tmp)
        # 1. default unchanged: SPEED_CAP unset, byte-identical to the prereg commit, all output files
        for setup in ("v2", "v3"):
            p, d = run(root / setup / "new", setup=setup)
            b, _ = run(root / setup / "base", module=base, setup=setup)
            assert p.name == b.name
            assert files(root / setup / "new") == files(root / setup / "base"), setup
            assert all("speed_cap" not in c for c in d["calls"])
            # empty value is also off
            e, _ = run(root / setup / "empty", setup=setup, SPEED_CAP="")
            assert files(root / setup / "empty") == files(root / setup / "base"), setup
            print(f"ok default {setup}: SPEED_CAP unset or empty, all output files byte-identical to {a.baseline}")

        # 2. active only when set
        p, d = run(root / "cap", SPEED_CAP="pub_alat", LAP_TAG="cap")
        recs = [c["speed_cap"] for c in d["calls"]]
        assert recs and all(r["mode"] == "pub_alat" and r["a_pub_mps2"] == 1.61 for r in recs)
        slowed = sum(r["segments_slowed"] for r in recs)
        assert all("raw_segment_speed_mps" in r and "capped_segment_speed_mps" in r for r in recs)
        for r in recs:
            assert len(r["raw_segment_speed_mps"]) == len(r["capped_segment_speed_mps"]) == r["segments"]
            for rv, cv in zip(r["raw_segment_speed_mps"], r["capped_segment_speed_mps"]):
                if rv is not None and cv is not None:
                    assert cv <= rv + 1e-9
            assert all(b >= a_ - 1e-12 for a_, b in zip(r["raw_t_s"], r["capped_t_s"]))
        print(f"ok active: SPEED_CAP=pub_alat recorded on {len(recs)} calls, {slowed} segments slowed; "
              f"call 0 raw mean {recs[0]['raw_mean_plan_speed_mps']} -> capped {recs[0]['capped_mean_plan_speed_mps']} m/s")

        # closed loop with a fast, constantly turning stand-in plan: the cap slows it and the driven lap changes
        def turning(world, car, ego):  # noqa: ARG001
            return curved_plan(speed=8.0, kappa=-0.05).float(), {}
        pu, du = run(root / "turn_off", planner=turning, LAP_TAG="turnoff")
        pc, dc = run(root / "turn_on", planner=turning, LAP_TAG="turnon", SPEED_CAP="pub_alat")
        assert all("speed_cap" not in c for c in du["calls"])
        slowed_calls = sum(1 for c in dc["calls"] if c["speed_cap"]["segments_slowed"] > 0)
        assert slowed_calls > 0
        assert du["calls"][0]["raw_plan"] == dc["calls"][0]["raw_plan"]
        assert du["calls"][0]["world_plan"] == dc["calls"][0]["world_plan"]
        vu = max(st["after"]["v"] for st in du["steps"])
        vc = max(st["after"]["v"] for st in dc["steps"])
        assert vc < vu, (vu, vc)
        r0 = dc["calls"][0]["speed_cap"]
        print(f"ok closed loop, turning stand-in at 8 m/s: cap slowed segments on {slowed_calls}/{len(dc['calls'])} calls; "
              f"first call raw speeds {r0['raw_segment_speed_mps'][:3]} -> capped {r0['capped_segment_speed_mps'][:3]}; "
              f"max driven speed {vu:.2f} -> {vc:.2f} m/s; first-call raw and world plan identical")

        # straight fast plan: cap must not slow a straight plan
        straight = curved_plan(speed=10.0, kappa=0.0)
        path = tracking.plan_polyline((0.0, 0.0, 0.0), straight, 0.5)
        t0 = list(path["t"])
        rec = swap_hooks.retime(path, straight, 0.5)
        assert path["t"] == t0 and rec["segments_slowed"] == 0
        print("ok straight plan at 10 m/s: times unchanged")

        # curved fast plan: capped segment speeds respect sqrt(A_PUB / |kappa|)
        for kap in (-0.05, 0.05, -0.03):
            plan = curved_plan(speed=8.0, kappa=kap)
            path = tracking.plan_polyline((0.0, 0.0, 0.0), plan, 0.5)
            pts0 = [tuple(q) for q in path["pts"]]
            rec = swap_hooks.retime(path, plan, 0.5)
            assert [tuple(q) for q in path["pts"]] == pts0
            assert rec["segments_slowed"] > 0
            for i, k_ in enumerate(rec["kappa_rad_per_m"]):
                lim = math.sqrt(1.61 / max(abs(k_), 1e-4))
                cv = rec["capped_segment_speed_mps"][i]
                assert cv <= lim + 1e-3, (kap, i, cv, lim)
            print(f"ok curved kappa {kap}: slowed {rec['segments_slowed']}/{rec['segments']}, "
                  f"raw {rec['raw_segment_speed_mps'][3]} -> capped {rec['capped_segment_speed_mps'][3]} m/s, "
                  f"kappa est {rec['kappa_rad_per_m'][3]}")

        # slow curved plan stays unchanged (cap only slows)
        slow = curved_plan(speed=1.0, kappa=-0.05)
        path = tracking.plan_polyline((0.0, 0.0, 0.0), slow, 0.5)
        t0 = list(path["t"])
        rec = swap_hooks.retime(path, slow, 0.5)
        assert path["t"] == t0 and rec["segments_slowed"] == 0
        print("ok slow curved plan at 1 m/s: times unchanged")

        # unknown value refused
        try:
            run(root / "bad", SPEED_CAP="public_alat_p99")
        except SystemExit as e:
            assert "SPEED_CAP" in str(e)
            print("ok unknown SPEED_CAP value refused:", e)
        else:
            raise AssertionError("unknown SPEED_CAP value was accepted")

    # 3. mirror symmetry
    for kap in (-0.05, -0.02, -0.08):
        left = curved_plan(speed=8.0, kappa=kap)
        right = left.clone()
        right[..., 1] *= -1
        right[..., 2] *= -1
        outs = []
        for plan in (left, right):
            path = tracking.plan_polyline((0.0, 0.0, 0.0), plan, 0.5)
            outs.append((swap_hooks.retime(path, plan, 0.5), [tuple(q) for q in path["pts"]]))
        (ra, pa), (rb, pb) = outs
        assert ra["capped_t_s"] == rb["capped_t_s"], (kap, ra["capped_t_s"], rb["capped_t_s"])
        assert ra["capped_segment_speed_mps"] == rb["capped_segment_speed_mps"]
        for ka, kb in zip(ra["kappa_rad_per_m"], rb["kappa_rad_per_m"]):
            assert abs(ka + kb) < 1e-5, (ka, kb)
        for (xa, ya), (xb, yb) in zip(pa, pb):
            assert abs(xa + xb) < 1e-9 and abs(ya - yb) < 1e-9  # world x is the ego lateral axis at yaw 0
        print(f"ok mirror kappa {kap}: identical retimed stamps, opposite curvature signs")

    # 4. no scene constants
    src = (JOB / "swap_hooks.py").read_text()
    banned = ["hellas", "underwood", "mars", "3.71", "0.72", "7.4", "muRoad", "muOff", "halfWidth", "gravity"]
    hits = [w for w in banned if re.search(re.escape(w), src, re.IGNORECASE)]
    assert not hits, hits
    nums = set(re.findall(r"(?<![\w.])\d+\.\d+", src))
    assert nums <= {"1.61", "1.613", "2.0", "0.0"}, nums  # 1.613 only in the derivation note; 2.0 and 0.0 are arithmetic
    print("ok no scene constants: swap_hooks.py names no scene and its only decimal constant is A_PUB = 1.61")
    print("ALL OK")


if __name__ == "__main__":
    main()
