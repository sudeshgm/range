#!/usr/bin/env python3
"""CPU tests for lap_policy.py (the STEPS=finish stop rules) and the one-place-for-thresholds rule.

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_lap_policy.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import lap_policy as lp  # noqa: E402

DT = 0.5


def car(v=0.0, on_road=True, finished=None, x=0.0, z=0.0, traveled=0.0):
    return SimpleNamespace(v=v, onRoad=on_road, finished=finished, x=x, z=z, traveled=traveled)


def q(dist=0.0, lateral=None, s=100.0):
    return {"dist": dist, "lateral": dist if lateral is None else lateral, "s": s}


def feed(mon, rows):
    """rows: iterable of (car, q, a_need, contact); returns the first stop reason."""
    for k, (c, qq, a_need, contact) in enumerate(rows):
        r = mon.update(k, c, qq, a_need, contact)
        if r:
            return r, k
    return None, None


def test_defaults_in_one_place():
    p = lp.LapPolicy()
    assert (p.stall_s, p.immobile_s, p.immobile_m, p.boundary_m) == (30.0, 90.0, 1.0, 25.0)
    # nothing else in the job may define its own stuck / off-road limits
    for f in ("infer.py", "mars_scene.py", "replay.py"):
        src = (JOB / f).read_text()
        assert not re.search(r"^(STUCK_S|STUCK_PROGRESS_M|OFF_ROAD_S)\b", src, re.M), f
        assert 'environ.get("STUCK_S"' not in src and 'environ.get("OFF_ROAD_S"' not in src, f


def test_off_road_never_stops():
    mon = lp.LapMonitor(lp.LapPolicy(), DT)
    # 20 minutes (2400 rows) off the road, moving, 12 m from the centreline: no stop
    rows = [(car(v=2.0, on_road=False, x=k * 1.0), q(12.0), 5.0, False) for k in range(2400)]
    assert feed(mon, rows) == (None, None)
    assert mon.off_road_rows == 2400
    assert [e["kind"] for e in mon.events] == ["off_road_start"]


def test_off_road_events_start_and_end():
    mon = lp.LapMonitor(lp.LapPolicy(), DT)
    seq = [True] * 3 + [False] * 4 + [True] * 2
    rows = [(car(v=2.0, on_road=on, x=k), q(1.0 if on else 9.0), 1.0, False) for k, on in enumerate(seq)]
    assert feed(mon, rows) == (None, None)
    assert [(e["kind"], e["step"]) for e in mon.events] == [("off_road_start", 3), ("off_road_end", 7)]
    assert mon.summary()["off_road_s"] == 2.0


def test_finished():
    mon = lp.LapMonitor(lp.LapPolicy(), DT)
    assert mon.update(0, car(finished=12.5), q(), 1.0, False) == "finished"


def test_stalled_needs_rest_and_no_forward_plan():
    p = lp.LapPolicy(stall_s=30.0)
    rows_needed = int(30.0 / DT)
    # at rest, plan asks for no acceleration: stalled on the row that completes 30 s
    mon = lp.LapMonitor(p, DT)
    got = feed(mon, [(car(v=0.0), q(), 0.0, False)] * 200)
    assert got == ("stalled", rows_needed - 1), got
    # a plan that brakes (target behind) counts as no forward acceleration
    mon = lp.LapMonitor(p, DT)
    assert feed(mon, [(car(v=0.0), q(), -40.0, False)] * 200)[0] == "stalled"
    # at rest but the plan wants to go (the drag trap / a blocked rover): not stalled
    mon = lp.LapMonitor(p, DT)
    assert feed(mon, [(car(v=0.0, x=0.0), q(), 30.0, False)] * (rows_needed * 2))[0] is None
    # moving: not stalled
    mon = lp.LapMonitor(p, DT)
    assert feed(mon, [(car(v=1.0, x=k), q(), 0.0, False) for k in range(200)])[0] is None
    # a pause shorter than 30 s resets: 59 rows at rest, one moving row, repeated
    mon = lp.LapMonitor(p, DT)
    rows = []
    for rep in range(5):
        rows += [(car(v=0.0, x=rep), q(), 0.0, False)] * 59 + [(car(v=1.0, x=rep + 0.5), q(), 0.0, False)]
    assert feed(mon, rows)[0] is None


def test_immobile_only_when_it_never_moved():
    p = lp.LapPolicy(immobile_s=90.0, immobile_m=1.0)
    window = int(90.0 / DT)
    # commanded to go, but never leaves a 1 m disc for 90 s
    mon = lp.LapMonitor(p, DT)
    got = feed(mon, [(car(v=0.0, x=0.2 * (k % 2)), q(), 30.0, False) for k in range(400)])
    assert got[0] == "immobile" and got[1] == window, got
    # a rover orbiting in a loop that closes (back at the start after 90 s) is moving: not immobile
    import math
    rows = []
    for k in range(400):
        a = 2 * math.pi * k / 24.0  # one loop per 12 s, radius 4 m
        rows.append((car(v=2.0, x=4 * math.cos(a), z=4 * math.sin(a)), q(), 30.0, False))
    assert feed(lp.LapMonitor(p, DT), rows)[0] is None


def test_out_of_bounds():
    mon = lp.LapMonitor(lp.LapPolicy(boundary_m=25.0), DT)
    rows = [(car(v=3.0, on_road=False), q(24.9), 1.0, False)] * 5 + [(car(v=3.0, on_road=False), q(25.1), 1.0, False)]
    assert feed(mon, rows) == ("out_of_bounds", 5)
    assert abs(mon.max_dist_m - 25.1) < 1e-9


def test_contact_events():
    mon = lp.LapMonitor(lp.LapPolicy(), DT)
    seq = [False, True, True, False, True]
    rows = [(car(v=1.5, x=k), q(0.3), 1.0, c) for k, c in enumerate(seq)]
    assert feed(mon, rows) == (None, None)
    assert [e["kind"] for e in mon.events] == ["solid_contact", "solid_contact"]
    assert mon.summary()["solid_contact_rows"] == 3


def test_env_overrides():
    old = {k: os.environ.get(k) for k in ("STALL_S", "IMMOBILE_S", "IMMOBILE_M", "BOUNDARY_M")}
    try:
        os.environ.update({"STALL_S": "2", "IMMOBILE_S": "4", "IMMOBILE_M": "0.5", "BOUNDARY_M": "10"})
        p = lp.LapPolicy.from_env()
        assert (p.stall_s, p.immobile_s, p.immobile_m, p.boundary_m) == (2.0, 4.0, 0.5, 10.0)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert lp.LapPolicy.from_env() == lp.LapPolicy()


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all test_lap_policy checks passed")


if __name__ == "__main__":
    main()
