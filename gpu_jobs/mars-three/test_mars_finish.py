#!/usr/bin/env python3
"""Local CPU tests for MODE=mars STEPS=finish: finish-line detection and the safety cap.

Uses a stand-in plan source (along the Hellas centreline, or a parked plan) so the hold-plan loop can be
exercised without loading a rover checkpoint. Does not write to gpu_jobs/mars-three/out/.

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_mars_finish.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer as infer_mod  # noqa: E402
import mars_scene as ms  # noqa: E402


class DummyRenderer:
    device = "cpu"

    def render(self, car, cam):  # noqa: ARG002
        return np.zeros((cam.height, cam.width, 3), np.uint8)


def along_track_plan(world, car, ego, speed=2.0):  # noqa: ARG001
    """Stand-in 4 s plan: 8 poses along the route centreline at `speed` m/s. Test only."""
    i = world.project_index(car.x, car.z)
    fx, fz, lx, lz = infer_mod._basis(car.yaw)
    poses = []
    for k in range(1, 9):
        ahead = max(1, int(round((speed * infer_mod.NAVSIM_DT * k) / 2.0)))  # samples are 2 m apart
        j = (i + ahead) % world.n
        x, z = world.sx[j], world.sz[j]
        yaw = math.atan2(-world.s["tx"][j], -world.s["tz"][j])
        dx, dz = x - car.x, z - car.z
        poses.append([dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(yaw - car.yaw, 2 * math.pi)])
    return torch.tensor([poses], dtype=torch.float32), {}


def parked_plan(world, car, ego):  # noqa: ARG001
    """Stand-in plan that stays at the current pose. Test only."""
    return torch.zeros((1, 8, 3), dtype=torch.float32), {}


@contextmanager
def env(**kwargs):
    keys = list(kwargs)
    old = {k: os.environ.get(k) for k in keys}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_loop(planner, **env_vars) -> dict:
    with env(**env_vars), tempfile.TemporaryDirectory(prefix="mars-finish-") as tmp:
        out = Path(tmp)
        (out / "frames").mkdir()
        return infer_mod.run_mars(
            "djepa", cache=JOB / "cache", out=out, planner=planner, renderer=DummyRenderer(),
        )


def test_spawn_need_and_progress_wrap():
    world = ms.World()
    assert abs(world.length - 930.3644439636964) < 1e-6
    for rover, back in ms.SPAWN_BACK.items():
        car = ms.Car.spawn(world, rover)
        assert car.need == back + world.length
        assert car.traveled == 0.0
        assert car.finished is None
        q = world.project(car.x, car.z)
        assert car.prevS == q["s"]
        # wrap: a large forward jump in s must unwrap and count as a short step, not almost a lap
        car.prevS = q["s"]
        car.x, car.z = world.sx[(q["index"] + 1) % world.n], world.sz[(q["index"] + 1) % world.n]
        ms.update_progress(car, world, 1.25)
        assert 0 < car.traveled < 4, car.traveled
        assert car.finished is None
    # crossing need marks finished at the tick time, matching plant.ts / the viewer HUD
    car = ms.Car.spawn(world, "djepa")
    car.traveled = car.need - 0.05
    i = world.project_index(car.x, car.z)
    car.x, car.z = world.sx[(i + 1) % world.n], world.sz[(i + 1) % world.n]
    ms.update_progress(car, world, 12.5)
    assert car.finished == 12.5
    assert car.traveled >= car.need


def test_default_cap():
    length = 930.3644439636964
    cap = infer_mod.default_max_steps(length, 0.5)
    assert cap == 2481, cap
    with env(STEPS="finish", MAX_STEPS=None):
        limit, until = infer_mod.mars_step_limit(length, 0.5)
        assert until is True and limit == 2481
    with env(STEPS="20"):
        limit, until = infer_mod.mars_step_limit(length, 0.5)
        assert until is False and limit == 20
    with env(STEPS="finish", MAX_STEPS="17"):
        limit, until = infer_mod.mars_step_limit(length, 0.5)
        assert until is True and limit == 17


def test_finish_detection():
    # Spawn is already ~10 m before the posts. Start 6 m short of need so a short stand-in drive crosses the line.
    def planner(world, car, ego):
        if car.traveled == 0.0:
            car.traveled = car.need - 6.0
        return along_track_plan(world, car, ego)

    result = run_loop(planner, STEPS="finish", MAX_STEPS="80", FRAME_EVERY="8")
    assert result["stop_reason"] == "finished", result
    assert result["finished"] is True
    assert result["lap_time_s"] is not None and result["lap_time_s"] > 0
    assert result["progress_m"] >= result["need_m"]
    assert result["steps"] < 80
    assert result["route_length_m"] == 930.364
    assert result["commands"] == result["steps"]
    # first call + last pose (every-8th would only add more if the run were long)
    assert result["frames"], result["frames"]
    names = [Path(f).name for f in result["frames"]]
    assert any(n.startswith("djepa_step00_") for n in names)
    last = result["steps"] - 1
    assert any(n.startswith(f"djepa_step{last:02d}_") for n in names)


def test_cap_and_numeric_steps():
    result = run_loop(along_track_plan, STEPS="finish", MAX_STEPS="6", FRAME_EVERY="1")
    assert result["stop_reason"] == "max_steps", result
    assert result["finished"] is False
    assert result["steps"] == 6
    assert result["commands"] == 6
    assert result["lap_time_s"] is None
    assert result["progress_m"] < result["need_m"]

    numeric = run_loop(along_track_plan, STEPS="5", FRAME_EVERY="1")
    assert numeric["stop_reason"] == "steps", numeric
    assert numeric["finished"] is False
    assert numeric["steps"] == 5


def test_stuck_stop():
    result = run_loop(parked_plan, STEPS="finish", MAX_STEPS="80", STUCK_S="2", FRAME_EVERY="8")
    assert result["stop_reason"] == "stuck", result
    assert result["finished"] is False
    # 2 s window at dt 0.5 is 4 rows; stop on the row that completes the window
    assert 4 <= result["steps"] <= 8, result["steps"]
    assert result["progress_m"] < 0.5


def main() -> None:
    test_spawn_need_and_progress_wrap()
    print("ok spawn/need/progress")
    test_default_cap()
    print("ok default cap")
    test_finish_detection()
    print("ok finish detection")
    test_cap_and_numeric_steps()
    print("ok cap and numeric STEPS")
    test_stuck_stop()
    print("ok stuck stop")
    print("all test_mars_finish checks passed")


if __name__ == "__main__":
    main()
