#!/usr/bin/env python3
"""Local CPU tests for MODE=mars STEPS=finish: finish-line detection and the safety cap.

Uses a stand-in plan source (along the Hellas centreline, or a parked plan) so the hold-plan loop can be
exercised without loading a rover checkpoint. Does not write to gpu_jobs/mars-three/out/.

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_mars_finish.py
"""

from __future__ import annotations

import json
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


def test_stalled_stop():
    """A rover that plans to stay put (throttle 0, v 0) ends the lap after STALL_S seconds as `stalled`."""
    result = run_loop(parked_plan, STEPS="finish", MAX_STEPS="80", STALL_S="2", FRAME_EVERY="8")
    assert result["stop_reason"] == "stalled", result
    assert result["finished"] is False
    # 2 s window at dt 0.5 is 4 rows; stop on the row that completes the window
    assert 4 <= result["steps"] <= 8, result["steps"]
    assert result["progress_m"] < 0.5


def straight_ahead_plan(world, car, ego, speed=2.5):  # noqa: ARG001
    """Stand-in plan that ignores the road: 8 poses straight along the current heading. Test only."""
    return torch.tensor([[[speed * infer_mod.NAVSIM_DT * k, 0.0, 0.0] for k in range(1, 9)]], dtype=torch.float32), {}


def run_loop_log(planner, **env_vars) -> tuple[dict, dict]:
    with env(**env_vars), tempfile.TemporaryDirectory(prefix="mars-finish-") as tmp:
        out = Path(tmp)
        (out / "frames").mkdir()
        res = infer_mod.run_mars("djepa", cache=JOB / "cache", out=out, planner=planner, renderer=DummyRenderer())
        return res, json.loads((out / "mars_djepa.json").read_text())


def test_off_road_is_an_event_not_a_stop():
    """Driving straight on at the first bend leaves the road. The old rule ended the lap after 30 s off-road
    (stop_reason off_road). Now it is logged, and the lap ends only at max_steps (boundary and stall disabled)."""
    result, log = run_loop_log(straight_ahead_plan, STEPS="finish", MAX_STEPS="160", FRAME_EVERY="8",
                               BOUNDARY_M="1e9", STALL_S="1e9", IMMOBILE_S="1e9")
    assert result["stop_reason"] == "max_steps", result["stop_reason"]
    assert result["steps"] == 160
    assert result["off_road_s"] > 30.0, result["off_road_s"]  # more than the old 30 s limit
    kinds = [e["kind"] for e in log["lap_events"]["events"]]
    assert "off_road_start" in kinds, kinds
    assert log["lap_events"]["policy"]["boundary_m"] == 1e9


def test_out_of_bounds_stop():
    result, log = run_loop_log(straight_ahead_plan, STEPS="finish", MAX_STEPS="400", FRAME_EVERY="8")
    assert result["stop_reason"] == "out_of_bounds", result["stop_reason"]
    assert result["max_dist_from_centreline_m"] > 25.0
    assert log["lap_events"]["events"][0]["kind"] == "off_road_start"


def test_off_road_rover_can_drive_back():
    """Start 4 m past the lane edge at rest, facing the road, and plan to drive straight on at 3 m/s. With the old
    constant 1.35 m/s^2 off-road drag the rover could not move (full throttle gives +0.5); now it gathers speed,
    climbs the berm and is back on the road (off_road_end), and the lap goes on instead of ending off_road."""
    done = {}

    def planner(world, car, ego):
        if not done:
            q = world.project(car.x, car.z)
            side = 1.0 if q["lateral"] >= 0 else -1.0
            off = side * (world.half + 4.0) - q["lateral"]
            car.x += q["lx"] * off
            car.z += q["lz"] * off
            car.yaw = math.atan2(side * q["lx"], side * q["lz"])  # forward = -side * (lx, lz): toward the centreline
            done["start_dist"] = world.project(car.x, car.z)["dist"]
        return straight_ahead_plan(world, car, ego, speed=3.0)

    result, log = run_loop_log(planner, STEPS="finish", MAX_STEPS="60", FRAME_EVERY="8")
    assert done["start_dist"] > 11.0, done
    kinds = [e["kind"] for e in log["lap_events"]["events"]]
    assert kinds[0] == "off_road_start" and "off_road_end" in kinds, kinds
    assert result["stop_reason"] != "off_road"
    assert max(r["after"]["v"] for r in log["steps"]) > 1.5


def test_same_start():
    """Since 57d4cb9 the baked slots are the same for all three rovers (centreline, 16 m back), so unset and
    SAME_START=1 agree: identical spawn pose, s, need and call-0 command."""
    right = [0.0, 0.0, 1.0, 0.0]
    world = ms.World()
    baked = {r: dict(world.spawn[r]) for r in ("djepa", "ipad", "sgdrive")}
    default = {
        "djepa": {"s": 32.0, "cmd": right, "back": 16.0},
        "ipad": {"s": 32.0, "cmd": right, "back": 16.0},
        "sgdrive": {"s": 32.0, "cmd": right, "back": 16.0},
    }
    with env(SAME_START=None):
        assert ms.same_start() is False
        poses = {}
        for rover in ("djepa", "ipad", "sgdrive"):
            car = ms.Car.spawn(world, rover)
            b = baked[rover]
            assert (car.x, car.z, car.yaw, car.h) == (b["x"], b["z"], b["yaw"], b["h"]), rover
            assert car.prevS == default[rover]["s"], (rover, car.prevS)
            assert car.need == default[rover]["back"] + world.length
            cmd = infer_mod.mars_route_command(world, car)
            assert cmd == default[rover]["cmd"], (rover, cmd)
            poses[rover] = (car.x, car.z, car.yaw, car.prevS)
        assert poses["djepa"] == poses["ipad"] == poses["sgdrive"]

    with env(SAME_START="1"):
        assert ms.same_start() is True
        cars = {r: ms.Car.spawn(world, r) for r in ("djepa", "ipad", "sgdrive")}
        cmds = {r: infer_mod.mars_route_command(world, c) for r, c in cars.items()}
        ref = cars["sgdrive"]
        key = lambda c: (c.x, c.z, c.yaw, c.h, c.prevS, c.need)  # noqa: E731
        for rover, car in cars.items():
            assert key(car) == key(ref), rover
            assert cmds[rover] == cmds["sgdrive"], rover
            assert car.need == ms.SAME_START_BACK + world.length
            assert car.prevS == 32.0
        # shared pose is today's SGDrive slot (centreline, 16 m back); command is therefore the same
        b = baked["sgdrive"]
        assert abs(ref.x - b["x"]) < 1e-12 and abs(ref.z - b["z"]) < 1e-12
        assert abs(ref.yaw - b["yaw"]) < 1e-12 and abs(ref.h - b["h"]) < 1e-9
        assert cmds["sgdrive"] == right

        result = run_loop(parked_plan, STEPS="1", FRAME_EVERY="1", SAME_START="1")
        assert result["same_start"] is True
        assert result["spawn"]["s"] == 32.0
        assert result["spawn"]["x"] == ref.x and result["spawn"]["z"] == ref.z
        assert result["spawn"]["yaw"] == ref.yaw
        assert result["call0_command"] == right
        assert result["need_m"] == round(ms.SAME_START_BACK + world.length, 3)

    # the short run above used a temp dir; check the same fields on a file written under SAME_START=1
    with env(SAME_START="1", STEPS="1", FRAME_EVERY="1"), tempfile.TemporaryDirectory(prefix="mars-same-") as tmp:
        out = Path(tmp)
        (out / "frames").mkdir()
        result = infer_mod.run_mars(
            "ipad", cache=JOB / "cache", out=out, planner=parked_plan, renderer=DummyRenderer(),
        )
        data = json.loads((out / "mars_ipad.json").read_text())
        assert result["same_start"] is True and data["same_start"] is True
        assert data["spawn"] == result["spawn"]
        assert data["spawn"]["s"] == 32.0
        assert data["call0_command"] == result["call0_command"] == right


def main() -> None:
    test_spawn_need_and_progress_wrap()
    print("ok spawn/need/progress")
    test_default_cap()
    print("ok default cap")
    test_finish_detection()
    print("ok finish detection")
    test_cap_and_numeric_steps()
    print("ok cap and numeric STEPS")
    test_stalled_stop()
    print("ok stalled stop")
    test_off_road_is_an_event_not_a_stop()
    print("ok off-road is an event, not a stop")
    test_out_of_bounds_stop()
    print("ok out_of_bounds stop")
    test_off_road_rover_can_drive_back()
    print("ok off-road rover drives back")
    test_same_start()
    print("ok SAME_START spawn and call-0 command")
    print("all test_mars_finish checks passed")


if __name__ == "__main__":
    main()
