#!/usr/bin/env python3
"""Plant tests for the recoverable off-road drag.

No torch. Proves: on-road behaviour is unchanged vs. the pre-soft-offroad
baseline; off-road from v=0 at throttle 1 and steer 0 gains speed; TypeScript
and Python constants / drag function stay in parity (mars_scene.py --check
covers the integrated stepCar port against hellas.json).

  python3 gpu_jobs/mars-three/test_plant_offroad.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402


# On-road SGDrive spawn, throttle already 1, steer 0, brake 0. Captured on
# main before the off-road change; on-road behaviour must stay identical.
ON_ROAD_SGDRIVE = [
    (1, 0.019200666666666664, 178.47391715932017, 31.35497825638447, 2.79277915718687),
    (30, 0.5754424416911184, 178.4231933969169, 31.49445014957452, 2.79277915718687),
    (60, 1.0669287850790767, 178.2802483475304, 31.88749703165657, 2.79277915718687),
    (120, 1.1749750706488493, 177.93758355727377, 32.82970054264031, 2.79277915718687),
]


def flat_offroad_pose(world: ms.World) -> tuple[float, float, float]:
    past = world.half + world.shoulder + 1.0
    for i in range(0, world.n, 5):
        for sign in (1, -1):
            x = world.sx[i] + world.s["lx"][i] * sign * past
            z = world.sz[i] + world.s["lz"][i] * sign * past
            q = world.project(x, z)
            h = world.height(x, z)
            yaw = math.atan2(-world.s["tx"][i], -world.s["tz"][i])
            slope = ms.slope_along(world, x, z, yaw)
            if q["dist"] > world.half + world.shoulder and abs(q["roadH"] - h) < 0.08 and abs(slope) < 0.05:
                return float(x), float(z), float(yaw)
    raise AssertionError("no flat off-road pose")


def test_off_road_drag_ramp() -> None:
    half, shoulder = 7.4, 5.0
    assert ms.off_road_drag(0.0, 0.0, half, shoulder) == 0.0
    assert ms.off_road_drag(3.0, half - 0.01, half, shoulder) == 0.0
    assert ms.off_road_drag(0.0, half, half, shoulder) == 0.0
    mid = ms.off_road_drag(0.0, half + shoulder / 2, half, shoulder)
    assert abs(mid - 0.5 * ms.OFF_ROAD_DRAG_C0) < 1e-12
    full = ms.OFF_ROAD_DRAG_C0 + ms.OFF_ROAD_DRAG_C1 * 2.0
    assert ms.off_road_drag(2.0, half + shoulder, half, shoulder) == full
    assert ms.off_road_drag(2.0, half + shoulder + 10.0, half, shoulder) == full
    # Constants must stay in lockstep with plant.ts (documented there too).
    assert ms.OFF_ROAD_DRAG_C0 == 0.2
    assert ms.OFF_ROAD_DRAG_C1 == 0.033


def test_on_road_unchanged() -> None:
    world = ms.World()
    car = ms.Car.spawn(world, "sgdrive")
    car.throttle = 1.0
    ticks = 0
    for want_ticks, v, x, z, yaw in ON_ROAD_SGDRIVE:
        while ticks < want_ticks:
            ms.step_car(car, world, 0.0, 1.0, 0.0, ms.TICK)
            ticks += 1
        assert abs(car.v - v) < 1e-9, (ticks, car.v, v)
        assert abs(car.x - x) < 1e-9, (ticks, car.x, x)
        assert abs(car.z - z) < 1e-9, (ticks, car.z, z)
        assert abs(car.yaw - yaw) < 1e-9, (ticks, car.yaw, yaw)
        assert car.onRoad is True


def test_off_road_gains_speed() -> None:
    world = ms.World()
    x, z, yaw = flat_offroad_pose(world)
    h = world.height(x, z)
    q0 = world.project(x, z)
    assert q0["dist"] >= world.half + world.shoulder
    car = ms.Car.spawn(world, "sgdrive")
    car.x, car.z, car.yaw = x, z, yaw
    car.v = 0.0
    car.wheel = 0.0
    car.throttle = 1.0
    car.brake = 0.0
    car.h = car.prevH = h
    car.onRoad = False
    speeds = [0.0]
    for _ in range(180):
        ms.step_car(car, world, 0.0, 1.0, 0.0, ms.TICK)
        speeds.append(car.v)
    assert car.onRoad is False
    assert speeds[30] > speeds[0], speeds[30]
    assert speeds[180] > speeds[30], (speeds[30], speeds[180])
    assert speeds[180] > 0.4, speeds[180]
    assert speeds[180] < 5.0, speeds[180]


def test_port_parity() -> None:
    out = ms.check_port(ms.World())
    assert out["height_max_err"] <= 1e-6
    assert out["index_mismatch"] == 0
    assert out["plant_max_err"] <= 1e-4


def main() -> None:
    test_off_road_drag_ramp()
    print("ok off-road drag ramp")
    test_on_road_unchanged()
    print("ok on-road unchanged")
    test_off_road_gains_speed()
    print("ok off-road gains speed")
    test_port_parity()
    print("ok port parity")
    print("all test_plant_offroad checks passed")


if __name__ == "__main__":
    main()
