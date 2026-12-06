#!/usr/bin/env python3
"""Local test: the Mars route command follows NAVSIM's definition (centreline point 20 m ahead, +-2 m lateral).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_route_command.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402

LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]


def car_at(world, i, lateral, yaw_off=0.0):
    """A car on sample i, `lateral` m to the road's left (+) or right (-), heading along the road + yaw_off (left +)."""
    s = world.s
    yaw = math.atan2(-s["tx"][i], -s["tz"][i])
    return ms.Car(id="djepa", x=float(s["x"][i] + s["lx"][i] * lateral), z=float(s["z"][i] + s["lz"][i] * lateral),
                  yaw=yaw + yaw_off)


def straightest(world):
    best, best_i = 1e9, 0
    for i in range(0, world.n - 12):
        j = i + 10
        s = world.s
        y = (s["x"][j] - s["x"][i]) * s["lx"][i] + (s["z"][j] - s["z"][i]) * s["lz"][i]
        if abs(y) < best:
            best, best_i = abs(y), i
    return best_i, best


def main() -> None:
    w = ms.World()
    i, off = straightest(w)
    assert off < 0.5, off  # a near-straight stretch exists to test on
    # sample "left" is the plant's left of travel (checked in the investigation): sign sanity
    s = w.s
    yaw = math.atan2(-s["tx"][i], -s["tz"][i])
    assert abs(-math.cos(yaw) - s["lx"][i]) < 1e-9 and abs(math.sin(yaw) - s["lz"][i]) < 1e-9
    assert infer.mars_route_command(w, car_at(w, i, 0.0)) == STRAIGHT
    assert infer.mars_route_command(w, car_at(w, i, -1.5)) == STRAIGHT   # < 2 m off the line: still straight
    assert infer.mars_route_command(w, car_at(w, i, -3.0)) == LEFT       # 3 m right of centre -> route is to the left
    assert infer.mars_route_command(w, car_at(w, i, +3.0)) == RIGHT      # 3 m left of centre -> route is to the right
    # heading error counts too: pointing 0.2 rad right of the road (shifts the point ~4 m left in the ego frame)
    assert infer.mars_route_command(w, car_at(w, i, 0.0, yaw_off=-0.2)) == LEFT
    assert infer.mars_route_command(w, car_at(w, i, 0.0, yaw_off=+0.2)) == RIGHT
    # the old bearing rule (0.35 rad ~ 7 m) said STRAIGHT for a 3 m offset; this one must not
    print("ok route command: +-2 m NAVSIM rule, left/right signs, heading offset")


if __name__ == "__main__":
    main()
