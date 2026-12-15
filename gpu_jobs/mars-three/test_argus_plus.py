#!/usr/bin/env python3
"""CPU checks for the Argus+ adapter (adapters/argus_plus.py), ROVER=argus_plus.

  python gpu_jobs/mars-three/test_argus_plus.py                    # weight-free checks
  ARGUS_CPU_FORWARD=1 PYTHONPATH=<timm safetensors> python ...     # + the real 93 MB checkpoint and DINOv2-B (346 MB)
                                                                   #   in cache/weights/argus_plus, cache/Argus at the pinned SHA

Always: registry entry (pinned SHA, two sha256-pinned public files, NAVSIM rig at 1148x672, 10 x 0.3 s plan), the goals are
the named constant and equal argus.inputs.route_goals(np.zeros((0, 2))) (checked when cache/Argus exists), the goal and the command never
change the ego block, the conditioning block ends with the constant goals, the rear-axle conversion keeps a straight plan
straight, the model sees cameras, ego block, conditioning only. With the weights: strict load, one forward on grey images
gives a finite 10-pose plan whose goals are the constant ones whatever the command is.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import adapters.argus_plus as A  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"


def test_registry_entry():
    s = registry.get("argus_plus")
    assert s.repo_sha == "b85aed614e9731565ae64a8fe02f80a39b9bbb5b" and s.history_frames == 1 and s.sub_hz == 0
    assert [w.files[0] for w in s.weights] == ["argus_dinov2_vitb14.pth", "vit_base_patch14_reg4_dinov2.lvd142m.safetensors"]
    assert all(w.kind == "url_file" and w.known_sha256 and len(w.known_sha256[0][1]) == 64 for w in s.weights)
    assert [c.name for c in s.cams] == ["cam_f0", "cam_b0", "cam_l0", "cam_r0"]  # policy.cameras["nuplan"]
    assert all((c.width, c.height) == (1148, 672) and not c.crop_top and not c.crop_left for c in s.cams)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (10, 0.3, "xyh") and not s.lidar and not s.route_target and not s.ego_can_bus


def test_constant_goal():
    assert A.ARGUS_CONSTANT_GOALS == ((40.0, 0.0, 0.0), (60.0, 0.0, 0.0), (80.0, 0.0, 0.0))
    repo = CACHE / "Argus"
    if (repo / "argus" / "inputs.py").exists():
        sys.path.insert(0, str(repo))
        from argus.inputs import route_goals

        assert np.allclose(route_goals(np.zeros((0, 2))), np.array(A.ARGUS_CONSTANT_GOALS))  # the release's own no-route default
        from argus.geometry import rear_axle_plan, PACIFICA_LENGTH, PACIFICA_WIDTH, PACIFICA_REAR_AXLE_TO_CENTER

        assert (A.VEH_LENGTH, A.VEH_WIDTH, A.REAR_AXLE_TO_CENTER) == (PACIFICA_LENGTH, PACIFICA_WIDTH, PACIFICA_REAR_AXLE_TO_CENTER)
        plan = np.stack([np.linspace(1, 10, 10), 0.05 * np.linspace(1, 10, 10) ** 2, np.zeros(10)], axis=1)
        assert np.allclose(rear_axle_plan(plan, A.REAR_AXLE_TO_CENTER), A.rear_axle_plan(plan, A.REAR_AXLE_TO_CENTER))
        print("  constant goals == argus.inputs.route_goals(np.zeros((0, 2))); vendored rear_axle_plan == argus.geometry.rear_axle_plan")
    cond = A.conditioning_block([0.0] * 18)
    assert cond.shape == (27,) and np.allclose(cond[18:], [0.2, 0, 0, 0.3, 0, 0, 0.4, 0, 0])  # x/200, y/200, dz/12


def test_ego_block_has_no_route_or_command():
    base = A.ego_block([6.0, 0.0], [0.5, 0.0])
    assert base.shape == (10,) and abs(base[0] - 0.1) < 1e-6 and base[6] == np.float32(40.0 / 60.0)
    assert np.allclose(base[7:], [1, 0, 0])  # a car
    turn = A.ego_block([6.0, 0.0], [0.5, 1.2])  # lateral acceleration -> steer estimate, ego state only
    assert turn[3] > 0 and turn[5] > 0 and np.allclose(turn[:3], base[:3])


def test_rear_axle_plan_straight():
    centre = np.stack([np.linspace(1.8, 18, 10), np.zeros(10), np.zeros(10)], axis=1)
    rear = A.rear_axle_plan(centre, A.REAR_AXLE_TO_CENTER)
    assert np.allclose(rear[:, 1:], 0.0, atol=1e-9) and np.allclose(rear[:, 0], centre[:, 0], atol=1e-9)


def test_preprocess_inputs_only():
    a = make_adapter("argus_plus", CACHE)
    a.prepare_preprocess()
    rng = np.random.default_rng(0)
    fr = [{c.name: rng.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams}]
    outs = []
    for command in ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]):
        ego = {"command": command, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
        outs.append(a.preprocess(fr, ego))
    for o in outs[1:]:  # the command changes nothing the model reads
        for k in ("images", "ego", "conditioning", "goals"):
            assert torch.equal(o[k], outs[0][k]), k
    o = outs[0]
    assert o["images"].shape == (1, 4, 3, 672, 1148) and o["images"].dtype == torch.uint8
    assert torch.equal(o["images"][0, 0].permute(1, 2, 0), torch.from_numpy(fr[0]["cam_f0"]))  # f0 first, no flip, RGB
    assert torch.equal(o["images"][0, 2].permute(1, 2, 0), torch.from_numpy(fr[0]["cam_l0"]))  # order f0 b0 l0 r0
    assert set(o) == {"images", "ego", "conditioning", "goals", "goal_mode", "command"}  # command is logged only
    assert o["goals"].tolist() == [list(g) for g in A.ARGUS_CONSTANT_GOALS]


def test_real_weights_forward():
    if os.environ.get("ARGUS_CPU_FORWARD") != "1":
        print("  SKIP real weights (ARGUS_CPU_FORWARD=1 with the files in cache/weights/argus_plus and cache/Argus)")
        return
    a = make_adapter("argus_plus", CACHE)
    info = a.single()
    assert info["state"] == "loaded" and info["poses"] == 10 and info["goals"] == [list(g) for g in A.ARGUS_CONSTANT_GOALS]
    assert all(math.isfinite(x) for x in info["first_pose"]), info
    print(f"  real weights, CPU fp32: {info['parameters']} parameters, first pose {info['first_pose']}, action {info['action']}")


def main():
    for t in [test_registry_entry, test_constant_goal, test_ego_block_has_no_route_or_command, test_rear_axle_plan_straight,
              test_preprocess_inputs_only, test_real_weights_forward]:
        t()
        print("OK", t.__name__)
    print("OK 6 tests")


if __name__ == "__main__":
    main()
