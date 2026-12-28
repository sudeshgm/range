#!/usr/bin/env python3
"""Unit and real-checkpoint CPU smoke tests for adapters/impromptu_vla.py.

  /workspace/range-venv/bin/python gpu_jobs/mars-three/test_impromptu_vla.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import adapters.impromptu_vla as IV  # noqa: E402
import plan as plan_mod  # noqa: E402
import registry  # noqa: E402


def test_rig_and_registry():
    spec = registry.get("impromptu_vla")
    assert spec.adapter == "adapters.impromptu_vla:ImpromptuVlaAdapter"
    assert spec.repo == "https://github.com/ahydchh/Impromptu-VLA.git"
    assert spec.repo_sha == "84f0f8516ea78f6dc0325c373fd90b7fdb07d029"
    assert spec.history_frames == 4
    assert spec.ego_can_bus is True
    assert spec.lidar == "" and spec.route_target == ""
    assert spec.plan == registry.PlanSpec(frame="navsim_ego", poses=6, dt=0.5, fields="xy")
    assert len(spec.cams) == 1 and spec.cams[0].name == "cam_f0"
    assert (spec.cams[0].width, spec.cams[0].height) == (800, 450)
    assert len(spec.weights) == 1 and len(spec.weights[0].files) == 13
    assert len(spec.weights[0].known_sha256) == 13


def test_prompt_and_parser():
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "velocity": [8.0, 0.0],
        "acceleration": [0.2, -0.1],
        "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "can_bus_frames": [
            {"vel": [7.5, 0.0], "acc": [0.1, 0.0]},
            {"vel": [7.7, 0.0], "acc": [0.1, 0.0]},
            {"vel": [7.9, 0.0], "acc": [0.2, -0.1]},
            {"vel": [8.0, 0.0], "acc": [0.2, -0.1]},
        ],
    }
    img = np.full((450, 800, 3), 120, dtype=np.uint8)
    inp = IV.build_inputs([{"cam_f0": img}], ego)
    prompt = inp["prompt"]
    assert "<image>" in prompt
    assert "over the last 1.5 seconds" in prompt
    assert "(t-1.5s) [-12.00, 0.00]" in prompt
    assert "(t-0.0s) [0.00, 0.00], Acceleration: X 0.20, Y -0.10 m/s^2, Velocity: 8.00 m/s" in prompt
    assert "Steering angle" not in prompt

    sample = (
        "<PLANNING>Predicted future movement details for the next 3 seconds (sampled at 0.5-second intervals), "
        "including BEV location in x and y directions (in meters). Positive x means forward direction while "
        "positive y means leftwards. The output is formatted as [x, y]: "
        "[4.0, 0.0], [8.0, 0.1], [12.0, 0.2], [16.0, 0.4], [20.0, 0.6], [24.0, 0.8]</PLANNING>"
    )
    xy = IV.extract_trajectory(sample)
    assert len(xy) == 6 and xy[0] == [4.0, 0.0] and xy[-1] == [24.0, 0.8]
    assert IV.extract_trajectory("no numbers here") == [[0.0, 0.0]] * 6
    assert IV.extract_trajectory("[1.0, 2.0], [3.0, 4.0]") == [[1.0, 2.0]] + [[3.0, 4.0]] * 5

    adapter = IV.ImpromptuVlaAdapter(registry.get("impromptu_vla"), Path("/tmp"))
    p = adapter.to_plan(torch.tensor(xy, dtype=torch.float32))
    assert isinstance(p, plan_mod.Plan) and p.poses == 6 and p.dt == 0.5
    assert p.trajectory.shape == (1, 6, 3) and p.heading_source == "derived_tangent"
    assert abs(float(p.trajectory[0, -1, 0]) - 24.0) < 1e-5 and abs(float(p.trajectory[0, -1, 1]) - 0.8) < 1e-5


def test_real_checkpoint_cpu_forward():
    ckpt = Path(os.environ.get("IMPROMPTU_VLA_CKPT", "/workspace/rcb39/ckpts/impromptu_vla"))
    deps = Path(os.environ.get("IMPROMPTU_VLA_DEPS", str(JOB.parent.parent / "cache/pydeps/impromptu_vla")))
    if not ((ckpt / "3B_AD_finetune" / "model-00001-of-00002.safetensors").is_file() and deps.is_dir()):
        print("  SKIP real-checkpoint forward (ckpt or pydeps absent)")
        return
    bundle, info = IV.load_models(ckpt, deps, device="cpu", check_sha=True)
    assert info["weights_matched"] == "824/824"
    assert info["dtype"] == "float16"
    assert info["attn_implementation"] == "sdpa"
    assert info["transformers_version"] == "4.49.0"

    img = np.zeros((450, 800, 3), dtype=np.uint8)
    img[:210] = [180, 200, 220]
    img[210:] = [90, 85, 80]
    img[210:, 325:475] = [60, 60, 65]
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "velocity": [8.0, 0.0],
        "acceleration": [0.0, 0.0],
        "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "can_bus_frames": [{"vel": [8.0, 0.0], "acc": [0.0, 0.0]}] * 4,
    }
    inp = IV.build_inputs([{"cam_f0": img}], ego)
    traj, extra = IV.run_forward(bundle, inp)
    assert traj.shape == (6, 2) and torch.isfinite(traj).all()
    assert extra["image_grid_thw"] == [1, 26, 48]
    assert extra["parsed_points"] >= 6
    assert float(traj[-1, 0]) > 15.0, f"expected forward progress > 15 m, got {traj[-1].tolist()}"
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, grid={extra['image_grid_thw']}, end={traj[-1].tolist()}")


def main() -> None:
    for fn in (test_rig_and_registry, test_prompt_and_parser, test_real_checkpoint_cpu_forward):
        fn()
        print(f"OK {fn.__name__}")


if __name__ == "__main__":
    main()
