#!/usr/bin/env python3
"""Unit tests for Batch-3 outside SOTA adapters: latent_wam, vavam_b, nord, minddriver.

Runs on CPU with no model weights downloaded. Verifies registry specs, fairness invariants,
input preprocessing, command mappings, parsers, coordinate transforms, and to_plan().
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry
import adapters.latent_wam as LW
import adapters.vavam_b as VV
import adapters.nord as ND
import adapters.minddriver as MD

BATCH3_ROVERS = ("latent_wam", "vavam_b", "nord", "minddriver")


def test_registry_specs():
    for name in BATCH3_ROVERS:
        spec = registry.get(name)
        assert spec.name == name
        assert spec.route == "navsim4"
        assert len(spec.weights) >= 1
        assert len(spec.cams) >= 1
        assert registry.expected_files(name), f"{name}: no expected weight files"
        assert registry.fetch_lines(name), f"{name}: no fetch lines"
    assert len(registry.get("latent_wam").cams) == 3
    assert len(registry.get("vavam_b").cams) == 1
    assert len(registry.get("nord").cams) == 3
    assert len(registry.get("minddriver").cams) == 6
    print("  OK registry specs for", ", ".join(BATCH3_ROVERS))


def test_latent_wam():
    img = np.full((288, 512, 3), 120, dtype=np.uint8)
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "velocity": [8.0, 0.1],
        "acceleration": [0.2, -0.1],
    }
    inp = LW.build_inputs([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
    assert inp["images"].shape == (3, 224, 448, 3) and inp["images"].dtype == torch.uint8
    assert inp["ego_status"].shape == (8,) and math.isclose(float(inp["ego_status"][4]), 8.0)
    adapter = LW.LatentWamAdapter(registry.get("latent_wam"), Path("/tmp"))
    raw = torch.zeros((1, 8, 3), dtype=torch.float32)
    raw[0, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 4.0
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 8, 3) and p.dt == 0.5 and p.horizon == 4.0
    print("  OK latent_wam 3-cam preprocess (224x448), 8-D ego_status, to_plan")


def test_vavam_b():
    img = np.full((288, 512, 3), 128, dtype=np.uint8)
    assert VV.command_to_vam([1.0, 0.0, 0.0, 0.0]) == 1  # left
    assert VV.command_to_vam([0.0, 1.0, 0.0, 0.0]) == 2  # straight
    assert VV.command_to_vam([0.0, 0.0, 1.0, 0.0]) == 0  # right
    inp = VV.build_inputs([{"cam_f0": img}], {"command": [0.0, 0.0, 1.0, 0.0]})
    assert inp["frame_tensor"].shape == (3, 288, 512)
    assert -1.0 <= float(inp["frame_tensor"].min()) and float(inp["frame_tensor"].max()) <= 1.0
    assert inp["command_id"] == 0
    adapter = VV.VavamBAdapter(registry.get("vavam_b"), Path("/tmp"))
    raw = torch.tensor([[4.0, 0.0], [8.0, 0.1], [12.0, 0.2], [16.0, 0.3], [20.0, 0.4], [24.0, 0.5]])
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 6, 3) and p.dt == 0.5 and p.horizon == 3.0
    print("  OK vavam_b front-cam preprocess [-1,1], command mapping, to_plan")


def test_nord():
    img = np.full((384, 672, 3), 110, dtype=np.uint8)
    ego = {
        "command": [1.0, 0.0, 0.0, 0.0],
        "velocity": [7.5, -0.2],
        "acceleration": [0.1, 0.0],
        "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    }
    inp = ND.build_inputs([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
    assert len(inp["images"]) == 3 and inp["driving_command"] == "left"
    assert "Driving command: left" in inp["user_text"]
    ids, ok = ND.parse_traj_tokens("TRAJ_0001 TRAJ_0002 TRAJ_0003 TRAJ_0004 TRAJ_0005 TRAJ_0006 TRAJ_0007 TRAJ_0008")
    assert ok and ids == [1, 2, 3, 4, 5, 6, 7, 8]
    adapter = ND.NordAdapter(registry.get("nord"), Path("/tmp"))
    raw = torch.zeros((1, 40, 3), dtype=torch.float32)
    raw[0, :, 0] = torch.linspace(0.8, 32.0, 40)
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 40, 3) and math.isclose(p.dt, 0.1) and math.isclose(p.horizon, 4.0)
    print("  OK nord 3-cam inputs, prompt, TRAJ_XXXX parser, 10 Hz to_plan")


def test_minddriver():
    img = np.full((315, 560, 3), 115, dtype=np.uint8)
    frame = {c: img for c in MD.SURROUND_CAMS}
    ego = {
        "command": [0.0, 0.0, 1.0, 0.0],
        "velocity": [8.0, 0.0],
        "acceleration": [0.3, 0.0],
        "history": [[-16.0, 0.0, 0.0], [-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0]],
    }
    inp = MD.build_inputs([frame], ego)
    assert len(inp["images"]) == 10
    assert inp["mission_goal"] == "RIGHT"
    assert inp["user_prompt"].count("<image>") == 10
    xy, ok = MD.parse_waypoints_nuscenes(
        "<think>road clear</think>\n<answer>[(0.50,4.00), (1.00,8.00), (1.50,12.00), (2.00,16.00), (2.50,20.00), (3.00,24.00)]</answer>"
    )
    assert ok and xy.shape == (6, 2) and math.isclose(xy[0, 0], 0.5) and math.isclose(xy[0, 1], 4.0)
    adapter = MD.MindDriverAdapter(registry.get("minddriver"), Path("/tmp"))
    # nuScenes x_right=+0.5, y_fwd=+4.0 -> NAVSIM x_fwd=+4.0, y_left=-0.5
    p = adapter.to_plan(torch.tensor(xy, dtype=torch.float32))
    assert p.trajectory.shape == (1, 6, 3) and p.dt == 0.5
    assert math.isclose(float(p.trajectory[0, 0, 0]), 4.0, abs_tol=1e-4)
    assert math.isclose(float(p.trajectory[0, 0, 1]), -0.5, abs_tol=1e-4)
    print("  OK minddriver 10-cam inputs, prompt, <answer> parser, nuScenes->NAVSIM to_plan")


def main() -> None:
    for fn in (test_registry_specs, test_latent_wam, test_vavam_b, test_nord, test_minddriver):
        fn()
    print("OK all 5 batch3 SOTA tests passed")


if __name__ == "__main__":
    main()
