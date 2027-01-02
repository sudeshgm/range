#!/usr/bin/env python3
"""Weight-free unit and CPU preprocessing/parsing/plan-conversion smoke tests for the 5 second-batch SOTA adapters:
curious_vla, wam_flow, drivema_2b, cordriver, minddrive_05b.

  /workspace/range-venv/bin/python3 gpu_jobs/mars-three/test_batch2_sota.py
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

import registry  # noqa: E402
import adapters.curious_vla as CV  # noqa: E402
import adapters.wam_flow as WF  # noqa: E402
import adapters.drivema_2b as DM  # noqa: E402
import adapters.cordriver as CD  # noqa: E402
import adapters.minddrive_05b as MD  # noqa: E402


def test_registry_specs():
    expected = {
        "curious_vla": ("adapters.curious_vla:CuriousVlaAdapter", 8, 0.5, 1),
        "wam_flow": ("adapters.wam_flow:WamFlowAdapter", 8, 0.5, 1),
        "drivema_2b": ("adapters.drivema_2b:DriveMa2bAdapter", 5, 1.0, 3),
        "cordriver": ("adapters.cordriver:CorDriverAdapter", 6, 0.5, 6),
        "minddrive_05b": ("adapters.minddrive_05b:MindDrive05bAdapter", 6, 0.5, 6),
    }
    for name, (adapter_cls, poses, dt, ncams) in expected.items():
        spec = registry.get(name)
        assert spec.adapter == adapter_cls, (name, spec.adapter)
        assert spec.plan.poses == poses and math.isclose(spec.plan.dt, dt), (name, spec.plan)
        assert len(spec.cams) == ncams, (name, len(spec.cams))
        assert spec.lidar == "", (name, spec.lidar)
        assert len(registry.fetch_lines(name)) >= 1, (name, "missing fetch lines")
        assert len(registry.expected_files(name)) >= 1, (name, "missing expected files")
    print("  OK registry specs & fetch lines for all 5 models")


def test_curious_vla():
    ego = {
        "command": [1.0, 0.0, 0.0, 0.0],
        "velocity": [6.0, 0.0],
        "acceleration": [0.1, 0.0],
        "history": [[-9.0, 0.0, 0.0], [-6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    }
    img = np.full((576, 1024, 3), 120, dtype=np.uint8)
    inp = CV.build_inputs([{"cam_f0": img}], ego)
    assert "turn left" in inp["prompt"]
    assert "<image>" in inp["prompt"]
    assert "Task 4: Future Trajectory Prediction" in inp["prompt"]

    # Zero normalized trajectory must denormalize exactly to TRAJ_MEAN
    sample_json = '{"future_trajectory": [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]}'
    poses, ok = CV.parse_trajectory(sample_json)
    assert ok and poses.shape == (8, 3)
    assert np.allclose(poses, CV.TRAJ_MEAN, atol=1e-6)

    adapter = CV.CuriousVlaAdapter(registry.get("curious_vla"), Path("/tmp"))
    p = adapter.to_plan(torch.tensor(poses, dtype=torch.float32))
    assert p.trajectory.shape == (1, 8, 3) and p.frame == "navsim_ego" and p.heading_source == "model"
    print("  OK curious_vla prompt, parser, denormalize, to_plan")


def test_wam_flow():
    ego = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [7.5, -0.2], "acceleration": [0.3, 0.0]}
    img = np.full((576, 1024, 3), 127, dtype=np.uint8)
    inp = WF.build_inputs([{"cam_f0": img}], ego)
    assert inp["image_tensor"].shape == (3, 384, 384)
    assert "The navigation information is: right" in inp["conversation"][0]["content"]
    assert "(7.50,-0.20)" in inp["conversation"][0]["content"]

    nums = WF.extract_num_list("Trajectory: 2.0,0.0,4.0,0.1,6.0,0.2 Driving decision: straight")
    assert len(nums) == 16 and math.isclose(nums[0], 2.0) and math.isclose(nums[-2], 6.0)
    adapter = WF.WamFlowAdapter(registry.get("wam_flow"), Path("/tmp"))
    p = adapter.to_plan(torch.zeros((8, 3), dtype=torch.float32))
    assert p.trajectory.shape == (1, 8, 3) and p.dt == 0.5
    print("  OK wam_flow resize_pad, conversation, extract_num_list, to_plan")


def test_drivema_2b():
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "velocity": [8.0, 0.0],
        "acceleration": [0.0, 0.0],
        "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "can_bus_frames": [{"vel": [8.0, 0.0], "acc": [0.0, 0.0]}] * 4,
    }
    img = np.full((384, 672, 3), 100, dtype=np.uint8)
    inp = DM.build_inputs([{"cam_l0": img, "cam_f0": img, "cam_r0": img}], ego)
    assert len(inp["images"]) == 3
    assert "Current high-level intent:GO_STRAIGHT" in inp["turn1_prompt"]
    assert inp["turn1_prompt"].count("<image>") == 3

    xy, ok = DM.parse_waypoints("[8.00, 0.00], [16.00, 0.10], [24.00, 0.25], [32.00, 0.40], [40.00, 0.60]")
    assert ok and xy.shape == (5, 2) and math.isclose(xy[0, 0], 8.0) and math.isclose(xy[4, 1], 0.6)
    adapter = DM.DriveMa2bAdapter(registry.get("drivema_2b"), Path("/tmp"))
    p = adapter.to_plan(torch.tensor(xy, dtype=torch.float32))
    assert p.trajectory.shape == (1, 5, 3) and p.dt == 1.0 and p.horizon == 5.0
    print("  OK drivema_2b 3-cam inputs, 4 Hz history resampling, 2-turn prompt, parser, to_plan")


def test_cordriver():
    import adapters.vad as vad_mod
    frame = {c: np.full((720, 1280, 3), 110, dtype=np.uint8) for c in vad_mod.CAMS}
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "velocity": [8.0, 0.5],
        "acceleration": [0.2, -0.1],
        "yaw_rate": 0.05,
        "history": [[-12.0, 0.0, 0.0], [-8.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    }
    inp = CD.build_inputs([frame] * 4, ego)
    assert len(inp["images"]) == 4 and inp["ego_lcf_feat"].shape == (1, 1, 1, 9)
    # Check LiDAR frame velocity conversion: vx_lidar=-vy_ego=-0.5, vy_lidar=vx_ego=8.0, steer=0.0
    f = inp["ego_lcf_feat"].view(-1).tolist()
    assert math.isclose(f[0], -0.5, abs_tol=1e-5) and math.isclose(f[1], 8.0, abs_tol=1e-5) and f[8] == 0.0
    assert registry.get("cordriver").ego_can_bus and registry.get("minddrive_05b").ego_can_bus
    snaps = [{"pos": [float(i), 0.0, 0.0], "yaw": 0.1 * i, "pitch": 0.0, "roll": 0.0,
              "vel": [8.0, 0.5], "acc": [0.2, -0.1], "yaw_rate": 0.1 * (i + 1)} for i in range(4)]
    tracked = {**ego, "can_bus_frames": snaps, "gravity": 3.721}
    del tracked["yaw_rate"]
    actual = CD.build_inputs([frame] * 4, tracked)
    for i in range(4):
        assert np.allclose(actual["can_buses"][i], vad_mod.can_bus_vector(snaps[i], 3.721))
    assert math.isclose(float(actual["ego_lcf_feat"].view(-1)[4]), 0.4, abs_tol=1e-5)
    import adapters.minddrive_05b as MD
    assert math.isclose(float(MD.build_can_bus(tracked)[15]), 0.4, abs_tol=1e-5)
    adapter = CD.CorDriverAdapter(registry.get("cordriver"), Path("/tmp"))
    raw = torch.tensor([[[0.0, 4.0], [0.0, 8.0], [0.0, 12.0], [0.0, 16.0], [0.0, 20.0], [0.0, 24.0]]])
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 6, 3) and p.trajectory[0, 0, 0] > 3.5
    print("  OK cordriver 6-cam preprocess, ego_lcf_feat, to_plan")


def test_minddrive_05b():
    frame = {c: np.full((900, 1600, 3), 110, dtype=np.uint8) for c in MD.CAMS}
    ego = {"command": [1.0, 0.0, 0.0, 0.0], "velocity": [8.0, 0.0], "acceleration": [0.0, 0.0], "yaw_rate": 0.0}
    inp = MD.build_inputs([frame], ego)
    assert inp["img"].shape == (1, 6, 3, 640, 640)
    assert inp["cmd_idx"] == 3 and "following the lane" in inp["command_text"]
    assert inp["ego_fut_cmd"].shape == (1, 1, 1, 6) and float(inp["ego_fut_cmd"][0, 0, 0, 3]) == 1.0
    junction = MD.build_inputs([frame], {**ego, "junction_command": "left"})
    assert junction["cmd_idx"] == 0 and "turn left" in junction["command_text"]
    assert float(junction["ego_fut_cmd"][0, 0, 0, 0]) == 1.0
    adapter = MD.MindDrive05bAdapter(registry.get("minddrive_05b"), Path("/tmp"))
    # LiDAR frame: x right (-0.5 = left), y forward (4, 8, ...)
    raw = torch.tensor([[-0.5, 4.0], [-1.0, 8.0], [-1.5, 12.0], [-2.0, 16.0], [-2.5, 20.0], [-3.0, 24.0]])
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 6, 3)
    assert math.isclose(float(p.trajectory[0, 0, 0]), 4.0, abs_tol=1e-4)
    assert math.isclose(float(p.trajectory[0, 0, 1]), 0.5, abs_tol=1e-4)
    print("  OK minddrive_05b 6-cam preprocess, command mapping, LiDAR->ego to_plan")


def main() -> None:
    for fn in (test_registry_specs, test_curious_vla, test_wam_flow, test_drivema_2b, test_cordriver, test_minddrive_05b):
        fn()
    print("OK all 6 batch2 SOTA tests passed")


if __name__ == "__main__":
    main()
