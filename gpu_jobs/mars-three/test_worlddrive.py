#!/usr/bin/env python3
"""CPU checks for the WorldDrive (NeurIPS 2026, NAVSIM) adapter. No GPU.

  PYTHONPATH=/workspace/rcb39/wddeps:/workspace/range-plans/setup-v2/overlay /workspace/range-venv/bin/python3 gpu_jobs/mars-three/test_worlddrive.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import route  # noqa: E402
import adapters.worlddrive as W  # noqa: E402


def test_rig_and_registry():
    s = registry.get("worlddrive")
    assert s.adapter == "adapters.worlddrive:WorldDriveAdapter"
    assert s.history_frames == 4
    assert s.sub_hz == 0
    assert s.plan == registry.PlanSpec(poses=8, dt=0.5, fields="xyh")
    assert s.ego_can_bus is False
    assert s.lidar == ""
    assert s.route_target == ""
    assert route.resolve_mode("auto", "worlddrive") == "openscene"
    assert len(s.cams) == 1
    c = s.cams[0]
    assert (c.name, c.width, c.height) == ("cam_f0", 1024, 512)
    fwd, left, up, yaw, pitch = registry.NAVSIM_RIG["cam_f0"]
    assert abs(c.forward - fwd) < 1e-6 and abs(c.left - left) < 1e-6
    assert abs(c.up - (up + registry.NAVSIM_EGO_ORIGIN_HEIGHT)) < 1e-6
    assert abs(c.yaw_deg - yaw) < 1e-6 and abs(c.pitch_deg - pitch) < 1e-6


def test_preprocess_matches_official():
    ego = {"velocity": (5.5, -0.3), "acceleration": (0.2, 0.1), "command": [0.0, 1.0, 0.0, 0.0]}

    # 4 pre-cropped 512x1024 frames
    frames4 = [{"cam_f0": np.full((512, 1024, 3), i * 50, dtype=np.uint8)} for i in range(4)]
    inp = W.build_inputs(frames4, ego)
    assert inp["video"].shape == (1, 3, 8, 512, 1024) and inp["video"].dtype == torch.float32
    assert inp["status_feature"].shape == (1, 8) and inp["status_feature"].dtype == torch.float32
    assert torch.allclose(inp["status_feature"], torch.tensor([[0.0, 1.0, 0.0, 0.0, 5.5, -0.3, 0.2, 0.1]]))
    # First 4 frames are zero-padded -> normalized to -1.0
    assert float(inp["video"][0, :, :4].min()) == -1.0
    assert float(inp["video"][0, :, :4].max()) == -1.0
    # Last 4 frames match (px / 255.0 - 0.5) * 2.0
    for i in range(4):
        exp = (i * 50.0 / 255.0 - 0.5) * 2.0
        assert abs(float(inp["video"][0, :, 4 + i].mean()) - exp) < 1e-5

    # Fewer than 4 frames: left-padded with frame 0
    inp2 = W.build_inputs(frames4[2:], ego)
    assert torch.equal(inp2["video"][0, :, 4], inp2["video"][0, :, 5])
    assert torch.equal(inp2["video"][0, :, 5], inp2["video"][0, :, 6])

    # Raw 1920x1080 frame: cropped [28:-28] and resized to 1024x512 (exact TrajWorldFeatureBuilder)
    raw = np.zeros((1080, 1920, 3), dtype=np.uint8)
    raw[:28] = 255
    raw[-28:] = 255
    raw[28:-28] = 128
    inp_raw = W.build_inputs([{"cam_f0": raw}], ego)
    exp_128 = (128.0 / 255.0 - 0.5) * 2.0
    assert abs(float(inp_raw["video"][0, :, 4:].mean()) - exp_128) < 1e-5


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("WORLDDRIVE_REPO", "/workspace/rcb39/repos/WorldDrive"))
    ckpt = Path(os.environ.get("WORLDDRIVE_CKPT", "/workspace/rcb39/ckpts/worlddrive"))
    deps = Path(os.environ.get("WORLDDRIVE_DEPS", "/workspace/rcb39/wddeps"))
    if not (repo.is_dir() and (ckpt / "worlddrive_stage2_train_89p2_pdms.ckpt").is_file() and deps.is_dir()):
        print("  SKIP real-checkpoint forward (repo, ckpt, or wddeps absent)")
        return
    bundle, info = W.load_models(repo, ckpt, deps_dir=deps, device="cpu", check_sha=True)
    assert info["vae_weights_matched"] == "436/436"
    assert info["planner_weights_matched"] == "408/408"
    assert info["weights_matched"] == "844/844"
    assert info["diffusers_version"] == "0.34.0"

    frames = []
    for _ in range(4):
        img = np.full((512, 1024, 3), 120, dtype=np.uint8)
        img[:240] = [180, 200, 220]
        img[240:, 300:724] = [70, 70, 75]
        frames.append({"cam_f0": img})
    ego_s = {"velocity": (6.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
    inp = W.build_inputs(frames, ego_s)
    trj, extra = W.run_forward(bundle, inp, seed=0)
    assert trj.shape == (1, 8, 3) and torch.isfinite(trj).all()
    assert float(trj[0, -1, 0]) > 0.0, f"expected forward progress, got {trj[0, -1].tolist()}"
    assert len(extra["topk_indices"]) == 5 and len(extra["refine_weights"]) == 5
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, end={trj[0, -1].tolist()}, topk={extra['topk_indices']}")


def main() -> None:
    for fn in (test_rig_and_registry, test_preprocess_matches_official, test_real_checkpoint_cpu_forward):
        fn()
        print(f"OK {fn.__name__}")


if __name__ == "__main__":
    main()
