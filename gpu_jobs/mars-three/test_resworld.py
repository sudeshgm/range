#!/usr/bin/env python3
"""CPU checks for the ResWorld (nuScenes, ICLR 2026) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_resworld.py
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
import adapters.resworld as R  # noqa: E402
import adapters.vad as V  # noqa: E402


def snap(x, y, yaw=0.0):
    return {"pos": [x, y, 0.0], "yaw": yaw, "pitch": 0.0, "roll": 0.0, "vel": [4.0, 0.0], "acc": [0.0, 0.0],
            "yaw_rate": 0.0}


def test_rig_and_registry():
    s = registry.get("resworld")
    assert s.adapter == "adapters.resworld:ResworldAdapter"
    assert s.repo_sha == "a5ae973001dd6001d95b3389020a9e263d73a56e"
    assert s.history_frames == 3 and s.ego_can_bus is True and s.lidar == "" and s.route_target == ""
    assert s.plan == registry.PlanSpec(poses=6, dt=0.5, fields="xy")
    assert route.resolve_mode("auto", "resworld") == "nusc3s"
    assert R.CHANNELS == ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
    assert R.CAMS == ("cam_l0", "cam_f0", "cam_r0", "cam_l2", "cam_b0", "cam_r2")
    for c, ch in zip(s.cams, R.CHANNELS):
        name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = registry.NUSCENES_RIG[ch]
        assert (c.name, c.width, c.height) == (name, 704, 256)
        assert np.allclose(c.intrinsics, (fx * 0.44, fy * 0.44, cx * 0.44, cy * 0.44 - 140)), c
    print("OK test_rig_and_registry")


def test_preprocess_and_frames():
    frames = []
    for t in range(3):  # oldest first
        frames.append({n: np.full((256, 704, 3), (10 * t + i, 50, 200 - 10 * t), dtype=np.uint8)
                       for i, n in enumerate(R.CAMS)})
    ego = {"command": [1.0, 0.0, 0.0, 0.0], "gravity": 9.81,
           "can_bus_frames": [snap(0.0, -4.0), snap(0.0, -2.0), snap(0.0, 0.0)],
           "target_point": [999.0, 999.0]}
    inp = R.build_inputs(frames, ego)
    assert set(inp) == set(R.INPUT_KEYS)
    assert inp["images"].shape == (1, 18, 3, 256, 704) and inp["images"].dtype == torch.float32
    # camera-major, current frame first inside each camera; upstream swaps R/B (PIL RGB through cv2 BGR2RGB)
    for c in range(6):
        for t_idx, t in enumerate((2, 1, 0)):
            px = inp["images"][0, c * 3 + t_idx, :, 0, 0]
            rgb = np.array([10 * t + c, 50, 200 - 10 * t], dtype=np.float32)
            exp = (rgb[::-1] - R.MEAN) / R.STD
            assert np.allclose(px.numpy(), exp, atol=1e-5), (c, t, px, exp)
    assert inp["sensor2ego"].shape == (1, 18, 4, 4) and inp["ego2global"].shape == (1, 18, 4, 4)
    # ego2global: current (y=0) first, then t-1 (y=-2), t-2 (y=-4) within each camera
    ys = inp["ego2global"][0, :3, 1, 3].tolist()
    assert np.allclose(ys, [0.0, -2.0, -4.0]), ys
    cb = inp["can_bus"][0]
    assert cb.shape == (3, 18)
    # relative: current - (t-1) = +2 in y, (t-1) - (t-2) = +2, oldest zeroed
    assert np.allclose(cb[:, 1].numpy(), [2.0, 2.0, 0.0]), cb[:, :3]
    assert int(inp["command"][0]) == V.VAD_LEFT
    intrins, post_rots, post_trans = R.geometry()
    assert intrins.shape == (1, 18, 3, 3) and post_rots.shape == (1, 18, 3, 3)
    assert abs(float(post_rots[0, 0, 0, 0]) - 0.44) < 1e-6 and abs(float(post_trans[0, 0, 1]) + 140.0) < 1e-6
    fx = registry.NUSCENES_RIG["CAM_FRONT_LEFT"][6]
    assert abs(float(intrins[0, 0, 0, 0]) - fx) < 1e-3
    # poison: other ego fields do not change the inputs
    ego2 = dict(ego, velocity=[99.0, 99.0], history=[[5, 5, 5]], acceleration=[7, 7])
    inp2 = R.build_inputs(frames, ego2)
    assert all(torch.equal(inp[k], inp2[k]) for k in inp)
    raw = torch.tensor([[[0.0, 3.0 * (k + 1)] for k in range(6)]], dtype=torch.float32)
    plan = V.lidar_to_plan(raw)
    assert plan.shape == (1, 6, 3) and plan[0, -1, 0] > 15.0
    print("OK test_preprocess_and_frames")


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("RESWORLD_REPO", "/workspace/rcb39/repos/resworld/repo"))
    ckpt = Path(os.environ.get("RESWORLD_CKPT", "/workspace/rcb39/ckpts/resworld/resworld.pth"))
    lib = Path(os.environ.get("RESWORLD_LIB", str(JOB / "cache" / "bench2drivezoo-vad")))
    if not ((repo / R.CONFIG_FILE).is_file() and ckpt.is_file() and lib.is_dir()):
        raise SystemExit("real-checkpoint forward needs the repo, checkpoint and Bench2DriveZoo lib")
    model, info = R.load_model(repo, lib, ckpt, check_sha=True)
    assert info["weights_matched"] == "704/704", info
    rng = np.random.default_rng(0)
    frames = [{n: rng.integers(30, 220, size=(256, 704, 3), dtype=np.uint8) for n in R.CAMS} for _ in range(3)]
    ends = {}
    for name, cmd in (("left", [1.0, 0.0, 0.0, 0.0]), ("straight", [0.0, 1.0, 0.0, 0.0]), ("right", [0.0, 0.0, 1.0, 0.0])):
        ego = {"command": cmd, "gravity": 9.81,
               "can_bus_frames": [snap(0.0, -4.0), snap(0.0, -2.0), snap(0.0, 0.0)]}
        inp = R.build_inputs(frames, ego)
        raw, extra = R.forward(model, inp)
        assert set(extra) >= {"resworld_command", "branch_end_lidar_xy"}
        assert raw.shape == (1, 6, 2) and torch.isfinite(raw).all(), raw
        plan = V.lidar_to_plan(raw)
        assert plan.shape == (1, 6, 3) and torch.isfinite(plan).all()
        ends[name] = [round(float(v), 3) for v in plan[0, -1]]
        if name == "straight":
            raw2, _ = R.forward(model, inp)
            assert torch.equal(raw, raw2), "forward is not deterministic"
    assert ends["straight"][0] > 1.0, f"expected forward progress, got {ends}"
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, params={info['params']}, ends={ends}")
    print("OK test_real_checkpoint_cpu_forward")


if __name__ == "__main__":
    test_rig_and_registry()
    test_preprocess_and_frames()
    test_real_checkpoint_cpu_forward()
