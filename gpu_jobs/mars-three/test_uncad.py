#!/usr/bin/env python3
"""CPU checks for the UncAD (nuScenes VAD_unc, ICRA 2025) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_uncad.py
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
import adapters.uncad as U  # noqa: E402
import adapters.vad as V  # noqa: E402


def snap(x, y, yaw=0.0):
    return {"pos": [x, y, 0.0], "yaw": yaw, "pitch": 0.0, "roll": 0.0, "vel": [4.0, 0.0], "acc": [0.0, 0.0],
            "yaw_rate": 0.0}


def test_rig_and_registry():
    s = registry.get("uncad")
    assert s.adapter == "adapters.uncad:UncadAdapter"
    assert s.repo_sha == "50dd4b586a82d7ed235b3432dc5ce89e506bd162"
    assert s.history_frames == 4 and s.ego_can_bus is True and s.lidar == "" and s.route_target == ""
    assert s.plan == registry.PlanSpec(poses=6, dt=0.5, fields="xy")
    assert route.resolve_mode("auto", "uncad") == "nusc3s"
    assert U.CAMS == tuple(c.name for c in registry.get("vad").cams)
    for c, v in zip(s.cams, registry.get("vad").cams):
        assert (c.name, c.width, c.height) == (v.name, 1280, 720)
        assert np.allclose(c.intrinsics, v.intrinsics)
    print("OK test_rig_and_registry")


def test_preprocess_and_frames():
    frames = []
    for t in range(4):
        frames.append({n: np.full((720, 1280, 3), (10 * t + i, 50, 200 - 10 * t), dtype=np.uint8)
                       for i, n in enumerate(U.CAMS)})
    ego = {"command": [1.0, 0.0, 0.0, 0.0], "gravity": 9.81,
           "can_bus_frames": [snap(0.0, -6.0), snap(0.0, -4.0), snap(0.0, -2.0), snap(0.0, 0.0)],
           "target_point": [999.0, 999.0]}
    inp = U.build_inputs(frames, ego)
    assert set(inp) == set(U.INPUT_KEYS)
    assert len(inp["images"]) == 4 and inp["images"][0].shape == (1, 6, 3, 736, 1280)
    px = inp["images"][2][0, 0, :, 0, 0].numpy()
    rgb = np.array([20 + 0, 50, 200 - 20], dtype=np.float32)
    assert np.allclose(px, (rgb - np.array(V.MEAN)) / np.array(V.STD), atol=1e-4), px
    assert float(inp["images"][0][0, 0, 0, 730, 0]) == 0.0  # bottom pad
    assert inp["can_bus"].shape == (4, 18)
    assert int(inp["vad_command"][0]) == V.VAD_LEFT
    ego2 = dict(ego, velocity=[99.0, 99.0], history=[[5, 5, 5]], acceleration=[7, 7])
    inp2 = U.build_inputs(frames, ego2)
    assert all(torch.equal(inp[k], inp2[k]) if torch.is_tensor(inp[k]) else
               all(torch.equal(a, b) for a, b in zip(inp[k], inp2[k])) for k in inp)
    print("OK test_preprocess_and_frames")


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("UNCAD_REPO", "/workspace/rcb39/repos/uncad/repo"))
    ckpt = Path(os.environ.get("UNCAD_CKPT", "/workspace/rcb39/ckpts/uncad/VAD_UncAD.pth"))
    lib = Path(os.environ.get("UNCAD_LIB", str(JOB / "cache" / "bench2drivezoo-vad")))
    if not ((repo / U.CONFIG_FILE).is_file() and ckpt.is_file() and lib.is_dir()):
        raise SystemExit("real-checkpoint forward needs the repo, checkpoint and Bench2DriveZoo lib")
    model, info = U.load_model(repo, lib, ckpt, check_sha=True)
    assert info["weights_matched"] == "1119/1119" and info["checkpoint_tensors"] == 1133, info
    assert info["unused_checkpoint_tensors"] == 14, info
    box = V.import_official(lib)["LiDARInstance3DBoxes"]
    rng = np.random.default_rng(0)
    frames = [{n: rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8) for n in U.CAMS} for _ in range(4)]
    ends = {}
    for name, cmd in (("left", [1.0, 0.0, 0.0, 0.0]), ("straight", [0.0, 1.0, 0.0, 0.0]), ("right", [0.0, 0.0, 1.0, 0.0])):
        ego = {"command": cmd, "gravity": 9.81,
               "can_bus_frames": [snap(0.0, -6.0), snap(0.0, -4.0), snap(0.0, -2.0), snap(0.0, 0.0)]}
        inp = U.build_inputs(frames, ego)
        raw, extra = U.forward(model, box, inp)
        assert set(extra) >= {"uncad_command", "selected_end_lidar_xy"}
        assert raw.shape == (1, 6, 2) and torch.isfinite(raw).all(), raw
        plan = V.lidar_to_plan(raw)
        assert plan.shape == (1, 6, 3) and torch.isfinite(plan).all()
        ends[name] = [round(float(v), 3) for v in plan[0, -1]]
        if name == "straight":
            raw2, _ = U.forward(model, box, inp)
            assert torch.equal(raw, raw2), "forward is not deterministic"
    assert ends["straight"][0] > 1.0, f"expected forward progress, got {ends}"
    assert ends["left"][1] > ends["straight"][1] > ends["right"][1], ends
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, params={info['params']}, ends={ends}")
    print("OK test_real_checkpoint_cpu_forward")


if __name__ == "__main__":
    test_rig_and_registry()
    test_preprocess_and_frames()
    test_real_checkpoint_cpu_forward()
