#!/usr/bin/env python3
"""CPU checks for the GenAD (nuScenes, ECCV 2024) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_genad.py
"""
from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
import adapters.genad as G  # noqa: E402
import adapters.vad as V  # noqa: E402


def car(yaw=0.3, pitch=0.0, roll=0.0, x=10.0, z=-4.0, h=2.0):
    return types.SimpleNamespace(x=x, z=z, h=h, yaw=yaw, pitch=pitch, roll=roll, v=0.0)


def body_axes(c):
    fx, fz, lx, lz = ms.basis(c.yaw)
    f, left, up = np.array([fx, 0.0, fz]), np.array([lx, 0.0, lz]), np.array([0.0, 1.0, 0.0])
    p, r = c.pitch, c.roll
    f2 = f * math.cos(p) + up * math.sin(p)
    up2 = up * math.cos(p) - f * math.sin(p)
    left2 = left * math.cos(r) + up2 * math.sin(r)
    up3 = up2 * math.cos(r) - left * math.sin(r)
    return f2, left2, up3


def test_rig_and_registry():
    s = registry.get("genad")
    assert s.adapter == "adapters.genad:GenadAdapter"
    assert s.history_frames == 3
    assert s.plan == registry.PlanSpec(poses=6, dt=0.5, fields="xy")
    assert s.ego_can_bus is True
    assert route.resolve_mode("auto", "genad") == "nusc3s"
    assert G.CHANNELS == ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    assert G.CAMS == ("cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2")
    for c, ch in zip(s.cams, G.CHANNELS):
        name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = registry.NUSCENES_RIG[ch]
        assert (c.name, c.width, c.height) == (name, 640, 360)
        assert np.allclose(c.intrinsics, (fx * 0.4, fy * 0.4, cx * 0.4, cy * 0.4))


def test_lidar2img_matches_renderer():
    c = car(yaw=0.4, pitch=0.05, roll=-0.03)
    f2, left2, up3 = body_axes(c)
    l2i_list = G.lidar2img_all()
    for cam, l2i in zip(G.SPEC.cams, l2i_list):
        c2e = V.cam2ego(cam)
        p_ego = (c2e @ np.array([0.5, -0.3, 10.0, 1.0]))[:3]
        p_lidar = (np.linalg.inv(V.LIDAR2EGO) @ np.array([*p_ego, 1.0]))[:3]
        uv = l2i @ np.array([*p_lidar, 1.0])
        u_l2i, v_l2i = uv[0] / uv[2], uv[1] / uv[2]
        pos, fw, lt, up = ms.cam_frame(c, cam)
        p_world = np.array([c.x, c.h, c.z]) + p_ego[0] * f2 + p_ego[1] * left2 + p_ego[2] * up3
        d = p_world - np.array(pos)
        zc = float(np.dot(d, fw))
        xc = float(-np.dot(d, lt))
        yc = float(-np.dot(d, up))
        fx, fy, cx, cy = cam.intrinsics
        u_ren, v_ren = fx * xc / zc + cx, fy * yc / zc + cy
        assert abs(u_l2i - u_ren) < 1e-4 and abs(v_l2i - v_ren) < 1e-4, (cam.name, u_l2i, u_ren, v_l2i, v_ren)


def test_preprocess_and_command_and_plan():
    frame = {name: np.full((360, 640, 3), 128, dtype=np.uint8) for name in G.CAMS}
    t = G.normalize_and_pad(frame)
    assert t.shape == (1, 6, 3, 384, 640) and t.dtype == torch.float32
    assert torch.all(t[:, :, :, 360:, :] == 0.0)
    expected_rgb = (128.0 - torch.tensor(V.MEAN)) / torch.tensor(V.STD)
    assert torch.allclose(t[0, 0, :, 0, 0], expected_rgb, atol=1e-5)

    assert V.vad_command([0.0, 0.0, 1.0, 0.0]) == 0  # Right
    assert V.vad_command([1.0, 0.0, 0.0, 0.0]) == 1  # Left
    assert V.vad_command([0.0, 1.0, 0.0, 0.0]) == 2  # Straight

    raw = torch.tensor([[[0.0, 5.0 * (k + 1)] for k in range(6)]], dtype=torch.float32)
    plan = V.lidar_to_plan(raw)
    assert plan.shape == (1, 6, 3)
    assert plan[0, -1, 0] > 25.0 and abs(plan[0, -1, 1]) < 1.0


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("GENAD_REPO", "/workspace/rcb39/repos/GenAD"))
    ckpt = Path(os.environ.get("GENAD_CKPT", "/workspace/rcb39/ckpts/genad.pth"))
    if not (repo.is_dir() and ckpt.is_file()):
        print("  SKIP real-checkpoint forward (repo or ckpt absent)")
        return
    model, info = G.load_model(repo, ckpt, check_sha=True)
    assert info["weights_matched"] == "1048/1048"
    box_type = V.import_official(repo / G.LIB_SUBDIR)["LiDARInstance3DBoxes"]
    torch.manual_seed(0)
    frame = {name: np.full((360, 640, 3), 100, dtype=np.uint8) for name in G.CAMS}
    imgs = [G.normalize_and_pad(frame) for _ in range(G.QUEUE)]
    cb = np.zeros(18, dtype=np.float64)
    cb[3] = 1.0
    raw, extra = G.forward(model, box_type, imgs, [cb.copy() for _ in range(G.QUEUE)], cmd=2)
    assert raw.shape == (1, 6, 2) and torch.isfinite(raw).all()
    plan = V.lidar_to_plan(raw)
    assert plan.shape == (1, 6, 3) and torch.isfinite(plan).all()
    assert plan[0, -1, 0] > 0.0, f"expected forward progress, got {plan[0, -1].tolist()}"
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, straight end={plan[0, -1].tolist()}, branches={extra['branch_end_lidar_xy']}")


def main() -> None:
    for fn in (test_rig_and_registry, test_lidar2img_matches_renderer, test_preprocess_and_command_and_plan, test_real_checkpoint_cpu_forward):
        fn()
        print(f"OK {fn.__name__}")


if __name__ == "__main__":
    main()
