#!/usr/bin/env python3
"""CPU checks for the VAD (nuScenes VAD-Base) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_vad.py           # all checks; the real-checkpoint forward runs only with
                                                    # VAD_CPU_FORWARD=1 and cache/weights/vad/VAD_base.pth (~2 min, 3.4 GB)
Checks:
  - the registry rig is the real nuScenes sample's calibration (6 cameras in VAD's order, K x 0.8 at 1280x720)
  - lidar2img (adapter) maps a point to the same pixel the renderer puts it at (mars_scene.cam_frame), every camera,
    with body pitch / roll, so the BEV queries sample our pixels where the official calibration says
  - image normalisation / padding, the command map, can_bus (quaternion, patch angle, gravity, mirror), the LiDAR ->
    ego plan conversion (lever arm, standstill), the MSDA chunking is exact
  - EgoTrack: can_bus keys only for vad; every other rover's ego dict is the NAVSIM one
  - replan interval min(4 s, horizon) = 3 s -> 6 rows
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

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import sanity  # noqa: E402
import adapters.vad as V  # noqa: E402

CACHE = JOB / "cache"


def car(yaw=0.3, pitch=0.0, roll=0.0, x=10.0, z=-4.0, h=2.0):
    return types.SimpleNamespace(x=x, z=z, h=h, yaw=yaw, pitch=pitch, roll=roll, v=0.0)


def body_axes(c):
    """mars_scene.cam_frame's body axes (forward f2, left2, up3 before the camera pitch)."""
    fx, fz, lx, lz = ms.basis(c.yaw)
    f, left, up = np.array([fx, 0.0, fz]), np.array([lx, 0.0, lz]), np.array([0.0, 1.0, 0.0])
    p, r = c.pitch, c.roll
    f2 = f * math.cos(p) + up * math.sin(p)
    up2 = up * math.cos(p) - f * math.sin(p)
    left2 = left * math.cos(r) + up2 * math.sin(r)
    up3 = up2 * math.cos(r) - left * math.sin(r)
    return f2, left2, up3


def test_rig():
    assert V.CHANNELS == ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    assert V.CAMS == ("cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2")
    for c, ch in zip(V.SPEC.cams, V.CHANNELS):
        name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = registry.NUSCENES_RIG[ch]
        assert (c.name, c.width, c.height) == (name, 1280, 720)
        assert np.allclose(c.intrinsics, (fx * 0.8, fy * 0.8, cx * 0.8, cy * 0.8))
        assert (c.forward, c.left, c.up, c.yaw_deg, c.pitch_deg) == (fwd, left, up, yaw, pitch)
    cams = ms.rover_cams("vad")
    assert [(k.width, k.height) for k in cams] == [(1280, 720)] * 6
    print("  rig: nuScenes n015 calibration, VAD camera order, 1280x720, K x 0.8")


def test_lidar2img_matches_renderer():
    l2i = V.lidar2img_all()
    e2l = np.linalg.inv(V.LIDAR2EGO)
    worst = 0.0
    for c_ in (car(), car(yaw=-2.1, pitch=0.05, roll=-0.04)):
        f2, left2, up3 = body_axes(c_)
        base = np.array([c_.x, c_.h, c_.z])
        for k, cam in enumerate(ms.rover_cams("vad")):
            for along, left, up in ((12.0, 1.5, -0.8), (6.0, -2.0, 0.6), (30.0, 0.0, 0.0)):
                p = sanity.marker_world(c_, cam, along, left, up)
                d = np.array(p) - base
                ego = np.array([d @ f2, d @ left2, d @ up3, 1.0])
                q = l2i[k] @ (e2l @ ego)
                u, v = q[0] / q[2], q[1] / q[2]
                ur, vr = sanity.renderer_pixel(cam, along, left, up)
                worst = max(worst, abs(u - ur), abs(v - vr))
    assert worst < 1e-6, worst
    print(f"  lidar2img = renderer projection on all 6 cameras (max {worst:.1e} px, with body pitch / roll)")


def test_image_and_command():
    frame = {n: np.full((720, 1280, 3), (10, 128, 250), np.uint8) for n in V.CAMS}
    t = V.image_tensor(frame)
    assert t.shape == (1, 6, 3, 736, 1280)
    want = [(10 - 123.675) / 58.395, (128 - 116.28) / 57.12, (250 - 103.53) / 57.375]
    assert torch.allclose(t[0, 0, :, :720].mean(dim=(1, 2)), torch.tensor(want), atol=1e-5)
    assert float(t[0, :, :, 720:].abs().max()) == 0.0
    try:
        V.image_tensor({**frame, "cam_f0": frame["cam_f0"][:, :1000]})
    except ValueError:
        pass
    else:
        raise AssertionError("wrong size accepted")
    assert V.vad_command([0, 0, 1, 0]) == V.VAD_RIGHT and V.vad_command([1, 0, 0, 0]) == V.VAD_LEFT
    assert V.vad_command([0, 1, 0, 0]) == V.vad_command([0, 0, 0, 1]) == V.VAD_STRAIGHT
    assert V.command_tensor(V.VAD_LEFT).tolist() == [[[[0.0, 1.0, 0.0]]]]
    print("  image normalise + pad 736, command right->Right, left->Left, straight/unknown->Straight")


def test_can_bus():
    snap = {"pos": [3.0, -7.0, 1.2], "yaw": 2.5, "pitch": 0.0, "roll": 0.0, "vel": [4.0, 0.1], "acc": [0.5, 0.2],
            "yaw_rate": 0.05}
    cb = V.can_bus_vector(snap, 3.721)
    assert cb.shape == (18,) and np.allclose(cb[:3], [3.0, -7.0, 1.2])
    assert abs(np.linalg.norm(cb[3:7]) - 1.0) < 1e-12
    assert np.allclose(cb[7:10], [0.5, 0.2, 3.721]) and np.allclose(cb[10:13], [0, 0, 0.05])
    assert np.allclose(cb[13:16], [4.0, 0.1, 0.0])
    assert abs(cb[17] - math.degrees(2.5)) < 1e-9 and abs(cb[16] - 2.5) < 1e-9
    neg = V.can_bus_vector({**snap, "yaw": -0.5}, 3.721)
    assert abs(neg[17] - (360 - math.degrees(0.5))) < 1e-9  # [0, 360) like nuScenes quaternion_yaw + 360
    up = V.can_bus_vector({**snap, "pitch": 0.1}, 3.721)  # nose up: an accelerometer reads + g sin(pitch) forward
    assert abs(up[7] - (0.5 + 3.721 * math.sin(0.1))) < 1e-9 and abs(up[9] - 3.721 * math.cos(0.1)) < 1e-9
    r = V.rot_matrix(V.quaternion_wxyz(0.0, 0.1, 0.0))
    assert r[2, 0] > 0  # the body x axis points up when the nose is up
    m = V.can_bus_vector(sanity.mirror_can_frame({**snap, "roll": 0.03}), 3.721)
    o = V.can_bus_vector({**snap, "roll": 0.03}, 3.721)
    assert np.allclose(m[[0, 2, 7, 9, 13]], o[[0, 2, 7, 9, 13]]) and np.allclose(m[[1, 8, 12, 14]], -o[[1, 8, 12, 14]])
    print("  can_bus: 18 values, unit quaternion, gravity in the body frame, patch angle [0, 360), mirror")


def test_plan_conversion():
    straight = torch.tensor([[[0.0, 2.0 * (k + 1)] for k in range(6)]])
    p = V.lidar_to_plan(straight)[0]
    assert p.shape == (6, 3)
    assert torch.allclose(p[:, 0], torch.tensor([2.0 * (k + 1) for k in range(6)]), atol=0.03), p
    assert float(p[:, 1].abs().max()) < 0.03 and float(p[:, 2].abs().max()) < 0.003  # LiDAR yawed 0.125 deg on the car
    rest = V.lidar_to_plan(torch.tensor([[[0.01, -0.02]] * 6]))[0]  # standstill noise: no lever-arm swing
    assert float(rest[:, :2].abs().max()) < 0.05, rest
    right = torch.tensor([[[0.0, 2.0], [0.2, 4.0], [0.8, 6.0], [1.8, 7.8], [3.2, 9.4], [5.0, 10.6]]])
    q = V.lidar_to_plan(right)[0]
    assert float(q[-1, 1]) < -4.0 and float(q[-1, 2]) < -0.3  # LiDAR x right -> ego y negative (right)
    # rear axle = LiDAR mount - 0.944 m along the heading: check the last point exactly
    h = float(q[-1, 2])
    lid = V.LIDAR2EGO[:3, :3] @ np.array([5.0, 10.6, 0.0]) + V.LIDAR2EGO[:3, 3]
    assert abs(float(q[-1, 0]) - (lid[0] - 0.943713 * math.cos(h))) < 1e-4
    assert abs(float(q[-1, 1]) - (lid[1] - 0.943713 * math.sin(h))) < 1e-4
    print("  plan: LiDAR (x right, y fwd) -> ego, lever arm 0.944 m along the tangent, steady at standstill")


def test_msda_chunking_exact():
    imp = V.import_official(V.ensure_lib(CACHE / "bench2drivezoo-vad")) if (CACHE / "bench2drivezoo-vad").exists() else None
    if imp is None:
        print("  msda chunking: skipped (library not checked out)")
        return
    g = torch.Generator().manual_seed(0)
    shapes = torch.tensor([[12, 20], [6, 10]])
    value = torch.randn(1, 12 * 20 + 6 * 10, 8, 32, generator=g)
    loc = torch.rand(1, 5000, 8, 2, 4, 2, generator=g)
    w = torch.rand(1, 5000, 8, 2, 4, generator=g)
    a = V._TorchMSDA.impl(value, shapes, loc, w)
    b = V._TorchMSDA.chunked(value, shapes, loc, w)
    assert torch.equal(a, b)
    import json
    assert imp["addict"] in ("builtin", "standin") and isinstance(imp["addict"], str)
    json.dumps({k: v for k, v in imp.items() if k in ("addict", "stubbed_modules", "msda_patched")})  # adapter_info
    print(f"  msda: chunked == one piece (bit-identical, 5000 queries); stubs {imp['stubbed_modules']}")


def test_ego_dict():
    world = types.SimpleNamespace(g=3.721)
    c = car()
    for can in (False, True):
        tr = infer.EgoTrack(c, "navsim4", "", can)
        import route as route_mod
        old = route_mod.command
        route_mod.command = lambda *a, **k: [0.0, 1.0, 0.0, 0.0]
        try:
            ego = tr.status(world, c)
        finally:
            route_mod.command = old
        assert ("can_bus_frames" in ego) == can and ("gravity" in ego) == can
        assert set(ego) - {"can_bus_frames", "gravity"} == {"command", "velocity", "acceleration", "history"}
        if can:
            f = ego["can_bus_frames"][-1]
            assert f["pos"] == [c.x, -c.z, c.h] and abs(f["yaw"] - math.remainder(c.yaw + math.pi / 2, 2 * math.pi)) < 1e-12
            assert len(ego["can_bus_frames"]) == 4 and ego["gravity"] == 3.721
    for r in registry.names():
        assert registry.get(r).ego_can_bus == (r in ("vad", "uniad", "ssr", "sparsedrive", "diffusiondrive_nusc", "heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31", "genad", "impromptu_vla", "unidrivevla", "resworld", "uncad", "cordriver", "minddrive_05b")), r
    spec = registry.get("vad")
    assert infer.plan_hold_rows(spec.plan.dt, spec.plan.poses * spec.plan.dt) == 6
    print("  ego: can_bus only for vad / uniad / ssr / sparsedrive / diffusiondrive_nusc; every other rover's status dict is the NAVSIM one; vad replans every 6 rows")


def test_real_forward():
    ckpt = CACHE / "weights" / "vad" / V.CKPT_FILE
    if os.environ.get("VAD_CPU_FORWARD") != "1" or not ckpt.exists():
        print("  real forward: skipped (VAD_CPU_FORWARD=1 to run, ~2 min)")
        return
    res = V.VadAdapter(V.SPEC, CACHE).single()
    assert res["weights_matched"] == "1062/1062" and res["poses"] == 6
    print(f"  real forward: 1062/1062, plan end {res['last_pose']}, branches {res['branch_end_lidar_xy']}")


def main() -> None:
    for t in (test_rig, test_lidar2img_matches_renderer, test_image_and_command, test_can_bus, test_plan_conversion,
              test_msda_chunking_exact, test_ego_dict, test_real_forward):
        t()
    print("test_vad: all passed")


if __name__ == "__main__":
    main()
