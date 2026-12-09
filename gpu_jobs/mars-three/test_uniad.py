#!/usr/bin/env python3
"""CPU checks for the UniAD (nuScenes UniAD-B stage-2 end-to-end) adapter. No GPU, no weights.

  python3 gpu_jobs/mars-three/test_uniad.py         # all checks; the real-checkpoint forward runs only with
                                                    # UNIAD_CPU_FORWARD=1 and cache/weights/uniad/* (~3 min per call, 4+ GB RAM)
Checks:
  - the registry rig is the real nuScenes calibration at native 1600x900 (K unscaled), UniAD's camera order
  - lidar2img (adapter) maps a point to the same pixel the renderer puts it at, every camera
  - image normalisation (BGR, mean only, pad 928), the command map (Right 0 / Left 1 / Forward 2)
  - l2g_t / l2g_r_mat follow the dataset's formulas (a point in the LiDAR frame -> the same global point as ego -> global)
  - DCNv2: torchvision.deform_conv2d == a transcription of the mmcv CUDA kernel (modulated, offsets, borders)
  - the deformable-attention layout the CUDA kernel reads when the module has more levels than the value (UniAD's seg head)
    == a scalar transcription of that kernel; a no-op when the levels agree
  - config: the official model dict builds with the renamed transformer class (no weights), 2457 parameters tensors
  - EgoTrack gives uniad the can_bus frames; preprocess inputs contain nothing about a target / goal / route
  - replan interval min(4 s, horizon) = 3 s -> 6 rows
"""

from __future__ import annotations

import json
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
import adapters.uniad as U  # noqa: E402
import adapters.vad as V  # noqa: E402
from test_vad import body_axes, car  # noqa: E402

CACHE = JOB / "cache"


def test_rig():
    assert U.CHANNELS == V.CHANNELS and U.CAMS == V.CAMS
    for c, ch in zip(U.SPEC.cams, U.CHANNELS):
        name, fwd, left, up, yaw, pitch, fx, fy, cx, cy = registry.NUSCENES_RIG[ch]
        assert (c.name, c.width, c.height) == (name, 1600, 900)
        assert np.allclose(c.intrinsics, (fx, fy, cx, cy))
        assert (c.forward, c.left, c.up, c.yaw_deg, c.pitch_deg) == (fwd, left, up, yaw, pitch)
    assert [(k.width, k.height) for k in ms.rover_cams("uniad")] == [(1600, 900)] * 6
    assert U.SPEC.history_frames == 3 and (U.SPEC.plan.poses, U.SPEC.plan.dt, U.SPEC.plan.fields) == (6, 0.5, "xy")
    assert U.SPEC.lidar == "" and U.SPEC.route_target == "" and U.SPEC.ego_can_bus
    print("  rig: nuScenes n015 calibration, UniAD camera order, 1600x900, K unscaled; 3 history frames; plan 6 x 0.5 s xy")


def test_lidar2img_matches_renderer():
    l2i = U.lidar2img_all()
    e2l = np.linalg.inv(V.LIDAR2EGO)
    worst = 0.0
    for c_ in (car(), car(yaw=-2.1, pitch=0.05, roll=-0.04)):
        f2, left2, up3 = body_axes(c_)
        base = np.array([c_.x, c_.h, c_.z])
        for k, cam in enumerate(ms.rover_cams("uniad")):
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
    frame = {n: np.full((900, 1600, 3), (10, 128, 250), np.uint8) for n in U.CAMS}  # RGB
    t = U.image_tensor(frame)
    assert t.shape == (1, 6, 3, 928, 1600)
    want = [250 - 103.53, 128 - 116.28, 10 - 123.675]  # BGR order, mean only
    assert torch.allclose(t[0, 0, :, :900].mean(dim=(1, 2)), torch.tensor(want), atol=1e-4)
    assert float(t[0, :, :, 900:].abs().max()) == 0.0
    try:
        U.image_tensor({**frame, "cam_f0": frame["cam_f0"][:, :1000]})
    except ValueError:
        pass
    else:
        raise AssertionError("wrong size accepted")
    assert V.vad_command([0, 0, 1, 0]) == U.UNIAD_RIGHT == 0 and V.vad_command([1, 0, 0, 0]) == U.UNIAD_LEFT == 1
    assert V.vad_command([0, 1, 0, 0]) == V.vad_command([0, 0, 0, 1]) == U.UNIAD_FORWARD == 2
    print("  image: BGR, mean (103.53, 116.28, 123.675) std 1, pad 928; command right 0 / left 1 / straight, unknown 2")


def test_pose_formulas():
    for yaw, pitch, roll in ((0.4, 0.0, 0.0), (-2.2, 0.03, -0.02)):
        snap = {"pos": [30.0, -12.0, 1.1], "yaw": yaw, "pitch": pitch, "roll": roll}
        r, t = U.lidar_to_global(snap)
        e2g_r = V.rot_matrix(V.quaternion_wxyz(yaw, pitch, roll))
        pt = np.array([1.3, -0.7, 0.2])  # a point in the LiDAR frame
        ego = V.LIDAR2EGO[:3, :3] @ pt + V.LIDAR2EGO[:3, 3]
        glob = e2g_r @ ego + np.array(snap["pos"])
        # the dataset stores row-vector matrices: x_global = x_lidar @ l2g_r_mat + l2g_t
        assert np.allclose(pt @ r + t, glob, atol=1e-12), (pt @ r + t, glob)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-5)  # LIDAR2EGO is the real calibration, to 6 digits
    print("  l2g_r_mat / l2g_t: x_lidar @ l2g_r_mat + l2g_t == ego-to-global of the LiDAR-mount point")


def mmcv_dcn_reference(x, offset, mask, weight, bias, stride, padding, dilation, deform_groups):
    """modulated_deformable_im2col_gpu_kernel + the grouped matmul, in scalar Python (groups == 1)."""
    n, cin, hin, win = x.shape
    cout, _, kh, kw = weight.shape
    hout = (hin + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    wout = (win + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    out = torch.zeros(n, cout, hout, wout, dtype=torch.float64)
    cpg = cin // deform_groups

    def bil(img, h, w):  # dmcn_im2col_bilinear
        h_low, w_low = math.floor(h), math.floor(w)
        h_high, w_high = h_low + 1, w_low + 1
        lh, lw = h - h_low, w - w_low
        hh, hw = 1 - lh, 1 - lw
        v1 = img[h_low, w_low] if h_low >= 0 and w_low >= 0 else 0.0
        v2 = img[h_low, w_high] if h_low >= 0 and w_high <= win - 1 else 0.0
        v3 = img[h_high, w_low] if h_high <= hin - 1 and w_low >= 0 else 0.0
        v4 = img[h_high, w_high] if h_high <= hin - 1 and w_high <= win - 1 else 0.0
        return hh * hw * v1 + hh * lw * v2 + lh * hw * v3 + lh * lw * v4

    for b in range(n):
        for ho in range(hout):
            for wo in range(wout):
                col = torch.zeros(cin, kh * kw, dtype=torch.float64)
                for c in range(cin):
                    g = c // cpg
                    for i in range(kh):
                        for j in range(kw):
                            tap = i * kw + j
                            oh = float(offset[b, g * 2 * kh * kw + 2 * tap, ho, wo])
                            ow = float(offset[b, g * 2 * kh * kw + 2 * tap + 1, ho, wo])
                            m = float(mask[b, g * kh * kw + tap, ho, wo])
                            h_im = ho * stride - padding + i * dilation + oh
                            w_im = wo * stride - padding + j * dilation + ow
                            val = 0.0
                            if h_im > -1 and w_im > -1 and h_im < hin and w_im < win:
                                val = float(bil(x[b, c], h_im, w_im))
                            col[c, tap] = val * m
                out[b, :, ho, wo] = weight.double().reshape(cout, -1) @ col.reshape(-1) + (bias.double() if bias is not None else 0)
    return out


def test_dcn_matches_mmcv_kernel():
    g = torch.Generator().manual_seed(1)
    for stride, dg in ((1, 1), (2, 2)):
        x = torch.randn(1, 4, 7, 9, generator=g)
        weight = torch.randn(5, 4, 3, 3, generator=g)
        bias = torch.randn(5, generator=g)
        ho, wo = (7 + 2 - 3) // stride + 1, (9 + 2 - 3) // stride + 1
        offset = torch.randn(1, 2 * dg * 9, ho, wo, generator=g) * 2.5  # large: samples fall outside the map
        mask = torch.sigmoid(torch.randn(1, dg * 9, ho, wo, generator=g))
        ref = mmcv_dcn_reference(x, offset, mask, weight, bias, stride, 1, 1, dg)
        got = U.deform_conv_torchvision(x, offset, mask, weight, bias, stride, 1, 1, 1, dg).double()
        assert torch.allclose(ref, got, atol=1e-4), float((ref - got).abs().max())
    print("  DCNv2: torchvision.deform_conv2d == mmcv modulated_deformable_im2col kernel (stride 1 / 2, 1 / 2 deform groups)")


def cuda_msda_reference(value, shapes, loc, weight):
    """ms_deformable_im2col_gpu_kernel in scalar Python: num_levels from spatial_shapes, flat reads from
    sampling_index * num_levels * num_point."""
    bs, nv, heads, ch = value.shape
    nq, points = loc.shape[1], loc.shape[4]
    levels = shapes.shape[0]
    starts = [0]
    for h, w in shapes.tolist()[:-1]:
        starts.append(starts[-1] + h * w)
    flat_loc, flat_w = loc.reshape(-1), weight.reshape(-1)
    out = torch.zeros(bs, nq, heads * ch, dtype=torch.float64)

    def bil(plane, h, w, hh, ww):  # ms_deform_attn_im2col_bilinear on one (h, w) plane
        h_low, w_low = math.floor(hh), math.floor(ww)
        lh, lw = hh - h_low, ww - w_low

        def at(y, x):
            return float(plane[y, x]) if 0 <= y < h and 0 <= x < w else 0.0

        return ((1 - lh) * (1 - lw) * at(h_low, w_low) + (1 - lh) * lw * at(h_low, w_low + 1)
                + lh * (1 - lw) * at(h_low + 1, w_low) + lh * lw * at(h_low + 1, w_low + 1))

    for b in range(bs):
        for q in range(nq):
            for m in range(heads):
                s = (b * nq + q) * heads + m
                wp, lp = s * levels * points, s * levels * points * 2
                col = torch.zeros(ch, dtype=torch.float64)
                for lv in range(levels):
                    h, w = shapes[lv].tolist()
                    feat = value[b, starts[lv]:starts[lv] + h * w].reshape(h, w, heads, ch)
                    for _ in range(points):
                        lw_, lh_ = float(flat_loc[lp]), float(flat_loc[lp + 1])
                        a = float(flat_w[wp])
                        h_im, w_im = lh_ * h - 0.5, lw_ * w - 0.5
                        if h_im > -1 and w_im > -1 and h_im < h and w_im < w:
                            col += torch.tensor([bil(feat[:, :, m, c], h, w, h_im, w_im) for c in range(ch)],
                                                dtype=torch.float64) * a
                        wp += 1
                        lp += 2
                out[b, q, m * ch:(m + 1) * ch] = col
    return out


def test_msda_cuda_layout():
    imp = V.import_official(V.ensure_lib(CACHE / "bench2drivezoo-vad")) if (CACHE / "bench2drivezoo-vad").exists() else None
    if imp is None:
        print("  msda cuda layout: skipped (library not checked out)")
        return
    g = torch.Generator().manual_seed(2)
    shapes = torch.tensor([[5, 6]])  # ONE feature map, the module built for 4 levels (UniAD seg head), 3 queries
    value = torch.randn(1, 30, 2, 4, generator=g)
    loc = torch.rand(1, 3, 2, 4, 4, 2, generator=g) * 1.2 - 0.1
    w = torch.softmax(torch.randn(1, 3, 2, 16, generator=g), -1).view(1, 3, 2, 4, 4)
    got = V._TorchMSDA.chunked(value, shapes, loc, w)
    ref = cuda_msda_reference(value, shapes, loc, w)
    assert torch.allclose(got.double(), ref, atol=1e-5), float((got.double() - ref).abs().max())
    # matching level counts: untouched (bit-identical to the plain implementation)
    shapes2 = torch.tensor([[5, 6], [3, 3]])
    v2 = torch.randn(1, 39, 2, 4, generator=g)
    l2 = torch.rand(1, 3, 2, 2, 4, 2, generator=g)
    w2 = torch.rand(1, 3, 2, 2, 4, generator=g)
    assert torch.equal(V._TorchMSDA.chunked(v2, shapes2, l2, w2), V._TorchMSDA.impl(v2, shapes2, l2, w2))
    print("  msda: levels mismatch == scalar transcription of the CUDA kernel's flat reads; matching levels untouched")


def test_config_builds():
    if not (CACHE / "bench2drivezoo-vad").exists() or not (CACHE / "uniad" / U.CONFIG_FILE).exists():
        print("  config build: skipped (library / UniAD config not checked out)")
        return
    anchors = CACHE / "weights" / "uniad" / U.ANCHOR_FILE
    if not anchors.exists():
        print("  config build: skipped (motion anchors not downloaded)")
        return
    torch.manual_seed(0)
    model, info = U.build_model(CACHE / "uniad", CACHE / "bench2drivezoo-vad", anchors)
    own = model.state_dict()
    assert len(own) == U.WEIGHTS_EXPECTED, len(own)
    assert model.queue_length == 3 and model.planning_head.planning_steps == 6 and model.planning_head.use_col_optim
    json.dumps(info)
    print(f"  config: official base_e2e model dict builds, {len(own)} tensors == the checkpoint's 2457; {info['dcn']}")


def test_inputs_and_ego():
    frame = {n: np.zeros((900, 1600, 3), np.uint8) for n in U.CAMS}
    snaps = [{"pos": [10.0 + k, 5.0, 1.0], "yaw": 0.2, "pitch": 0.0, "roll": 0.0, "vel": [2.0, 0.0], "acc": [0.1, 0.0],
              "yaw_rate": 0.0} for k in range(4)]
    ego = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [2.0, 0.0], "acceleration": [0.1, 0.0],
           "history": [], "can_bus_frames": snaps, "gravity": 3.721}
    ad = U.UniadAdapter.__new__(U.UniadAdapter)
    inputs = ad.preprocess([frame] * 3, ego)
    assert set(inputs) == {"images", "can_bus", "l2g_r_mat", "l2g_t", "timestamp", "lidar2img", "uniad_command", "snaps"}
    assert [tuple(i.shape) for i in inputs["images"]] == [(1, 6, 3, 928, 1600)] * 3
    assert inputs["can_bus"].shape == (3, 18) and inputs["l2g_t"].shape == (3, 3) and inputs["l2g_r_mat"].shape == (3, 3, 3)
    assert inputs["timestamp"].tolist() == [0.0, 0.5, 1.0] and inputs["uniad_command"].tolist() == [0]
    assert np.allclose(inputs["can_bus"][:, 0].numpy(), [11.0, 12.0, 13.0])  # the last 3 of the 4 snapshots
    for bad in ("target_point", "goal", "route", "centreline"):
        assert not any(bad in k for k in inputs), bad
    assert inputs["uniad_command"].numel() == 1  # a turn-level command, nothing else about the route
    for can in (False, True):
        c = car()
        tr = infer.EgoTrack(c, "navsim4", "", can)
        import route as route_mod
        old = route_mod.command
        route_mod.command = lambda *a, **k: [0.0, 1.0, 0.0, 0.0]
        try:
            e = tr.status(types.SimpleNamespace(g=3.721), c)
        finally:
            route_mod.command = old
        assert ("can_bus_frames" in e) == can
    assert registry.get("uniad").ego_can_bus and infer.plan_hold_rows(0.5, 3.0) == 6
    print("  inputs: 3 x (1, 6, 3, 928, 1600), can_bus (3, 18), pose + time, one command index; no target / goal / route")


def test_real_forward():
    ckpt = CACHE / "weights" / "uniad" / U.CKPT_FILE
    if os.environ.get("UNIAD_CPU_FORWARD") != "1" or not ckpt.exists():
        print("  real forward: skipped (UNIAD_CPU_FORWARD=1 and the downloaded weights to run, ~3 min)")
        return
    res = U.UniadAdapter(U.SPEC, CACHE).single()
    assert res["weights_matched"] == "2457/2457" and res["poses"] == 6
    print(f"  real forward: 2457/2457, plan end {res['last_pose']}, {res['col_optim_applied']=}")


def main() -> None:
    for t in (test_rig, test_lidar2img_matches_renderer, test_image_and_command, test_pose_formulas,
              test_dcn_matches_mmcv_kernel, test_msda_cuda_layout, test_config_builds, test_inputs_and_ego,
              test_real_forward):
        t()
    print("test_uniad: all passed")


if __name__ == "__main__":
    main()
