#!/usr/bin/env python3
"""CPU checks for the openpilot adapter (adapters/openpilot.py), ROVER=openpilot.

  PYTHONPATH=<onnxruntime> python gpu_jobs/mars-three/test_openpilot.py
  OPENPILOT_CPU_FORWARD=1 ...   # + the real ONNX model (cache/weights/openpilot/driving_supercombo.onnx, 70 MB)

Always: registry entry (two virtual 512x256 pinholes, 20 Hz streaming, digest), the YUV420 6-channel packing, the plan
conversion (y right -> left, yaw sign, camera -> rear axle), the command is only ever a desire pulse (default off) and
the model is blind to target keys. With the file: the metadata's output slices, 20 recurrent steps on a rendered-like
frame, a finite 8 x 3 plan.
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

import registry  # noqa: E402
import adapters.openpilot as O  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"
ONNX = CACHE / "weights" / "openpilot" / O.ONNX_FILE


def test_registry_entry():
    s = registry.get("openpilot")
    assert s.adapter == "adapters.openpilot:OpenpilotAdapter" and s.sub_hz == 20 and s.history_frames == 1
    assert [(c.name, c.width, c.height, c.intrinsics) for c in s.cams] == [
        ("cam_f0", 512, 256, (910.0, 910.0, 256.0, 47.6)), ("cam_w0", 512, 256, (455.0, 455.0, 256.0, 151.8))]
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    w = s.weights[0]
    assert w.kind == "url_file" and w.files == (O.ONNX_FILE,) and dict(w.known_sha256) == {O.ONNX_FILE: O.ONNX_SHA256}
    assert s.repo_sha in w.url and O.ONNX_BYTES == 69_699_274
    print("  registry: two virtual pinholes, 20 Hz streaming, 8 x 0.5 s plan, pinned LFS file + sha256")


def test_yuv_packing():
    rgb = np.zeros((256, 512, 3), np.uint8)
    rgb[...] = (255, 255, 255)
    p = O.pack_yuv6(rgb)
    assert p.shape == (6, 128, 256) and p.dtype == np.uint8
    assert (p[:4] == 235).all() and (p[4:] == 128).all()  # BT.601 limited range white
    rgb[...] = 0
    p = O.pack_yuv6(rgb)
    assert (p[:4] == 16).all() and (p[4:] == 128).all()
    g = np.random.default_rng(0).integers(0, 256, (256, 512, 3), dtype=np.uint8)
    y, _, _ = O.rgb_to_yuv420(g)
    q = O.pack_yuv6(g)
    assert np.array_equal(q[0], y[0::2, 0::2]) and np.array_equal(q[1], y[1::2, 0::2]) and np.array_equal(q[2], y[0::2, 1::2]) \
        and np.array_equal(q[3], y[1::2, 1::2])
    assert O.pack_frame(g, g).shape == (2, 6, 128, 256)
    print("  YUV420 packing: BT.601 limited range, Y planes 2x2 interleaved, U V half size")


def test_plan_conversion():
    plan = np.zeros((33, 15), np.float32)
    t = np.asarray(O.T_IDXS)
    plan[:, 0] = 10.0 * t / 10.0  # 1 m/s ahead
    plan[:, 1] = 0.5 * t          # drifting RIGHT (y right-positive)
    plan[:, 11] = 0.1 * t         # yaw right-positive
    traj = O.plan_to_navsim(plan, cam_forward=1.656)
    assert traj.shape == (1, 8, 3)
    assert (traj[0, :, 1] < 0).all() and (traj[0, :, 2] < 0).all()  # right = negative y and heading in the left-positive frame
    straight = np.zeros((33, 15), np.float32)
    straight[:, 0] = t
    s = O.plan_to_navsim(straight, cam_forward=1.656)
    assert torch.allclose(s[0, :, 0], torch.tensor([0.5 * k for k in range(1, 9)]), atol=0.02)  # axle path = camera path shifted
    assert torch.allclose(s[0, :, 1:], torch.zeros(8, 2), atol=1e-5)
    print("  plan_to_navsim: y right -> left, yaw sign flipped, straight stays straight")


def test_command_is_only_a_pulse():
    none = O.command_pulse([1.0, 0, 0, 0], "none")
    assert not none.any()
    left, right = O.command_pulse([1.0, 0, 0, 0], "command"), O.command_pulse([0, 0, 1.0, 0], "command")
    assert left[O.DESIRE_TURN_LEFT] == 1 and left.sum() == 1 and right[O.DESIRE_TURN_RIGHT] == 1 and right.sum() == 1
    assert not O.command_pulse([0, 1.0, 0, 0], "command").any()
    print("  command: nothing by default; OPENPILOT_DESIRE=command only sets a turn desire pulse")


def test_preprocess_blind_to_targets():
    a = make_adapter("openpilot", CACHE)
    g = np.random.default_rng(2)
    fr = [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in a.spec.cams} for _ in range(3)]
    ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    i1 = a.preprocess(fr, ego)
    i2 = a.preprocess(fr, dict(ego, target_point=[40.0, 9.0], centreline_offset=3.0))
    assert i1.keys() == i2.keys() and all(np.array_equal(np.asarray(i1[k]), np.asarray(i2[k])) for k in i1)
    print("  preprocess: frames + command only; target keys change nothing")


def test_real_model():
    if not ONNX.exists() or os.environ.get("OPENPILOT_CPU_FORWARD") != "1":
        print("  SKIP real model (OPENPILOT_CPU_FORWARD=1 with the ONNX file)")
        return
    m = O.SuperCombo(ONNX, threads=4)
    assert "plan" in m.slices and m.slices["plan"].start == O.PLAN_OFF
    g = np.random.default_rng(1)
    base = g.integers(0, 256, (256, 512, 3), dtype=np.uint8)
    for _ in range(20):
        raw = m.step(O.pack_frame(base, base), np.zeros(8, np.float32), False)
    plan = m.plan(raw)
    traj = O.plan_to_navsim(plan, 1.656)
    assert plan.shape == (33, 15) and torch.isfinite(traj).all() and traj.shape == (1, 8, 3)
    print(f"  real ONNX, 20 steps: plan x at 4 s = {plan[:, 0].max():.1f} m, finite 8 x 3 NAVSIM plan")


def main():
    for t in (test_registry_entry, test_yuv_packing, test_plan_conversion, test_command_is_only_a_pulse,
              test_preprocess_blind_to_targets, test_real_model):
        t()
        print("OK", t.__name__)
    print("OK 6 tests")


if __name__ == "__main__":
    main()
