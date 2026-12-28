#!/usr/bin/env python3
"""CPU checks for the PWM (Policy World Model, NeurIPS 2025, NAVSIM) adapter. No GPU.

  PYTHONPATH=/workspace/rcb39/pwmdeps /workspace/ddfix-env/venv/bin/python gpu_jobs/mars-three/test_pwm.py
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
import adapters.pwm as P  # noqa: E402


def test_rig_and_registry():
    s = registry.get("pwm")
    assert s.adapter == "adapters.pwm:PwmAdapter"
    assert s.history_frames == 1
    assert s.sub_hz == 10
    assert s.plan == registry.PlanSpec(poses=8, dt=0.5, fields="xyh")
    assert s.ego_can_bus is False
    assert s.lidar == ""
    assert s.route_target == ""
    assert route.resolve_mode("auto", "pwm") == "openscene"
    assert len(s.cams) == 1
    c = s.cams[0]
    assert (c.name, c.width, c.height) == ("cam_f0", 448, 256)
    fwd, left, up, yaw, pitch = registry.NAVSIM_RIG["cam_f0"]
    assert abs(c.forward - fwd) < 1e-6 and abs(c.left - left) < 1e-6
    assert abs(c.up - (up + registry.NAVSIM_EGO_ORIGIN_HEIGHT)) < 1e-6
    assert abs(c.yaw_deg - yaw) < 1e-6 and abs(c.pitch_deg - pitch) < 1e-6


def test_preprocess_and_ring_buffer():
    ad = P.PwmAdapter(registry.get("pwm"), Path("/tmp/pwm-test-cache"))
    ego = {"velocity": (5.0, -0.2), "acceleration": (0.3, 0.1), "command": [0.0, 1.0, 0.0, 0.0]}

    # First call: 5 frames at 10 Hz -> left-padded to 20 with frame 0
    f0 = [{"cam_f0": np.full((256, 448, 3), i * 10, dtype=np.uint8)} for i in range(5)]
    inp = ad.preprocess(f0, ego)
    assert inp["prev_img_context_1s"].shape == (1, 2, 3, 256, 448)
    assert inp["prev_img_dynamic_1s"].shape == (1, 10, 3, 128, 224)
    assert inp["prev_img_context_2s"].shape == (1, 2, 3, 256, 448)
    assert inp["prev_img_dynamic_2s"].shape == (1, 10, 3, 128, 224)
    assert inp["next_img_context"].shape == (1, 2, 3, 256, 448)
    assert inp["next_img_dynamic"].shape == (1, 2, 3, 128, 224)
    assert inp["ego_status"].shape == (1, 8) and inp["ego_status"].dtype == torch.float32
    assert torch.allclose(inp["ego_status"], torch.tensor([[5.0, -0.2, 0.3, 0.1, 0.0, 1.0, 0.0, 0.0]]))
    assert float(inp["prev_img_context_1s"].min()) == -1.0
    assert float(inp["prev_img_context_1s"].max()) == -1.0
    exp_30 = (30.0 / 255.0 - 0.5) / 0.5
    exp_40 = (40.0 / 255.0 - 0.5) / 0.5
    assert abs(float(inp["next_img_context"][0, 0].mean()) - exp_30) < 1e-4
    assert abs(float(inp["next_img_context"][0, 1].mean()) - exp_40) < 1e-4
    assert torch.equal(inp["next_img_dynamic"][0, 0], inp["next_img_dynamic"][0, 1])

    # Feed 15 more frames -> ring full (20 frames, pixel 0..190)
    f1 = [{"cam_f0": np.full((256, 448, 3), i * 10, dtype=np.uint8)} for i in range(5, 20)]
    inp2 = ad.preprocess(f1, ego)
    assert len(ad._ring) == 20
    exp_0 = (0.0 / 255.0 - 0.5) / 0.5
    exp_100 = (100.0 / 255.0 - 0.5) / 0.5
    assert abs(float(inp2["prev_img_context_1s"][0, 0].mean()) - exp_0) < 1e-4
    assert abs(float(inp2["prev_img_context_2s"][0, 0].mean()) - exp_100) < 1e-4

    ad.reset()
    assert len(ad._ring) == 0


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("PWM_REPO", "/workspace/rcb39/repos/Policy-World-Model"))
    ckpt = Path(os.environ.get("PWM_CKPT", "/workspace/rcb39/ckpts/pwm"))
    deps = Path(os.environ.get("PWM_DEPS", "/workspace/rcb39/pwmdeps"))
    if not (repo.is_dir() and (ckpt / "ckpt_sft_navsim/unwrapped_model/pytorch_model.bin").is_file() and deps.is_dir()):
        print("  SKIP real-checkpoint forward (repo, ckpt, or pwmdeps absent)")
        return
    bundle, info = P.load_models(repo, ckpt, deps_dir=deps, device="cpu", check_sha=True)
    assert info["vq_weights_matched"] == "904/904"
    assert info["showo_weights_matched"] == "452/452"
    assert info["weights_matched"] == "1356/1356"
    assert info["transformers_version"] == "4.49.0"

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    frames = [rng.integers(60, 180, size=(256, 448, 3), dtype=np.uint8) for _ in range(20)]
    ego = {"velocity": (5.0, 0.0), "acceleration": (0.0, 0.0), "command": [0.0, 1.0, 0.0, 0.0]}
    inp = P.build_inputs(frames, ego)
    trj, extra = P.run_forward(bundle, inp)
    assert trj.shape == (1, 8, 3) and torch.isfinite(trj).all()
    assert float(trj[0, -1, 0]) > 0.0, f"expected forward progress, got {trj[0, -1].tolist()}"
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, end={trj[0, -1].tolist()}, seq_len={extra['input_seq_len']}")


def main() -> None:
    for fn in (test_rig_and_registry, test_preprocess_and_ring_buffer, test_real_checkpoint_cpu_forward):
        fn()
        print(f"OK {fn.__name__}")


if __name__ == "__main__":
    main()
