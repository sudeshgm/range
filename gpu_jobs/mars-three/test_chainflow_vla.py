#!/usr/bin/env python3
"""CPU checks for the ChainFlow-VLA (NAVSIM v1, NeurIPS 2026) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_chainflow_vla.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import route  # noqa: E402
import adapters.chainflow_vla as C  # noqa: E402


def gradient(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 210, C.NATIVE_W)[None, :, None] * np.ones((C.NATIVE_H, 1, 3))
    return np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)


def test_rig_and_registry():
    s = registry.get("chainflow_vla")
    assert s.adapter == "adapters.chainflow_vla:ChainflowVLAAdapter"
    assert s.repo_sha == "0f3565f66546139a0183bc5807d5f7234ae2d4b0"
    assert s.history_frames == 1 and s.lidar == "" and s.route_target == "" and not s.ego_can_bus
    assert s.plan == registry.PlanSpec(poses=8, dt=0.5, fields="xyh")
    assert route.resolve_mode("auto", "chainflow_vla") == "openscene"
    assert C.CAMS == ("cam_f0", "cam_b0", "cam_l0", "cam_r0")
    d = dict(zip(C.CAMS, registry.get("drivor").cams))
    for c in s.cams:
        assert (c.width, c.height) == (1920, 1080)
        r = d[c.name]
        assert (c.forward, c.left, c.up, c.yaw_deg, c.pitch_deg) == (r.forward, r.left, r.up, r.yaw_deg, r.pitch_deg)
    digests = registry.known_digests()
    assert digests["chainflow_vla/weights/stage_2/stage2_navtrainval_9485.ckpt"] == C.CKPT_SHA256
    assert sum(k.startswith("chainflow_vla/vlm/") for k in digests) == 13
    print("OK test_rig_and_registry")


def test_preprocess_and_frames():
    from PIL import Image

    a = C.ChainflowVLAAdapter(registry.get("chainflow_vla"), Path(tempfile.mkdtemp()))
    a.prepare_preprocess()
    frames = [{n: gradient(i) for i, n in enumerate(C.CAMS)}]
    ego = {"command": [1.0, 0.0, 0.0, 0.0], "velocity": [3.0, 0.1], "acceleration": [0.2, -0.1],
           "history": [[-3.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
           "target_point": [999.0, 999.0]}
    inp = a.preprocess(frames, ego)
    assert set(inp) == {"image", "ego_status", "front_png", "history", "command"}
    assert inp["image"].shape == (1, 4, 3, 672, 1148) and inp["image"].dtype == torch.float32
    small = np.asarray(Image.fromarray(frames[0]["cam_b0"]).resize((1148, 672)), dtype=np.float32) / 255.0
    exp = ((small - C.MEAN) / C.STD).transpose(2, 0, 1)
    assert np.allclose(inp["image"][0, 1].numpy(), exp, atol=1e-6)
    assert inp["ego_status"].shape == (1, 1, 11)
    assert inp["ego_status"][0, 0].tolist() == [0.0, 0.0, 0.0, 3.0, 0.1, 0.2, -0.1, 1.0, 0.0, 0.0, 0.0] or \
        np.allclose(inp["ego_status"][0, 0].numpy(), [0, 0, 0, 3.0, 0.1, 0.2, -0.1, 1, 0, 0, 0])
    assert np.array_equal(np.asarray(Image.open(inp["front_png"]).convert("RGB")), frames[0]["cam_f0"])
    q = C.question_text(inp["history"], inp["command"])
    assert "t-3: (-3.00, 0.0, 0.0)" in q and "[TURN LEFT]" in q and q.startswith("<image>\n"), q
    try:
        a.preprocess(frames, dict(ego, command=[0.0, 0.0, 0.0, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("UNKNOWN command accepted")
    print("OK test_preprocess_and_frames")


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("CHAINFLOW_REPO", "/workspace/rcb39/repos/chainflow_vla/repo"))
    root = Path(os.environ.get("CHAINFLOW_WEIGHTS", "/workspace/rcb39/ckpts"))
    deps = Path(os.environ.get("CHAINFLOW_DEPS", "/workspace/rcb39/pydeps_chainflow"))
    C.ensure_deps(deps)
    ckpt, vlm_dir = C.ensure_weights(root, check_sha=True)
    model, info = C.load_planner(repo, ckpt)
    assert info["planner_weights_matched"] == "843/843", info
    vlm, tok, vinfo = C.load_vlm(vlm_dir, torch.float32)
    assert vinfo["vlm_weights_matched"] == "685/685" and vinfo["vlm_llm_attn"] != "flash_attention_2", vinfo
    a = C.ChainflowVLAAdapter(registry.get("chainflow_vla"), Path(tempfile.mkdtemp()))
    a.prepare_preprocess()
    frames = [{n: gradient(i) for i, n in enumerate(C.CAMS)}]
    ends, first = {}, None
    for name, cmd in (("left", [1.0, 0.0, 0.0, 0.0]), ("straight", [0.0, 1.0, 0.0, 0.0]), ("right", [0.0, 0.0, 1.0, 0.0])):
        ego = {"command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0],
               "history": [[-6.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
        inp = a.preprocess(frames, ego)
        raw, extra = C.forward(repo, model, vlm, tok, inp)
        assert raw.shape == (1, 8, 3) and torch.isfinite(raw).all(), raw
        assert extra["vlm_patches"] == 9, extra
        ends[name] = [round(float(v), 3) for v in raw[0, -1]]
        if name == "straight":
            raw2, _ = C.forward(repo, model, vlm, tok, inp)
            assert torch.equal(raw, raw2), "forward is not deterministic"
    assert ends["straight"][0] > 1.0, f"expected forward progress, got {ends}"
    print(f"  real-checkpoint CPU forward OK: planner {info['planner_weights_matched']}, vlm "
          f"{vinfo['vlm_weights_matched']}, params planner {info['planner_params']}, ends={ends}")
    print("OK test_real_checkpoint_cpu_forward")


if __name__ == "__main__":
    test_rig_and_registry()
    test_preprocess_and_frames()
    test_real_checkpoint_cpu_forward()
