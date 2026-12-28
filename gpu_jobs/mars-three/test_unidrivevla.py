#!/usr/bin/env python3
"""Tests for the UniDriveVLA (nuScenes 2B, arXiv 2604.02190) adapter."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import registry
from adapters import unidrivevla as U
from adapters import vad as V


def test_rig_and_registry():
    spec = registry.get("unidrivevla")
    assert spec.name == "unidrivevla"
    assert spec.adapter == "adapters.unidrivevla:UniDriveVlaAdapter"
    assert spec.repo == "https://github.com/xiaomi-research/unidrivevla.git"
    assert spec.repo_sha == "9ab5308c8146cd1124d11cbc315144852b56b5bb"
    assert len(spec.cams) == 6
    assert tuple(c.name for c in spec.cams) == ("cam_f0", "cam_r0", "cam_l0", "cam_b0", "cam_l2", "cam_r2")
    for c in spec.cams:
        assert (c.width, c.height) == (960, 544)
        assert len(c.intrinsics) == 4
    assert spec.history_frames == 4
    assert spec.route == "navsim4"
    assert spec.ego_can_bus is True
    assert spec.plan.poses == 6 and spec.plan.dt == 0.5 and spec.plan.fields == "xy"
    assert len(spec.weights) == 2
    assert spec.weights[0].repo == "owl10/UniDriveVLA_Nusc_Base_Stage3"
    assert spec.weights[1].repo == "Qwen/Qwen3-VL-2B-Instruct"
    print("OK test_rig_and_registry")


def test_preprocess_and_frames():
    frame = {}
    for i, name in enumerate(U.CAMS):
        arr = np.zeros((U.IMG_H, U.IMG_W, 3), dtype=np.uint8)
        arr[:, :, 0] = 10 + i  # R
        arr[:, :, 1] = 20 + i  # G
        arr[:, :, 2] = 30 + i  # B
        frame[name] = arr

    ego = {
        "command": [1.0, 0.0, 0.0, 0.0],  # NAVSIM Left -> VAD 1 (TURN LEFT)
        "history": [[-6.0, 1.5, 0.0], [-4.0, 1.0, 0.0], [-2.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
        "can_bus_frames": [{"pos": [1.0, 2.0, 0.0], "yaw": 0.1, "pitch": 0.0, "roll": 0.0, "time": 1.5}],
    }
    inp = U.build_inputs([frame], ego)
    assert inp["img"].shape == (1, 6, 3, U.IMG_H, U.IMG_W)
    assert float(inp["img"][0, 0, 0, 0, 0]) == 30.0
    assert float(inp["img"][0, 0, 2, 0, 0]) == 10.0
    assert inp["projection_mat"].shape == (1, 6, 4, 4)
    assert inp["image_wh"].shape == (1, 6, 2)
    assert int(inp["command"][0].item()) == V.VAD_LEFT
    expected_hist = np.array([[-1.5, -6.0], [-1.0, -4.0], [-0.5, -2.0], [0.0, 0.0]], dtype=np.float32)
    assert np.allclose(inp["hist_traj"][0].numpy(), expected_hist, atol=1e-5)

    w_base = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    a = torch.tensor([[0.5, -0.5]], dtype=torch.bfloat16)
    b = torch.tensor([[2.0], [-1.0]], dtype=torch.bfloat16)
    raw = {
        "planning_head.qwen3_vl_with_expert.qwen3_vl.model.language_model.base_model.model.layers.0.self_attn.q_proj.base_layer.weight": w_base,
        "planning_head.qwen3_vl_with_expert.qwen3_vl.model.language_model.base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": a,
        "planning_head.qwen3_vl_with_expert.qwen3_vl.model.language_model.base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": b,
        "planning_head.occ_decoder.vae.dummy": torch.zeros(1),
    }
    merged, n_lora = U.merge_lora_and_extract_sd(raw, lora_alpha=128.0, lora_r=64.0)
    assert n_lora == 1
    assert "planning_head.occ_decoder.vae.dummy" not in merged
    key = "planning_head.qwen3_vl_with_expert.qwen3_vl.model.language_model.layers.0.self_attn.q_proj.weight"
    expected = (w_base.float() + 2.0 * (b.float() @ a.float())).to(torch.float16)
    assert torch.allclose(merged[key], expected, atol=1e-3)

    adapter = U.UniDriveVlaAdapter(registry.get("unidrivevla"), Path("/tmp"))
    raw_lidar = torch.tensor([[[0.0, 2.0], [0.0, 4.0], [0.0, 6.0], [0.0, 8.0], [0.0, 10.0], [0.0, 12.0]]])
    p = adapter.to_plan(raw_lidar)
    assert p.trajectory.shape == (1, 6, 3)
    assert np.allclose(p.trajectory[0, :, 0].numpy(), [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], atol=0.05)
    assert np.allclose(p.trajectory[0, :, 1].numpy(), 0.0, atol=0.2)
    print("OK test_preprocess_and_frames")


def test_real_checkpoint_cpu_forward():
    repo = Path(os.environ.get("UNIDRIVEVLA_REPO", "/workspace/rcb39/repos/unidrivevla"))
    ckpt = Path(os.environ.get("UNIDRIVEVLA_CKPT", "/workspace/rcb39/ckpts/unidrivevla/UniDriveVLA_Stage3_Nuscenes_2B.pt"))
    vlm_cfg = Path(os.environ.get("UNIDRIVEVLA_CFG", "/workspace/rcb39/ckpts/unidrivevla/qwen3_vl_2b_cfg"))
    deps = Path(os.environ.get("UNIDRIVEVLA_DEPS", str(HERE.parent.parent / "cache" / "pydeps" / "unidrivevla")))
    if not (repo.is_dir() and ckpt.is_file() and vlm_cfg.is_dir() and deps.is_dir()):
        print("SKIP test_real_checkpoint_cpu_forward (local checkpoint/repo not present)")
        return

    model, info = U.load_model(repo, deps, ckpt, vlm_cfg, device="cpu", check_sha=False)
    assert info["lora_merged"] == 196, info
    rng = np.random.default_rng(0)
    frame = {name: rng.integers(40, 200, size=(U.IMG_H, U.IMG_W, 3), dtype=np.uint8) for name in U.CAMS}
    ego = {
        "command": [0.0, 1.0, 0.0, 0.0],
        "history": [[-6.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "can_bus_frames": [{"pos": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "time": 0.5}],
    }
    inp = U.build_inputs([frame], ego)
    raw, extra = U.run_forward(model, inp, device="cpu", noise_seed=42)
    assert raw.shape == (1, 6, 2) and torch.isfinite(raw).all(), raw
    adapter = U.UniDriveVlaAdapter(registry.get("unidrivevla"), Path("/tmp"))
    p = adapter.to_plan(raw)
    assert p.trajectory.shape == (1, 6, 3) and torch.isfinite(p.trajectory).all()
    end_xy = p.trajectory[0, -1, :2].tolist()
    assert 4.0 < end_xy[0] < 35.0, f"unexpected forward displacement: {end_xy}"
    print(f"  real-checkpoint CPU forward OK: {info['weights_matched']}, lora={info['lora_merged']}, end={end_xy}")
    print("OK test_real_checkpoint_cpu_forward")


if __name__ == "__main__":
    test_rig_and_registry()
    test_preprocess_and_frames()
    test_real_checkpoint_cpu_forward()
