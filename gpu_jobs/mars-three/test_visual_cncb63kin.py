"""Lightweight CPU tests for CNCB63-KIN v1 (r31_cncb63_kin_20261231.md, amended train_zoom=input_zoom=1.00):
- Gate 0 checks on a random-init CNCB63KinHead
- Tiny 2-batch training smoke test (CPU, synthetic data, frozen trunk bit-identical)
- Architecture, registry, and adapter lifecycle tests
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_cncb63kin_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import architecture as ARCH  # noqa: E402
import cpu_precheck_cncb63kin_v1 as PRE  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import train_cncb63kin_v1 as T  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_cncb63kin_model as KIN  # noqa: E402
from adapters.visual_scr_cncb import VisualCncb63kinAdapter  # noqa: E402


class _TinyDummyTrunk(nn.Module):
    """Lightweight deterministic trunk producing (B, 324, 384) fp32 tokens for CPU smoke tests."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, MT.TRUNK_DIM, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def set_unfrozen(self, k: int):
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pool (B, 3, 126, 504) -> (B, 3, 9, 36) -> (B, 324, 3) -> (B, 324, 384)
        pooled = torch.nn.functional.adaptive_avg_pool2d(x.float(), (MT.GRID_H, MT.GRID_W))
        return self.proj(pooled.flatten(2).transpose(1, 2))


def test_names_params_and_registry_arch():
    assert (T.HEAD_FILE, T.HEAD_FORMAT, T.ARM) == ("head_CNCB63KINv1.pt", "visual_cncb63kin-v1", "CNCB63KINv1")
    assert T.ZOOM == 1.00 and T.DEPLOY_ZOOM == 1.00
    assert KIN.TRAIN_ZOOM == 1.00 and KIN.INPUT_ZOOM == 1.00
    assert T.LR_HEAD == 3e-4 and T.WD_HEAD == 0.01 and T.EPOCHS == 8 and T.TRAIN_SEED == 31
    assert (T.W_IMIT, T.W_PAIR, T.W_AUX, T.W_CURV, T.W_CONSIST, T.W_SMOOTH, T.W_HINGE) == (
        1.0, 1.0, 0.5, 0.5, 1.0, 0.05, 0.0
    )

    head = KIN.CNCB63KinHead()
    n_total = sum(p.numel() for p in head.parameters())
    n_bias = sum(p.numel() for p in head.cmd_bias.parameters())
    n_kin_ref = sum(p.numel() for p in B2.KinematicHead().parameters())
    assert n_total == 2_359_498
    assert n_bias == 456
    assert n_total - n_bias == 2_359_042 == n_kin_ref
    # Last layer of cmd_bias starts zero-initialized
    assert float(head.cmd_bias[-1].weight.detach().abs().max()) == 0.0
    assert float(head.cmd_bias[-1].bias.detach().abs().max()) == 0.0

    spec = registry.get("visual_cncb63kin")
    assert spec.adapter == "adapters.visual_scr_cncb:VisualCncb63kinAdapter"
    assert spec.cams == registry.get("visual_cncb63het").cams
    assert spec.history_frames == 1 and spec.spawn_back == 16.0

    arch = ARCH.ARCH["visual_cncb63kin"]
    assert arch.family == "single regression" and arch.training_data == "other"
    assert "CNCB63-KIN v1" in arch.detail


def test_gate0_random_init():
    torch.manual_seed(31)
    head = KIN.CNCB63KinHead()
    g0 = PRE.kin_gate0_checks(head, epoch_dir=None, epochs=8)
    print("GATE0:", json.dumps(g0, indent=2))
    assert g0["params_ok"] is True
    assert g0["n_params"] == 2_359_498
    assert g0["n_vis_params"] == 2_359_042
    assert g0["n_bias_params"] == 456
    assert g0["mirror_err_fp32"] == 0.0
    assert g0["ds_cmd_neutral_err"] == 0.0
    assert g0["dpsi_vis_cmd_neutral_err"] == 0.0
    assert g0["bias_straight_max"] == 0.0
    assert g0["bias_lr_odd_err"] == 0.0
    assert g0["bias_img_indep_err"] == 0.0
    assert g0["mask_accel_err"] == 0.0
    assert g0["clean_only_lcurv_zero_grad_max"] == 0.0
    assert g0["clean_only_curv_source_ok"] is True
    assert g0["grads_finite_all_params"] is True


def test_two_batch_training_smoke(tmp_path):
    """Tiny 2-batch CPU training smoke test (clean + dyaw + pure-dlat dropped + held eval + checkpoint save/load)."""
    torch.manual_seed(31)
    trunk = _TinyDummyTrunk().eval()
    ref_trunk_sd = {k: v.clone() for k, v in trunk.state_dict().items()}
    head = KIN.CNCB63KinHead()
    init_out_w = head.out.weight.detach().clone()
    model = KIN.VisualCncb63Kin(trunk, head, mask_accel=True).float()

    # Build tiny synthetic view table with 8 train rows (4 clean + 4 dyaw, plus 2 pure-dlat that must be dropped)
    # and 4 moving held rows (2 clean + 2 dyaw).
    # 2 batches of MICRO=4 -> 2 micro-batches in 1 epoch!
    n_frames = 6
    imgs = {fid: np.full((256, 1024, 3), 80 + 20 * fid, dtype=np.uint8) for fid in range(n_frames)}

    class _FakeLoader:
        def get(self, tok):
            return imgs[int(tok)]

    rows = []
    # Train frames 0..3: clean + dyaw(+5 deg) + pure-dlat(+1 m, to be dropped)
    for fid in range(4):
        rows.append((fid, 0, 0, 0.0, 0.0, 1, 1))
        rows.append((fid, 0, 1, math.radians(5.0), 0.0, 1, 1))
        if fid < 2:
            rows.append((fid, 0, 2, 0.0, 1.0, 1, 1))  # pure-dlat -> must be dropped
    # Held frames 4..5: clean + dyaw(+5 deg)
    for fid in (4, 5):
        rows.append((fid, 1, 0, 0.0, 0.0, 1, 1))
        rows.append((fid, 1, 1, math.radians(5.0), 0.0, 1, 1))

    N = len(rows)
    u = torch.zeros(N, 8)
    u[:, 1] = 1.0  # STRAIGHT
    u[:, 4] = 5.0  # vx = 5 m/s
    y = torch.zeros(N, 8, 3)
    y[:, :, 0] = torch.linspace(2.0, 16.0, 8)
    y[:, :, 1] = torch.linspace(0.05, 0.4, 8)
    y[:, :, 2] = torch.linspace(0.01, 0.08, 8)

    d_raw = {
        "frame": torch.tensor([r[0] for r in rows], dtype=torch.long),
        "split": torch.tensor([r[1] for r in rows], dtype=torch.long),
        "cond": torch.tensor([r[2] for r in rows], dtype=torch.long),
        "dyaw": torch.tensor([r[3] for r in rows], dtype=torch.float32),
        "dlat": torch.tensor([r[4] for r in rows], dtype=torch.float32),
        "moving": torch.tensor([r[5] for r in rows], dtype=torch.long),
        "near": torch.tensor([r[6] for r in rows], dtype=torch.long),
        "u": u,
        "y": y,
        "tok": [str(r[0]) for r in rows],
    }

    d, drop_info = T.drop_pure_dlat_rows(d_raw)
    assert drop_info["remaining_dlat_rows"] == 0
    assert drop_info["dropped_pure_dlat_total"] == 2

    # Monkeypatch render_rows + MICRO/ACCUM for fast 2-batch CPU smoke test
    old_render = T.render_rows
    old_micro, old_accum = T.MICRO, T.ACCUM
    T.render_rows = lambda loader, d_, row_ids: [imgs[int(d_["frame"][int(i)])] for i in row_ids]
    T.MICRO, T.ACCUM = 4, 2  # 8 train rows / 4 = exactly 2 micro-batches -> 1 optimizer step
    try:
        hist, info, best = T.train(model, d, _FakeLoader(), device="cpu", epochs=1, seed=31)
    finally:
        T.render_rows = old_render
        T.MICRO, T.ACCUM = old_micro, old_accum

    assert len(hist) == 1
    assert np.isfinite(hist[0]["train_loss"])
    assert hist[0]["optimiser_steps"] == 1
    assert info["row_counts"]["dlat"] == 0
    assert not torch.equal(model.head.out.weight.detach(), init_out_w), "head weights did not update"
    td = T.trunk_diff_vs(model, ref_trunk_sd)
    assert td["bit_identical"] is True

    # Verify save_checkpoint + weights_only=True load + metadata
    ckpt_path = tmp_path / "head_CNCB63KINv1.pt"
    sha = T.save_checkpoint(
        ckpt_path,
        model,
        {"name": "head_B2v6_3.pt", "sha256": T.SOURCE_SHA256},
        {"train_zoom": 1.00, "input_zoom": 1.00},
        {"epochs": 8, "selected_epoch": 1},
    )
    assert len(sha) == 64
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ck["format"] == "visual_cncb63kin-v1"
    assert ck["arm"] == "CNCB63KINv1"
    assert ck["train_zoom"] == 1.00 and ck["input_zoom"] == 1.00
    assert ck["shrinkage"] is False and ck["distillation"] is False and ck["teacher"] is None
    assert ck["torch_version"] == str(torch.__version__)
    assert ck["n_head_params"] == 2_359_498 and ck["n_bias_params"] == 456


def test_adapter_lifecycle_and_validation(tmp_path, monkeypatch):
    """Test VisualCncb63kinAdapter setup/load/step/reset/single and bad-metadata rejection without downloading DINOv2."""
    # Patch B2.TrainableTrunk to return our tiny dummy trunk so the test runs offline in <2s
    monkeypatch.setattr(B2, "TrainableTrunk", lambda *a, **kw: _TinyDummyTrunk())
    _orig_find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: object() if name == "timm" else _orig_find(name, *a, **kw))

    trunk = _TinyDummyTrunk().eval()
    head = KIN.CNCB63KinHead().eval()
    model = KIN.VisualCncb63Kin(trunk, head, mask_accel=True).float()
    head_path = tmp_path / "head_CNCB63KINv1.pt"
    T.save_checkpoint(
        head_path,
        model,
        {"name": "head_B2v6_3.pt", "sha256": T.SOURCE_SHA256},
        {"train_zoom": 1.00, "input_zoom": 1.00},
        {"epochs": 8, "selected_epoch": 1},
    )

    monkeypatch.setenv("VISUAL_CNCB63KIN_HEAD", str(head_path))
    monkeypatch.setenv("VISUAL_SCR_CNCB_CHECK", "1")
    ad = VisualCncb63kinAdapter(registry.get("visual_cncb63kin"), tmp_path / "cache")
    res = ad.single()
    assert res["state"] == "loaded"
    assert res["poses"] == 8
    assert res["dtype"] == "fp32"
    assert res["format"] == "visual_cncb63kin-v1"
    assert res["arm"] == "CNCB63KINv1"
    assert res["train_zoom"] == 1.00 and res["input_zoom"] == 1.00
    assert res["shrinkage"] is False
    assert res["n_head_params"] == 2_359_498
    assert res["oddness_residual"] == 0.0

    # Reject wrong train_zoom
    bad_path = tmp_path / "bad_zoom.pt"
    ck_bad = torch.load(head_path, map_location="cpu", weights_only=True)
    ck_bad["train_zoom"] = 1.30
    torch.save(ck_bad, bad_path)
    monkeypatch.setenv("VISUAL_CNCB63KIN_HEAD", str(bad_path))
    with pytest.raises(RuntimeError, match="train_zoom"):
        VisualCncb63kinAdapter(registry.get("visual_cncb63kin"), tmp_path / "cache2").open()

    # Reject shrinkage=True
    bad_shrink = tmp_path / "bad_shrink.pt"
    ck_s = torch.load(head_path, map_location="cpu", weights_only=True)
    ck_s["shrinkage"] = True
    torch.save(ck_s, bad_shrink)
    monkeypatch.setenv("VISUAL_CNCB63KIN_HEAD", str(bad_shrink))
    with pytest.raises(RuntimeError, match="shrinkage"):
        VisualCncb63kinAdapter(registry.get("visual_cncb63kin"), tmp_path / "cache3").open()
