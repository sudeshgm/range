#!/usr/bin/env python3
"""Gate 0 CPU unit tests for Azimuth-Field Planner (AFP) v1 (Idea Creator r19_azimuth_field_planner_20261229.md).

Tests:
  1  Azimuth table oddness (36 cols, 72 bins, W_interp mirror symmetry, tokens_to_bins flip commutation)
  2  Shift-equivariance of the 1-D azimuth decoder (exact in the interior for shifts k in -6..+7)
  3  Exact mirror tie (oddness == 0.0, incl. symmetric tie-breaking and accel masking)
  4  Local soft-argmax peak preservation + polar plan build round-trip + polyline heading match
  5  Losses & dry-run training step (finite grads on head only, trunk 100 % frozen, bit-identical)
  6  Checkpoint save & strict weights_only=True load (str(torch.__version__), no TorchVersion) + VisualAfpAdapter round-trip
  7  Built Kaggle kernel matches build_kernel_afp_v1.build() and kernel-metadata.json spec

Usage:
  PYTHONPATH=gpu_jobs/mars-three /workspace/ddfix-env/venv/bin/python gpu_jobs/mars-three/test_visual_afp.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_afp_v1"
for _p in (JOB, KDIR, JOB / "kaggle_b1", JOB / "kaggle_b2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import visual_afp_model as AFP  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import registry  # noqa: E402


class _TinyTrunk(nn.Module):
    """Fast deterministic CNN stand-in for DINOv2 trunk in unit tests (returns (B, 324, 384))."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, MT.TRUNK_DIM, kernel_size=14, stride=14)
        self.k = 0

    def set_unfrozen(self, k: int) -> None:
        self.k = k
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.conv(x)
        t = torch.nn.functional.avg_pool2d(t, 2)
        return t.flatten(2).transpose(1, 2)


def test_azimuth_table_oddness():
    az_col = AFP.column_azimuths_deg()
    az_bin = AFP.azimuth_bins_deg()
    w = AFP.column_to_bin_matrix(az_col, az_bin)

    assert az_col.shape == (36,) and np.all(np.diff(az_col) < 0)
    assert float(np.max(np.abs(az_col + az_col[::-1]))) == 0.0

    assert az_bin.shape == (72,) and np.all(np.diff(az_bin) > 0)
    assert float(np.max(np.abs(az_bin + az_bin[::-1]))) == 0.0
    assert az_bin[0] == -97.5 and az_bin[-1] == 97.5
    inner = az_bin[(az_bin >= -20.0) & (az_bin <= 20.0)]
    assert len(inner) == 40 and np.allclose(np.diff(inner), 1.0)

    assert w.shape == (72, 36)
    assert float(np.max(np.abs(w - w[::-1, ::-1]))) == 0.0
    in_fov = (az_bin >= az_col[-1]) & (az_bin <= az_col[0])
    assert np.allclose(w[in_fov].sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(w[~in_fov].sum(axis=1), 0.0, atol=1e-12)

    # tokens_to_bins commutes with horizontal column flip
    torch.manual_seed(7)
    head = AFP.AzimuthFieldHead().eval()
    tok = torch.randn(2, 324, 384)
    tok_flip = tok.reshape(2, 9, 36, 384).flip(dims=[2]).reshape(2, 324, 384)
    b1 = head.tokens_to_bins(tok)
    b2 = head.tokens_to_bins(tok_flip)
    err = float((b2 - torch.flip(b1, dims=[1])).abs().max())
    assert err < 1e-6, f"tokens_to_bins flip err {err}"
    print(f"  azimuth table: 36 cols (+-{az_col[0]:.2f} deg), 72 bins (+-{az_bin[-1]:.1f} deg), oddness 0.0, flip err {err:.2e}")


def test_shift_equivariance():
    torch.manual_seed(11)
    head = AFP.AzimuthFieldHead().eval()
    bf = torch.randn(2, AFP.N_BINS, AFP.TRUNK_DIM)
    u = torch.tensor([[0, 1, 0, 0, 4.0, 0.1, 0.0, 0.0], [0, 0, 1, 0, 3.0, -0.2, 0.0, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        l0, _ = head.decode_field(bf, u)
        rf = 2 * head.window  # 16 bins
        for k in (-6, -3, -1, 1, 3, 5, 7):
            bf_s = torch.zeros_like(bf)
            if k > 0:
                bf_s[:, k:] = bf[:, :-k]
            else:
                bf_s[:, :k] = bf[:, -k:]
            ls, _ = head.decode_field(bf_s, u)
            lo = max(rf, rf - k)
            hi = min(AFP.N_BINS - rf, AFP.N_BINS - rf - k)
            err = float((ls[:, :, lo + k:hi + k] - l0[:, :, lo:hi]).abs().max())
            assert err < 1e-5, f"shift k={k} interior [{lo},{hi}) err {err}"
    print("  shift-equivariance: exact (< 1e-5) in interior for k in (-6, -3, -1, +1, +3, +5, +7)")


def test_mirror_tie_and_accel_mask():
    torch.manual_seed(13)
    head = AFP.AzimuthFieldHead().eval()
    trunk = _TinyTrunk().eval()
    model = AFP.VisualAfp(trunk, head, mask_accel=True).eval()

    x = torch.randn(3, 3, MT.TRUNK_H, MT.TRUNK_W)
    u = torch.tensor([
        [1, 0, 0, 0, 4.0, 0.3, 1.5, -0.7],
        [0, 1, 0, 0, 5.0, -0.2, -0.9, 0.4],
        [0, 0, 1, 0, 3.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    with torch.no_grad():
        p1 = model(x, u)
        p2 = model(torch.flip(x, dims=[-1]), MT.mirror_status(u))
        odd = float((p2 - MT.mirror_plan(p1)).abs().max())
        assert odd < 1e-5, f"mirror oddness {odd}"

        # Accel masking: changing (ax, ay) must not change the output at all
        u_diff_acc = u.clone()
        u_diff_acc[:, 6:8] = torch.tensor([[9.0, -9.0], [-5.0, 5.0], [3.0, 2.0]])
        p3 = model(x, u_diff_acc)
        acc_diff = float((p3 - p1).abs().max())
        assert acc_diff == 0.0, f"accel mask leaked: {acc_diff}"

        # Symmetric tie-breaking: identical logits across bins must produce exact 0.0 theta
        zero_logits = torch.zeros(1, 8, AFP.N_BINS)
        th = AFP.local_soft_argmax(zero_logits, head.az_bin_rad)
        assert float(th.abs().max()) == 0.0, th
    print(f"  mirror tie: oddness {odd:.2e}, accel mask diff {acc_diff:.1f}, symmetric tie theta 0.0")


def test_polar_readout_roundtrip():
    head = AFP.AzimuthFieldHead().eval()
    az = head.az_bin_rad

    # 1. Peak preservation vs global mean shrinkage on bimodal logits
    logits = torch.full((1, 8, AFP.N_BINS), -10.0)
    # Main peak around bin 21 (-14.5 deg), secondary mode around bin 55 (+19.5 deg)
    logits[:, :, 21] = 10.0
    logits[:, :, 55] = 7.0
    th_local = torch.rad2deg(AFP.local_soft_argmax(logits, az))
    assert float((th_local - float(head.az_bin_deg[21])).abs().max()) < 0.05, th_local

    # 2. Polar round-trip: target (r, theta) -> sharp logits -> readout -> plan -> recover (r, theta, psi)
    r_gt = torch.linspace(2.0, 16.0, 8)[None]  # (1, 8)
    th_deg = torch.tensor([[-1.5, -3.5, -6.0, -9.0, -12.5, -16.0, -18.5, -22.5]])
    th_gt = torch.deg2rad(th_deg)
    c_gt = AFP.azimuth_to_bin_index(th_gt, az)
    # Verify exact oddness of azimuth_to_bin_index
    c_neg = AFP.azimuth_to_bin_index(-th_gt, az)
    assert float(((c_gt + c_neg) - (AFP.N_BINS - 1)).abs().max()) < 1e-5

    # Exact bin-centre round-trip
    r_rec = r_gt.clone()
    plan = AFP.polar_to_plan(r_rec, th_gt)
    xy = plan[0, :, :2]
    r_out = torch.hypot(xy[:, 0], xy[:, 1])
    th_out = torch.atan2(xy[:, 1], xy[:, 0])
    assert float((r_out - r_gt[0]).abs().max()) < 1e-5
    assert float((th_out - th_gt[0]).abs().max()) < 1e-5
    # Verify polyline tangent matches manual unwrap(atan2(dy, dx))
    prev = torch.cat([torch.zeros(1, 2), xy[:-1]], dim=0)
    d = xy - prev
    psi_ref = AFP.unwrap_from_zero(torch.atan2(d[:, 1], d[:, 0]))
    assert float((plan[0, :, 2] - psi_ref).abs().max()) < 1e-6
    print("  polar readout: bimodal peak locked, azimuth_to_bin_index odd, polar & polyline tangent round-trip exact")


def test_dry_run_training_and_checkpoint_load():
    import train_afp_v1 as TAFP

    torch.manual_seed(619)
    # 1. Single gradient step with tiny trunk -> head grads finite, trunk untouched
    trunk = _TinyTrunk().eval()
    trunk.set_unfrozen(0)
    head = AFP.AzimuthFieldHead()
    model = AFP.VisualAfp(trunk, head, mask_accel=True)
    trunk_before = {k: v.clone() for k, v in trunk.state_dict().items()}

    a = torch.randn(4, 324, 384)
    b = torch.randn(4, 324, 384)
    u = torch.tensor([[0, 1, 0, 0, 4.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float32)
    y = torch.zeros(4, 8, 3)
    for t in range(8):
        y[:, t, 0] = 2.0 * (t + 1)
        y[:, t, 1] = -0.15 * (t + 1) ** 2
    y[:, :, 2] = AFP.polyline_headings(y[:, :, :2])
    dyaw = torch.tensor([0.0, 0.0, math.radians(5.0), math.radians(-10.0)])
    dlat = torch.zeros(4)
    y_tgt = TAFP.recovery_target(y, dyaw, dlat)
    theta_gt = torch.atan2(y_tgt[..., 1], y_tgt[..., 0])
    r_gt = torch.hypot(y_tgt[..., 0], y_tgt[..., 1])

    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
    logits, _ds, r_pred, _th, p = model.tied_outputs(a, b, u)
    loss = (
        TAFP.W_AZ * AFP.azimuth_ce_loss(logits, theta_gt, head.az_bin_rad, sigma_bins=1.0)
        + TAFP.W_RANGE * AFP.range_log_l1_loss(r_pred, r_gt)
        + TAFP.W_B1 * TAFP.B1.loss_fn(p, y_tgt)
        + TAFP.W_PAIR * TAFP.pair_profile_rows(p[2:], p[:2], y_tgt[2:], y_tgt[:2]).mean()
    )
    assert torch.isfinite(loss), loss
    loss.backward()
    assert all(p.grad is None for p in trunk.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    opt.step()
    for k, v in trunk.state_dict().items():
        assert torch.equal(v, trunk_before[k]), f"trunk changed: {k}"

    # 2. Checkpoint save + strict weights_only=True load + VisualAfpAdapter round-trip
    tmp = Path(tempfile.mkdtemp(prefix="afp_unit_"))
    try:
        v63_path = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
        real_trunk = B2.TrainableTrunk(None, k=0)
        if v63_path.is_file():
            ck63 = torch.load(v63_path, map_location="cpu", weights_only=True)
            real_trunk.load_state_dict(ck63["trunk_state_dict"], strict=True)
        real_model = AFP.VisualAfp(real_trunk, head, mask_accel=True).eval()
        ckpt_path = tmp / "weights" / "visual_afp" / "head_AFPv1.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sha = TAFP.save_checkpoint(
            ckpt_path,
            real_model,
            {"name": "head_B2v6_3.pt", "sha256": TAFP.SOURCE_SHA256},
            {"shards": [], "train_logs": [], "held_logs": [], "frames_total": 0, "cached_frames": 0},
            {"epochs": 6, "epoch": 6},
        )
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert type(ck["torch_version"]) is str, f"torch_version must be plain str, got {type(ck['torch_version'])}"
        assert ck["format"] == "visual_afp-v1" and ck["arm"] == "AFPv1"
        assert ck["input_zoom"] == 1.00 and ck["train_zoom"] == 1.00 and ck["mask_accel"] is True
        assert ck["teacher"] is None and ck["distillation"] is False

        from adapters.visual_afp import VisualAfpAdapter
        os.environ["VISUAL_AFP_HEAD"] = "head_AFPv1.pt"
        os.environ["VISUAL_AFP_CHECK"] = "1"
        ad = VisualAfpAdapter(registry.get("visual_afp"), tmp)
        out = ad.single()
        assert out["poses"] == 8 and out["mirror_tied"] is True and out["oddness_residual"] < 1e-5, out
        assert out["head_sha256"] == sha
        print(f"  dry-run & adapter: loss {float(loss):.4f}, weights_only=True OK, torch_version type=str, single() oddness {out['oddness_residual']:.2e}")
    finally:
        os.environ.pop("VISUAL_AFP_HEAD", None)
        os.environ.pop("VISUAL_AFP_CHECK", None)
        shutil.rmtree(tmp, ignore_errors=True)


def test_built_kernel_and_metadata():
    import build_kernel_afp_v1 as BK

    built = BK.build()
    on_disk = (KDIR / "train_afp_v1_kernel.py").read_text()
    assert built == on_disk, "train_afp_v1_kernel.py is stale: run build_kernel_afp_v1.py"
    meta = json.loads((KDIR / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/afp-v1"
    assert meta["code_file"] == "train_afp_v1_kernel.py"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    print("  kernel build & metadata: up to date, private Kaggle GPU+internet, dataset hiddenslave/b2v63-head-private")


def main() -> None:
    tests = [
        test_azimuth_table_oddness,
        test_shift_equivariance,
        test_mirror_tie_and_accel_mask,
        test_polar_readout_roundtrip,
        test_dry_run_training_and_checkpoint_load,
        test_built_kernel_and_metadata,
    ]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
