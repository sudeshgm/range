#!/usr/bin/env python3
"""Gate 0 unit tests for Azimuth-Field Planner (AFP) v1.1 (r19b_azimuth_field_planner_v1_1_20261229.md).

Run:
  PYTHONPATH=/workspace/rcb25-afp/gpu_jobs/mars-three:/workspace/range-plans/setup-v2/overlay \
      /workspace/ddfix-env/venv/bin/python /workspace/rcb25-afp/gpu_jobs/mars-three/test_visual_afp.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "adapters"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import visual_afp_model as AFP


class TinyTrunk(nn.Module):
    """Exact-mirror-equivariant dummy trunk matching v6.3 DINOv2 (B,3,126,504) -> (B,324,384) token layout."""

    def __init__(self, c: int = 384):
        super().__init__()
        self.proj = nn.Conv2d(3, c, kernel_size=14, stride=14, bias=True)
        with torch.no_grad():
            w = self.proj.weight
            self.proj.weight.copy_(0.5 * (w + torch.flip(w, dims=[-1])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (126, 504):
            x = F.interpolate(x, size=(126, 504), mode='bilinear', align_corners=False)
        f = self.proj(x)  # (B, 384, 9, 36)
        return f.flatten(2).transpose(1, 2)


def _make_model() -> AFP.VisualAfp:
    torch.manual_seed(19)
    head = AFP.AzimuthFieldHead(c_in=384, d=256, nhead=4, dim_ff=512, layers=2)
    return AFP.VisualAfp(TinyTrunk(384), head, mask_accel=True)


def test_azimuth_table_and_interp():
    az = AFP.azimuth_bins_deg()
    assert az.shape == (AFP.N_BINS,) == (140,), az.shape
    assert abs(float(az[0]) - (-69.5)) < 1e-6 and abs(float(az[-1]) - 69.5) < 1e-6
    diffs = np.diff(az)
    assert float(np.max(np.abs(diffs - 1.0))) < 1e-6, "bins must be uniform 1 deg"
    assert float(np.max(np.abs(az + az[::-1]))) < 1e-6, "bins must be odd"

    cols = AFP.column_azimuths_deg()
    assert cols.shape == (36,)
    assert float(np.max(np.abs(cols + cols[::-1]))) < 1e-6
    assert float(np.min(az)) > float(np.min(cols)) and float(np.max(az)) < float(np.max(cols))

    W = AFP.column_to_bin_matrix(cols, az)
    assert W.shape == (140, 36)
    row_sums = W.sum(axis=-1)
    assert float(np.max(np.abs(row_sums - 1.0))) < 1e-6, f"row sums not 1: {row_sums.min()}..{row_sums.max()}"
    assert float(np.max(np.abs(W - W[::-1, ::-1]))) < 1e-6, "W_interp not mirror symmetric"
    print("PASS test_azimuth_table_and_interp (140 uniform 1 deg bins, row_sums=1, W sym=0)")


def test_mirror_tie_after_nonzero_cmd_prior():
    m = _make_model().eval()
    # Explicitly populate cmd_prior with random nonzero weights and biases
    torch.manual_seed(99)
    with torch.no_grad():
        m.head.cmd_prior.weight.normal_(0.0, 0.25)
        m.head.cmd_prior.bias.normal_(0.0, 0.25)
    assert float(m.head.cmd_prior.weight.detach().abs().max()) > 0.1
    assert float(m.head.cmd_prior.bias.detach().abs().max()) > 0.1

    rng = np.random.default_rng(19)
    max_plan = 0.0
    max_logits = 0.0
    max_r = 0.0
    max_th = 0.0
    for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]):
        x = torch.from_numpy(rng.standard_normal((2, 3, 126, 504)).astype(np.float32))
        u = torch.tensor([cmd + [4.0, 0.3, 0.2, -0.5], cmd + [6.5, -0.4, -0.1, 0.7]], dtype=torch.float32)
        with torch.no_grad():
            a1, b1 = m.tokens(x)
            a2, b2 = m.tokens(torch.flip(x, dims=[-1]))
            l1, _ds1, r1, th1, p1 = m.tied_outputs(a1, b1, u)
            l2, _ds2, r2, th2, p2 = m.tied_outputs(a2, b2, MT.mirror_status(u))
            fp1 = m(x, u)
            fp2 = m(torch.flip(x, dims=[-1]), MT.mirror_status(u))
        max_plan = max(max_plan, float((fp2 - MT.mirror_plan(fp1)).abs().max()), float((p2 - MT.mirror_plan(p1)).abs().max()))
        max_logits = max(max_logits, float((l2 - torch.flip(l1, dims=[-1])).abs().max()))
        max_r = max(max_r, float((r2 - r1).abs().max()))
        max_th = max(max_th, float((th2 + th1).abs().max()))
    assert max_plan <= 1e-6, f"plan mirror error {max_plan}"
    assert max_logits <= 1e-6, f"logits mirror error {max_logits}"
    assert max_r <= 1e-6, f"r mirror error {max_r}"
    assert max_th <= 1e-6, f"theta mirror error {max_th}"
    print(f"PASS test_mirror_tie_after_nonzero_cmd_prior (plan={max_plan:.2e}, logits={max_logits:.2e}, r={max_r:.2e}, th={max_th:.2e})")


def test_interior_shift_equivariance():
    m = _make_model().eval()
    # With zero-init cmd_prior, rolling an interior feature pulse by delta bins shifts interior logits identically
    # (and rolling an interior logit peak by delta bins shifts both local_soft_argmax and coupled_readout by delta * 1 deg)
    torch.manual_seed(7)
    hd = m.head
    N, D = AFP.N_BINS, AFP.TRUNK_DIM
    idx = torch.arange(N, dtype=torch.float32)
    u = torch.tensor([[0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]])
    r = torch.linspace(2.0, 16.0, AFP.N_POSE).unsqueeze(0)

    base_pulse = torch.exp(-0.5 * ((idx - 70.0) / 2.5) ** 2).view(1, N, 1)
    h0 = base_pulse * torch.randn(1, 1, D)
    # Interior logit peak centered at bin 70 (+0.5 deg) for readout shift check
    peak_logits = (-0.5 * ((idx - 70.0) / 2.0) ** 2 * 10.0).view(1, 1, N).expand(1, AFP.N_POSE, N).clone()

    with torch.no_grad():
        l0, _ = hd.decode_field(h0, u)
        th0_pk, th0_cpl, _ = AFP.coupled_readout(peak_logits, r, hd.az_bin_rad)

        max_logit_err = 0.0
        max_readout_err_deg = 0.0
        for delta in (-15, -7, 7, 15):
            ld, _ = hd.decode_field(torch.roll(h0, shifts=delta, dims=1), u)
            l0_roll = torch.roll(l0, shifts=delta, dims=-1)
            max_logit_err = max(max_logit_err, float((ld[..., 30:110] - l0_roll[..., 30:110]).abs().max()))

            thd_pk, thd_cpl, _ = AFP.coupled_readout(torch.roll(peak_logits, shifts=delta, dims=-1), r, hd.az_bin_rad)
            expected_deg = float(delta) * 1.0
            got_pk_deg = math.degrees(float((thd_pk - th0_pk).mean()))
            got_cpl_deg = math.degrees(float((thd_cpl - th0_cpl).mean()))
            max_readout_err_deg = max(max_readout_err_deg, abs(got_pk_deg - expected_deg), abs(got_cpl_deg - expected_deg))
    assert max_logit_err < 1e-5, f"interior logit shift error {max_logit_err:.3e}"
    assert max_readout_err_deg < 1e-3, f"interior readout shift error {max_readout_err_deg:.4f} deg"
    print(f"PASS test_interior_shift_equivariance (interior_logit_err={max_logit_err:.2e}, readout_err={max_readout_err_deg:.2e} deg)")


def test_coupled_readout_and_ideal_logits():
    az_rad = torch.deg2rad(torch.from_numpy(AFP.azimuth_bins_deg()))
    torch.manual_seed(11)
    logits = torch.randn(4, 8, AFP.N_BINS, requires_grad=True)
    r = (torch.linspace(1.5, 16.0, 8).unsqueeze(0).repeat(4, 1) + 0.2 * torch.rand(4, 8)).detach().requires_grad_(True)
    _th_pk, th, plan = AFP.coupled_readout(logits, r, az_rad)
    assert plan.shape == (4, 8, 3) and th.shape == (4, 8)
    assert torch.isfinite(plan).all()

    # Mirror exactness of coupled_readout
    _thpkm, _thm, plan_m = AFP.coupled_readout(torch.flip(logits.detach(), dims=[-1]), r.detach(), az_rad)
    err_m = float((plan_m - MT.mirror_plan(plan.detach())).abs().max())
    assert err_m <= 1e-6, f"coupled readout mirror err {err_m}"

    # Finite non-zero gradients to both logits and r
    loss = plan.pow(2).mean()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and float(logits.grad.abs().max()) > 1e-6
    assert r.grad is not None and torch.isfinite(r.grad).all() and float(r.grad.abs().max()) > 1e-6

    # Ideal logits centered on a curved ground-truth trajectory reproduce oracle_readout_plan
    t = torch.arange(1, 9, dtype=torch.float32) * 0.5
    s_arc = 5.0 * t
    kappa = 0.03
    psi = kappa * s_arc
    x_gt = torch.sin(psi) / kappa
    y_gt = (1.0 - torch.cos(psi)) / kappa
    plan_gt = torch.stack([x_gt, y_gt, psi], dim=-1).unsqueeze(0)  # (1, 8, 3)
    r_gt = torch.hypot(x_gt, y_gt).unsqueeze(0)
    th_gt = torch.atan2(y_gt, x_gt).unsqueeze(0)

    sigma = math.radians(1.0)
    ideal_logits = -0.5 * ((az_rad.view(1, 1, -1) - th_gt.unsqueeze(-1)) / sigma) ** 2
    _thpk_id, _th_id, plan_id = AFP.coupled_readout(ideal_logits, r_gt, az_rad)
    oracle_plan = AFP.oracle_readout_plan(plan_gt, az_rad)
    diff_vs_oracle = float((plan_id - oracle_plan).abs().max())
    assert diff_vs_oracle < 0.02, f"ideal logits vs oracle_readout_plan diff {diff_vs_oracle}"

    # Check readout_jump_deg
    j_smooth = AFP.readout_jump_deg(plan_id)
    jagged = plan_id.clone()
    jagged[:, 3, 1] += 1.5
    j_jagged = AFP.readout_jump_deg(jagged)
    assert abs(j_smooth["median_deg"] - math.degrees(0.03 * 2.5)) < 0.5 and j_jagged["p95_deg"] > 10.0
    print(f"PASS test_coupled_readout_and_ideal_logits (mirror={err_m:.2e}, vs_oracle={diff_vs_oracle:.4f}, jump_smooth={j_smooth['median_deg']:.2f} deg)")


def test_command_prior_toy_batch():
    """Verify cmd_prior alone resolves LEFT vs RIGHT on a spatially uniform field while preserving exact mirror tie."""
    m = _make_model()
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.head.cmd_prior.parameters():
        p.requires_grad_(True)

    opt = torch.optim.Adam(m.head.cmd_prior.parameters(), lr=3e-2)
    x_uni = torch.zeros(2, 3, 126, 504)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0],  # LEFT
        [0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0],  # RIGHT
    ])
    az_tgt = torch.tensor([math.radians(20.0), math.radians(-20.0)]).view(2, 1).expand(2, 8)
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        a, b = m.tokens(x_uni)
        logits, _ds, _r, _th, _plan = m.tied_outputs(a, b, u)
        loss = AFP.azimuth_ce_loss(logits, az_tgt, m.head.az_bin_rad, sigma_bins=1.0)
        loss.backward()
        opt.step()

    m.eval()
    with torch.no_grad():
        a, b = m.tokens(x_uni)
        _l, _ds, _r, th, plan = m.tied_outputs(a, b, u)
        th_left = math.degrees(float(th[0].mean()))
        th_right = math.degrees(float(th[1].mean()))
        am, bm = m.tokens(torch.flip(x_uni, dims=[-1]))
        _lm, _dsm, _rm, _thm, plan_m = m.tied_outputs(am, bm, MT.mirror_status(u))
        err_m = float((plan_m - MT.mirror_plan(plan)).abs().max())
    assert th_left > 10.0 and th_right < -10.0, f"cmd_prior failed to separate LEFT/RIGHT: {th_left:.2f}, {th_right:.2f}"
    assert err_m <= 1e-6, f"mirror err after cmd_prior training: {err_m}"
    print(f"PASS test_command_prior_toy_batch (LEFT={th_left:+.2f} deg, RIGHT={th_right:+.2f} deg, mirror={err_m:.2e})")


def test_dry_run_step_weights_only_and_adapter():
    m = _make_model()
    for p in m.trunk.parameters():
        p.requires_grad_(False)
    trunk_before = {k: v.detach().clone() for k, v in m.trunk.state_dict().items()}

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
    torch.manual_seed(3)
    x = torch.randn(4, 3, 126, 504)
    u = torch.tensor([
        [0, 1, 0, 0, 5.0, 0.1, 0.0, 0.0],
        [1, 0, 0, 0, 4.0, -0.2, 0.1, 0.1],
        [0, 0, 1, 0, 6.0, 0.0, -0.1, -0.2],
        [0, 1, 0, 0, 3.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float32)
    t = torch.arange(1, 9, dtype=torch.float32) * 0.5
    y = torch.stack([4.5 * t, 0.08 * t * t, 0.03 * t], dim=-1).unsqueeze(0).repeat(4, 1, 1)

    a, b = m.tokens(x)
    logits, _ds, r_pred, _th, plan = m.tied_outputs(a, b, u)
    r_gt = torch.hypot(y[..., 0], y[..., 1])
    th_gt = torch.atan2(y[..., 1], y[..., 0])
    loss = (
        AFP.azimuth_ce_loss(logits, th_gt, m.head.az_bin_rad, sigma_bins=1.0)
        + 0.3 * AFP.range_log_l1_loss(r_pred, r_gt)
        + 0.25 * F.smooth_l1_loss(plan[..., :2], y[..., :2])
        + 0.5 * F.smooth_l1_loss(plan[..., 2], y[..., 2])
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in m.trunk.parameters()), "frozen trunk got grad"
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for p in m.head.parameters())
    opt.step()
    for k, v in m.trunk.state_dict().items():
        assert torch.equal(v, trunk_before[k]), f"frozen trunk changed: {k}"

    # Save and load with weights_only=True using str(torch.__version__)
    tmp = Path(tempfile.mkdtemp(prefix="afp_v11_test_"))
    try:
        ckpt_path = tmp / "head_AFPv1_1.pt"
        torch.save({
            "format": "visual_afp-v1.1",
            "arm": "AFPv1.1",
            "symmetric": True,
            "teacher": None,
            "distillation": False,
            "train_zoom": 1.00,
            "input_zoom": 1.00,
            "mask_accel": True,
            "epochs": 6,
            "torch_version": str(torch.__version__),
            "head_cfg": dict(c_in=384, d=256, nhead=4, dim_ff=512, layers=2),
            "trunk_state_dict": m.trunk.state_dict(),
            "state_dict": m.head.state_dict(),
        }, ckpt_path)
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert loaded["format"] == "visual_afp-v1.1"
        assert isinstance(loaded["torch_version"], str)

        from adapters.visual_afp import VisualAfpAdapter
        import registry
        wdir = tmp / "weights" / "visual_afp"
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_path, wdir / "head_AFPv1_1.pt")
        os.environ["VISUAL_AFP_HEAD"] = "head_AFPv1_1.pt"

        import visual_b2_model as B2
        orig_build = B2.TrainableTrunk
        try:
            B2.TrainableTrunk = lambda *a, **kw: TinyTrunk(384)
            ad = VisualAfpAdapter(registry.get("visual_afp"), tmp)
            ad.open()
            assert abs(ad.input_zoom - 1.00) < 1e-9
            fr = {"cam_l0": np.zeros((256, 272, 3), dtype=np.uint8), "cam_f0": np.zeros((256, 480, 3), dtype=np.uint8), "cam_r0": np.zeros((256, 272, 3), dtype=np.uint8)}
            ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
            pl, ex, pr = ad.step([fr], ego)
            arr = np.asarray(pl.trajectory[0], dtype=np.float32)
            assert arr.shape == (8, 3) and np.isfinite(arr).all()
            assert ad.info["arm"] == "AFPv1.1" and ad.info["format"] == "visual_afp-v1.1"
            s_out = ad.single()
            assert s_out is not None
            assert ad.info["dtype"] == ("fp16 trunk + fp32/fp64 head" if ad.device == "cuda" else "fp32/fp64")
        finally:
            B2.TrainableTrunk = orig_build
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS test_dry_run_step_weights_only_and_adapter")


def test_built_kernel_consistency():
    kdir = JOB / "kaggle_b2_v6" / "kernel_afp_v1_1"
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("/afp-v1-1"), meta["id"]
    assert meta["code_file"] == "train_afp_v1_1_kernel.py"
    assert "hiddenslave/b2v63-head-private" in meta["dataset_sources"]
    ksrc = (kdir / "train_afp_v1_1_kernel.py").read_text()
    assert "visual_afp-v1.1" in ksrc and "AFPv1.1" in ksrc and "held_oracle_report" in ksrc
    assert "cmd_prior" in ksrc and "coupled_readout" in ksrc
    print("PASS test_built_kernel_consistency")


def main() -> int:
    test_azimuth_table_and_interp()
    test_mirror_tie_after_nonzero_cmd_prior()
    test_interior_shift_equivariance()
    test_coupled_readout_and_ideal_logits()
    test_command_prior_toy_batch()
    test_dry_run_step_weights_only_and_adapter()
    test_built_kernel_consistency()
    print("ALL GATE 0 TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
