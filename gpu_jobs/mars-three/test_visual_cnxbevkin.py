"""Unit & Gate 0 tests for r35 CNX-BEV-KIN v1 (visual_cnxbevkin)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

JOB = Path(__file__).resolve().parent
K = JOB / "kaggle_b2_v6" / "kernel_cnxbevkin_v1"
for _p in (JOB, JOB / "adapters", K):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cpu_precheck_cnxbevkin_v1 as PRE  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import visual_cnxbevkin_model as CNX  # noqa: E402
from adapters.visual_cnxbevkin import VisualCnxBevKinAdapter  # noqa: E402

timm = pytest.importorskip("timm", reason="timm is needed for the ConvNeXt encoder")


def test_registry_and_adapter():
    spec = registry.get("visual_cnxbevkin")
    assert spec.adapter == "adapters.visual_cnxbevkin:VisualCnxBevKinAdapter"
    assert spec.name == "visual_cnxbevkin"
    assert VisualCnxBevKinAdapter.head_env == "VISUAL_CNXBEVKIN_HEAD"
    assert CNX.HEAD_FORMAT == "visual_cnxbevkin-v1"
    assert CNX.ARM == "CNXBEVKINv1"
    assert CNX.INPUT_ZOOM == 1.00 and CNX.TRAIN_ZOOM == 1.00
    assert CNX.ENCODER_SHA256 == "77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a"


def test_param_counts_and_local_encoder():
    enc = CNX.build_encoder(None, pretrained=False)
    head = CNX.make_head()
    assert sum(p.numel() for p in enc.parameters()) == 1_235_040
    assert sum(p.numel() for p in head.parameters()) == 869_459
    assert CNX.forbidden_modules(enc) == []
    with torch.no_grad():
        f = enc(torch.zeros(1, 3, 256, 1024))[0]
    assert tuple(f.shape) == (1, 192, 32, 128)
    x = torch.rand(1, 3, 256, 1024)
    xn = CNX.stitch_to_cnx_input(x)
    assert tuple(xn.shape) == (1, 3, 256, 1024)


def test_head_gate0_exact_zero():
    g0 = PRE.bevkin_gate0_checks(CNX.make_head())
    for k in ("params_ok", "lift_params_zero", "grid_homography_calib_only", "grads_finite_all_params",
              "bias_module_same_as_r31", "bias_code_same_as_r31", "offset_profile_same_as_scr"):
        assert g0[k] is True, k
    for k in ("coord_sym_err", "mirror_err_fp32", "cmd_neutral_err", "mask_accel_err",
              "clean_only_lcurv_zero_grad_max", "bias_straight_max", "bias_lr_odd_err", "bias_img_indep_err",
              "straight_plan_equals_nobias", "off_mirror_odd_err", "off_sym_zero_max"):
        assert g0[k] == 0.0, (k, g0[k])


def test_full_model_mirror_impulse_and_grads():
    torch.manual_seed(0)
    enc = CNX.build_encoder(None, pretrained=False)
    head = CNX.make_head()
    with torch.no_grad():
        head.curv_head.weight.normal_(0.0, 0.05)
        head.off_head.weight.normal_(0.0, 0.05)
        head.cmd_bias[-1].weight.normal_(0.0, 0.05)
    model = CNX.VisualCnxBevKin(enc, head, mask_accel=True).eval()
    eg0 = PRE.encoder_gate0_checks(model)
    assert eg0["forbidden_modules_zero"] and eg0["feature_shape_ok"]
    assert eg0["impulse_far_diff"] == 0.0 and eg0["impulse_near_diff"] > 0.0
    assert eg0["e2e_grads_finite"] and eg0["e2e_grads_nonzero"]
    g = torch.Generator().manual_seed(1)
    x01 = torch.rand(2, 3, 256, 1024, generator=g)
    x = CNX.stitch_to_cnx_input(x01)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.0, 0.2, 0.3, -0.5],
        [0.0, 0.0, 1.0, 0.0, 6.0, -0.1, -0.4, 0.2],
    ])
    with torch.no_grad():
        p = model(x, u)
        pm = model(torch.flip(x, dims=[-1]), MT.mirror_status(u))
    assert p.shape == (2, 8, 3) and torch.isfinite(p).all()
    assert float((pm - MT.mirror_plan(p)).abs().max()) == 0.0


def test_wrapper_plain_launch_ok_only():
    src = (K / "cnxbevkin_v1_gcp.py").read_text()
    assert "launch_rule_cncb63_v1.py" in src
    assert 'lap_kind = "gate-validation"' not in src
    assert "hf_hub_download" in src and CNX.ENCODER_SHA256 in src
    assert "CNX_ENCODER_WEIGHTS" in src
    assert "head_B2v6_3.pt" not in src

def test_accumulation_preserves_original_loss_and_has_no_batchnorm():
    import train_cnxbevkin_v1 as TR

    assert (TR.MICRO, TR.ACCUM) == (4, 16)
    model = CNX.VisualCnxBevKin(CNX.build_encoder(None, pretrained=False), CNX.make_head())
    assert not any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.SyncBatchNorm)) for m in model.modules())

    gen = torch.Generator().manual_seed(0)
    n = 70  # full optimizer batch plus a partial final group
    perm = torch.randperm(n, generator=gen)
    clean = torch.rand(n, generator=gen) > 0.5
    pair = torch.rand(n, generator=gen) > 0.4
    consist = torch.zeros(n, dtype=torch.bool)
    consist[perm[:8]] = True
    rows = torch.arange(n, dtype=torch.float64).pow(2) / 100.0

    def masked_mean(idx, mask):
        sel = idx[mask[idx]]
        return float(rows[sel].mean()) if len(sel) else 0.0

    old = [0.0, 0.0]
    for step0 in range(0, n, 64):
        s = step0 // 64
        old_sum = [0.0, 0.0]
        for k in range(step0, min(n, step0 + 64), 16):
            g = perm[k:min(n, step0 + 64, k + 16)]
            old_sum[0] += float(rows[g].mean()) / 4
            old_sum[1] += masked_mean(g, clean) / 4 + masked_mean(g, pair) / 4 + masked_mean(g, consist) / 4
        new_sum = [0.0, 0.0]
        for k in range(step0, min(n, step0 + 64), TR.MICRO):
            j = perm[k:k + TR.MICRO]
            w, div, _ = TR.accumulation_weights(k, perm, clean, pair, consist)
            new_sum[0] += w["all"] * float(rows[j].mean()) / div
            new_sum[1] += (w["clean"] * masked_mean(j, clean) + w["pair"] * masked_mean(j, pair)
                           + w["consist"] * masked_mean(j, consist)) / div
        for i in range(2):
            assert abs(old_sum[i] - new_sum[i]) < 1e-9, (s, old_sum, new_sum)
            old[i] += old_sum[i]
