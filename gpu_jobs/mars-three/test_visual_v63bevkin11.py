"""Unit & Gate 0 tests for r33b V63-BEV-KIN v1.1 (visual_v63bevkin11)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
K = JOB / "kaggle_b2_v6" / "kernel_v63bevkin_v1_1"
for _p in (JOB, JOB / "adapters", K):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cpu_precheck_v63bevkin_v1_1 as PRE  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import visual_v63bevkin_model as R33  # noqa: E402
import visual_v63bevkin11_model as BEVKIN  # noqa: E402
from adapters.visual_v63bevkin11 import VisualV63BevKin11Adapter  # noqa: E402


def test_registry_and_adapter():
    spec = registry.get("visual_v63bevkin11")
    assert spec.adapter == "adapters.visual_v63bevkin11:VisualV63BevKin11Adapter"
    assert spec.name == "visual_v63bevkin11"
    assert VisualV63BevKin11Adapter.head_env == "VISUAL_V63BEVKIN11_HEAD"
    assert VisualV63BevKin11Adapter.head_format == "visual_v63bevkin-v1.1"
    assert VisualV63BevKin11Adapter.head_arm == "V63BEVKINv1_1"
    assert BEVKIN.INPUT_ZOOM == 1.00 and BEVKIN.TRAIN_ZOOM == 1.00


def test_param_count():
    head = BEVKIN.V63BevKin11Head()
    assert sum(p.numel() for p in head.parameters()) == 894_035
    assert sum(p.numel() for p in head.cmd_bias.parameters()) == 456
    assert sum(p.numel() for p in head.off_head.parameters()) == 129
    for k in ("sample_grid", "vis_mask", "bev_coords"):
        assert k not in head.state_dict()


def test_gate0_all_checks_exact_zero():
    g0 = PRE.bevkin_gate0_checks(BEVKIN.V63BevKin11Head())
    for k in ("params_ok", "lift_params_zero", "grid_homography_calib_only", "grads_finite_all_params",
              "bias_module_same_as_r31", "bias_code_same_as_r31", "offset_profile_same_as_scr"):
        assert g0[k] is True, k
    for k in ("coord_sym_err", "mirror_err_fp32", "cmd_neutral_err", "mask_accel_err",
              "clean_only_lcurv_zero_grad_max", "bias_straight_max", "bias_lr_odd_err", "bias_img_indep_err",
              "straight_plan_equals_nobias", "off_mirror_odd_err", "off_sym_zero_max"):
        assert g0[k] == 0.0, (k, g0[k])
    assert g0["bias_probe_absmax"] > 0.0 and g0["off_probe_absmax"] > 0.0


def test_reduces_to_r33_when_offset_and_bias_zero_and_full_model_mirror():
    class _DummyTrunk(torch.nn.Module):
        def forward(self, x):
            g = torch.nn.functional.interpolate(x, size=(18, 72), mode="bilinear", align_corners=False)
            return g.repeat(1, 128, 1, 1)

    torch.manual_seed(3)
    head = BEVKIN.V63BevKin11Head().eval()
    with torch.no_grad():
        head.curv_head.weight.normal_(0.0, 0.1)
        head.off_head.weight.normal_(0.0, 0.1)
    r33 = R33.V63BevKinHead().eval()
    r33.load_state_dict({k: v for k, v in head.state_dict().items() if k in r33.state_dict()}, strict=True)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 3, 252, 1008, generator=g)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.0, 0.2, 0.3, -0.5],
        [0.0, 0.0, 1.0, 0.0, 6.0, -0.1, -0.4, 0.2],
    ])
    model = BEVKIN.VisualV63BevKin11(_DummyTrunk(), head, mask_accel=True).eval()
    base = R33.VisualV63BevKin(_DummyTrunk(), r33, mask_accel=True).eval()
    with torch.no_grad():
        ds, kap, ramp, off, db = head.parts(model.tokens(x), model.tokens(torch.flip(x, dims=[-1])), u)
        assert float(db.abs().max()) == 0.0  # zero-init bias
        assert float((BEVKIN.unicycle_plan(ds, kap, ramp) - base(x, u)).abs().max()) == 0.0
        assert float(off.abs().max()) > 0.0
        p = model(x, u)
        pm = model(torch.flip(x, dims=[-1]), MT.mirror_status(u))
    assert p.shape == (2, 8, 3) and torch.isfinite(p).all()
    assert float((pm - MT.mirror_plan(p)).abs().max()) == 0.0


def test_wrapper_gate_validation_rule_and_diagnostic_order():
    src = (K / "v63bevkin_v1_1_gcp.py").read_text()
    assert "launch_rule_cncb63_v1.py" in src
    assert 'lap_kind = "gate-validation"' in src and "ratio <= 1.60" in src
    idx_probe_dir = src.index('probe_dir = W / "eval" / "probe"')
    idx_copy = src.index('shutil.copy2(src, probe_dir / f"full_memzero.{ext}")')
    idx_kbs = src.index("kappa_by_speed_v63bevkin_v1_1.json")
    assert idx_probe_dir < idx_copy < idx_kbs
