"""Unit & Gate 0 tests for r33 V63-BEV-KIN v1 (visual_v63bevkin)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
K33 = JOB / "kaggle_b2_v6" / "kernel_v63bevkin_v1"
for _p in (JOB, JOB / "adapters", K33):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cpu_precheck_v63bevkin_v1 as PRE  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import visual_v63bevkin_model as BEVKIN  # noqa: E402
from adapters.visual_v63bevkin import VisualV63BevKinAdapter  # noqa: E402


def test_registry_and_adapter_camera_calibration():
    spec = registry.get("visual_v63bevkin")
    assert spec.adapter == "adapters.visual_v63bevkin:VisualV63BevKinAdapter"
    assert spec.name == "visual_v63bevkin"
    assert VisualV63BevKinAdapter.head_format == "visual_v63bevkin-v1"
    assert VisualV63BevKinAdapter.head_arm == "V63BEVKINv1"
    assert VisualV63BevKinAdapter.head_env == "VISUAL_V63BEVKIN_HEAD"
    assert BEVKIN.INPUT_ZOOM == 1.00
    assert BEVKIN.CALIBRATION_CONSTANTS["FX"] == 1545 / 4


def test_param_count_and_lift_zero():
    head = BEVKIN.V63BevKinHead()
    assert sum(p.numel() for p in head.parameters()) == 893_450
    assert BEVKIN.EXPECTED_HEAD_PARAMS == 893_450
    sd = head.state_dict()
    for k in ("sample_grid", "vis_mask", "bev_coords"):
        assert k not in sd
    assert head.sample_grid.shape == (1, 33, 25, 2)
    assert head.vis_mask.shape == (1, 1, 33, 25)
    assert head.bev_coords.shape == (1, 4, 11, 9)


def test_gate0_all_checks_pass_exact_zero():
    head = BEVKIN.V63BevKinHead()
    g0 = PRE.bevkin_gate0_checks(head)
    assert g0["params_ok"] is True
    assert g0["n_params"] == 893_450
    assert g0["lift_params_zero"] is True
    assert g0["grid_homography_calib_only"] is True
    assert g0["coord_sym_err"] == 0.0
    assert g0["mirror_err_fp32"] == 0.0
    assert g0["cmd_neutral_err"] == 0.0
    assert g0["mask_accel_err"] == 0.0
    assert g0["clean_only_lcurv_zero_grad_max"] == 0.0
    assert g0["clean_only_curv_source_ok"] is True
    assert g0["grads_finite_all_params"] is True


def test_load_roundtrip_and_full_model_forward():
    class _DummyTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, x):
            g = torch.nn.functional.interpolate(x, size=(18, 72), mode="bilinear", align_corners=False)
            return g.repeat(1, 128, 1, 1)

    head = BEVKIN.V63BevKinHead()
    model = BEVKIN.VisualV63BevKin(_DummyTrunk(), head, mask_accel=True).eval()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 3, 252, 1008, generator=g)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.0, 0.2, 0.3, -0.5],
        [0.0, 0.0, 1.0, 0.0, 6.0, -0.1, -0.4, 0.2],
    ])
    with torch.no_grad():
        p = model(x, u)
        pm = model(torch.flip(x, dims=[-1]), MT.mirror_status(u))
    assert p.shape == (2, 8, 3)
    assert torch.isfinite(p).all()
    assert float((pm - MT.mirror_plan(p)).abs().max()) < 1e-6


def test_wrapper_diagnostics_run_after_inputs_exist():
    src = (K33 / "v63bevkin_v1_gcp.py").read_text()
    idx_probe_dir = src.index('probe_dir = W / "eval" / "probe"')
    idx_copy = src.index('shutil.copy2(src, probe_dir / f"full_memzero.{ext}")')
    idx_kbs = src.index('kappa_by_speed_v63bevkin_v1.json')
    assert idx_probe_dir < idx_copy < idx_kbs
