"""Gate 0 CPU tests for DEL-S v1.1 (r26_dels_dyaw_curve_exemption_20261231.md)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_dels_v1_1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import train_dels_v1_1 as D
import visual_dels_model as DELS


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_parity_with_r26_prototype_architecture():
    torch.manual_seed(0)
    model = DELS.VisualDels(pretrained=False).eval()
    assert sum(p.numel() for p in model.parameters()) == 22_298_091
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 269_931
    assert (D.HEAD_FILE, D.HEAD_FORMAT, D.ARM) == ("head_DELSv1_1.pt", "visual_dels11-v1", "DELSv1_1")
    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 3, 256, 1024, generator=g)
    u = torch.tensor(
        [[0, 0, 1, 0, 4.0, 0.1, 0, 0], [1, 0, 0, 0, 5.0, -0.2, 0, 0], [0, 1, 0, 0, 3.0, 0, 0, 0]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        p = model(x, u)
        pm = model(torch.flip(x, [-1]), MT.mirror_status(u))
    assert float((pm[..., 1] + p[..., 1]).abs().max()) == 0.0
    assert float((pm - MT.mirror_plan(p)).abs().max()) == 0.0
    old = _module("train_dels_v1_ref", JOB / "kaggle_b2_v6/kernel_dels_v1/train_dels_v1.py")
    assert D._prep_signature() == old._prep_signature()
    for name in ("EPOCHS", "FALLBACK_EPOCHS", "TRAIN_SEED", "LR_ENC", "LR_PLANNER", "WD", "HARD_CAP_MIN",
                 "W_FINAL", "W_AUX", "W_PAIR", "W_CONSIST", "W_CURVE", "SEL_KAP4_MIN", "SEL_REC1S_MIN"):
        assert getattr(D, name) == getattr(old, name), name


def test_curve_loss_zero_weighted_on_non_clean_rows():
    kap_t = torch.tensor([[0.0], [0.02], [0.2], [-0.1]])
    ramp_t = torch.zeros_like(kap_t)
    kap_p = kap_t + torch.tensor([[0.01], [0.03], [-0.04], [0.05]])
    ramp_p = torch.tensor([[0.01], [-0.02], [0.03], [0.00]])
    clean = torch.tensor([True, False, True, False])
    masked = D.weighted_curve_loss(kap_p, ramp_p, kap_t, ramp_t, clean_mask=clean)
    only = D.weighted_curve_loss(kap_p[clean], ramp_p[clean], kap_t[clean], ramp_t[clean])
    torch.testing.assert_close(masked, only)
    # Changing a non-clean prediction does not change the loss.
    kap_p2 = kap_p.clone()
    kap_p2[~clean] += 1.0
    masked2 = D.weighted_curve_loss(kap_p2, ramp_p, kap_t, ramp_t, clean_mask=clean)
    torch.testing.assert_close(masked, masked2)
    none = D.weighted_curve_loss(kap_p, ramp_p, kap_t, ramp_t, clean_mask=torch.zeros(4, dtype=torch.bool))
    assert float(none) == 0.0
    # Without a mask the r25 loss is unchanged.
    old = _module("train_dels_v1_loss", JOB / "kaggle_b2_v6/kernel_dels_v1/train_dels_v1.py")
    torch.testing.assert_close(
        D.weighted_curve_loss(kap_p, ramp_p, kap_t, ramp_t),
        old.weighted_curve_loss(kap_p, ramp_p, kap_t, ramp_t),
    )


def test_fp16_cache_matches_end_to_end_within_tolerance():
    torch.manual_seed(0)
    model = DELS.VisualDels(pretrained=False).eval()
    g = torch.Generator().manual_seed(3)
    x = torch.rand(2, 3, 256, 1024, generator=g)
    u = torch.tensor([[0, 1, 0, 0, 4.0, 0.1, 0, 0], [1, 0, 0, 0, 5.0, -0.2, 0, 0]], dtype=torch.float32)
    with torch.no_grad():
        e2e = model(x, u)
        ta = model.tokens(x)
        tb = model.tokens(torch.flip(x, dims=[-1]))
        cached = model.forward_from_tokens(ta.half().float(), tb.half().float(), u)
    rel = float((ta.half().float() - ta).norm() / ta.norm().clamp_min(1e-12))
    assert rel < 1e-3
    assert float((cached - e2e).abs().max()) < 1e-3
    assert D._token_signature.__code__ is not None
