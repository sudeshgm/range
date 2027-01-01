"""Unit and Gate 0 tests for r36 PPR v1 (visual_ppr1)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
K = JOB / "kaggle_b2_v6" / "kernel_ppr_v1"
for _p in (JOB, JOB / "adapters", K):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import visual_ppr1_model as PPR  # noqa: E402
from adapters.visual_ppr1 import VisualPPR1Adapter  # noqa: E402


def test_registry_and_adapter():
    spec = registry.get("visual_ppr1")
    assert spec.adapter == "adapters.visual_ppr1:VisualPPR1Adapter"
    assert VisualPPR1Adapter.head_env == "VISUAL_PPR1_HEAD"
    assert VisualPPR1Adapter.head_format == "visual_ppr1-v1"
    assert VisualPPR1Adapter.head_arm == "PPRv1"
    assert PPR.INPUT_ZOOM == 1.00 and PPR.TRAIN_ZOOM == 1.00


def test_param_count_and_seeded_queries():
    torch.manual_seed(36)
    head = PPR.PPRHead()
    assert sum(p.numel() for p in head.parameters()) == 894_676
    assert tuple(head.queries.shape) == (4, 128)
    assert float(head.score.weight.abs().max()) == 0.0
    assert float(head.score.bias.abs().max()) == 0.0


def test_proposal_mirror_and_fusion():
    torch.manual_seed(36)
    head = PPR.PPRHead().eval()
    g = torch.Generator().manual_seed(7)
    a = torch.randn(2, 384, 18, 72, generator=g)
    b = torch.randn(2, 384, 18, 72, generator=g)
    u = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 4.0, 0.2, 0.3, -0.5],
        [0.0, 0.0, 1.0, 0.0, 6.0, -0.1, -0.4, 0.2],
    ])
    with torch.no_grad():
        fused, props, w, logits = head.forward_all(a, b, u)
        fm, pm, _, _ = head.forward_all(b, a, MT.mirror_status(u))
    assert props.shape == (2, 8, 8, 3)
    assert fused.shape == (2, 8, 3)
    assert torch.isfinite(fused).all()
    target = MT.mirror_plan(props.reshape(-1, 8, 3)).reshape(props.shape)
    paired = torch.cat([target[:, 4:], target[:, :4]], dim=1)
    assert float((pm - paired).abs().max()) < 1e-5
    assert float((fm - MT.mirror_plan(fused)).abs().max()) < 1e-5
    assert torch.allclose(w.sum(1), torch.ones(2), atol=1e-6)
    assert w.dtype == torch.float32


def test_winner_ties_keep_lowest_index():
    props = torch.zeros(1, 8, 8, 3)
    y = torch.zeros(1, 8, 3)
    k = PPR.winner_index(props, y)
    assert int(k[0]) == 0


def test_wrapper_uses_normal_launch_rule_only():
    src = (K / "ppr_v1_gcp.py").read_text()
    assert "normal launch_ok" in src
    assert 'lap_kind == "gate-validation"' not in src
    assert "head_B2v6_3.pt" in src
