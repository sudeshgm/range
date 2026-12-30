"""Gate 0 CPU tests for DEL-S v1 (r25_dino_ego_lift_spatial_readout_20261231.md)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_dels_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import registry
import train_dels_v1 as D
import visual_dels_model as DELS
import visual_elr_model as ELR
from adapters.visual_elr import VisualDelsAdapter, VisualElrTwAdapter

WEIGHTS = Path(os.environ.get(
    "DELS_TIMM_WEIGHTS",
    "/workspace/d1_scratch/trunk.safetensors",
))
PROTO = Path("/workspace/idea_creator/research/range_iter/audit_r25/r25_proto.py")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _proto_cls():
    src = PROTO.read_text()
    cut = src.index("m = DinoLift().eval()")
    ns = {}
    exec(compile(src[:cut], str(PROTO), "exec"), ns)
    return ns["DinoLift"]


def _inputs():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 3, 256, 1024, generator=g)
    u = torch.tensor(
        [[0, 0, 1, 0, 4.0, 0.1, 0, 0], [1, 0, 0, 0, 5.0, -0.2, 0, 0], [0, 1, 0, 0, 3.0, 0, 0, 0]],
        dtype=torch.float32,
    )
    return x, u


@pytest.mark.skipif(not WEIGHTS.is_file() or not PROTO.is_file(), reason="public DINOv2 weights or r25 prototype missing")
def test_parity_with_r25_prototype():
    DinoLift = _proto_cls()
    torch.manual_seed(0)
    proto = DinoLift().eval()
    torch.manual_seed(0)
    model = DELS.VisualDels(pretrained=True, pretrained_file=str(WEIGHTS)).eval()
    assert sum(p.numel() for p in model.parameters()) == 22_298_091
    assert sum(p.numel() for p in model.vit.parameters()) == 22_028_160
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 269_931
    assert all(not p.requires_grad for p in model.vit.parameters())
    sd_p, sd_m = proto.state_dict(), model.state_dict()
    assert list(sd_p) == list(sd_m)
    assert max(float((sd_p[k] - sd_m[k]).abs().max()) for k in sd_p) == 0.0
    x, u = _inputs()
    with torch.no_grad():
        pp = proto(x, u)[0]
        pm = model(x, u)
        pm_m = model(torch.flip(x, [-1]), MT.mirror_status(u))
        tok = model.tokens(x)
    assert list(tok.shape) == [3, 384, 18, 72]
    assert float((pp - pm).abs().max()) == 0.0
    assert float((pm_m - MT.mirror_plan(pm)).abs().max()) == 0.0
    outs = []
    with torch.no_grad():
        for c in range(3):
            uc = u.clone()
            uc[:, :4] = 0
            uc[:, c] = 1
            outs.append(model(x, uc))
    assert float(max((outs[i] - outs[j]).abs().max() for i in range(3) for j in range(3))) == 0.0


def test_token_cache_matches_end_to_end():
    torch.manual_seed(0)
    model = DELS.VisualDels(pretrained=False).eval()
    x, u = _inputs()
    with torch.no_grad():
        e2e = model(x, u)
        ta = model.tokens(x)
        tb = model.tokens(torch.flip(x, dims=[-1]))
        cached = model.forward_from_tokens(ta, tb, u)
        cached_saved = model.forward_from_tokens(ta.cpu().float(), tb.cpu().float(), u)
    assert float((cached - e2e).abs().max()) == 0.0
    assert float((cached_saved - e2e).abs().max()) == 0.0


def test_turn_weighted_loss_and_selection():
    deg = torch.tensor([[0.0], [0.5], [-0.5], [1.5]])
    w = D.turn_weight(deg.deg2rad())
    expected = torch.tensor([[1.0], [2.5], [2.5], [3.25]])
    torch.testing.assert_close(w, expected, atol=1e-5, rtol=1e-5)
    kt = deg.deg2rad()
    kp = torch.full_like(kt, 0.03)
    z = torch.zeros_like(kt)
    ref = (expected * ((kp - kt).abs() + z)).sum() / (expected.sum() * ELR.K_SCALE)
    torch.testing.assert_close(D.weighted_curve_loss(kp, z, kt, z), ref)
    assert D.W_CURVE == 0.5
    assert D.HARD_CAP_MIN == 120.0
    assert D.EPOCHS == 6 and D.FALLBACK_EPOCHS == 4 and D.TIMING_STEPS == 50

    def h(e, b1, kap, rec):
        return {"epoch": e, "held_report": {
            "b1_loss_final": b1,
            "curvature_gain": {"median_abs_kap4_pred_over_gt": kap},
            "held_recovery_heading_per_deg_1s": rec,
            "turn_frame_kap4": {"ratio_of_medians": 0.2},
        }}

    s = D.select_epoch([h(1, 0.1, 0.2999, 0.9), h(2, 0.2, 0.9, 0.3499), h(3, 1.0, 0.30, 0.35), h(4, 1.1, 0.8, 0.8)])
    assert s["eligible_epochs"] == [3, 4] and s["selected_epoch"] == 3 and s["selection_fallback"] is False
    s = D.select_epoch([h(1, 1.3, 0.1, 0.5), h(2, 1.1, 0.2, 0.5)])
    assert s["eligible_epochs"] == [] and s["selected_epoch"] == 2 and s["selection_fallback"] is True
    em = D.epoch_metrics(2, h(2, 1.1, 0.2, 0.5)["held_report"])
    assert em["held_lat_slope"] is None
    assert "no lateral offsets" in em["held_lat_slope_note"]


def test_prep_signature_matches_elr_v1():
    old = _module("train_elr_v1_sig", JOB / "kaggle_b2_v6/kernel_elr_v1/train_elr_v1.py")
    assert D._prep_signature() == old._prep_signature()
    assert D.PREP_FORMAT == "visual_elr-prep-v1"
    assert (D.HEAD_FILE, D.HEAD_FORMAT, D.ARM) == ("head_DELSv1.pt", "visual_dels-v1", "DELSv1")


def test_adapter_rejects_other_heads(tmp_path, monkeypatch):
    torch.manual_seed(0)
    m = DELS.VisualDels(pretrained=False)
    head = tmp_path / "head_DELSv1.pt"
    torch.save({
        "format": "visual_dels-v1", "arm": "DELSv1", "symmetric": True, "input_zoom": 1.0, "train_zoom": 1.0,
        "mask_accel": True, "teacher": None, "distillation": False, "encoder_model": DELS.ENCODER_MODEL,
        "torch_version": str(torch.__version__), "state_dict": m.state_dict(),
    }, head)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("VISUAL_DELS_HEAD", str(head))
    ad = VisualDelsAdapter(registry.get("visual_dels"), tmp_path)
    ad.open()
    assert ad.info["format"] == "visual_dels-v1" and ad.info["arm"] == "DELSv1"
    assert ad.info["param_count"] == 22_298_091
    bad = tmp_path / "bad.pt"
    torch.save({
        "format": "visual_elr_tw-v1", "arm": "ELRTWv1", "symmetric": True, "input_zoom": 1.0,
        "mask_accel": True, "teacher": None, "distillation": False, "state_dict": {},
    }, bad)
    monkeypatch.setenv("VISUAL_DELS_HEAD", str(bad))
    with pytest.raises(RuntimeError):
        VisualDelsAdapter(registry.get("visual_dels"), tmp_path).open()


def test_precheck_cpu_fp32(tmp_path, monkeypatch):
    pc = _module("precheck_dels", KDIR / "cpu_precheck_dels_v1.py")
    torch.manual_seed(0)
    m = DELS.VisualDels(pretrained=False)
    head = tmp_path / "head.pt"
    torch.save({
        "format": "visual_dels-v1", "arm": "DELSv1", "symmetric": True, "input_zoom": 1.0, "train_zoom": 1.0,
        "mask_accel": True, "teacher": None, "distillation": False, "encoder_model": DELS.ENCODER_MODEL,
        "torch_version": str(torch.__version__), "state_dict": m.state_dict(),
    }, head)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ad = pc.open_adapter(head, tmp_path / "root")
    assert ad.device == "cpu"
    assert pc.oddness_fp32(ad) == 0.0
    assert next(ad.model.parameters()).dtype == torch.float32


def test_launch_rule_unchanged(tmp_path):
    lr = _module("launch_dels", KDIR / "launch_rule_dels_v1.py")
    old = _module("launch_tw", JOB / "kaggle_b2_v6/kernel_elr_tw_v1/launch_rule_elr_tw_v1.py")
    g, p = tmp_path / "g.json", tmp_path / "p.json"
    for required, kill, n, pre in ((True, False, 5, "PASS"), (False, False, 6, "PASS"),
                                   (True, True, 7, "PASS"), (True, False, 4, "PASS"), (True, False, 7, "FAIL")):
        gates = {k: {"pass": required if k == "g5_right" else True} for k in ("g4_straight", "g5_right", "g7_kink")}
        g.write_text(json.dumps({"any_kill": kill, "n_pass": n, "gates": gates}))
        p.write_text(json.dumps({"verdict": pre}))
        a = lr.evaluate_launch(g, p)
        assert a["launch_ok"] == old.evaluate_launch(g, p)["launch_ok"]
        assert a["launch_ok"] == (required and not kill and n >= 5 and pre == "PASS")
