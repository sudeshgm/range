"""Gate 0 CPU tests for CNCB63 v1 (r27_cncb_v63_clean_curve_20261231.md)."""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_cncb63_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import train_cncb63_v1 as T
import visual_scr_cncb_model as CN
import visual_scr_model as SCR

PROTO_HEAD = Path("/workspace/gpubot/scr-cncb-v1/gcp_train/extracted/train/head_CNCBv1.pt")
MARS_TOKS = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")
V63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
ST = [40, 100, 200, 350, 450, 540]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_parity_with_r27_prototype():
    assert (T.HEAD_FILE, T.HEAD_FORMAT, T.ARM) == ("head_CNCB63v1.pt", "visual_cncb63-v1", "CNCB63v1")
    assert abs(math.degrees(float(SCR.OFF_MAX)) - 12.0) < 1e-6
    head = CN.CNCBHead()
    assert sum(p.numel() for p in head.parameters()) == 1_007_468
    scr = SCR.SCRHead()
    assert sum(p.numel() for p in scr.parameters()) == 1_007_243
    if not (PROTO_HEAD.is_file() and MARS_TOKS.is_file()):
        return
    ck = torch.load(PROTO_HEAD, map_location="cpu", weights_only=True)
    head.load_state_dict(ck["state_dict"], strict=True)
    head.eval()
    toks = torch.load(MARS_TOKS, map_location="cpu")
    u = torch.zeros(1, 8)
    u[:, 1] = 1
    u[:, 4] = 4.0
    rows = {}
    odd_off = odd_kap = 0.0
    with torch.no_grad():
        for s in ST:
            for h in (-10, 0, 10):
                a, b = toks[f"audit_v66lap/renders/s{s}_lat0_h{h}.npz"]
                ds, kap, ramp, off = head.parts(a[None].float(), b[None].float(), u)
                p = SCR.plan(ds, kap, ramp, off)[0]
                ds2, kap2, ramp2, off2 = head.parts(b[None].float(), a[None].float(), MT.mirror_status(u))
                odd_off = max(odd_off, float((off + off2).abs().max()))
                odd_kap = max(odd_kap, float((kap + kap2).abs().max()))
                rows[(s, h)] = (math.degrees(float(off)), float(p[7, 1]))
    assert odd_off == 0.0
    assert odd_kap == 0.0
    clean = {s: round(rows[(s, 0)][0], 3) for s in ST}
    assert clean == {40: -5.177, 100: -5.628, 200: -2.264, 350: -7.478, 450: -3.133, 540: -8.0}
    hm = {s: round((rows[(s, -10)][1] - rows[(s, 0)][1]) / 10, 4) for s in ST}
    hp = {s: round(-(rows[(s, 10)][1] - rows[(s, 0)][1]) / 10, 4) for s in ST}
    assert hm == {40: 0.0632, 100: 0.1629, 200: 0.1812, 350: 0.0863, 450: 0.1617, 540: 0.1494}
    assert hp == {40: 0.1364, 100: 0.1541, 200: 0.1917, 350: -0.0003, 450: 0.1146, 540: 0.0397}
    assert sum(v > 0 for v in hm.values()) == 6


def test_clean_only_curve_loss():
    kap_t = torch.tensor([[0.0], [0.02], [0.2], [-0.1]])
    ramp_t = torch.zeros_like(kap_t)
    kap_p = kap_t + torch.tensor([[0.01], [0.03], [-0.04], [0.05]])
    ramp_p = torch.tensor([[0.01], [-0.02], [0.03], [0.00]])
    clean = torch.tensor([True, False, True, False])
    masked = T.clean_curve_loss(kap_p, ramp_p, kap_t, ramp_t, clean)
    only = ((kap_p[clean] - kap_t[clean]).abs() + (ramp_p[clean] - ramp_t[clean]).abs()).mean() / SCR.K_SCALE
    torch.testing.assert_close(masked, only)
    kap_p2 = kap_p.clone()
    kap_p2[~clean] += 1.0
    ramp_p2 = ramp_p.clone()
    ramp_p2[~clean] -= 1.0
    torch.testing.assert_close(masked, T.clean_curve_loss(kap_p2, ramp_p2, kap_t, ramp_t, clean))
    none = T.clean_curve_loss(kap_p, ramp_p, kap_t, ramp_t, torch.zeros(4, dtype=torch.bool))
    assert float(none) == 0.0
    # All-clean mask equals the original CNCB curve loss over the whole microbatch.
    old = _module("train_cncb_v1_ref", JOB / "kaggle_b2_v6/kernel_scr_cncb_v1/train_cncb_v1.py")
    all_clean = T.clean_curve_loss(kap_p, ramp_p, kap_t, ramp_t, torch.ones(4, dtype=torch.bool))
    ref = ((kap_p - kap_t).abs() + (ramp_p - ramp_t).abs()).mean() / SCR.K_SCALE
    torch.testing.assert_close(all_clean, ref)
    assert old.W_CURVE == T.W_CURVE
    # Offset target stays -dyaw on dyaw rows and 0 on clean rows.
    src = (KDIR / "train_cncb63_v1.py").read_text()
    assert "off_t = torch.where(dyaw != 0, -dyaw, torch.zeros_like(dyaw))[:, None]" in src
    assert "l_curve = clean_curve_loss(kap_p, ramp_p, kap_t[j], ramp_t[j], (cond[j.cpu()] == 0))" in src


def test_trunk_source_is_v63_and_selection_is_held_only():
    assert T.SOURCE_SHA256 == V63_SHA
    if V63.is_file():
        assert _sha(V63) == V63_SHA
    hist = [
        {"epoch": 1, "held_report": {"b1_loss_final": 1.0, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.10}, "held_recovery_heading_per_deg_1s": 0.50}},
        {"epoch": 2, "held_report": {"b1_loss_final": 1.4, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.40}, "held_recovery_heading_per_deg_1s": 0.40}},
        {"epoch": 3, "held_report": {"b1_loss_final": 1.2, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.50}, "held_recovery_heading_per_deg_1s": 0.45}},
    ]
    sel = T.select_epoch(hist)
    assert sel["selected_epoch"] == 3 and sel["selection_fallback"] is False
    assert sel["eligible_epochs"] == [2, 3]
    none = T.select_epoch(hist[:1])
    assert none["selected_epoch"] == 1 and none["selection_fallback"] is True
