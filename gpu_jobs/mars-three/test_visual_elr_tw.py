"""Gate 0 CPU tests for ELR-TW v1 (r24_elr_turn_weighted_curve_20261230.md)."""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_elr_tw_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import registry
import train_elr_tw_v1 as TW
import visual_elr_model as ELR
from adapters.visual_elr import VisualElrAdapter, VisualElrTwAdapter


def _labels():
    g = torch.Generator().manual_seed(24)
    ds = torch.full((6, 8), 2.5)
    kap = torch.tensor([0.0, 0.1, -0.5, 0.5, 1.7, -3.0]).deg2rad()[:, None]
    ramp = torch.tensor([0.0, 0.02, 0.1, -0.1, -0.3, 0.4]).deg2rad()[:, None]
    y = ELR.plan(ds, kap, ramp)
    return y, g


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_weights_and_normalised_loss():
    deg = torch.tensor([[0.0], [0.5], [-0.5], [1.5], [-1000.0]])
    w = TW.turn_weight(deg.deg2rad())
    expected = torch.tensor([[1.0], [2.5], [2.5], [3.25], [1 + 3 * 1000 / 1000.5]])
    torch.testing.assert_close(w, expected, atol=1e-5, rtol=1e-5)

    kt = deg[:4].deg2rad().clone().requires_grad_(True)
    rt = torch.zeros_like(kt)
    kp = torch.full_like(kt, 0.03).requires_grad_(True)
    rp = torch.full_like(kt, -0.01).requires_grad_(True)
    loss = TW.weighted_curve_loss(kp, rp, kt, rt)
    ww = expected[:4]
    ref = (ww * ((kp - kt).abs() + (rp - rt).abs())).sum() / (ww.sum() * ELR.K_SCALE)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    assert not TW.turn_weight(kt).requires_grad
    assert torch.isfinite(kp.grad).all()

    # Equal weights on straight labels reduce to the r23 mean loss.
    z = torch.zeros(3, 1)
    p = torch.tensor([[0.1], [-0.2], [0.3]])
    torch.testing.assert_close(TW.weighted_curve_loss(p, z, z, z), p.abs().mean() / ELR.K_SCALE)
    assert TW.W_CURVE == 0.5


def test_weight_and_loss_are_mirror_even():
    y, g = _labels()
    kt, rt = ELR.curve_target(y)
    ktm, rtm = ELR.curve_target(MT.mirror_plan(y))
    torch.testing.assert_close(ktm, -kt, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(TW.turn_weight(ktm), TW.turn_weight(kt), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(TW.turn_weight(-kt), TW.turn_weight(kt), atol=0, rtol=0)
    kp = kt + torch.randn(kt.shape, generator=g) * 0.01
    rp = rt + torch.randn(rt.shape, generator=g) * 0.01
    a = TW.weighted_curve_loss(kp, rp, kt, rt)
    b = TW.weighted_curve_loss(-kp, -rp, ktm, rtm)
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_parity_with_r24_prototype_and_elr_v1():
    y, g = _labels()
    kt, rt = ELR.curve_target(y)
    kp = kt + torch.randn(kt.shape, generator=g) * 0.01
    rp = rt + torch.randn(rt.shape, generator=g) * 0.01

    proto = Path(os.environ.get("ELR_R24_PROTO", "/workspace/idea_creator/research/range_iter/audit_r23/r24_proto.py"))
    if proto.is_file():
        # The prototype is a script; execute only its weighting function definition.
        tree = ast.parse(proto.read_text())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "turn_weight"]
        ns = {"torch": torch, "K0": 0.5, "W_MAX": 4.0}
        exec(compile(ast.Module(body=fn, type_ignores=[]), str(proto), "exec"), ns)
        pw = ns["turn_weight"](kt[:, 0])
    else:
        kd = np.abs(np.degrees(kt[:, 0].numpy()))
        pw = torch.tensor(1.0 + 3.0 * kd / (kd + 0.5), dtype=torch.float32)
    torch.testing.assert_close(TW.turn_weight(kt)[:, 0], pw, atol=0, rtol=0)
    per_row = (kp[:, 0] - kt[:, 0]).abs() + (rp[:, 0] - rt[:, 0]).abs()
    torch.testing.assert_close(TW.weighted_curve_loss(kp, rp, kt, rt),
                               (pw * per_row).sum() / pw.sum() / ELR.K_SCALE)

    # Same architecture as ELR v1: identical initial weights and output plans.
    old = _module("train_elr_v1_reference", JOB / "kaggle_b2_v6/kernel_elr_v1/train_elr_v1.py")
    m1 = ELR.VisualElr(pretrained=False).eval()
    assert sum(p.numel() for p in m1.parameters()) == 1_473_899
    assert TW._prep_signature() == old._prep_signature()
    for name in ("EPOCHS", "FALLBACK_EPOCHS", "TRAIN_SEED", "LR_ENC", "LR_PLANNER", "WD", "HARD_CAP_MIN",
                 "W_FINAL", "W_AUX", "W_PAIR", "W_CONSIST", "W_CURVE"):
        assert getattr(TW, name) == getattr(old, name), name
    assert TW.HARD_CAP_MIN == 120.0


def _h(e, b1, kap, rec, turn=None):
    return {"epoch": e, "held_report": {
        "b1_loss_final": b1,
        "curvature_gain": {"median_abs_kap4_pred_over_gt": kap},
        "held_recovery_heading_per_deg_1s": rec,
        "turn_frame_kap4": {"ratio_of_medians": turn},
    }}


def test_held_only_selection_and_fallback():
    # Recorded ELR v1 held metrics from the r24 spec.
    rows = [(1.2463, 0.0837, 0.3966), (1.2832, 0.1431, 0.3246), (1.3628, 0.1782, 0.3210),
            (1.3383, 0.3005, 0.3727), (1.2987, 0.3035, 0.3699), (1.3005, 0.3198, 0.3689)]
    hist = [_h(i + 1, *r) for i, r in enumerate(rows)]
    s = TW.select_epoch(hist)
    assert s["eligible_epochs"] == [4, 5, 6]
    assert s["selected_epoch"] == 5 and s["selection_fallback"] is False

    # Inclusive boundaries; diagnostic turn ratio never affects selection.
    s = TW.select_epoch([_h(1, 0.1, 0.2999, 0.9), _h(2, 0.2, 0.9, 0.3499),
                         _h(3, 1.0, 0.30, 0.35, turn=0.0), _h(4, 1.1, 0.8, 0.8, turn=1.0)])
    assert s["eligible_epochs"] == [3, 4]
    assert s["selected_epoch"] == 3 and not s["selection_fallback"]

    s = TW.select_epoch([_h(1, 1.3, 0.1, 0.5), _h(2, 1.1, None, 0.5), _h(3, 1.2, 0.4, None),
                         _h(4, 1.25, float("nan"), 0.4)])
    assert s["eligible_epochs"] == []
    assert s["selected_epoch"] == 2 and s["selection_fallback"] is True


def test_turn_frame_diagnostic():
    y, _ = _labels()
    half = y.clone()
    half[..., 2] *= 0.5
    r = TW.turn_frame_ratio(half, y)
    ky = TW.kap4_deg_per_m(y).abs()
    m = ky >= 0.5
    assert r["n"] == int(m.sum()) > 0
    assert r["diagnostic_only"] is True
    assert r["ratio_of_medians"] == pytest.approx(0.5, abs=1e-5)
    assert TW.turn_frame_ratio(y[:1], y[:1])["ratio_of_medians"] is None


def _save_head(path, fmt, arm):
    torch.manual_seed(0)
    m = ELR.VisualElr(pretrained=False)
    torch.save({"format": fmt, "arm": arm, "symmetric": True, "input_zoom": 1.0, "train_zoom": 1.0,
                "mask_accel": True, "teacher": None, "distillation": False,
                "torch_version": str(torch.__version__), "state_dict": m.state_dict()}, path)
    return m


def test_separate_rover_and_head_formats(tmp_path, monkeypatch):
    assert (TW.HEAD_FILE, TW.HEAD_FORMAT, TW.ARM) == ("head_ELRTWv1.pt", "visual_elr_tw-v1", "ELRTWv1")
    new = tmp_path / TW.HEAD_FILE
    old = tmp_path / "head_ELRv1.pt"
    _save_head(new, "visual_elr_tw-v1", "ELRTWv1")
    _save_head(old, "visual_elr-v1", "ELRv1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    monkeypatch.setenv("VISUAL_ELR_TW_HEAD", str(new))
    a = VisualElrTwAdapter(registry.get("visual_elr_tw"), tmp_path)
    a.open()
    assert a.info["format"] == "visual_elr_tw-v1" and a.info["arm"] == "ELRTWv1"

    monkeypatch.setenv("VISUAL_ELR_TW_HEAD", str(old))
    with pytest.raises(RuntimeError):
        VisualElrTwAdapter(registry.get("visual_elr_tw"), tmp_path).open()
    monkeypatch.setenv("VISUAL_ELR_HEAD", str(new))
    with pytest.raises(RuntimeError):
        VisualElrAdapter(registry.get("visual_elr"), tmp_path).open()
    monkeypatch.setenv("VISUAL_ELR_HEAD", str(old))
    b = VisualElrAdapter(registry.get("visual_elr"), tmp_path)
    b.open()
    assert b.info["format"] == "visual_elr-v1"


@pytest.mark.parametrize("kernel,rover,fmt,arm", [
    ("elr_tw_v1", "visual_elr_tw", "visual_elr_tw-v1", "ELRTWv1"),
    ("elr_v1", "visual_elr", "visual_elr-v1", "ELRv1"),
])
def test_precheck_stays_on_cpu_fp32_on_cuda_vm(tmp_path, monkeypatch, kernel, rover, fmt, arm):
    pc = _module("precheck_" + kernel, JOB / "kaggle_b2_v6" / ("kernel_" + kernel) / ("cpu_precheck_" + kernel + ".py"))
    head = tmp_path / "head.pt"
    _save_head(head, fmt, arm)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    orig = VisualElrAdapter.load

    def load_as_cuda_vm(self):
        orig(self)
        self.device = "cuda"  # state of an adapter opened on a CUDA VM

    monkeypatch.setattr(VisualElrAdapter, "load", load_as_cuda_vm)
    monkeypatch.setenv("VISUAL_ELR_TW_HEAD", "")
    monkeypatch.setenv("VISUAL_ELR_HEAD", "")
    ad = pc.open_adapter(head, tmp_path / "root")
    assert ad.device == "cpu"
    assert pc.oddness_fp32(ad) == 0.0

    # Build the camera stitch dimensions used by the adapter.
    from adapters import ltf as LTF
    arr = np.full((LTF.CAM_H, LTF.CAM_W, 3), 100, np.uint8)
    fr = {"cam_l0": arr[:, :272], "cam_f0": arr[:, 272:752], "cam_r0": arr[:, 752:]}
    p = pc.plan(ad, fr, 4.0)
    q = pc.plan(ad, fr, 4.0, use_bias=False)
    assert p.shape == (8, 3) and q.shape == (8, 3)
    assert next(ad.model.parameters()).dtype == torch.float32


def test_launch_rule_unchanged(tmp_path):
    import json
    lr = _module("launch_tw", KDIR / "launch_rule_elr_tw_v1.py")
    old = _module("launch_old", JOB / "kaggle_b2_v6/kernel_elr_v1/launch_rule_elr_v1.py")
    g, p = tmp_path / "g.json", tmp_path / "p.json"
    p.write_text(json.dumps({"verdict": "PASS"}))
    for required, kill, n, pre in ((True, False, 5, "PASS"), (False, False, 6, "PASS"),
                                   (True, True, 7, "PASS"), (True, False, 4, "PASS"), (True, False, 7, "FAIL")):
        gates = {k: {"pass": required if k == "g5_right" else True} for k in ("g4_straight", "g5_right", "g7_kink")}
        g.write_text(json.dumps({"any_kill": kill, "n_pass": n, "gates": gates}))
        p.write_text(json.dumps({"verdict": pre}))
        a = lr.evaluate_launch(g, p)
        assert a["launch_ok"] == old.evaluate_launch(g, p)["launch_ok"]
        assert a["launch_ok"] == (required and not kill and n >= 5 and pre == "PASS")
