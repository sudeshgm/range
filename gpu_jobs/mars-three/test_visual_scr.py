#!/usr/bin/env python3
"""Gate 0 CPU unit tests for Split Curve-Recovery Planner (SCR) v1 (r21_split_curve_recovery_planner_v1_20261229.md)."""
from __future__ import annotations

import importlib.util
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

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "adapters", HERE / "kaggle_b2", HERE / "kaggle_b1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import registry  # noqa: E402
import train_b1 as B1  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_scr_model as SCR  # noqa: E402
from adapters.visual_scr import VisualScrAdapter  # noqa: E402

PROTO_PATH = Path("/workspace/idea_creator/research/range_iter/audit_pcr/scp_proto.py")
PCR_HELD = Path("/workspace/gpubot/pcr-v1/train/kout/held_preds.npz")
MARS_TOKS_PATH = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")
KDIR = HERE / "kaggle_b2_v6" / "kernel_scr_v1"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _toy():
    a = torch.randn(3, 324, 384)
    b = torch.randn(3, 324, 384)
    u = torch.tensor([
        [1, 0, 0, 0, 4.0, 0.2, 0.3, -0.4],
        [0, 1, 0, 0, 5.0, -0.1, -0.2, 0.1],
        [0, 0, 1, 0, 6.0, 0.0, 0.5, 0.5],
    ], dtype=torch.float32)
    return a, b, u


def test_prototype_parity_and_init():
    torch.manual_seed(0)
    head = SCR.SCRHead().eval()
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 1_007_243, f"expected 1,007,243 params, got {n_params}"
    assert abs(float(torch.nn.functional.softplus(head.ds.bias.detach()).mean()) - 3.0) < 1e-5
    for layer in (head.curv, head.off):
        assert float(layer.weight.abs().max()) == 0.0 and float(layer.bias.abs().max()) == 0.0
    assert PROTO_PATH.is_file(), PROTO_PATH
    proto = _load_mod("scp_proto_ref", PROTO_PATH)
    torch.manual_seed(7)
    pm = proto.SCPHead().eval()
    for layer in (pm.curv, pm.off):
        nn.init.normal_(layer.weight, std=0.05)
        nn.init.normal_(layer.bias, std=0.01)
    head.load_state_dict(pm.state_dict(), strict=True)
    a, b, u = _toy()
    ours = head.combine(a, b, u)
    ref = pm.combine(a, b, u)
    err = float((ours - ref).abs().max())
    assert err < 1e-5, err
    for x, z in zip(head.parts(a, b, u), pm.parts(a, b, u)):
        assert float((x - z).abs().max()) < 1e-5
    ds = torch.full((3, 8), 2.5)
    kap = torch.tensor([[0.01], [-0.015], [0.0]])
    ramp = torch.tensor([[-0.02], [0.005], [0.0]])
    off = torch.tensor([[0.1], [-0.05], [0.0]])
    assert float((SCR.plan(ds, kap, ramp, off) - proto.plan(ds, kap, ramp, off)).abs().max()) < 1e-6
    y = SCR.plan(ds, kap, ramp, torch.zeros_like(off))
    k1, r1 = SCR.curve_target(y)
    k2, r2 = proto.curve_target(y)
    assert float((k1 - k2).abs().max()) < 1e-7 and float((r1 - r2).abs().max()) < 1e-7
    print(f"PASS: test_prototype_parity_and_init (params {n_params}, plan err {err:.2e})")


def test_fit_check_pcr_held():
    if not PCR_HELD.is_file():
        print("SKIP: test_fit_check_pcr_held (PCR held_preds.npz not found)")
        return
    rv = _load_mod("rv_scr", Path("/workspace/idea_creator/research/range_iter/audit_v611/recovery_v611.py"))
    Dd = np.load(PCR_HELD)
    y = torch.tensor(Dd["y"]).float()
    U = torch.tensor(Dd["u"]).float()
    ds = B2.plan_step_lengths(y)
    k, r = SCR.curve_target(y)
    f = SCR.plan(ds, k, r, torch.zeros_like(k))
    fit = float((f[..., :2] - y[..., :2]).norm(dim=-1).mean())
    ns = (U[:, 1] == 1) & (y[:, 7, 1].abs() < 0.5) & (y[:, 7, 2].abs() < 0.05)
    dy = torch.full((int(ns.sum()),), math.radians(10))
    t = rv.recovery_target(y[ns], dy, torch.zeros_like(dy))
    g = SCR.plan(ds[ns], k[ns], r[ns], -dy[:, None])
    rec = float((g[..., :2] - t[..., :2]).norm(dim=-1).mean())
    herr = math.degrees(float((g[..., 2] - t[..., 2]).abs().mean()))
    print(f"fit check (n={len(y)}): curve fit {fit:.4f} m; 10 deg recovery fit {rec:.4f} m, heading err {herr:.3f} deg")
    assert len(y) == 1059
    assert abs(fit - 0.061) < 0.003 and abs(rec - 0.036) < 0.003 and abs(herr - 0.05) < 0.01
    print("PASS: test_fit_check_pcr_held")


def test_oddness_and_grads():
    torch.manual_seed(42)
    head = SCR.SCRHead().eval()
    for layer in (head.curv, head.off):
        nn.init.normal_(layer.weight, std=0.05)
        nn.init.normal_(layer.bias, std=0.02)
    a, b, u = _toy()
    p1 = head.combine(a, b, u)
    p2 = head.combine(b, a, MT.mirror_status(u))
    odd = float((MT.mirror_plan(p1) - p2).abs().max())
    assert odd <= 1e-6, odd
    parts1 = head.parts(a, b, u)
    parts2 = head.parts(b, a, MT.mirror_status(u))
    for x, z in zip(parts1[1:], parts2[1:]):
        assert float((x + z).abs().max()) <= 1e-6
    assert float(parts1[3].abs().max()) > 0
    if MARS_TOKS_PATH.is_file():
        T = torch.load(MARS_TOKS_PATH, map_location="cpu", weights_only=False)
        ma, mb = [t[None].float() for t in T["audit_v71/mars/s350_lat0.npz"]]
        mu = torch.tensor([[0, 0, 1, 0, 4.0, 0.1, 0.0, 0.0]])
        o = float((MT.mirror_plan(head.combine(ma, mb, mu)) - head.combine(mb, ma, MT.mirror_status(mu))).abs().max())
        assert o <= 1e-6, o
    head.train()
    p = head.combine(a, b, u)
    y = torch.randn_like(p)
    y[..., 0] = y[..., 0].abs() + 1.0
    _, kap, ramp, off = head.parts(a, b, u)
    loss = B1.loss_fn(p, y) + 0.5 * B2.kinematic_aux_loss(p, y) + kap.abs().mean() + ramp.abs().mean() + off.abs().mean()
    loss.backward()
    missing = [n for n, q in head.named_parameters() if q.grad is None]
    nonfin = [n for n, q in head.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
    assert not missing, missing
    assert not nonfin, nonfin
    print(f"PASS: test_oddness_and_grads (odd {odd:.2e})")


def test_split_targets_and_v611_parity():
    v611 = _load_mod("train_v611_ref_scr", HERE / "kaggle_b2_v6" / "kernel_v611" / "train_v611.py")
    ts = _load_mod("train_scr_v1_ref", KDIR / "train_scr_v1.py")
    fids = list(range(1, 201))
    u = torch.zeros((len(fids), 8), dtype=torch.float32)
    u[:, 1] = 1.0
    u[:, 4] = torch.linspace(0.5, 12.0, len(fids))
    for ep in (1, 2, 8):
        for sd in (611, 621):
            for f in fids[:25]:
                assert ts.vx_draw_v6(f, ep, sd) == v611.vx_draw_v6(f, ep, sd)
            u1, m1 = ts.vx_jitter_v6(u, fids, ep, sd)
            u2, m2 = v611.vx_jitter_v6(u, fids, ep, sd)
            assert torch.equal(u1, u2) and m1 == m2
    torch.manual_seed(11)
    y = torch.randn(16, 8, 3)
    y[..., 0] = torch.linspace(1.0, 20.0, 8)[None] + 0.1 * y[..., 0].abs()
    dyaw = torch.tensor([0.0, math.radians(-10), math.radians(-5), math.radians(5), math.radians(10)] * 3 + [0.0])
    dlat = torch.zeros(16)
    assert torch.equal(ts.recovery_target(y, dyaw, dlat), v611.recovery_target(y, dyaw, dlat))
    q = [torch.randn(12, 8, 3) for _ in range(4)]
    assert torch.equal(ts.pair_profile_rows(*q), v611.pair_profile_rows(*q))
    plans = {0: torch.randn(10, 8, 3), 1: torch.randn(10, 8, 3), 2: torch.randn(10, 8, 3)}
    assert torch.equal(ts.consistency_straight_loss_y8(plans), v611.consistency_straight_loss_y8(plans))
    for f in (1, 17, 99):
        assert ts.frame_aug(f, 3, 621) == v611.frame_aug(f, 3, 621)

    assert (ts.W_FINAL, ts.W_AUX, ts.W_PAIR, ts.W_CONSIST, ts.W_CURVE, ts.W_OFF) == (1.0, 0.5, 1.0, 1.0, 0.5, 0.5)
    _src = Path(ts.__file__).read_text()
    assert "l_curve = ((kap_p" in _src and "l_off = (off_p" in _src  # 0.5 weight applied once
    assert not hasattr(ts, "W_STAGE")
    assert abs(ts.OFF_NORM - math.radians(10.0)) < 1e-12
    assert ts.CONSIST_MARGIN_Y == 0.25
    assert ts.LR_HEAD == 2e-4 and ts.WD_HEAD == 0.05
    assert ts.EPOCHS == 8 and ts.TRAIN_SEED == 621 and ts.HARD_CAP_MIN == 120.0
    assert ts.MICRO == 16 and ts.ACCUM == 4
    assert ts.ZOOM == 1.00 and ts.DEPLOY_ZOOM == 1.00
    assert ts.VX_ZERO_P == 0.05 and ts.VX_JITTER_P == 0.35 and ts.VX_KEEP_P == 0.60

    # split targets: dyaw rows take the clean partner's label; a dyaw row without partner uses its own logged label
    torch.manual_seed(5)
    frames = torch.tensor([10, 10, 11, 12, 12, 13])
    cond = torch.tensor([0, 1, 1, 0, 1, 0])
    dy = torch.tensor([0.0, math.radians(10), math.radians(-5), 0.0, math.radians(-10), 0.0])
    yy = torch.randn(6, 8, 3)
    yy[..., 0] = torch.linspace(1.0, 18.0, 8)[None]
    yy[1] = yy[0] + 0.3  # pretend the dyaw row stored something else: partner label must win
    yy[4] = yy[3]
    d = {"y": yy, "dyaw": dy, "cond": cond, "frame": frames, "dlat": torch.zeros(6)}
    ids = torch.arange(6)
    pair = ts.partner_of(d, ids)
    kap, ramp, off, info = ts.split_targets(d, ids, pair)
    src = yy.clone()
    src[1] = yy[0]
    ek, er = SCR.curve_target(src)
    assert torch.equal(kap, ek) and torch.equal(ramp, er)
    rk, _ = SCR.curve_target(ts.recovery_target(yy, dy, torch.zeros(6)))
    assert not torch.allclose(kap[1], rk[1]), "dyaw curve target must not come from the recovery target"
    assert torch.equal(off[:, 0], torch.where(dy != 0, -dy, torch.zeros_like(dy)))
    assert info["dyaw_rows_without_clean_partner_used_own_logged_label"] == 1
    k11, _ = SCR.curve_target(yy[2:3])
    assert torch.equal(kap[2:3], k11)
    print("PASS: test_split_targets_and_v611_parity")


def test_adapter_weights_only_and_single():
    tmp = Path(tempfile.mkdtemp(prefix="scr_adapter_test_"))
    try:
        torch.manual_seed(3)
        head = SCR.SCRHead()
        for layer in (head.curv, head.off):
            nn.init.normal_(layer.weight, std=0.02)
        trunk = B2.TrainableTrunk(None, k=0)
        ck = {
            "format": SCR.HEAD_FORMAT, "arm": SCR.ARM, "symmetric": True,
            "input_zoom": 1.00, "train_zoom": 1.00, "mask_accel": True,
            "torch_version": str(torch.__version__),
            "state_dict": head.state_dict(), "trunk_state_dict": trunk.state_dict(),
            "trunk": {"sha256": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081", "unfrozen": "none"},
            "teacher": None, "distillation": False,
        }
        wdir = tmp / "weights" / "visual_scr"
        wdir.mkdir(parents=True, exist_ok=True)
        hp = wdir / "head_SCRv1.pt"
        torch.save(ck, hp)
        assert isinstance(torch.load(hp, map_location="cpu", weights_only=True)["torch_version"], str)
        prev = {k: os.environ.get(k) for k in ("VISUAL_SCR_HEAD", "VISUAL_SCR_CHECK")}
        os.environ["VISUAL_SCR_HEAD"] = hp.name
        os.environ["VISUAL_SCR_CHECK"] = "1"
        try:
            out = VisualScrAdapter(registry.get("visual_scr"), tmp).single()
            assert out["state"] == "loaded" and out["poses"] == 8 and out["mirror_tied"] is True
            assert out["oddness_residual"] <= 1e-5, out["oddness_residual"]
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: test_adapter_weights_only_and_single")


def test_launch_rule_all_branches():
    lr = _load_mod("launch_rule_scr_v1_test", KDIR / "launch_rule_scr_v1.py")
    tmp = Path(tempfile.mkdtemp(prefix="scr_launch_test_"))
    try:
        def _run(pre_v, any_kill, n_pass, g4, g5, g7):
            gp, pp = tmp / "g.json", tmp / "p.json"
            gp.write_text(json.dumps({
                "n_rows": 324, "n_pass": n_pass, "any_kill": any_kill, "failed_gates": [],
                "gates": {"g4_straight": {"pass": g4}, "g5_right": {"pass": g5}, "g7_kink": {"pass": g7}},
            }))
            pp.write_text(json.dumps({"verdict": pre_v, "failed_checks": [] if pre_v == "PASS" else ["x"]}))
            return lr.evaluate_launch(gp, pp)["launch_ok"]

        assert _run("PASS", False, 5, True, True, True) is True
        assert _run("PASS", False, 7, True, True, True) is True
        assert _run("FAIL", False, 7, True, True, True) is False
        assert _run("PASS", True, 6, True, True, True) is False
        assert _run("PASS", False, 4, True, True, True) is False
        assert _run("PASS", False, 6, False, True, True) is False
        assert _run("PASS", False, 6, True, False, True) is False
        assert _run("PASS", False, 6, True, True, False) is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: test_launch_rule_all_branches")


def test_built_kernel_consistency():
    bk = _load_mod("build_kernel_scr_v1_test", KDIR / "build_kernel_scr_v1.py")
    assert bk.build() == (KDIR / "train_scr_v1_kernel.py").read_text(), "stale kernel; rebuild"
    meta = json.loads((KDIR / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/scr-v1" and meta["code_file"] == "train_scr_v1_kernel.py"
    assert meta["is_private"] == "true" and meta["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    print("PASS: test_built_kernel_consistency")


if __name__ == "__main__":
    test_prototype_parity_and_init()
    test_fit_check_pcr_held()
    test_oddness_and_grads()
    test_split_targets_and_v611_parity()
    test_adapter_weights_only_and_single()
    test_launch_rule_all_branches()
    test_built_kernel_consistency()
    print("ALL SCR v1 GATE 0 TESTS PASSED")
