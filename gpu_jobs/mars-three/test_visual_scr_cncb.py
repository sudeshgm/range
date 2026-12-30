#!/usr/bin/env python3
"""Gate 0 CPU unit tests for SCR-CNCB v1 (r22_scr_command_neutral_bias_20261230.md)."""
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
import visual_scr_cncb_model as CNCB  # noqa: E402
import visual_scr_model as SCRV1  # noqa: E402
from adapters.visual_scr_cncb import VisualScrCncbAdapter  # noqa: E402

PROTO_PATH = Path("/workspace/idea_creator/research/range_iter/audit_pcr/cncb_proto.py")
PCR_HELD = Path("/workspace/gpubot/scr-v1/train/kout/held_preds.npz")
MARS_TOKS_PATH = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")
KDIR = HERE / "kaggle_b2_v6" / "kernel_scr_cncb_v1"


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
    head = CNCB.CNCBHead().eval()
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 1_007_468, f"expected 1,007,243 params, got {n_params}"
    assert abs(float(torch.nn.functional.softplus(head.ds.bias.detach()).mean()) - 3.0) < 1e-5
    for layer in (head.curv, head.off):
        assert float(layer.weight.abs().max()) == 0.0 and float(layer.bias.abs().max()) == 0.0
    assert PROTO_PATH.is_file(), PROTO_PATH
    proto = _load_mod("cncb_proto_ref", PROTO_PATH)
    torch.manual_seed(7)
    pm = proto.CNCBHead().eval()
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
    assert float((CNCB.plan(ds, kap, ramp, off) - proto.SCR.plan(ds, kap, ramp, off)).abs().max()) < 1e-6
    y = CNCB.plan(ds, kap, ramp, torch.zeros_like(off))
    k1, r1 = CNCB.curve_target(y)
    k2, r2 = proto.SCR.curve_target(y)
    assert float((k1 - k2).abs().max()) < 1e-7 and float((r1 - r2).abs().max()) < 1e-7
    print(f"PASS: test_prototype_parity_and_init (params {n_params}, plan err {err:.2e})")


def test_fit_check_scr_held():
    if not PCR_HELD.is_file():
        print("SKIP: test_fit_check_pcr_held (PCR held_preds.npz not found)")
        return
    rv = _load_mod("rv_scr", Path("/workspace/idea_creator/research/range_iter/audit_v611/recovery_v611.py"))
    Dd = np.load(PCR_HELD)
    y = torch.tensor(Dd["y"]).float()
    U = torch.tensor(Dd["u"]).float()
    ds = B2.plan_step_lengths(y)
    k, r = CNCB.curve_target(y)
    f = CNCB.plan(ds, k, r, torch.zeros_like(k))
    fit = float((f[..., :2] - y[..., :2]).norm(dim=-1).mean())
    ns = (U[:, 1] == 1) & (y[:, 7, 1].abs() < 0.5) & (y[:, 7, 2].abs() < 0.05)
    dy = torch.full((int(ns.sum()),), math.radians(10))
    t = rv.recovery_target(y[ns], dy, torch.zeros_like(dy))
    g = CNCB.plan(ds[ns], k[ns], r[ns], -dy[:, None])
    rec = float((g[..., :2] - t[..., :2]).norm(dim=-1).mean())
    herr = math.degrees(float((g[..., 2] - t[..., 2]).abs().mean()))
    print(f"fit check (n={len(y)}): curve fit {fit:.4f} m; 10 deg recovery fit {rec:.4f} m, heading err {herr:.3f} deg")
    assert len(y) == 1059
    assert abs(fit - 0.061) < 0.003 and abs(rec - 0.036) < 0.003 and abs(herr - 0.05) < 0.01
    print("PASS: test_fit_check_scr_held")


def test_oddness_and_grads():
    torch.manual_seed(42)
    head = CNCB.CNCBHead().eval()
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
    ts = _load_mod("train_cncb_v1_ref", KDIR / "train_cncb_v1.py")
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
    assert ts.EPOCHS == 8 and ts.TRAIN_SEED == 622 and ts.HARD_CAP_MIN == 120.0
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
    ek, er = CNCB.curve_target(src)
    assert torch.equal(kap, ek) and torch.equal(ramp, er)
    rk, _ = CNCB.curve_target(ts.recovery_target(yy, dy, torch.zeros(6)))
    assert not torch.allclose(kap[1], rk[1]), "dyaw curve target must not come from the recovery target"
    assert torch.equal(off[:, 0], torch.where(dy != 0, -dy, torch.zeros_like(dy)))
    assert info["dyaw_rows_without_clean_partner_used_own_logged_label"] == 1
    k11, _ = CNCB.curve_target(yy[2:3])
    assert torch.equal(kap[2:3], k11)
    print("PASS: test_split_targets_and_v611_parity")


def test_adapter_weights_only_and_single():
    tmp = Path(tempfile.mkdtemp(prefix="scr_adapter_test_"))
    try:
        torch.manual_seed(3)
        head = CNCB.CNCBHead()
        for layer in (head.curv, head.off):
            nn.init.normal_(layer.weight, std=0.02)
        trunk = B2.TrainableTrunk(None, k=0)
        ck = {
            "format": CNCB.HEAD_FORMAT, "arm": CNCB.ARM, "symmetric": True,
            "input_zoom": 1.00, "train_zoom": 1.00, "mask_accel": True,
            "torch_version": str(torch.__version__),
            "state_dict": head.state_dict(), "trunk_state_dict": trunk.state_dict(),
            "trunk": {"sha256": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081", "unfrozen": "none"},
            "teacher": None, "distillation": False,
        }
        wdir = tmp / "weights" / "visual_scr_cncb"
        wdir.mkdir(parents=True, exist_ok=True)
        hp = wdir / "head_CNCBv1.pt"
        torch.save(ck, hp)
        assert isinstance(torch.load(hp, map_location="cpu", weights_only=True)["torch_version"], str)
        prev = {k: os.environ.get(k) for k in ("VISUAL_SCR_CNCB_HEAD", "VISUAL_SCR_CNCB_CHECK")}
        os.environ["VISUAL_SCR_CNCB_HEAD"] = hp.name
        os.environ["VISUAL_SCR_CNCB_CHECK"] = "1"
        try:
            out = VisualScrCncbAdapter(registry.get("visual_scr_cncb"), tmp).single()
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
    lr = _load_mod("launch_rule_cncb_v1_test", KDIR / "launch_rule_cncb_v1.py")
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
    bk = _load_mod("build_kernel_scr_cncb_v1_test", KDIR / "build_kernel_cncb_v1.py")
    assert bk.build() == (KDIR / "train_cncb_v1_kernel.py").read_text(), "stale kernel; rebuild"
    meta = json.loads((KDIR / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/scr-cncb-v1" and meta["code_file"] == "train_cncb_v1_kernel.py"
    assert meta["is_private"] == "true" and meta["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    print("PASS: test_built_kernel_consistency")


KEYS = [f"audit_v71/mars/s{s}_lat0.npz" for s in (40, 100, 200, 350, 450, 540)]


def _stations():
    T = torch.load(MARS_TOKS_PATH, map_location="cpu", weights_only=False)
    A = torch.stack([T[k][0] for k in KEYS]).float()
    Bm = torch.stack([T[k][1] for k in KEYS]).float()
    return A, Bm


def _U(c, v=4.0, vy=0.0, n=6):
    u = torch.zeros(n, 8)
    u[:, c] = 1
    u[:, 4] = v
    u[:, 5] = vy
    return u


def _odd(h, a, b, u):
    p = h.combine(a, b, u)
    q = h.combine(b, a, MT.mirror_status(u))
    return float((p * torch.tensor([1.0, -1.0, -1.0]) - q).abs().max())


def test_cncb_prototype_checks():
    """Reproduce audit_pcr/cncb_proto.py on the six lat0 cached Mars stations."""
    assert MARS_TOKS_PATH.is_file(), MARS_TOKS_PATH
    proto = _load_mod("cncb_proto_checks", PROTO_PATH)
    torch.manual_seed(0)
    base = proto.SCR.SCRHead().eval()
    ref = proto.CNCBHead().eval()
    ref.load_state_dict(base.state_dict(), strict=False)
    for m in (base, ref):
        nn.init.normal_(m.curv.weight, std=0.05)
        nn.init.normal_(m.off.weight, std=0.05)
    ours = CNCB.CNCBHead().eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    n_scr = sum(x.numel() for x in base.parameters())
    n_cncb = sum(x.numel() for x in ours.parameters())
    added = sum(x.numel() for x in ours.cmd_bias.parameters())
    assert (n_scr, n_cncb, added) == (1_007_243, 1_007_468, 225), (n_scr, n_cncb, added)
    assert float(ours.cmd_bias[-1].weight.abs().max()) == 0.0 and float(ours.cmd_bias[-1].bias.abs().max()) == 0.0
    A, Bm = _stations()
    with torch.no_grad():
        odd0 = _odd(ours, A, Bm, _U(2, vy=0.3))
        pS, pR, pL = (ours.combine(A, Bm, _U(c)) for c in (1, 2, 0))
        dRS = float((pR - pS).abs().max())
        dLS = float((pL - pS).abs().max())
        err = max(float((ours.combine(A, Bm, _U(c, vy=0.2)) - ref.combine(A, Bm, _U(c, vy=0.2))).abs().max()) for c in (0, 1, 2))
        # command-neutral visual path: ds, ramp, off identical across commands
        parts = [ours.parts(A, Bm, _U(c)) for c in (0, 1, 2)]
        neutral = max(float((parts[c][i] - parts[1][i]).abs().max()) for c in (0, 2) for i in (0, 2, 3))
    assert odd0 == 0.0 and dRS == 0.0 and dLS == 0.0, (odd0, dRS, dLS)
    assert err < 1e-6, err
    assert neutral == 0.0, neutral

    g = torch.Generator().manual_seed(123)
    w_rand = torch.randn(ref.cmd_bias[-1].weight.shape, generator=g) * 0.5
    b_rand = torch.randn(ref.cmd_bias[-1].bias.shape, generator=g) * 0.5
    for h in (ref, ours):
        with torch.no_grad():
            h.cmd_bias[-1].weight.copy_(w_rand)
            h.cmd_bias[-1].bias.copy_(b_rand)
    with torch.no_grad():
        oddR = _odd(ours, A, Bm, _U(2, vy=0.3))
        oddL = _odd(ours, A, Bm, _U(0, vy=-0.2))
        dkap = (ours.parts(A, Bm, _U(2))[1] - ours.parts(A, Bm, _U(1))[1]).squeeze(1)
        spread = float(dkap.max() - dkap.min())
        y = ours.combine(A, Bm, _U(2))[:, 7, 1] - ours.combine(A, Bm, _U(1))[:, 7, 1]
        bias_v = {v: float(ours.bias(_U(2, v))[0]) * 1000 for v in (2.0, 4.0, 6.0)}
        err2 = float((ours.combine(A, Bm, _U(2, vy=0.3)) - ref.combine(A, Bm, _U(2, vy=0.3))).abs().max())
        # odd bias: b(LEFT) = -b(RIGHT), b(STRAIGHT) = 0
        bL, bR, bSt = (float(ours.bias(_U(c))[0]) for c in (0, 2, 1))
    assert oddR == 0.0 and oddL == 0.0, (oddR, oddL)
    assert spread < 1e-8, spread  # prototype: 5.8e-10 mrad/m
    assert abs(bL + bR) < 1e-9 and bSt == 0.0, (bL, bR, bSt)
    assert err2 < 1e-6, err2

    ours.train()
    a, b, u = A[:4], Bm[:4], _U(2)[:4]
    ds, kap, ramp, off = ours.parts(a, b, u)
    loss = CNCB.plan(ds, kap, ramp, off).abs().mean() + kap.pow(2).mean()
    loss.backward()
    grads = {n: (None if p.grad is None else float(p.grad.abs().sum())) for n, p in ours.named_parameters()
             if n.startswith("cmd_bias") or n in ("curv.weight", "off.weight", "ds.weight")}
    for n, gv in grads.items():
        assert gv is not None and math.isfinite(gv), (n, gv)
    for n in ("cmd_bias.0.weight", "cmd_bias.2.weight", "curv.weight", "off.weight"):
        assert grads[n] > 0, (n, grads[n])
    print(f"params SCR {n_scr} params CNCB {n_cncb} added {added}")
    print(f"oddness zero bias RIGHT vy=0.3: {odd0}")
    print(f"init max|plan(R)-plan(S)| {dRS} max|plan(L)-plan(S)| {dLS}; parity vs proto max err {err:.2e}; command-neutral ds/ramp/off diff {neutral}")
    print(f"oddness nonzero bias RIGHT vy=0.3: {oddR}; LEFT vy=-0.2: {oddL}")
    print("nonzero bias kap(R)-kap(S) mrad/m", [round(float(x) * 1000, 4) for x in dkap], "spread", spread)
    print("nonzero bias y4 R-S", [round(float(x), 4) for x in y])
    print("bias RIGHT mrad/m", {k: round(v, 3) for k, v in bias_v.items()}, "parity nonzero", f"{err2:.2e}")
    print("grads", {k: round(v, 6) for k, v in grads.items()})
    print("PASS: test_cncb_prototype_checks")


def test_scr_v1_unchanged_plan():
    """Plan equation and curve target are the SCR v1 ones."""
    ds = torch.full((3, 8), 2.5)
    kap = torch.tensor([[0.01], [-0.015], [0.0]])
    ramp = torch.tensor([[-0.02], [0.005], [0.0]])
    off = torch.tensor([[0.1], [-0.05], [0.0]])
    assert torch.equal(CNCB.plan(ds, kap, ramp, off), SCRV1.plan(ds, kap, ramp, off))
    assert SCRV1.T_REC == 2.0 and CNCB.BIAS_MAX == 0.02
    print("PASS: test_scr_v1_unchanged_plan")


if __name__ == "__main__":
    test_prototype_parity_and_init()
    test_cncb_prototype_checks()
    test_scr_v1_unchanged_plan()
    test_fit_check_scr_held()
    test_oddness_and_grads()
    test_split_targets_and_v611_parity()
    test_adapter_weights_only_and_single()
    test_launch_rule_all_branches()
    test_built_kernel_consistency()
    print("ALL SCR-CNCB v1 GATE 0 TESTS PASSED")
