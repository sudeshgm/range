#!/usr/bin/env python3
"""Gate 0 CPU unit tests for Projected Curve Refiner (PCR) v1 (r20_projected_curve_refiner_v1_20261229.md)."""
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
import visual_pcr_model as PCR  # noqa: E402
from adapters.visual_pcr import VisualPcrAdapter  # noqa: E402

PROTO_PATH = Path("/workspace/idea_creator/research/range_iter/audit_pcr/pcr_proto.py")
MINI_ALL_PATH = Path("/workspace/idea_creator/research/range_iter/audit_afp/mini_all.pt")
MARS_TOKS_PATH = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_prototype_parity_and_init():
    torch.manual_seed(0)
    head = PCR.PCRHead().eval()
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 1_567_694, f"expected 1,567,694 params, got {n_params}"

    # ds bias initialised to log(expm1(3.0)) so softplus(bias) == 3.0 m
    expected_bias = math.log(math.expm1(3.0))
    assert float((head.ds.bias - expected_bias).abs().max()) < 1e-6
    assert abs(float(torch.nn.functional.softplus(head.ds.bias).mean()) - 3.0) < 1e-5
    for layer in [head.init, *head.upd]:
        assert float(layer.weight.abs().max()) == 0.0
        assert float(layer.bias.abs().max()) == 0.0

    # Projection mirror symmetry
    xy = torch.tensor([[10.0, 3.0], [20.0, -5.0], [15.0, 20.0], [3.0, 0.0], [40.0, 30.0]])
    u, v, vis = PCR.project(xy)
    um, vm, vism = PCR.project(xy * torch.tensor([1.0, -1.0]))
    assert float((u - (1024.0 - um)).abs().max()) < 1e-4
    assert float((v - vm).abs().max()) < 1e-4
    assert float((vis - vism).abs().max()) == 0.0

    if PROTO_PATH.is_file():
        proto = _load_mod("pcr_proto_ref", PROTO_PATH)
        pu, pv, pvis = proto.project(xy)
        assert float((u - pu).abs().max()) < 1e-5
        assert float((v - pv).abs().max()) < 1e-5
        assert float((vis - pvis).abs().max()) == 0.0

        ds = torch.full((3, 8), 2.5)
        k = torch.tensor([[0.01, -0.02], [-0.015, 0.005], [0.0, 0.0]])
        c1, c2 = PCR.curve(ds, k), proto.curve(ds, k)
        assert float((c1 - c2).abs().max()) < 1e-6
        p1, p2 = PCR.path_pts(ds, k), proto.path_pts(ds, k)
        assert float((p1 - p2).abs().max()) < 1e-6
        fk1, fk2 = PCR.fit_k(c1), proto.fit_k(c1)
        assert float((fk1 - fk2).abs().max()) < 1e-6

        torch.manual_seed(7)
        pm = proto.PCR().eval()
        for layer in [pm.init, *pm.upd]:
            nn.init.normal_(layer.weight, std=0.05)
            nn.init.normal_(layer.bias, std=0.01)
        head.load_state_dict(pm.state_dict(), strict=True)
        a = torch.randn(2, 324, 384)
        b = torch.randn(2, 324, 384)
        u_st = torch.tensor([[0, 0, 1, 0, 4.0, 0.1, 0.2, -0.3], [1, 0, 0, 0, 6.0, -0.2, 0.0, 0.5]], dtype=torch.float32)
        o_ours = head.tied_stages(a, b, u_st, mask_accel=True)
        o_proto = proto.forward(pm, a, b, u_st)
        assert len(o_ours) == len(o_proto) == 3
        for si, (x, z) in enumerate(zip(o_ours, o_proto)):
            err = float((x - z).abs().max())
            assert err < 1e-5, f"stage {si} proto parity err {err}"
    print("PASS: test_prototype_parity_and_init")


def test_oddness_all_stages_and_grads():
    torch.manual_seed(42)
    head = PCR.PCRHead().eval()
    for layer in [head.init, *head.upd]:
        nn.init.normal_(layer.weight, std=0.05)
        nn.init.normal_(layer.bias, std=0.02)

    a = torch.randn(3, 324, 384)
    b = torch.randn(3, 324, 384)
    u = torch.tensor([
        [1, 0, 0, 0, 4.0, 0.2, 0.3, -0.4],
        [0, 1, 0, 0, 5.0, -0.1, -0.2, 0.1],
        [0, 0, 1, 0, 6.0, 0.0, 0.5, 0.5],
    ], dtype=torch.float32)
    o1 = head.tied_stages(a, b, u, mask_accel=True)
    o2 = head.tied_stages(b, a, MT.mirror_status(u), mask_accel=True)
    for si, (x, z) in enumerate(zip(o1, o2)):
        odd = float((MT.mirror_plan(x) - z).abs().max())
        assert odd <= 1e-6, f"stage {si} oddness {odd}"

    if MARS_TOKS_PATH.is_file():
        T = torch.load(MARS_TOKS_PATH, map_location="cpu", weights_only=False)
        ma, mb = [t[None].float() for t in T["audit_v71/mars/s350_lat0.npz"]]
        mu = torch.tensor([[0, 0, 1, 0, 4.0, 0.1, 0.0, 0.0]])
        mo1 = head.tied_stages(ma, mb, mu, mask_accel=True)
        mo2 = head.tied_stages(mb, ma, MT.mirror_status(mu), mask_accel=True)
        for si, (x, z) in enumerate(zip(mo1, mo2)):
            odd = float((MT.mirror_plan(x) - z).abs().max())
            assert odd <= 1e-6, f"mars stage {si} oddness {odd}"

    # Finite gradients on every parameter
    head.train()
    outs = head.tied_stages(a, b, u, mask_accel=True)
    y = torch.randn_like(outs[-1])
    y[..., 0] = y[..., 0].abs() + 1.0
    loss = B1.loss_fn(outs[-1], y) + 0.5 * 0.5 * (B1.loss_fn(outs[0], y) + B1.loss_fn(outs[1], y)) + 0.5 * B2.kinematic_aux_loss(outs[-1], y)
    loss.backward()
    missing = [n for n, p in head.named_parameters() if p.grad is None]
    nonfin = [n for n, p in head.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing, f"missing grads: {missing}"
    assert not nonfin, f"non-finite grads: {nonfin}"
    print("PASS: test_oddness_all_stages_and_grads")


def test_curve_fit_mini_figures():
    if not MINI_ALL_PATH.is_file():
        print("SKIP: test_curve_fit_mini_figures (mini_all.pt not found)")
        return
    tpcr = _load_mod("train_pcr_v1_fit", HERE / "kaggle_b2_v6" / "kernel_pcr_v1" / "train_pcr_v1.py")
    y, vx, C = torch.load(MINI_ALL_PATH, map_location="cpu", weights_only=False)
    mv = (vx >= 1.5) & (y[:, 7, 0] >= 6.0)
    y, C = y[mv], C[mv]
    assert len(y) == 27128, f"expected 27128 moving frames, got {len(y)}"
    f = PCR.curve(B2.plan_step_lengths(y), PCR.fit_k(y))
    e = (f[..., :2] - y[..., :2]).norm(dim=-1)
    xy_err = float(e.mean())
    p99_err = float(torch.quantile(e.max(1).values, 0.99))
    k4 = lambda p: torch.rad2deg(p[:, 7, 2]) / B2.plan_step_lengths(p).sum(1)
    kg = k4(y)
    m = kg.abs() >= 0.1
    gain = float((k4(f).abs()[m] / kg.abs()[m]).median())
    kink = float(((torch.rad2deg(f[:, 0, 2]) / f[:, 0, :2].norm(dim=-1)).abs() / k4(f).abs().clamp_min(1e-3)).median())

    ns = (C[:, 1] == 1) & (y[:, 7, 1].abs() < 0.5) & (y[:, 7, 2].abs() < 0.05)
    yy = y[ns]
    R = []
    for d_deg in (-10, -5, 5, 10):
        t = tpcr.recovery_target(yy, torch.full((len(yy),), math.radians(d_deg)), torch.zeros(len(yy)))
        g = PCR.curve(B2.plan_step_lengths(t), PCR.fit_k(t))
        R.append([
            float((-torch.rad2deg(g[:, 1, 2] - f[ns][:, 1, 2]) / d_deg).mean()),
            float((-torch.rad2deg(g[:, 7, 2] - f[ns][:, 7, 2]) / d_deg).mean()),
        ])
    rec1, rec4 = [float(x) for x in np.mean(R, 0)]
    print(f"mini_all curve-fit (n={len(y)}): xy={xy_err:.4f}m p99={p99_err:.4f}m gain={gain:.4f} kink={kink:.4f} rec1s={rec1:.4f} rec4s={rec4:.4f}")
    assert abs(xy_err - 0.051) < 0.005
    assert abs(p99_err - 0.47) < 0.03
    assert abs(gain - 1.004) < 0.01
    assert abs(kink - 1.33) < 0.05
    assert abs(rec1 - 0.559) < 0.01
    assert abs(rec4 - 0.978) < 0.01
    print("PASS: test_curve_fit_mini_figures")


def test_reused_v611_parity():
    v611 = _load_mod("train_v611_ref", HERE / "kaggle_b2_v6" / "kernel_v611" / "train_v611.py")
    tpcr = _load_mod("train_pcr_v1_ref", HERE / "kaggle_b2_v6" / "kernel_pcr_v1" / "train_pcr_v1.py")

    # 1. vx_draw_v6 and vx_jitter_v6 exact equality
    fids = list(range(1, 201))
    u = torch.zeros((len(fids), 8), dtype=torch.float32)
    u[:, 1] = 1.0
    u[:, 4] = torch.linspace(0.5, 12.0, len(fids))
    for ep in (1, 2, 8):
        for sd in (611, 620):
            for f in fids[:25]:
                assert tpcr.vx_draw_v6(f, ep, sd) == v611.vx_draw_v6(f, ep, sd)
            u1, m1 = tpcr.vx_jitter_v6(u, fids, ep, sd)
            u2, m2 = v611.vx_jitter_v6(u, fids, ep, sd)
            assert torch.equal(u1, u2), f"vx_jitter mismatch ep={ep} sd={sd}"
            assert m1 == m2, f"vx_modes mismatch {m1} != {m2}"

    # 2. recovery_target exact equality
    torch.manual_seed(11)
    y = torch.randn(16, 8, 3)
    y[..., 0] = torch.linspace(1.0, 20.0, 8)[None] + 0.1 * y[..., 0].abs()
    dyaw = torch.tensor([0.0, math.radians(-10), math.radians(-5), math.radians(5), math.radians(10)] * 3 + [0.0])
    dlat = torch.zeros(16)
    rt1 = tpcr.recovery_target(y, dyaw, dlat)
    rt2 = v611.recovery_target(y, dyaw, dlat)
    assert torch.equal(rt1, rt2), "recovery_target mismatch vs v6.11"

    # 3. pair_profile_rows exact equality
    p_pert, p_orig, y_pert, y_orig = [torch.randn(12, 8, 3) for _ in range(4)]
    pr1 = tpcr.pair_profile_rows(p_pert, p_orig, y_pert, y_orig)
    pr2 = v611.pair_profile_rows(p_pert, p_orig, y_pert, y_orig)
    assert torch.equal(pr1, pr2), "pair_profile_rows mismatch vs v6.11"

    # 4. consistency_straight_loss_y8 exact equality
    plans = {0: torch.randn(10, 8, 3), 1: torch.randn(10, 8, 3), 2: torch.randn(10, 8, 3)}
    c1 = tpcr.consistency_straight_loss_y8(plans)
    c2 = v611.consistency_straight_loss_y8(plans)
    assert torch.equal(c1, c2), "consistency_straight_loss_y8 mismatch vs v6.11"

    # 5. frame_aug (appearance aug) exact equality
    for f in (1, 17, 99):
        a1 = tpcr.frame_aug(f, 3, 620)
        a2 = v611.frame_aug(f, 3, 620)
        assert a1 == a2, f"frame_aug mismatch: {a1} != {a2}"

    # 6. Loss weights & hyperparams match r20 spec
    assert (tpcr.W_FINAL, tpcr.W_STAGE, tpcr.W_AUX, tpcr.W_PAIR, tpcr.W_CONSIST) == (1.0, 0.5, 0.5, 1.0, 1.0)
    assert tpcr.CONSIST_MARGIN_Y == 0.25
    assert tpcr.LR_HEAD == 2e-4 and tpcr.WD_HEAD == 0.05
    assert tpcr.EPOCHS == 8 and tpcr.TRAIN_SEED == 620
    assert tpcr.MICRO == 16 and tpcr.ACCUM == 4
    assert tpcr.ZOOM == 1.00 and tpcr.DEPLOY_ZOOM == 1.00
    assert tpcr.VX_ZERO_P == 0.05 and tpcr.VX_JITTER_P == 0.35 and tpcr.VX_KEEP_P == 0.60
    print("PASS: test_reused_v611_parity")


def test_adapter_weights_only_and_single():
    tmp = Path(tempfile.mkdtemp(prefix="pcr_adapter_test_"))
    try:
        torch.manual_seed(3)
        head = PCR.PCRHead()
        for layer in [head.init, *head.upd]:
            nn.init.normal_(layer.weight, std=0.02)
        trunk = B2.TrainableTrunk(None, k=0)
        ck = {
            "format": PCR.HEAD_FORMAT,
            "arm": PCR.ARM,
            "symmetric": True,
            "input_zoom": 1.00,
            "train_zoom": 1.00,
            "mask_accel": True,
            "torch_version": str(torch.__version__),
            "state_dict": head.state_dict(),
            "trunk_state_dict": trunk.state_dict(),
            "trunk": {"sha256": VisualPcrAdapter.__module__ and "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081", "unfrozen": "none"},
            "teacher": None,
            "distillation": False,
        }
        wdir = tmp / "weights" / "visual_pcr"
        wdir.mkdir(parents=True, exist_ok=True)
        hp = wdir / "head_PCRv1.pt"
        torch.save(ck, hp)
        loaded = torch.load(hp, map_location="cpu", weights_only=True)
        assert isinstance(loaded["torch_version"], str)

        prev_h = os.environ.get("VISUAL_PCR_HEAD")
        prev_c = os.environ.get("VISUAL_PCR_CHECK")
        os.environ["VISUAL_PCR_HEAD"] = hp.name
        os.environ["VISUAL_PCR_CHECK"] = "1"
        try:
            ad = VisualPcrAdapter(registry.get("visual_pcr"), tmp)
            out = ad.single()
            assert out["state"] == "loaded"
            assert out["poses"] == 8
            assert out["mirror_tied"] is True
            assert out["oddness_residual"] <= 1e-5, out["oddness_residual"]
        finally:
            if prev_h is None:
                os.environ.pop("VISUAL_PCR_HEAD", None)
            else:
                os.environ["VISUAL_PCR_HEAD"] = prev_h
            if prev_c is None:
                os.environ.pop("VISUAL_PCR_CHECK", None)
            else:
                os.environ["VISUAL_PCR_CHECK"] = prev_c
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: test_adapter_weights_only_and_single")


def test_launch_rule_all_branches():
    lr = _load_mod("launch_rule_pcr_v1_test", HERE / "kaggle_b2_v6" / "kernel_pcr_v1" / "launch_rule_pcr_v1.py")
    tmp = Path(tempfile.mkdtemp(prefix="pcr_launch_test_"))
    try:
        def _run(pre_v, any_kill, n_pass, g4, g5):
            gp = tmp / "g.json"
            pp = tmp / "p.json"
            gp.write_text(json.dumps({
                "n_rows": 324, "n_pass": n_pass, "any_kill": any_kill, "failed_gates": [],
                "gates": {"g4_straight": {"pass": g4}, "g5_right": {"pass": g5}},
            }))
            pp.write_text(json.dumps({"verdict": pre_v, "failed_checks": [] if pre_v == "PASS" else ["x"]}))
            return lr.evaluate_launch(gp, pp)["launch_ok"]

        assert _run("PASS", False, 5, True, True) is True
        assert _run("PASS", False, 7, True, True) is True
        assert _run("FAIL", False, 7, True, True) is False
        assert _run("PASS", True, 6, True, True) is False
        assert _run("PASS", False, 4, True, True) is False
        assert _run("PASS", False, 6, False, True) is False
        assert _run("PASS", False, 6, True, False) is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS: test_launch_rule_all_branches")


def test_built_kernel_consistency():
    bk = _load_mod("build_kernel_pcr_v1_test", HERE / "kaggle_b2_v6" / "kernel_pcr_v1" / "build_kernel_pcr_v1.py")
    kdir = HERE / "kaggle_b2_v6" / "kernel_pcr_v1"
    built = bk.build()
    on_disk = (kdir / "train_pcr_v1_kernel.py").read_text()
    assert built == on_disk, "train_pcr_v1_kernel.py is stale; rebuild with build_kernel_pcr_v1.py"
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/pcr-v1"
    assert meta["code_file"] == "train_pcr_v1_kernel.py"
    assert meta["is_private"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    print("PASS: test_built_kernel_consistency")


if __name__ == "__main__":
    test_prototype_parity_and_init()
    test_oddness_all_stages_and_grads()
    test_curve_fit_mini_figures()
    test_reused_v611_parity()
    test_adapter_weights_only_and_single()
    test_launch_rule_all_branches()
    test_built_kernel_consistency()
    print("ALL PCR v1 GATE 0 TESTS PASSED")
