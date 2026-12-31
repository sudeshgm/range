"""Lightweight CPU tests for CNCB63-HET v1 (r29b_cncb63_het_ensemble_20261231.md), including the Gate 0 checks."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
KDIR = JOB / "kaggle_b2_v6" / "kernel_cncb63het_v1"
K28B = JOB / "kaggle_b2_v6" / "kernel_cncb63sn_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import train_cncb63het_v1 as T  # noqa: E402
import visual_cncb63het_model as HET  # noqa: E402

V63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
MARS_TOKS = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")
PREP_TAR = Path("/workspace/gpubot/elr-v1/gcp_r2/prep/elr_v1_prep.tar")
VC = 7.135379076004028
S2 = 0.00028395720311689347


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


def _tokens(n=6):
    if MARS_TOKS.is_file() and n == 1:
        a, b = torch.load(MARS_TOKS, map_location="cpu")["audit_v66lap/renders/s40_lat0_h0.npz"]
        return a[None].float(), b[None].float()
    g = torch.Generator().manual_seed(3)
    return torch.randn(n, 324, 384, generator=g), torch.randn(n, 324, 384, generator=g)


def _status(n, cmd=1, v=4.0):
    u = torch.zeros(n, 8)
    u[:, cmd] = 1
    u[:, 4] = v
    return u


def _ens():
    e = HET.CNCB63HetEnsemble(seed=T.TRAIN_SEED)
    e.freeze_curve_vx(VC)
    e.freeze_s2_prior(S2)
    return e.eval()


def test_names_params_and_member_seeds():
    assert (T.HEAD_FILE, T.HEAD_FORMAT, T.ARM) == ("head_CNCB63HETv1.pt", "visual_cncb63het-v1", "CNCB63HETv1")
    assert T.SOURCE_SHA256 == V63_SHA and T.W_NLL == 0.1
    e = HET.CNCB63HetEnsemble(seed=T.TRAIN_SEED)
    assert [sum(p.numel() for p in m.parameters()) for m in e.members] == [1_007_661] * 4
    assert sum(p.numel() for p in e.parameters()) == 4_030_644
    w = [m.enc.q.weight if hasattr(m.enc, "q") else next(m.parameters()) for m in e.members]
    assert not torch.equal(w[0], w[1]) and not torch.equal(w[1], w[2])
    for m in e.members:
        assert float(m.log_var_kap.bias) == -9.0 and float(m.log_var_kap.weight.abs().max()) == 0.0
    import registry
    spec = registry.get("visual_cncb63het")
    assert spec.adapter == "adapters.visual_scr_cncb:VisualCncb63hetAdapter"
    assert spec.cams == registry.get("visual_cncb63sn").cams


def test_deployed_formula_and_member_raw_equals_sn():
    e = _ens()
    a, b = _tokens()
    u = _status(6)
    u[:, 5] = 0.2
    with torch.no_grad():
        ds, kap, ramp, off, ale, epi, w = e.parts_full(a, b, u)
        outs = e.member_outputs(a, b, u)
        kv = torch.stack([o[1] for o in outs])
        bk = torch.stack([o[2] for o in outs])
        lv = torch.stack([o[5] for o in outs])
        ale_r = torch.exp(lv).mean(0)
        epi_r = kv.var(0, unbiased=False)
        w_r = S2 / (S2 + ale_r + epi_r)
        kap_r = w_r * kv.mean(0) + bk.mean(0)
        assert torch.equal(w, w_r) and torch.equal(kap, kap_r) and torch.equal(ale, ale_r) and torch.equal(epi, epi_r)
        assert torch.equal(ds, torch.stack([o[0] for o in outs]).mean(0))
        # each member's raw output equals the r28b SN head with the same weights
        import visual_cncb63sn_model as SN
        m = e.members[0]
        sn = SN.CNCB63SNHead()
        sn.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("log_var_kap.")}, strict=True)
        sn.freeze_curve_vx(VC)
        sn.eval()
        ds_s, kap_s, ramp_s, off_s = sn.parts(a, b, u)
        ds_m, kap_m, ramp_m, off_m, _ = m.raw_parts(a, b, u)
        assert torch.equal(ds_s, ds_m) and torch.equal(kap_s, kap_m) and torch.equal(ramp_s, ramp_m) and torch.equal(off_s, off_m)
        assert bool((lv >= -14.0).all() and (lv <= -2.0).all())
    assert torch.equal(e.parts(a, b, u)[1], kap)


def test_mirror_and_vx_invariance_zero():
    e = _ens()
    a, b = _tokens()
    worst_m = 0.0
    with torch.no_grad():
        for cmd in (0, 1, 2):
            u = _status(6, cmd, 4.0)
            u[:, 5] = 0.3
            d1 = e.parts_full(a, b, u)
            d2 = e.parts_full(b, a, MT.mirror_status(u))
            p1, p2 = HET.plan(*d1[:4]), HET.plan(*d2[:4])
            worst_m = max(worst_m, float((d1[0] - d2[0]).abs().max()), float((d1[1] + d2[1]).abs().max()),
                          float((d1[2] + d2[2]).abs().max()), float((d1[3] + d2[3]).abs().max()),
                          *[float((d1[i] - d2[i]).abs().max()) for i in (4, 5, 6)],
                          float((p1[..., 0] - p2[..., 0]).abs().max()), float((p1[..., 1] + p2[..., 1]).abs().max()),
                          float((p1[..., 2] + p2[..., 2]).abs().max()))
        ks, ws, ds_ = [], [], []
        for v in (2.0, 4.0, 6.0):
            o = e.parts_full(a, b, _status(6, 1, v))
            ds_.append(o[0]); ks.append(o[1]); ws.append(o[6])
    assert worst_m == 0.0
    assert all(torch.equal(k, ks[0]) for k in ks) and all(torch.equal(w, ws[0]) for w in ws)
    assert not torch.equal(ds_[0], ds_[2])


def test_nll_grads_finite_and_no_grad_through_w():
    e = _ens()
    e.train()
    a, b = _tokens()
    u = _status(6)
    for m in e.members:
        ds, kap, ramp, off, lv = m.raw_parts(a, b, u)
        loss = HET.shifted_gaussian_nll(kap, lv, torch.full_like(kap, 0.01), torch.tensor([True, False] * 3))
        loss.backward()
        g = m.log_var_kap.bias.grad
        assert g is not None and torch.isfinite(g).all() and torch.isfinite(m.log_var_kap.weight.grad).all()
        assert float(g.abs().max()) > 0
    e.zero_grad(set_to_none=True)
    e.parts_full(a, b, u)[1].sum().backward()
    for m in e.members:
        assert m.log_var_kap.weight.grad is None or float(m.log_var_kap.weight.grad.abs().max()) == 0.0
    # clean-only: non-clean rows do not change the NLL
    kap = torch.tensor([[0.0], [0.5], [0.2]])
    lv = torch.full((3, 1), -9.0)
    kt = torch.zeros(3, 1)
    c = torch.tensor([True, False, True])
    base = HET.shifted_gaussian_nll(kap, lv, kt, c)
    kap2 = kap.clone(); kap2[1] = 9.0
    assert torch.equal(base, HET.shifted_gaussian_nll(kap2, lv, kt, c))
    assert float(HET.shifted_gaussian_nll(kap, lv, kt, torch.zeros(3, dtype=torch.bool))) == 0.0
    exp = 0.5 * ((lv[[0, 2]] + 14.0) + kap[[0, 2]] ** 2 * torch.exp(-lv[[0, 2]])).mean()
    torch.testing.assert_close(base, exp)


def test_constants_from_public_train_split():
    d = {"split": torch.tensor([0, 0, 0, 0, 1]), "cond": torch.tensor([0, 1, 0, 0, 0]),
         "frame": torch.tensor([1, 1, 2, 3, 4]), "moving": torch.ones(5, dtype=torch.long), "u": torch.zeros(5, 8)}
    d["u"][:, 4] = torch.tensor([3.0, 3.0, 9.0, 6.0, 1.0])
    assert T.train_split_vx_median(d)["curve_vx_constant"] == 6.0
    if not PREP_TAR.is_file():
        return
    import train_b2_v5 as T5
    with tarfile.open(PREP_TAR, "r:*") as tf:
        meta = pickle.load(tf.extractfile(tf.next()))
    rows = meta["rows"]
    keep = {r["fid"] for r in rows if not r["held"] and T5.is_moving(r)}
    rows2 = [r for r in rows if r["held"] or r["fid"] in keep]
    cache = T.ViewTable(T.cache_capacity(rows2))
    T.build_view_table(rows2, cache, np.random.default_rng(0))
    dd, _ = T.drop_pure_dlat_rows(cache.tensors())
    info = T.train_split_s2_prior(dd)
    assert info["n_rows"] == 4846 and abs(info["s2_prior"] - S2) < 1e-12, info
    assert info["command_neutral"] and info["set_from_mars_or_sim"] is False and "training split" in info["source_split"]
    assert abs(T.train_split_vx_median(dd)["curve_vx_constant"] - VC) < 1e-9
    src = (KDIR / "train_cncb63het_v1.py").read_text()
    i = src.index("s2_info = train_split_s2_prior(d)")
    j = src.index("model.head.freeze_s2_prior(")
    k = src.index('log("s2_prior (public-prior shrinkage)"')
    assert i < j < k < src.index("hist, info, best = train(")


def test_trunk_frozen_and_selection_unchanged():
    T28 = _module("train_cncb63sn_v1_ref", K28B / "train_cncb63sn_v1.py")
    for k in ("SEL_KAP4_MIN", "SEL_REC1S_MIN", "EPOCHS", "W_CURVE", "W_FINAL", "W_OFF"):
        assert getattr(T, k) == getattr(T28, k), k
    if V63.is_file():
        assert _sha(V63) == V63_SHA
        src = torch.load(V63, map_location="cpu", weights_only=True)
        model, rep = T.make_model(src, "cpu")
        assert isinstance(model.head, HET.CNCB63HetEnsemble)
        td = T.trunk_diff_vs(model, src["trunk_state_dict"])
        assert td["bit_identical"] and td["tensors"] == 174 and rep["head_trainable_params"] == 4_030_644


def test_launch_rule_and_build():
    assert (KDIR / "launch_rule_cncb63_v1.py").read_bytes() == (K28B / "launch_rule_cncb63_v1.py").read_bytes()
    import build_kernel_cncb63het_v1 as BK
    built = (KDIR / "train_cncb63het_v1_kernel.py").read_text()
    assert built == BK.build() and "visual_cncb63sn_model" in built and "visual_cncb63het_model" in built
    for f in (KDIR / "train_cncb63het_v1.py", JOB / "visual_cncb63het_model.py"):
        assert "bfloat16" not in f.read_text() and "flash_attn" not in f.read_text()
    src = (KDIR / "train_cncb63het_v1.py").read_text()
    assert '"teacher": None' in src and '"distillation": False' in src


class _TinyTrunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 384)

    def forward(self, x):
        g = torch.nn.functional.adaptive_avg_pool2d(x, (1, 4))
        return self.proj(g.permute(0, 2, 3, 1).flatten(1, 2))


def _tiny_saved(tmp: Path):
    torch.manual_seed(0)
    trunk = _TinyTrunk().eval().requires_grad_(False)
    head = HET.CNCB63HetEnsemble(seed=T.TRAIN_SEED)
    head.freeze_curve_vx(VC)
    head.freeze_s2_prior(S2)
    model = HET.VisualCncb63het(trunk, head).eval()
    v63 = tmp / "v63.pt"
    torch.save({"trunk_state_dict": trunk.state_dict()}, v63)
    T.CURVE_VX_INFO.clear()
    T.CURVE_VX_INFO.update({"curve_vx_constant": VC, "source_split": T.CURVE_VX_SOURCE_SPLIT, "set_from_mars_or_sim": False,
                            "frozen_before_training_loop": True})
    T.S2_INFO.clear()
    T.S2_INFO.update({"s2_prior": S2, "source_split": T.S2_PRIOR_SOURCE_SPLIT, "set_from_mars_or_sim": False,
                      "command_neutral": True, "frozen_before_training_loop": True})
    meta = {"epochs": 8, "selected_epoch": 1, "held_report_selected": {"held_recovery_heading_per_deg_1s": 0.5}}
    hp = tmp / "head_CNCB63HETv1.pt"
    T.save_checkpoint(hp, model, {"name": "v63.pt", "sha256": _sha(v63)}, {}, meta)
    for ep in range(1, 9):
        T.save_checkpoint(tmp / f"head_CNCB63HETv1_ep{ep:02d}.pt", model, {"name": "v63.pt", "sha256": _sha(v63)}, {},
                          {**meta, "epoch": ep})
        for k, m in enumerate(head.members):
            T.atomic_save({"format": T.HEAD_FORMAT, "arm": T.ARM, "epoch": ep, "member": k,
                           "state_dict": {kk: v.detach().cpu() for kk, v in m.state_dict().items()}},
                          tmp / f"head_CNCB63HETv1_ep{ep:02d}_m{k}.pt")
    return model, hp, v63


def test_adapter_loads_and_rejects_r28b(tmp_path):
    import registry
    from adapters.visual_scr_cncb import VisualCncb63hetAdapter
    if importlib.util.find_spec("timm") is None or not V63.is_file():
        return
    src = torch.load(V63, map_location="cpu", weights_only=True)
    model, _ = T.make_model(src, "cpu")
    model.head.freeze_curve_vx(VC)
    model.head.freeze_s2_prior(S2)
    hp = tmp_path / "head_CNCB63HETv1.pt"
    T.save_checkpoint(hp, model, {"name": "v63", "sha256": V63_SHA}, {}, {"epochs": 8})
    os.environ["VISUAL_CNCB63HET_HEAD"] = str(hp)
    try:
        ad = VisualCncb63hetAdapter(registry.get("visual_cncb63het"), tmp_path / "cache")
        ad.open()
        assert isinstance(ad.model.head, HET.CNCB63HetEnsemble)
        assert ad.s2_prior == S2 and ad.curve_vx_constant == VC
        x = torch.randn(1, 3, 252, 1008)
        with torch.no_grad():
            p = ad.model(x, _status(1)).float()
        assert p.shape == (1, 8, 3) and torch.isfinite(p).all()
    finally:
        os.environ.pop("VISUAL_CNCB63HET_HEAD", None)


def test_precheck_gate0_lightweight(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    P = _module("cpu_precheck_cncb63het_v1_test", KDIR / "cpu_precheck_cncb63het_v1.py")
    model, hp, v63 = _tiny_saved(tmp_path)
    frame = {k: np.zeros((1, 1, 3), dtype=np.float32) for k in P.KEYS}
    for st in (40, 350):
        for suffix in ("_lat0", "_lat-4", "_lat4", "_lat0_h0", "_lat0_h-10"):
            np.savez(tmp_path / f"s{st}{suffix}.npz", **frame)
    ad = SimpleNamespace(model=model, input_zoom=1.0, curve_vx_constant=VC, s2_prior=S2)

    def tiny_plan(adapter, fr, v):
        x = torch.from_numpy(np.concatenate([fr[k] for k in P.KEYS], axis=1)).permute(2, 0, 1)[None] / 255.0
        with torch.no_grad():
            return adapter.model(x, _status(1, v=v))[0].numpy().astype(np.float64)

    def tiny_oddness(adapter):
        x = torch.zeros(1, 3, 2, 4)
        u = _status(1)
        with torch.no_grad():
            p1 = adapter.model(x, u)
            p2 = adapter.model(torch.flip(x, [-1]), MT.mirror_status(u))
        return float((p2 - MT.mirror_plan(p1)).abs().max())

    res = tmp_path / "results.json"
    res.write_text(json.dumps({"status": "complete", "curve_vx": dict(T.CURVE_VX_INFO), "s2_prior": dict(T.S2_INFO),
                               "pure_dlat_drop": {"remaining_dlat_rows": 0}}))
    out = tmp_path / "pre.json"
    monkeypatch.setattr(P, "open_adapter", lambda h, root: ad)
    monkeypatch.setattr(P, "plan", tiny_plan)
    monkeypatch.setattr(P, "oddness_fp32", tiny_oddness)
    monkeypatch.setattr(P, "STATIONS", [40, 350])
    monkeypatch.setattr(P, "V63_SHA", _sha(v63))
    monkeypatch.setattr(MT, "stitch_to_trunk_input", lambda x: x)
    for w in P.WRAPPERS:
        monkeypatch.delenv(w, raising=False)
    monkeypatch.setattr(sys, "argv", ["precheck", "--head", str(hp), "--v63", str(v63), "--results", str(res),
                                      "--renders", str(tmp_path), "--head-renders", str(tmp_path),
                                      "--epoch-heads", str(tmp_path), "--out", str(out)])
    P.main()
    capsys.readouterr()
    rep = json.loads(out.read_text())
    c = rep["checks"]
    for k in ("curve_vx_logged_with_source", "curve_vx_frozen_before_epoch_1", "s2_prior_logged_with_source",
              "s2_prior_frozen_before_epoch_1", "mirror_error_zero", "vx_invariance_zero", "nll_grads_finite",
              "no_grad_through_w_into_lv", "het_params_ok", "log_var_within_clamp", "clean_only_nll_mask",
              "every_epoch_saved_per_member", "trunk_bit_identical_vs_v63", "torch_version_stored",
              "no_teacher_no_distill", "wrappers_unset", "oddness_fp32_zero", "meta_format_arm_sym"):
        assert c[k] is True, (k, rep["het"])
    assert rep["torch_version"] == str(torch.__version__)
    assert "median_w" in rep["mars_shrinkage_w_diagnostic"]

    (tmp_path / "head_CNCB63HETv1_ep03_m2.pt").unlink()
    ck = torch.load(hp, map_location="cpu", weights_only=True)
    ck["s2_prior_source"] = "Mars"
    torch.save(ck, hp)
    assert P.main() == 2
    capsys.readouterr()
    rep = json.loads(out.read_text())
    assert rep["checks"]["every_epoch_saved_per_member"] is False
    assert rep["checks"]["s2_prior_logged_with_source"] is False
