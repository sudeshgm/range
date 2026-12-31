"""CPU tests for CNCB63-SN v1 (r28b_cncb63_speed_neutral_kap_20261231.md), including the Gate 0 checks."""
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
KDIR = JOB / "kaggle_b2_v6" / "kernel_cncb63sn_v1"
K27 = JOB / "kaggle_b2_v6" / "kernel_cncb63_v1"
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b1", JOB / "kaggle_b2", KDIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import train_cncb63sn_v1 as T  # noqa: E402
import visual_cncb63sn_model as SN  # noqa: E402
import visual_scr_cncb_model as CN  # noqa: E402

V63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
R27_HEAD = Path("/workspace/gpubot/cncb63-v1/heads/head_CNCB63v1.pt")
MARS_TOKS = Path("/workspace/idea_creator/research/range_iter/audit_afp/mars_toks.pt")
PREP_TAR = Path("/workspace/gpubot/elr-v1/gcp_r2/prep/elr_v1_prep.tar")
ST = [40, 100, 200, 350, 450, 540]
VC = 7.135379076004028  # public train-split median (one clean row per train frame), from the ELR prep cache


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


def _status(cmd: int, v: float) -> torch.Tensor:
    u = torch.zeros(1, 8)
    u[:, cmd] = 1
    u[:, 4] = v
    return u


def _tokens():
    if MARS_TOKS.is_file():
        toks = torch.load(MARS_TOKS, map_location="cpu")
        a, b = toks["audit_v66lap/renders/s40_lat0_h0.npz"]
        return a[None].float(), b[None].float()
    g = torch.Generator().manual_seed(3)
    return torch.randn(1, 324, 384, generator=g), torch.randn(1, 324, 384, generator=g)


def test_names_params_and_state_dict_match_r27():
    assert (T.HEAD_FILE, T.HEAD_FORMAT, T.ARM) == ("head_CNCB63SNv1.pt", "visual_cncb63sn-v1", "CNCB63SNv1")
    assert T.SOURCE_SHA256 == V63_SHA
    h = SN.CNCB63SNHead()
    r = CN.CNCBHead()
    assert sum(p.numel() for p in h.parameters()) == 1_007_468
    assert sorted(h.state_dict()) == sorted(r.state_dict())
    assert not list(h.buffers())
    import registry
    spec = registry.get("visual_cncb63sn")
    assert spec.adapter == "adapters.visual_scr_cncb:VisualCncb63snAdapter"
    assert spec.cams == registry.get("visual_cncb63").cams


def test_constant_must_be_frozen_and_cannot_change():
    h = SN.CNCB63SNHead()
    a, b = _tokens()
    try:
        h.parts(a, b, _status(1, 4.0))
        raise AssertionError("parts ran without a frozen constant")
    except RuntimeError:
        pass
    h.freeze_curve_vx(VC)
    h.freeze_curve_vx(VC)
    try:
        h.freeze_curve_vx(VC + 1.0)
        raise AssertionError("frozen constant changed")
    except RuntimeError:
        pass
    assert h.curve_vx_constant == VC


def test_curve_branch_sees_constant_ds_sees_true_vx():
    a, b = _tokens()
    ref = CN.CNCBHead().eval()
    if R27_HEAD.is_file():
        ref.load_state_dict(torch.load(R27_HEAD, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    h = SN.CNCB63SNHead().eval()
    h.load_state_dict(ref.state_dict(), strict=True)
    h.freeze_curve_vx(VC)
    kaps = []
    with torch.no_grad():
        for v in (0.0, 2.0, 4.0, 6.0, 11.0):
            for cmd in (0, 1, 2):
                u = _status(cmd, v)
                ds, kap, ramp, off = h.parts(a, b, u)
                ds_t, _, _, _ = ref.parts(a, b, u)
                uc = u.clone()
                uc[:, 4] = VC
                _, kap_c, ramp_c, off_c = ref.parts(a, b, uc)
                assert torch.equal(ds, ds_t), "ds must see the true vx"
                assert torch.equal(kap, kap_c) and torch.equal(ramp, ramp_c) and torch.equal(off, off_c)
                if cmd == 1:
                    kaps.append((v, float(kap), float(ds.flatten()[0])))
    assert len({round(k, 9) for _, k, _ in kaps}) == 1, "curve readout must not depend on true vx"
    assert len({round(d, 6) for _, _, d in kaps}) > 1, "ds must depend on true vx"


def test_matches_spec_diagnostic_on_r27_head():
    """audit_r28/speed_neutral.py swapped vx = 5.8128 (held median) on the trained r27 ep3 head."""
    if not (R27_HEAD.is_file() and MARS_TOKS.is_file()):
        return
    sd = torch.load(R27_HEAD, map_location="cpu", weights_only=True)["state_dict"]
    ref = CN.CNCBHead().eval()
    ref.load_state_dict(sd, strict=True)
    h = SN.CNCB63SNHead().eval()
    h.load_state_dict(sd, strict=True)
    h.freeze_curve_vx(5.812800407409668)
    toks = torch.load(MARS_TOKS, map_location="cpu")
    with torch.no_grad():
        for s in ST:
            a, b = toks[f"audit_v66lap/renders/s{s}_lat0_h0.npz"]
            u = _status(1, 4.0)
            ds, kap, ramp, off = h.parts(a[None].float(), b[None].float(), u)
            ds0, _, _, _ = ref.parts(a[None].float(), b[None].float(), u)
            un = u.clone()
            un[:, 4] = 5.812800407409668
            _, kap1, ramp1, off1 = ref.parts(a[None].float(), b[None].float(), un)
            p = SN.plan(ds, kap, ramp, off)
            p_diag = CN.plan(ds0, kap1, ramp1, off1)
            assert torch.equal(p, p_diag)


def test_oddness_zero_and_mirror_symmetry():
    a, b = _tokens()
    h = SN.CNCB63SNHead().eval()
    if R27_HEAD.is_file():
        h.load_state_dict(torch.load(R27_HEAD, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    h.freeze_curve_vx(VC)
    worst = 0.0
    with torch.no_grad():
        for cmd in (0, 1, 2):
            for v in (0.0, 2.0, 4.0, 6.0):
                u = _status(cmd, v)
                u[:, 5] = 0.3
                p1 = h.combine(a, b, u)
                p2 = h.combine(b, a, MT.mirror_status(u))
                worst = max(worst, float((p2 - MT.mirror_plan(p1)).abs().max()))
    assert worst == 0.0, worst


def test_tiny_smoke_forward_backward():
    torch.manual_seed(0)
    h = SN.CNCB63SNHead()
    h.freeze_curve_vx(VC)
    h.train()
    g = torch.Generator().manual_seed(1)
    a = torch.randn(4, 324, 384, generator=g)
    b = torch.randn(4, 324, 384, generator=g)
    u = torch.zeros(4, 8)
    u[:, 1] = 1
    u[:, 4] = torch.tensor([0.0, 2.0, 5.0, 9.0])
    y = torch.randn(4, 8, 3, generator=g)
    ds, kap, ramp, off = h.parts(a, b, u)
    p = SN.plan(ds, kap, ramp, off)
    assert p.shape == (4, 8, 3) and torch.isfinite(p).all()
    clean = torch.tensor([True, False, True, False])
    loss = (p - y).abs().mean() + T.clean_curve_loss(kap, ramp, torch.zeros_like(kap), torch.zeros_like(ramp), clean)
    loss.backward()
    grads = [q.grad for q in h.parameters() if q.grad is not None]
    assert grads and all(torch.isfinite(q).all() for q in grads)
    assert sum(float(q.abs().sum()) for q in grads) > 0
    assert h.curve_vx_constant == VC


def test_clean_only_curve_loss_unchanged_from_r27():
    T27 = _module("train_cncb63_v1_ref", K27 / "train_cncb63_v1.py")
    kap_t = torch.tensor([[0.0], [0.02], [0.2], [-0.1]])
    ramp_t = torch.zeros_like(kap_t)
    kap_p = kap_t + torch.tensor([[0.01], [0.03], [-0.04], [0.05]])
    ramp_p = torch.tensor([[0.01], [-0.02], [0.03], [0.00]])
    for clean in (torch.tensor([True, False, True, False]), torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)):
        assert torch.equal(T.clean_curve_loss(kap_p, ramp_p, kap_t, ramp_t, clean),
                           T27.clean_curve_loss(kap_p, ramp_p, kap_t, ramp_t, clean))
    src = (KDIR / "train_cncb63sn_v1.py").read_text()
    assert "l_curve = clean_curve_loss(kap_p, ramp_p, kap_t[j], ramp_t[j], (cond[j.cpu()] == 0))" in src
    assert "off_t = torch.where(dyaw != 0, -dyaw, torch.zeros_like(dyaw))[:, None]" in src
    for k in ("W_FINAL", "W_AUX", "W_PAIR", "W_CONSIST", "W_CURVE", "W_OFF", "EPOCHS", "LR_HEAD", "TRAIN_SEED"):
        assert getattr(T, k) == getattr(T27, k), k


def test_selection_unchanged_held_only():
    hist = [
        {"epoch": 1, "held_report": {"b1_loss_final": 1.0, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.10}, "held_recovery_heading_per_deg_1s": 0.50}},
        {"epoch": 2, "held_report": {"b1_loss_final": 1.4, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.40}, "held_recovery_heading_per_deg_1s": 0.40}},
        {"epoch": 3, "held_report": {"b1_loss_final": 1.2, "curvature_gain": {"median_abs_kap4_pred_over_gt": 0.50}, "held_recovery_heading_per_deg_1s": 0.45}},
    ]
    sel = T.select_epoch(hist)
    assert sel["selected_epoch"] == 3 and sel["selection_fallback"] is False and sel["eligible_epochs"] == [2, 3]
    none = T.select_epoch(hist[:1])
    assert none["selected_epoch"] == 1 and none["selection_fallback"] is True
    assert (T.SEL_KAP4_MIN, T.SEL_REC1S_MIN) == (0.30, 0.35)


def _public_train_table():
    import train_b2_v5 as T5
    with tarfile.open(PREP_TAR, "r:*") as tf:
        meta = pickle.load(tf.extractfile(tf.next()))
    rows = meta["rows"]
    keep = {r["fid"] for r in rows if not r["held"] and T5.is_moving(r)}
    rows2 = [r for r in rows if r["held"] or r["fid"] in keep]
    cache = T.ViewTable(T.cache_capacity(rows2))
    T.build_view_table(rows2, cache, np.random.default_rng(0))
    d, _ = T.drop_pure_dlat_rows(cache.tensors())
    return d


def test_constant_from_public_train_split():
    d = {
        "split": torch.tensor([0, 0, 0, 0, 0, 1, 1]),
        "cond": torch.tensor([0, 1, 0, 0, 1, 0, 0]),
        "frame": torch.tensor([1, 1, 2, 3, 3, 4, 5]),
        "moving": torch.ones(7, dtype=torch.long),
        "u": torch.zeros(7, 8),
    }
    d["u"][:, 4] = torch.tensor([3.0, 3.0, 9.0, 6.0, 6.0, 1.0, 1.0])
    info = T.train_split_vx_median(d)
    assert info["curve_vx_constant"] == 6.0 and info["n_train_frames"] == 3
    assert "training split" in info["source_split"] and info["set_from_mars_or_sim"] is False
    if PREP_TAR.is_file():
        info = T.train_split_vx_median(_public_train_table())
        assert info["n_train_frames"] == 4846
        assert abs(info["curve_vx_constant"] - VC) < 1e-9, info
        assert abs(info["held_moving_median_vx_not_used"] - 5.812800407409668) < 1e-9


def test_trunk_source_bit_identical_and_frozen():
    if not V63.is_file():
        return
    assert _sha(V63) == V63_SHA
    src = torch.load(V63, map_location="cpu", weights_only=True)
    model, rep = T.make_model(src, "cpu")
    assert isinstance(model.head, SN.CNCB63SNHead)
    td = T.trunk_diff_vs(model, src["trunk_state_dict"])
    assert td["bit_identical"] and td["tensors"] == 174
    assert rep["trunk_trainable_tensors"] == 0 and rep["head_trainable_params"] == 1_007_468


def test_launch_rule_reused_identical():
    assert (KDIR / "launch_rule_cncb63_v1.py").read_bytes() == (K27 / "launch_rule_cncb63_v1.py").read_bytes()


def test_built_kernel_matches_sources_and_no_bf16():
    import build_kernel_cncb63sn_v1 as BK
    built = (KDIR / "train_cncb63sn_v1_kernel.py").read_text()
    assert built == BK.build()
    assert "visual_cncb63sn_model" in built
    for f in (KDIR / "train_cncb63sn_v1.py", JOB / "visual_cncb63sn_model.py", KDIR / "cpu_precheck_cncb63sn_v1.py"):
        txt = f.read_text()
        assert "bfloat16" not in txt and "flash_attn" not in txt


def test_no_teacher_no_wrappers_in_sources():
    src = (KDIR / "train_cncb63sn_v1.py").read_text()
    assert '"teacher": None' in src and '"distillation": False' in src
    assert "teacher_model" not in src and "distill_loss" not in src


def _fake_checkpoint(tmp: Path, const=VC) -> Path:
    src_sd = None
    if V63.is_file():
        src_sd = torch.load(V63, map_location="cpu", weights_only=True)["trunk_state_dict"]
    h = SN.CNCB63SNHead()
    info = {"curve_vx_constant": const, "source_split": T.CURVE_VX_SOURCE_SPLIT, "set_from_mars_or_sim": False,
            "frozen_before_training_loop": True, "n_train_frames": 4846}
    ck = {
        "format": "visual_cncb63sn-v1", "arm": "CNCB63SNv1", "symmetric": True, "input_zoom": 1.0, "train_zoom": 1.0,
        "mask_accel": True, "teacher": None, "distillation": False, "epochs": 8, "torch_version": str(torch.__version__),
        "speed_neutral_curve": True, "curve_vx_constant": const, "curve_vx_frozen_before_epoch_1": True,
        "curve_vx_source": T.CURVE_VX_SOURCE_SPLIT, "curve_vx_info": info,
        "state_dict": h.state_dict(),
        "trunk_state_dict": src_sd if src_sd is not None else {},
        "trunk": {},
    }
    p = tmp / "head_CNCB63SNv1.pt"
    torch.save(ck, p)
    return p


def test_adapter_loads_constant_and_rejects_r27_format(tmp_path=None):
    import tempfile
    import registry
    from adapters.visual_scr_cncb import VisualCncb63snAdapter
    if not V63.is_file():
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        hp = _fake_checkpoint(tmp)
        os.environ["VISUAL_CNCB63SN_HEAD"] = str(hp)
        ad = VisualCncb63snAdapter(registry.get("visual_cncb63sn"), tmp / "cache")
        ad.open()
        assert isinstance(ad.model.head, SN.CNCB63SNHead)
        assert ad.curve_vx_constant == VC and ad.model.head.curve_vx_frozen
        if R27_HEAD.is_file():
            os.environ["VISUAL_CNCB63SN_HEAD"] = str(R27_HEAD)
            ad2 = VisualCncb63snAdapter(registry.get("visual_cncb63sn"), tmp / "cache2")
            try:
                ad2.open()
                raise AssertionError("r27 head accepted by the SN adapter")
            except RuntimeError:
                pass
        os.environ.pop("VISUAL_CNCB63SN_HEAD", None)


def test_precheck_gate0_checks_on_synthetic_head(tmp_path, monkeypatch, capsys):
    """Runs the real precheck main() with two stations and tiny synthetic renders; GPU Bot runs the full precheck on the VM."""
    from types import SimpleNamespace

    P = _module("cpu_precheck_cncb63sn_v1_test", KDIR / "cpu_precheck_cncb63sn_v1.py")

    class TinyTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(3, 384)

        def forward(self, x):
            g = torch.nn.functional.adaptive_avg_pool2d(x, (1, 4))
            return self.proj(g.permute(0, 2, 3, 1).flatten(1, 2))

    torch.manual_seed(0)
    trunk = TinyTrunk().eval().requires_grad_(False)
    head = SN.CNCB63SNHead().eval()
    d = {
        "split": torch.tensor([0, 0, 0, 1]),
        "cond": torch.zeros(4, dtype=torch.long),
        "frame": torch.tensor([0, 1, 2, 3]),
        "moving": torch.ones(4, dtype=torch.long),
        "u": torch.zeros(4, 8),
    }
    d["u"][:, 4] = torch.tensor([3.0, 6.0, 9.0, 100.0])
    info = T.train_split_vx_median(d)
    head.freeze_curve_vx(info["curve_vx_constant"])
    info["frozen_before_training_loop"] = True
    monkeypatch.setattr(T, "CURVE_VX_INFO", dict(info))
    model = SN.VisualCncb63sn(trunk, head).eval()
    hp = tmp_path / "head_CNCB63SNv1.pt"
    v63 = tmp_path / "v63.pt"
    torch.save({"trunk_state_dict": trunk.state_dict()}, v63)
    src_info = {"name": "v63.pt", "sha256": _sha(v63)}
    T.save_checkpoint(hp, model, src_info, {}, {"epochs": 8, "selected_epoch": 1,
                      "held_report_selected": {"held_recovery_heading_per_deg_1s": 0.5}})

    frame = {k: np.zeros((1, 1, 3), dtype=np.float32) for k in P.KEYS}
    for st in (40, 350):
        for suffix in ("_lat0", "_lat-4", "_lat4", "_lat0_h0", "_lat0_h-10"):
            np.savez(tmp_path / f"s{st}{suffix}.npz", **frame)

    ad = SimpleNamespace(model=model, input_zoom=1.0, curve_vx_constant=info["curve_vx_constant"])
    calls = []

    def tiny_plan(adapter, fr, v):
        calls.append(1)
        x = torch.from_numpy(np.concatenate([fr[k] for k in P.KEYS], axis=1)).permute(2, 0, 1)[None] / 255.0
        with torch.no_grad():
            return adapter.model(x, _status(1, v))[0].numpy().astype(np.float64)

    res = tmp_path / "results.json"
    res_doc = {"status": "complete", "curve_vx": info, "pure_dlat_drop": {"remaining_dlat_rows": 0}}
    res.write_text(json.dumps(res_doc))
    out = tmp_path / "pre.json"
    monkeypatch.setattr(P, "open_adapter", lambda head_path, root: ad)
    monkeypatch.setattr(P, "plan", tiny_plan)
    monkeypatch.setattr(P, "STATIONS", [40, 350])
    monkeypatch.setattr(P, "V63_SHA", _sha(v63))
    monkeypatch.setattr(MT, "stitch_to_trunk_input", lambda x: x[..., ::128, ::256])

    def tiny_oddness(adapter):
        x = torch.zeros(1, 3, 2, 4)
        u = _status(1, 4.0)
        with torch.no_grad():
            p1 = adapter.model(x, u)
            p2 = adapter.model(torch.flip(x, [-1]), MT.mirror_status(u))
        return float((p2 - MT.mirror_plan(p1)).abs().max())

    monkeypatch.setattr(P, "oddness_fp32", tiny_oddness)
    for w in P.WRAPPERS:
        monkeypatch.delenv(w, raising=False)
    monkeypatch.setattr(sys, "argv", ["precheck", "--head", str(hp), "--v63", str(v63), "--results", str(res),
                                    "--renders", str(tmp_path), "--head-renders", str(tmp_path),
                                    "--epoch-heads", str(tmp_path / "none"), "--out", str(out)])

    def run():
        rc = P.main()
        capsys.readouterr()
        return rc, json.loads(out.read_text())

    rc, rep = run()
    c = rep["checks"]
    gate0 = ("sn_constant_logged_with_source", "sn_constant_frozen_before_epoch_1", "sn_curve_branch_sees_constant",
             "sn_ds_sees_true_vx", "sn_no_added_params", "clean_only_curve_mask_unchanged", "torch_version_stored",
             "trunk_bit_identical_vs_v63", "no_teacher_no_distill", "wrappers_unset", "oddness_fp32_zero",
             "meta_format_arm_sym")
    for k in gate0:
        assert c[k] is True, (k, rep.get("speed_neutral"))
    assert rep["oddness_fp32"] == 0.0
    assert rep["torch_version"] == str(torch.__version__)
    assert rep["checkpoint_torch_version"] == str(torch.__version__)
    assert calls

    # Negative case: a wrong source, a teacher and a wrapper must fail the corresponding checks.
    ck = torch.load(hp, map_location="cpu", weights_only=True)
    ck["curve_vx_source"] = "Mars"
    ck["curve_vx_frozen_before_epoch_1"] = False
    ck["teacher"] = "some teacher"
    ck.pop("torch_version")
    torch.save(ck, hp)
    monkeypatch.setenv("GOV", "1")
    rc, rep = run()
    assert rc == 2 and rep["verdict"] == "FAIL"
    for k in ("sn_constant_logged_with_source", "sn_constant_frozen_before_epoch_1", "no_teacher_no_distill",
              "wrappers_unset", "torch_version_stored"):
        assert rep["checks"][k] is False, k


def test_kernel_freezes_and_logs_constant_before_training():
    src = (KDIR / "train_cncb63sn_v1.py").read_text()
    compute = src.index("curve_vx_info = train_split_vx_median(d)")
    freeze = src.index('model.head.freeze_curve_vx(curve_vx_info["curve_vx_constant"])')
    logged = src.index('log("curve vx constant (speed-neutral curve readout)"')
    train = src.index("hist, info, best = train(")
    assert compute < freeze < logged < train
