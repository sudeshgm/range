#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.9 (Idea Creator r15b_visual_b2_v6_9_20261227.md): mixed-zoom pair-only dyaw.
Clean imitation rows at Z 1.00; v6.6 dyaw rows and their clean partners at Z 1.30, supervised only by L_pair.
No multi-camera fill. Synthetic fake shards for the training smoke, no downloads.
Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_9.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

PY = sys.executable
V69 = JOB / "kaggle_b2_v6" / "kernel_v69"
SRC66 = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
SRC66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v69_training_config_matches_spec():
    W = _load(V69 / "train_v69.py", "train_v69_cfg")
    assert W.HEAD_FORMAT_V6 == "visual_b2-v6" and W.ARM_V6 == "B2v6" and W.ABLATION_NAME == "B2v6.9"
    assert W.HEAD_NAME == "head_B2v6_9.pt" and W.EPOCH_HEAD_PREFIX == "head_B2v6_9_ep"
    assert W.KERNEL_NAME == "b2-visual-v6-9"
    assert W.ZOOM == 1.00 and W.T5.ZOOM == 1.00 and W.PAIR_ZOOM == 1.30
    assert W.TRAIN_SEED == 69 and W.HEAD_INIT_SEED == 69
    assert W.EPOCHS == int(os.environ.get("V69_EPOCHS", 4)) and W.STAGE_A_EPOCHS == W.EPOCHS
    assert W.UNFREEZE_K == 0
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (5e-5, 0.01)
    assert (W.W_PAIR, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == (1.0, 0.5, 1.0, 0.05, 0.0, 0.0)
    assert W.TARGET_MODE == "v5"
    assert W.SOURCE_SHA256 == SRC66_SHA
    src = (V69 / "train_v69.py").read_text()
    assert "def multicam" not in src
    print("  v6.9 defaults: clean Z 1.00, pair Z 1.30, seed 69, lr_head 5e-5, W_PAIR 1.0, W_CURV 0, 4 ep, v5 labels")


def _stack():
    rng = np.random.default_rng(3)
    return rng.integers(0, 255, (3 * 270, 480, 3), dtype=np.uint8)


def test_v69_explicit_zoom_matches_shared_renderer_and_leaves_global_zoom():
    W = _load(V69 / "train_v69.py", "train_v69_zoom")
    stack = _stack()
    assert float(W.T5.ZOOM) == 1.00
    cases = [(0.0, 0.0), (math.radians(5), 0.0), (math.radians(-5), 0.0),
             (math.radians(10), 0.0), (math.radians(-10), 0.0)]
    for zoom in (1.00, 1.30):
        old = W.T5.ZOOM
        W.T5.ZOOM = zoom
        try:
            for dy, dl in cases:
                ref = W.T5.perturb_stack(stack, dy, dl)
                got = W.perturb_stack_at(stack, dy, dl, zoom)
                assert got.shape == ref.shape and got.dtype == ref.dtype
                assert np.array_equal(got, ref), (zoom, dy, float(np.max(np.abs(got - ref))))
        finally:
            W.T5.ZOOM = old
    assert float(W.T5.ZOOM) == 1.00
    a = W.perturb_stack_at(stack, math.radians(5), 0.0, 1.00)
    b = W.perturb_stack_at(stack, math.radians(5), 0.0, 1.30)
    assert not np.array_equal(a, b)
    assert float(W.T5.ZOOM) == 1.00 and W.ZOOM == 1.00
    print("  explicit-zoom renderer matches T5.perturb_stack at 1.00 and 1.30; T5.ZOOM stays 1.00")


def test_v69_per_row_zoom_and_perturbed_at_1_rejected():
    W = _load(V69 / "train_v69.py", "train_v69_rowzoom")
    d = {
        "dyaw": torch.tensor([0.0, math.radians(5), math.radians(-10), 0.0]),
        "dlat": torch.tensor([0.0, 0.0, 0.0, 0.0]),
        "cond": torch.tensor([0, 1, 1, 0]),
        "frame": torch.tensor([0, 0, 1, 1]),
    }
    assert W.row_zoom(d, 0) == 1.00 and W.row_zoom(d, 3) == 1.00
    assert W.row_zoom(d, 1) == 1.30 and W.row_zoom(d, 2) == 1.30
    assert W.row_zoom(d, 0, 1.30) == 1.30

    class _L:
        class table:
            rows = [{"token": "x"}]
        store = {}

    orig = W.T5.frame_png
    W.T5.frame_png = lambda token, store: _stack()
    try:
        try:
            W.render_rows(_L(), d, [1], zoom=1.00)
            raise AssertionError("perturbed row at Z 1.00 was accepted")
        except RuntimeError as e:
            assert "Z 1.00" in str(e)
        clean = W.render_rows(_L(), d, [0])
        pair = W.render_rows(_L(), d, [1])
        partner = W.render_rows(_L(), d, [0], zoom=1.30)
        assert np.array_equal(clean[0], W.perturb_stack_at(_stack(), 0.0, 0.0, 1.00))
        assert np.array_equal(partner[0], W.perturb_stack_at(_stack(), 0.0, 0.0, 1.30))
        assert np.array_equal(pair[0], W.perturb_stack_at(_stack(), float(d["dyaw"][1]), 0.0, 1.30))
        assert not np.array_equal(clean[0], partner[0])
    finally:
        W.T5.frame_png = orig
    assert float(W.T5.ZOOM) == 1.00
    print("  per-row zoom: clean default 1.00, dyaw default 1.30, partner override 1.30, perturbed at 1.00 rejected")


def test_v69_render_rows_uses_loader_pool_and_matches_serial():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    W = _load(V69 / "train_v69.py", "train_v69_pool")
    src = (V69 / "train_v69.py").read_text()
    assert "is_pair & (cond == 0)" not in src
    assert "is_pair.cpu() & (cond.cpu() == 0)" in src
    assert "clean OpenScene rows only; no dyaw row" not in src

    stacks = {}
    rng = np.random.default_rng(11)
    for fid in range(3):
        stacks[fid] = rng.integers(0, 255, (3 * 270, 480, 3), dtype=np.uint8)
    d = {
        "dyaw": torch.tensor([0.0, math.radians(5), 0.0, math.radians(-10), math.radians(10), 0.0]),
        "dlat": torch.zeros(6),
        "cond": torch.tensor([0, 1, 0, 1, 1, 0]),
        "frame": torch.tensor([0, 0, 1, 1, 2, 2]),
    }

    class _Table:
        rows = [{"token": f"t{i}"} for i in range(3)]

    class Serial:
        table = _Table()
        store = {}

    class Pooled:
        table = _Table()
        store = {}
        def __init__(self):
            self.pool = ThreadPoolExecutor(max_workers=3)
            self.threads = set()
            self.calls = 0
            orig = self.pool.map
            def mapped(fn, items):
                self.calls += 1
                def wrap(x):
                    self.threads.add(threading.get_ident())
                    return fn(x)
                return orig(wrap, items)
            self.pool.map = mapped

    orig_png = W.T5.frame_png
    W.T5.frame_png = lambda token, store: stacks[int(token[1:])]
    try:
        serial = Serial()
        pooled = Pooled()
        rows = [0, 1, 2, 3, 4, 5, 0]
        for zoom in (None, 1.30):
            a = W.render_rows(serial, d, rows, zoom=zoom)
            b = W.render_rows(pooled, d, rows, zoom=zoom)
            assert len(a) == len(b) == len(rows)
            for x, y in zip(a, b):
                assert np.array_equal(x, y), zoom
        assert pooled.calls >= 2, pooled.calls
        # clean partner override and default dyaw zoom stay explicit
        partner = W.render_rows(pooled, d, [0], zoom=1.30)
        assert np.array_equal(partner[0], W.perturb_stack_at(stacks[0], 0.0, 0.0, 1.30))
        dy = W.render_rows(pooled, d, [1])
        assert np.array_equal(dy[0], W.perturb_stack_at(stacks[0], float(d["dyaw"][1]), 0.0, 1.30))
        pooled.pool.shutdown(wait=True)
    finally:
        W.T5.frame_png = orig_png
    assert float(W.T5.ZOOM) == 1.00
    print("  loader.pool render matches serial output; zoom stays explicit; device-safe pair/clean assert")


def test_v69_dyaw_smear_z130_bounds():
    W = _load(V69 / "train_v69.py", "train_v69_smear")
    sm = W.dyaw_smear_check_130()
    ent = sm["dyaw_entries"]
    assert sm["pass"] and len(ent) == 4, sm
    assert ent["dyaw -5 dlat +0"]["replicated_frac"] == 0.0
    assert ent["dyaw +5 dlat +0"]["replicated_frac"] == 0.0
    assert ent["dyaw -10 dlat +0"]["replicated_frac"] <= 0.04
    assert ent["dyaw +10 dlat +0"]["replicated_frac"] <= 0.04
    ref = W.T5.border_smear_check(1.30)["per_perturbation_frac"]
    for k, v in ent.items():
        assert v["replicated_frac"] == float(ref[k])
    assert float(W.T5.ZOOM) == 1.00
    print("  Z 1.30 dyaw smear:", {k: round(v["replicated_frac"], 6) for k, v in ent.items()})


def test_v69_yaw_guard_reproduces_references():
    PC = _load(V69 / "cpu_precheck_v69.py", "pc_v69_guard")
    assert PC.SLOPE_LIMIT == -0.050 and PC.KAP_LIMIT == 1.45
    assert PC.X4_V4_LIMIT == 21.871309280395508
    renders = Path("/workspace/idea_creator/research/range_iter/audit_v66lap/renders")
    if not renders.is_dir():
        print("  SKIP guard: renders missing")
        return
    rep = PC.validate_guard(renders)
    assert rep["pass"], rep
    assert rep["v6.7"]["rounded_dy4"] == 0.2223 and rep["v6.7"]["rounded_dh1"] == 0.424
    assert rep["v6.8"]["rounded_dy4"] == 0.1903 and rep["v6.8"]["rounded_dh1"] == 0.3839
    print("  yaw guard reproduces v6.7 (0.2223, 0.4240) and v6.8 (0.1903, 0.3839)")


def test_v69_kernel_build_current_and_metadata():
    Bk = _load(V69 / "build_kernel_v69.py", "bk_v69")
    built = V69 / "train_v69_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kernel_v69/build_kernel_v69.py"
    compile(built.read_text(), str(built), "exec")
    for f in ("train_v69.py", "cpu_precheck_v69.py", "gates_v69.py", "kink_post_v69.py", "build_kernel_v69.py"):
        ast.parse((V69 / f).read_text())
    meta = json.loads((V69 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-9" and meta["title"] == "b2-visual-v6-9"
    assert meta["code_file"] == "train_v69_kernel.py"
    assert meta["dataset_sources"] == ["hiddenslave/b2v66-head-private"]
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    a = (V69 / "kink_post_v69.py").read_text().splitlines()
    b = (JOB / "kaggle_b2_v6" / "kernel_v68" / "kink_post_v68.py").read_text().splitlines()
    assert a[1:] == b[1:], "kink_post_v69 body must match kink_post_v68"
    repo = JOB.parent.parent
    for rel in ("adapters/visual_b2.py", "visual_b2_model.py", "mirror_tied_model.py",
                "kaggle_b2_v6/kernel_v66", "kaggle_b2_v6/kernel_v67", "kaggle_b2_v6/kernel_v68",
                "kaggle_b2/train_b2_v5.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    print("  kernel build current; metadata slug b2-visual-v6-9; shared modules and adapter unchanged")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V69_OUT=str(out), V6_TMP=str(tmp), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V69_EPOCHS="1", V69_WARM_START_HEAD=str(SRC66))
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V69_RESUME", "V69_RESUME_CKPT", "V69_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V69 / "train_v69_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return json.loads((Path(out) / "results.json").read_text())


def test_v69_smoke_kernel_mixed_zoom_pair_rows():
    if not SRC66.is_file():
        print("  SKIP v6.9 smoke: head_B2v6_6.pt not present")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v69_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-9" and res["ablation"] == "B2v6.9"
    assert res["input_zoom"] == 1.0 and res["loss_weights"]["pair"] == 1.0 and res["loss_weights"]["curv"] == 0.0
    dr = res["pure_dlat_drop"]
    assert dr["train_pure_dlat_rows_after"] == 0 and dr["held_pure_dlat_rows_after"] == 0
    assert dr["train_dyaw_rows_after"] > 0 and dr["train_clean_rows_after"] > 0
    mz = res["mixed_zoom"]
    assert mz["clean_zoom"] == 1.0 and mz["dyaw_pair_zoom"] == 1.30 and mz["pair_losses"] == "L_pair only"
    assert mz["multicam_fill"] is False and res["perturbed_rows_at_zoom_1_00"] == 0
    assert res["dyaw_smear_z130"]["pass"] is True
    assert len(res["history"]) == 1
    h = res["history"][0]
    assert h["row_counts"]["train_dlat_rows"] == 0 and h["row_counts"]["dyaw_rows_seen_this_epoch"] > 0
    assert h["pair_rows_dyaw"] > 0 and h["pair_rows_dlat"] == 0
    assert h["train_curv"] == 0.0
    assert h["trunk_trainable_tensors"] == 0 and h["trunk_training_mode"] is False
    hp = res["held_pair_loss_z130_by_epoch"]
    assert hp and hp[0]["held_pair_loss_z130"] is not None and hp[0]["zoom"] == 1.30
    hg = res["held_curvature_gain_by_epoch"]
    assert hg and "median_abs_kap4_pred_over_gt" in hg[0] and hg[0].get("zoom", 1.0) == 1.0
    assert h["held_report"]["curvature_gain_zoom"] == 1.0
    ef = torch.load(ref / "head_B2v6_9.pt", weights_only=True)
    assert ef["format"] == "visual_b2-v6" and ef["arm"] == "B2v6" and ef["ablation"] == "B2v6.9"
    assert ef["input_zoom"] == 1.0 and ef["pair_zoom"] == 1.30 and ef["w_pair"] == 1.0 and ef["w_curv"] == 0.0
    assert ef["multicam_fill"] is False and ef["candidate"] == "final epoch only" and ef["lr_head"] == 5e-5
    assert ef["source_head"]["sha256"] == SRC66_SHA
    logtxt = (ref / "log.txt").read_text()
    assert "clean ZOOM 1.00" in logtxt and "pair ZOOM 1.30" in logtxt
    print(f"  v6.9 smoke: train clean {dr['train_clean_rows_after']} dyaw {dr['train_dyaw_rows_after']} dlat 0; "
          f"pair rows {h['pair_rows_dyaw']}; held pair {hp[0]['held_pair_loss_z130']:.4f}; "
          f"held kap4 {hg[0]['median_abs_kap4_pred_over_gt']}")


def test_v69_loss_routing_forced_pair_only_and_clean_only_microbatches():
    """In-process fake train, MICRO 2, permutation starts with two dyaw rows then two clean rows."""
    if not SRC66.is_file():
        print("  SKIP routing: head missing")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v69_route_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    keys = ("V6_FAKE", "V69_OUT", "V6_TMP", "V6_MICRO", "V6_ACCUM", "V69_EPOCHS",
            "V69_WARM_START_HEAD", "CUDA_VISIBLE_DEVICES", "B2_FAKE")
    env_keep = {k: os.environ.get(k) for k in keys}
    os.environ.update(V6_FAKE="1", B2_FAKE="1", V69_OUT=str(base / "out"), V6_TMP=str(base / "tmp"),
                      V6_MICRO="2", V6_ACCUM="1", V69_EPOCHS="1", V69_WARM_START_HEAD=str(SRC66),
                      CUDA_VISIBLE_DEVICES="")
    try:
        W = _load(V69 / "train_v69.py", "train_v69_route")
        assert W.MICRO == 2
        seen = []
        orig_render = W.render_rows

        def render_spy(loader, d, rows, zoom=None):
            for r in [int(x) for x in rows]:
                seen.append({"row": r, "zoom_arg": zoom, "zoom": W.row_zoom(d, r, zoom),
                             "dyaw": float(d["dyaw"][r]), "dlat": float(d["dlat"][r]),
                             "cond": int(d["cond"][r]), "frame": int(d["frame"][r])})
            return orig_render(loader, d, rows, zoom=zoom)

        state = {}
        orig_partner = W.partner_of

        def partner_spy(d, ids):
            state["d"] = d
            state["ids"] = ids.detach().cpu().clone()
            return orig_partner(d, ids)

        orig_perm = torch.randperm

        def perm_spy(n, *a, **kw):
            if "ids" not in state or kw.get("generator") is not None or len(a) > 0 and not isinstance(a[0], (str,)) and "device" not in kw and False:
                return orig_perm(n, *a, **kw)
            if int(n) != int(state["ids"].numel()):
                return orig_perm(n, *a, **kw)
            ids = state["ids"]
            d = state["d"]
            cond = d["cond"][ids]
            dyaw_local = [i for i in range(int(n)) if int(cond[i]) != 0]
            clean_local = [i for i in range(int(n)) if int(cond[i]) == 0]
            assert len(dyaw_local) >= 2 and len(clean_local) >= 2, (len(dyaw_local), len(clean_local))
            order = dyaw_local[:2] + clean_local[:2] + dyaw_local[2:] + clean_local[2:]
            assert sorted(order) == list(range(int(n)))
            t = torch.tensor(order, dtype=torch.long)
            dev = kw.get("device", None)
            if dev is not None:
                t = t.to(dev)
            return t

        W.render_rows = render_spy
        W.partner_of = partner_spy
        torch.randperm = perm_spy
        try:
            rc = W.main()
        finally:
            torch.randperm = orig_perm
            W.partner_of = orig_partner
            W.render_rows = orig_render
        assert rc == 0
        res = json.loads((base / "out" / "results.json").read_text())
        assert res["status"] == "complete", res.get("traceback")
        for s in seen:
            if s["dyaw"] != 0 or s["dlat"] != 0:
                assert abs(s["zoom"] - 1.30) < 1e-12, s
            if s["zoom_arg"] is not None and abs(float(s["zoom_arg"]) - 1.00) < 1e-12:
                assert s["cond"] == 0 and s["dyaw"] == 0.0, s
            if s["zoom_arg"] is not None and abs(float(s["zoom_arg"]) - 1.30) < 1e-12:
                assert abs(s["zoom"] - 1.30) < 1e-12, s
        assert any(abs(s["zoom"] - 1.00) < 1e-12 and s["cond"] == 0 for s in seen)
        assert any(abs(s["zoom"] - 1.30) < 1e-12 and s["cond"] != 0 for s in seen)
        assert any(abs(s["zoom"] - 1.30) < 1e-12 and s["cond"] == 0 for s in seen), "clean partner not rendered at 1.30"
        assert float(W.T5.ZOOM) == 1.00
        h = res["history"][0]
        assert math.isfinite(h["train_loss"]) and math.isfinite(h["train_pair"]) and math.isfinite(h["train_imit"])
        assert h["train_pair"] > 0 and h["train_curv"] == 0.0
        print(f"  routing smoke: renders {len(seen)}; dyaw at Z 1.30; clean partner at Z 1.30; "
              f"train_imit {h['train_imit']:.4f} train_pair {h['train_pair']:.4f}; T5.ZOOM {W.T5.ZOOM}")
    finally:
        for k, v in env_keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print("FAIL", t.__name__, type(e).__name__, e)
    print("failed", failed, "of", len(tests))
    raise SystemExit(1 if failed else 0)
