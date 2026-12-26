#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.6 (frozen v6.3 trunk, head-only, no pure-dlat rows; Idea Creator
r12_visual_b2_v6_6_20261226.md). Synthetic data, no downloads. Output head_B2v6_6.pt (format visual_b2-v6, arm B2v6,
ablation B2v6.6, input_zoom 1.30). Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_6.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import mirror_tied_model as MT
import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

PY = sys.executable
V66 = JOB / "kaggle_b2_v6" / "kernel_v66"
V65 = JOB / "kaggle_b2_v6" / "kernel_v65"
SRC63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
SRC63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_v66_defaults_match_spec():
    W = _load(V66 / "train_b2_v6_6.py", "train_b2_v6_6")
    assert W.HEAD_FORMAT_V6 == "visual_b2-v6" and W.ARM_V6 == "B2v6" and W.ABLATION_NAME == "B2v6.6"
    assert W.HEAD_NAME == "head_B2v6_6.pt" and W.EPOCH_HEAD_PREFIX == "head_B2v6_6_ep"
    assert W.VERDICT_NAME == "verdict_B2v6_6.json" and W.KERNEL_NAME == "b2-visual-v6-6"
    assert W.CKPT_LATEST == "ckpt_v66_latest.pt" and W.CKPT_PREFIX == "ckpt_v66_epoch"
    assert W.ZOOM == 1.30 and W.T5.ZOOM == 1.30
    assert W.TRAIN_SEED == 66 and W.HEAD_INIT_SEED == 66
    assert W.EPOCHS == int(os.environ.get("V66_EPOCHS", 4)) and W.STAGE_A_EPOCHS == W.EPOCHS
    assert W.UNFREEZE_K == 0
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (1e-4, 0.01)
    assert (W.W_PAIR, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == (1.0, 0.5, 1.0, 0.05, 0.5, 0.0)
    assert W.CONSIST_MARGIN_Y == 0.25
    assert (W.VX_ZERO_P, W.VX_JITTER_P, W.VX_KEEP_P) == (0.05, 0.35, 0.60) and W.TARGET_MODE == "v5"
    assert os.environ.get("V6_SKIP_STAGE1") == "1"
    assert W.SOURCE_SHA256 == SRC63_SHA
    assert W.N_PERT == 2 and len(W.PERTURB) == 8
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-2.0, -1.0, 1.0, 2.0]  # v6.3 pool
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-10, -5, 5, 10]
    assert len(W.DYAW_ONLY) == 4 and all(dl == 0.0 for _, dl in W.DYAW_ONLY)
    # v6.3 renderer unchanged (no horizon-clamp patch)
    assert W.T5.perturb_stack is W.T5._perturb_stack_unclamped
    V63 = _load(JOB / "kaggle_b2_v6" / "kernel_v63" / "train_b2_v6_3.py", "train_b2_v6_3")
    assert list(W.PERTURB) == list(V63.PERTURB), (W.PERTURB, V63.PERTURB)
    assert (W.VX_ZERO_P, W.VX_JITTER_P, W.VX_KEEP_P) == (V63.VX_ZERO_P, V63.VX_JITTER_P, V63.VX_KEEP_P)
    assert W.APPEARANCE_AUG == V63.APPEARANCE_AUG
    print("  v6.6 defaults: Z 1.30, 4 ep, seed 66, lr_head 1e-4 wd 0.01, MICRO 16 x ACCUM 4, clip 1.0, losses "
          "imit 1 / pair 1 / aux 0.5 / consist 1 (y8, 0.25 m) / smooth 0.05 / curv 0.5 / hinge 0, v5 labels, v6.3 pool + augs")


def _table(W):
    """Synthetic v6.3-style view table: 40 train frames (clean + 2 draws) and 6 held near-straight frames (clean + 8)."""
    t = W.ViewTable(10000)
    rng = np.random.default_rng(0)
    rows = []
    for fid in range(40):
        rows.append({"u": np.zeros(8, np.float32), "y": np.zeros((8, 3), np.float32), "fid": fid, "held": False,
                     "near_straight": True, "vx": 4.0})
    for fid in range(100, 106):
        rows.append({"u": np.zeros(8, np.float32), "y": np.zeros((8, 3), np.float32), "fid": fid, "held": True,
                     "near_straight": True, "vx": 4.0})
    orig = W.T5.is_moving
    W.T5.is_moving = lambda r: True
    try:
        W.build_view_table(rows, t, rng)
    finally:
        W.T5.is_moving = orig
    return t.tensors()


def test_v66_pure_dlat_filter():
    W = _load(V66 / "train_b2_v6_6.py", "train_b2_v6_6_f")
    d = _table(W)
    out, info = W.drop_pure_dlat_rows(d)
    before_dlat = int((d["dlat"] != 0).sum())
    assert before_dlat > 0
    assert info["pure_dlat_rows_dropped"] == before_dlat
    assert int((out["dlat"] != 0).sum()) == 0
    keep = d["dlat"] == 0
    for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near"):
        assert torch.equal(out[k], d[k][keep]), k
    # clean and dyaw rows kept intact
    assert int((out["cond"] == 0).sum()) == int((d["cond"] == 0).sum())
    assert int((out["dyaw"] != 0).sum()) == int((d["dyaw"] != 0).sum()) > 0
    # dyaw pairs intact: every kept perturbed training row still finds its clean partner
    ids_b = torch.nonzero(d["split"] == 0).flatten()
    ids_a = torch.nonzero(out["split"] == 0).flatten()
    pb, pa = W.partner_of(d, ids_b), W.partner_of(out, ids_a)
    dyaw_pairs_before = sum(1 for n, r in enumerate(ids_b.tolist()) if pb[n] != n and float(d["dyaw"][r]) != 0)
    dyaw_pairs_after = sum(1 for n, r in enumerate(ids_a.tolist()) if pa[n] != n and float(out["dyaw"][r]) != 0)
    dlat_pairs_after = sum(1 for n, r in enumerate(ids_a.tolist()) if pa[n] != n and float(out["dlat"][r]) != 0)
    assert dyaw_pairs_before == dyaw_pairs_after > 0 and dlat_pairs_after == 0
    for n, r in enumerate(ids_a.tolist()):
        if pa[n] != n:
            assert int(out["frame"][r]) == int(out["frame"][ids_a[pa[n]]]) and int(out["cond"][ids_a[pa[n]]]) == 0
    print(f"  pure-dlat filter: {info['rows_before']} rows -> {info['rows_after']} (dropped {before_dlat} pure-dlat; "
          f"train dropped {info['train_pure_dlat_rows_dropped']}, held dropped {info['held_pure_dlat_rows_dropped']}); "
          f"clean kept {int((out['cond'] == 0).sum())}, dyaw kept {int((out['dyaw'] != 0).sum())}, "
          f"dyaw pairs {dyaw_pairs_after}/{dyaw_pairs_before}, dlat pairs after {dlat_pairs_after}")


def test_v66_trunk_frozen_bit_identical_after_steps():
    if not SRC63.is_file():
        print("  SKIP trunk freeze: head_B2v6_3.pt missing")
        return
    assert _sha(SRC63) == SRC63_SHA
    W = _load(V66 / "train_b2_v6_6.py", "train_b2_v6_6_t")
    src = torch.load(SRC63, map_location="cpu", weights_only=True)
    model, n_head = W.make_model(src, "cpu")
    fr = W.frozen_report(model)
    assert fr["exact"] and fr["trainable_trunk_tensors"] == 0 and fr["trainable_trunk_params"] == 0, fr
    assert not model.trunk.training
    assert n_head == 46
    assert W.trunk_diff_vs(model, src["trunk_state_dict"])["max_abs_diff"] == 0.0
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": head_params, "lr": W.LR_HEAD, "weight_decay": W.WD_HEAD}])
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not (opt_ids & {id(p) for p in model.trunk.parameters()})
    assert sum(len(g["params"]) for g in opt.param_groups) == 46
    import train_b1 as B1
    g = torch.Generator().manual_seed(3)
    h0 = {k: v.clone() for k, v in model.head.state_dict().items()}
    model.head.train()
    model.trunk.eval()
    for step in range(3):
        x = torch.rand(2, 3, MT.TRUNK_H, MT.TRUNK_W, generator=g)
        with torch.no_grad():
            a = model.trunk(x)
            b = model.trunk(torch.flip(x, dims=[-1]))
        u = torch.zeros(2, 8)
        u[:, 1] = 1
        u[:, 4] = 4.0
        p = model.combine(a, b, u)
        y = torch.zeros(2, 8, 3)
        y[..., 0] = torch.arange(1, 9) * 2.0
        y[..., 1] = 0.3
        loss = B1.loss_fn(p, y) + 0.05 * W.smoothness_loss(p)
        opt.zero_grad()
        loss.backward()
        assert all(q.grad is None for q in model.trunk.parameters())
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        model.trunk.train()  # a stray train() call must not matter for weights; restore eval as the trainer does
        model.trunk.eval()
    td = W.trunk_diff_vs(model, src["trunk_state_dict"])
    assert td["changed_tensors"] == 0 and td["max_abs_diff"] == 0.0 and td["bit_identical"], td
    head_changed = sum(1 for k, v in model.head.state_dict().items() if not torch.equal(v, h0[k]))
    assert head_changed > 0
    print(f"  trunk frozen: {fr}; optimiser tensors {sum(len(gg['params']) for gg in opt.param_groups)} (head only); after 3 "
          f"steps trunk changed {td['changed_tensors']}/{td['trunk_tensors']} max abs diff {td['max_abs_diff']}; "
          f"head tensors changed {head_changed}/46")


def test_v66_kernel_build_current_and_metadata():
    Bk = _load(V66 / "build_kernel_v66.py", "bk_v66")
    built = V66 / "train_b2_v6_6_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v66/build_kernel_v66.py"
    ast.parse(built.read_text())
    compile(built.read_text(), str(built), "exec")
    for f in ("train_b2_v6_6.py", "cpu_precheck_v66.py", "gates_v66.py", "kink_post_v66.py"):
        ast.parse((V66 / f).read_text())
    meta = json.loads((V66 / "kernel-metadata.json").read_text())
    ref = json.loads((V65 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-6" and meta["code_file"] == "train_b2_v6_6_kernel.py"
    assert meta["dataset_sources"] == ref["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    print("  v6.6 kernel build current + deterministic; AST ok; dataset", meta["dataset_sources"], "; kernel sha256", _sha(built))


def test_v66_earlier_kernels_and_adapter_untouched():
    repo = JOB.parent.parent
    for rel in ("kaggle_b2_v6/kernel_v63", "kaggle_b2_v6/kernel_v64", "kaggle_b2_v6/kernel_v65", "kaggle_b2_v6/kernel_v7",
                "kaggle_b2_v6/kernel_v71", "kaggle_b2_v6/kernel_v72", "kaggle_b2/train_b2_v5.py", "kaggle_b1/train_b1.py",
                "adapters/visual_b2.py", "visual_b2_model.py", "mirror_tied_model.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    bad = [l for l in st if not l.startswith("??") and "kernel_v66" not in l and "test_visual_b2_v6_6" not in l]
    assert not bad, bad
    print("  kernel_v63..v65 / v7x / shared loaders / adapters/visual_b2.py / model files unchanged vs HEAD")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V66_OUT=str(out), V6_TMP=str(tmp), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V66_EPOCHS="2", V66_WARM_START_HEAD=str(SRC63))
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V66_RESUME", "V66_RESUME_CKPT", "V66_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V66 / "train_b2_v6_6_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads((Path(out) / "results.json").read_text())


def _adapter_file(path, cache):
    sys.path.insert(0, str(JOB))
    from adapters.base import make_adapter
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


def _odd_brake(model):
    import mirror_tied_model as MT
    m = model.cpu().float().eval()
    g = torch.Generator().manual_seed(7)
    a = torch.randn(16, 324, 384, generator=g)
    b = torch.randn(16, 324, 384, generator=g)
    u = torch.zeros(16, 8)
    u[torch.arange(16), torch.arange(16) % 3] = 1
    u[:, 4] = 5.0
    u[:, 6] = -1.0
    with torch.no_grad():
        p = m.combine(a, b, u)
        pm = m.combine(b, a, MT.mirror_status(u))
        odd = float((pm - MT.mirror_plan(p)).abs().max())
        br = 0.0
        for ax in (-2.0, 0.0):
            ub = u.clone()
            ub[:, 6] = ax
            br = max(br, float((m.combine(a, b, ub) - p).abs().max()))
    return odd, br


def test_v66_smoke_kernel_frozen_trunk_no_dlat_roundtrip_resume():
    if not SRC63.is_file():
        print("  SKIP v6.6 smoke: head_B2v6_3.pt not present")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v66_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    src = torch.load(SRC63, map_location="cpu", weights_only=True)
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-6" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.6"
    wc = res["warm_start_check"]
    assert wc["trunk_tensors_equal_source"] == 174 and wc["head_tensors_equal_source"] == 46, wc
    assert res["warm_start"]["sha256"] == SRC63_SHA
    dr = res["pure_dlat_drop"]
    assert dr["pure_dlat_rows_dropped"] > 0 and dr["train_pure_dlat_rows_after"] == 0 and dr["held_pure_dlat_rows_after"] == 0
    assert len(res["history"]) == 2
    for h in res["history"]:
        rc = h["row_counts"]
        assert rc["train_pure_dlat_rows"] == 0 and rc["held_pure_dlat_rows"] == 0
        assert rc["pure_dlat_rows_seen_this_epoch"] == 0 and rc["pair_rows_pure_dlat_this_epoch"] == 0
        assert h["pair_rows_dlat"] == 0 and h["pair_rows_dyaw"] > 0
        assert h["trunk_trainable_tensors"] == 0 and h["trunk_training_mode"] is False
        assert h["lr_trunk"] == 0.0 and h["stage"] == "A"
        assert rc["train_clean_rows"] + rc["train_dyaw_rows"] == rc["train_rows"]
    tc = res["trunk_change"]
    assert tc["changed_tensors"] == 0 and tc["max_abs_diff"] == 0.0 and tc["bit_identical"] is True, tc
    logtxt = (ref / "log.txt").read_text()
    assert logtxt.count("row counts:") == 2
    for ep in (1, 2):
        assert (ref / f"ckpt_v66_epoch{ep:02d}.pt").is_file() and (ref / f"head_B2v6_6_ep{ep:02d}.pt").is_file()
    assert (ref / "ckpt_v66_latest.pt").is_file() and (ref / "verdict_B2v6_6.json").is_file()
    ef = torch.load(ref / "head_B2v6_6.pt", weights_only=True)
    assert ef["format"] == "visual_b2-v6" and ef["arm"] == "B2v6" and ef["ablation"] == "B2v6.6" and ef["variant"] == "v6.6"
    assert ef["input_zoom"] == 1.30 and ef["mask_accel"] is True and ef["symmetric"] is True
    assert ef["source_head"]["sha256"] == SRC63_SHA and ef["trunk"]["frozen"] is True
    assert all(dl == 0.0 for _, dl in ef["perturbations"])
    assert len(ef["trunk_state_dict"]) == 174 and len(ef["state_dict"]) == 46
    ch = [k for k in src["trunk_state_dict"] if not torch.equal(ef["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float())]
    mx = max(float((ef["trunk_state_dict"][k].double() - src["trunk_state_dict"][k].double()).abs().max())
             for k in src["trunk_state_dict"] if src["trunk_state_dict"][k].is_floating_point())
    assert len(ch) == 0 and mx == 0.0, (len(ch), mx)
    head_changed = sum(1 for k in src["state_dict"] if not torch.equal(ef["state_dict"][k], src["state_dict"][k]))
    assert head_changed > 0
    e2 = torch.load(ref / "head_B2v6_6_ep02.pt", weights_only=True)
    assert e2["epoch"] == 2 and all(torch.equal(e2[k][n], ef[k][n]) for k in ("state_dict", "trunk_state_dict") for n in ef[k])
    # adapter round-trip (SETUP=v3 MODE=mars ROVER=visual_b2 path loads through adapters/visual_b2.py)
    ad = _adapter_file(ref / "head_B2v6_6.pt", base / "cache_ad")
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.30
    assert ad.model.mask_accel is True
    odd, brake = _odd_brake(ad.model)
    assert odd == 0.0 and brake == 0.0, (odd, brake)
    ad3 = _adapter_file(SRC63, base / "cache_63")
    odd63, _ = _odd_brake(ad3.model)
    assert odd63 == 0.0
    ck63 = torch.load(SRC63, weights_only=True)
    same63 = all(torch.equal(ad3_t, ck63["trunk_state_dict"][k].float()) for k, ad3_t in
                 ((k, v.cpu().float()) for k, v in ad3.model.trunk.state_dict().items()))
    assert same63

    # resume from epoch 1
    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(rs, base / "tmp_res", {"V66_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "ckpt_v66_epoch01.pt").is_file()
    r2 = _run(rs, base / "tmp_res", {"V66_RESUME_CKPT": str(rs / "ckpt_v66_epoch01.pt")})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    b = torch.load(rs / "head_B2v6_6.pt", weights_only=True)
    same = all(torch.equal(ef[k][n], b[k][n]) for k in ("state_dict", "trunk_state_dict") for n in ef[k])
    assert same
    for k in ("train_loss", "pair_loss_dyaw"):
        assert res["history"][1][k] == r2["history"][1][k], k
    print(f"  v6.6 smoke (2 ep, fake data): drop {json.dumps(dr)}; per-epoch row counts "
          f"{[h['row_counts'] for h in res['history']]}; trunk changed {len(ch)}/174, max abs diff {mx}; head tensors changed "
          f"{head_changed}/46; adapter format {ad.info['format']} arm {ad.info['arm']} zoom {ad.input_zoom}; fp32 oddness "
          f"{odd} (v6.3 {odd63}) braking {brake}; ep02 head == final {True}; resume bit-identical {same}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    order = ["test_v66_defaults_match_spec", "test_v66_pure_dlat_filter", "test_v66_trunk_frozen_bit_identical_after_steps",
             "test_v66_kernel_build_current_and_metadata", "test_v66_earlier_kernels_and_adapter_untouched",
             "test_v66_smoke_kernel_frozen_trunk_no_dlat_roundtrip_resume"]
    fails = 0
    for name in order:
        print(name, flush=True)
        try:
            globals()[name]()
            print("  PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            fails += 1
            print("  FAIL", repr(e), flush=True)
    print(f"{len(order) - fails}/{len(order)} passed")
    raise SystemExit(1 if fails else 0)
