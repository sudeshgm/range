#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.8 (head-only native Z=1.00 on clean OpenScene rows only; Idea Creator
r14_visual_b2_v6_8_20261227.md). Synthetic data for the training smoke, no downloads. Output head_B2v6_8.pt (format
visual_b2-v6, arm B2v6, ablation B2v6.8, input_zoom 1.00).
Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_8.py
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
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

PY = sys.executable
V68 = JOB / "kaggle_b2_v6" / "kernel_v68"
SRC66 = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
SRC66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
SRC63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
SRC63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
HEAD67 = Path("/workspace/gpubot/b2-v6-7/head_B2v6_7.pt")
PROBE67 = Path("/workspace/gpubot/b2-v6-7/stage2-probe/a1/out/full_memzero.json")
KINK67 = Path("/workspace/gpubot/b2-v6-7/stage2-probe/a1/post/kink_guard_B2v6_7_post.json")
torch.set_num_threads(2)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v68_training_config_matches_spec():
    W = _load(V68 / "train_v68.py", "train_v68")
    assert W.HEAD_FORMAT_V6 == "visual_b2-v6" and W.ARM_V6 == "B2v6" and W.ABLATION_NAME == "B2v6.8"
    assert W.HEAD_NAME == "head_B2v6_8.pt" and W.EPOCH_HEAD_PREFIX == "head_B2v6_8_ep"
    assert W.VERDICT_NAME == "verdict_B2v6_8.json" and W.KERNEL_NAME == "b2-visual-v6-8"
    assert W.CKPT_LATEST == "ckpt_v68_latest.pt" and W.CKPT_PREFIX == "ckpt_v68_epoch"
    assert W.ZOOM == 1.00 and W.T5.ZOOM == 1.00
    assert W.TRAIN_SEED == 68 and W.HEAD_INIT_SEED == 68
    assert W.EPOCHS == int(os.environ.get("V68_EPOCHS", 4)) and W.STAGE_A_EPOCHS == W.EPOCHS
    assert W.UNFREEZE_K == 0
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (1e-4, 0.01)
    assert (W.W_PAIR, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == (0.0, 0.5, 1.0, 0.05, 0.5, 0.0)
    assert W.CONSIST_MARGIN_Y == 0.25
    assert W.TARGET_MODE == "v5"
    assert W.SOURCE_SHA256 == SRC66_SHA
    V66 = _load(JOB / "kaggle_b2_v6" / "kernel_v66" / "train_b2_v6_6.py", "train_b2_v6_6_ref")
    assert (W.VX_ZERO_P, W.VX_JITTER_P, W.VX_KEEP_P) == (V66.VX_ZERO_P, V66.VX_JITTER_P, V66.VX_KEEP_P)
    assert W.APPEARANCE_AUG == V66.APPEARANCE_AUG
    assert (W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == (V66.W_AUX, V66.W_CONSIST, V66.W_SMOOTH,
                                                                     V66.W_CURV, V66.W_HINGE)
    cfg = W.train_config()
    assert cfg["variant"] == "v6.8" and cfg["zoom"] == 1.00 and cfg["w_pair"] == 0.0 and cfg["seed"] == 68
    print("  v6.8 defaults: Z 1.00, 4 ep, seed 68, lr_head 1e-4 wd 0.01, MICRO 16 x ACCUM 4, clip 1.0, losses imit 1 / "
          "pair 0 / aux 0.5 / consist 1 (y8, 0.25 m) / smooth 0.05 / curv 0.5 / hinge 0, v5 labels, v6.6 vx jitter + augs, "
          "warm start head_B2v6_6.pt")


def _table(W):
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


def test_v68_zero_perturbation_rows():
    W = _load(V68 / "train_v68.py", "train_v68_f")
    d = _table(W)
    out, info = W.drop_perturbed_rows(d)
    assert int((d["dyaw"] != 0).sum()) > 0 and int((d["dlat"] != 0).sum()) > 0
    assert info["dyaw_rows_dropped"] == int((d["dyaw"] != 0).sum())
    assert info["dlat_rows_dropped"] == int((d["dlat"] != 0).sum())
    for k in ("dyaw", "dlat", "cond"):
        assert int((out[k] != 0).sum()) == 0, k
    keep = (d["dyaw"] == 0) & (d["dlat"] == 0) & (d["cond"] == 0)
    for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near"):
        assert torch.equal(out[k], d[k][keep]), k
    assert info["rows_after"] == int(keep.sum()) == int((d["cond"] == 0).sum())
    assert info["train_dyaw_rows_after"] == 0 and info["train_dlat_rows_after"] == 0
    assert info["held_dyaw_rows_after"] == 0 and info["held_dlat_rows_after"] == 0
    ids = torch.nonzero(out["split"] == 0).flatten()
    p = W.partner_of(out, ids)
    assert int((p != torch.arange(len(ids))).sum()) == 0, "no pair rows"
    # a table that still holds a dyaw row is refused by the training assertions: emulate by checking the drop is idempotent
    again, info2 = W.drop_perturbed_rows(out)
    assert info2["perturbed_rows_dropped"] == 0 and info2["rows_after"] == info["rows_after"]
    print(f"  perturbation filter: {info['rows_before']} rows -> {info['rows_after']} clean rows (dropped "
          f"{info['dyaw_rows_dropped']} dyaw + {info['dlat_rows_dropped']} dlat); 0 dyaw / 0 dlat rows remain; pair rows 0")


def test_v68_trunk_frozen_bit_identical_after_steps():
    if not SRC66.is_file():
        print("  SKIP trunk freeze: head_B2v6_6.pt missing")
        return
    assert _sha(SRC66) == SRC66_SHA
    W = _load(V68 / "train_v68.py", "train_v68_t")
    src, info = W.load_source_head()
    assert info["sha256"] == SRC66_SHA and info["name"] == "head_B2v6_6.pt"
    model, n_head = W.make_model(src, "cpu")
    fr = W.frozen_report(model)
    assert fr["exact"] and fr["trainable_trunk_tensors"] == 0 and fr["trainable_trunk_params"] == 0, fr
    assert not model.trunk.training and n_head == 46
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
    for _ in range(3):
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
    td = W.trunk_diff_vs(model, src["trunk_state_dict"])
    assert td["changed_tensors"] == 0 and td["max_abs_diff"] == 0.0 and td["bit_identical"], td
    if SRC63.is_file():
        assert _sha(SRC63) == SRC63_SHA
        t63 = torch.load(SRC63, map_location="cpu", weights_only=True)["trunk_state_dict"]
        td63 = W.trunk_diff_vs(model, t63)
        assert td63["changed_tensors"] == 0 and td63["max_abs_diff"] == 0.0, td63
    head_changed = sum(1 for k, v in model.head.state_dict().items() if not torch.equal(v, h0[k]))
    assert head_changed > 0
    # wrong warm start (v6.3 head) refused by sha256
    if SRC63.is_file():
        old = os.environ.get("V68_WARM_START_HEAD")
        os.environ["V68_WARM_START_HEAD"] = str(SRC63)
        try:
            W.load_source_head()
        except RuntimeError as e:
            assert "sha256" in str(e)
        else:
            raise AssertionError("v6.3 head accepted as v6.8 warm start")
        finally:
            if old is None:
                os.environ.pop("V68_WARM_START_HEAD", None)
            else:
                os.environ["V68_WARM_START_HEAD"] = old
    print(f"  trunk frozen: optimiser tensors 46 (head only); after 3 steps trunk changed {td['changed_tensors']}/174 vs v6.6 "
          f"(and vs v6.3), max abs diff {td['max_abs_diff']}; head tensors changed {head_changed}/46; v6.3 head refused")


def test_v68_kernel_build_current_and_metadata():
    Bk = _load(V68 / "build_kernel_v68.py", "bk_v68")
    built = V68 / "train_v68_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v68/build_kernel_v68.py"
    compile(built.read_text(), str(built), "exec")
    for f in ("train_v68.py", "cpu_precheck_v68.py", "gates_v68.py", "kink_post_v68.py", "build_kernel_v68.py"):
        ast.parse((V68 / f).read_text())
    meta = json.loads((V68 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-8" and meta["code_file"] == "train_v68_kernel.py"
    assert meta["dataset_sources"] == ["hiddenslave/b2v66-head-private"]
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    a = (V68 / "kink_post_v68.py").read_text().splitlines()
    b = (JOB / "kaggle_b2_v6" / "kernel_v66" / "kink_post_v66.py").read_text().splitlines()
    assert a[1:] == b, "kink_post_v68.py must be kink_post_v66.py verbatim (plus one header comment)"
    repo = JOB.parent.parent
    for rel in ("adapters/visual_b2.py", "visual_b2_model.py", "mirror_tied_model.py", "kaggle_b2_v6/kernel_v66",
                "kaggle_b2_v6/kernel_v67", "kaggle_b2/train_b2_v5.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    print("  kernel build current; scripts parse; metadata dataset", meta["dataset_sources"],
          "; kink_post_v68 == kink_post_v66 verbatim; adapter / v6.6 / v6.7 unchanged vs HEAD")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V68_OUT=str(out), V6_TMP=str(tmp), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V68_EPOCHS="2", V68_WARM_START_HEAD=str(SRC66))
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V68_RESUME", "V68_RESUME_CKPT", "V68_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V68 / "train_v68_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads((Path(out) / "results.json").read_text())


def _adapter_file(path, cache):
    from adapters.base import make_adapter
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    os.environ.pop("VISUAL_B2_HEAD", None)
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


def _odd(model):
    import mirror_tied_model as MT
    m = model.cpu().float().eval()
    g = torch.Generator().manual_seed(7)
    a = torch.randn(16, 324, 384, generator=g)
    b = torch.randn(16, 324, 384, generator=g)
    u = torch.zeros(16, 8)
    u[torch.arange(16), torch.arange(16) % 3] = 1
    u[:, 4] = 5.0
    with torch.no_grad():
        p = m.combine(a, b, u)
        pm = m.combine(b, a, MT.mirror_status(u))
    return float((pm - MT.mirror_plan(p)).abs().max())


def test_v68_smoke_kernel_clean_rows_frozen_trunk_zoom_1_roundtrip_resume():
    if not SRC66.is_file():
        print("  SKIP v6.8 smoke: head_B2v6_6.pt not present")
        return None
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v68_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    src = torch.load(SRC66, map_location="cpu", weights_only=True)
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-8" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.8"
    assert res["input_zoom"] == 1.0 and res["loss_weights"]["pair"] == 0.0
    assert res["warm_start"]["sha256"] == SRC66_SHA
    wc = res["warm_start_check"]
    assert wc["trunk_tensors_equal_source"] == 174 and wc["head_tensors_equal_source"] == 46, wc
    dr = res["perturbed_drop"]
    assert dr["perturbed_rows_dropped"] > 0 and dr["dyaw_rows_dropped"] > 0 and dr["dlat_rows_dropped"] > 0
    assert dr["train_dyaw_rows_after"] == 0 and dr["train_dlat_rows_after"] == 0 and dr["train_perturbed_rows_after"] == 0
    assert len(res["history"]) == 2
    for h in res["history"]:
        rc = h["row_counts"]
        assert rc["train_dyaw_rows"] == 0 and rc["train_dlat_rows"] == 0 and rc["train_perturbed_rows"] == 0
        assert rc["dyaw_rows_seen_this_epoch"] == 0 and rc["dlat_rows_seen_this_epoch"] == 0
        assert rc["perturbed_rows_seen_this_epoch"] == 0 and rc["pair_rows_this_epoch"] == 0
        assert h["train_pair"] == 0.0
        assert h["trunk_trainable_tensors"] == 0 and h["trunk_training_mode"] is False
        assert h["lr_trunk"] == 0.0 and h["stage"] == "A"
        assert rc["train_clean_rows"] == rc["train_rows"]
    tc = res["trunk_change"]
    assert tc["changed_tensors"] == 0 and tc["max_abs_diff"] == 0.0 and tc["bit_identical"] is True, tc
    logtxt = (ref / "log.txt").read_text()
    assert logtxt.count("data: ZOOM 1.00") == 3  # after the drop + once per epoch
    for ep in (1, 2):
        assert (ref / f"ckpt_v68_epoch{ep:02d}.pt").is_file() and (ref / f"head_B2v6_8_ep{ep:02d}.pt").is_file()
    ef = torch.load(ref / "head_B2v6_8.pt", weights_only=True)
    assert ef["format"] == "visual_b2-v6" and ef["arm"] == "B2v6" and ef["ablation"] == "B2v6.8" and ef["variant"] == "v6.8"
    assert ef["input_zoom"] == 1.0 and ef["mask_accel"] is True and ef["symmetric"] is True
    assert ef["source_head"]["sha256"] == SRC66_SHA and ef["trunk"]["frozen"] is True
    assert ef["perturbations"] == [] and ef["w_pair"] == 0.0 and ef["zoom"] == 1.0
    ch = [k for k in src["trunk_state_dict"] if not torch.equal(ef["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float())]
    assert len(ch) == 0
    head_changed = sum(1 for k in src["state_dict"] if not torch.equal(ef["state_dict"][k], src["state_dict"][k]))
    assert head_changed > 0
    ad = _adapter_file(ref / "head_B2v6_8.pt", base / "cache_ad")
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.0
    assert ad.model.mask_accel is True
    odd = _odd(ad.model)
    assert odd == 0.0, odd

    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(rs, base / "tmp_res", {"V68_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "ckpt_v68_epoch01.pt").is_file()
    r2 = _run(rs, base / "tmp_res", {"V68_RESUME_CKPT": str(rs / "ckpt_v68_epoch01.pt")})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    b = torch.load(rs / "head_B2v6_8.pt", weights_only=True)
    same = all(torch.equal(ef[k][n], b[k][n]) for k in ("state_dict", "trunk_state_dict") for n in ef[k])
    assert same
    assert res["history"][1]["train_loss"] == r2["history"][1]["train_loss"]
    print(f"  v6.8 smoke (2 ep, fake data): drop {dr['rows_before']} -> {dr['rows_after']} clean rows; trunk changed 0/174; "
          f"head tensors changed {head_changed}/46; adapter zoom {ad.input_zoom}; fp32 oddness {odd}; resume bit-identical {same}")
    return {"head": ref / "head_B2v6_8.pt", "results": ref / "results.json", "log": ref / "log.txt"}


def test_v68_cpu_precheck_thresholds():
    PC = _load(V68 / "cpu_precheck_v68.py", "pc_v68")
    assert PC.KAP_LIMIT == 1.45 and PC.SLOPE_LIMIT == -0.0345
    assert PC.X4_V4_LIMIT == 21.871309280395508 and PC.X4_V4_LIMIT >= 21.871
    assert PC.V66_SHA == SRC66_SHA and PC.V63_SHA == SRC63_SHA
    if not (SRC66.is_file() and SRC63.is_file()):
        print("  SKIP precheck run: source heads missing")
        return
    base = Path(tempfile.mkdtemp(prefix="b2v68_pre_", dir="/tmp"))
    sm = test_v68_smoke_kernel_clean_rows_frozen_trunk_zoom_1_roundtrip_resume.__globals__.get("_SMOKE")
    if sm is None:
        print("  SKIP precheck run: smoke output missing")
        return
    out = base / "pre.json"
    r = subprocess.run([PY, str(V68 / "cpu_precheck_v68.py"), "--head", str(sm["head"]), "--results", str(sm["results"]),
                        "--log", str(sm["log"]), "--out", str(out)], capture_output=True, text=True, timeout=1800)
    d = json.loads(out.read_text())
    c = d["checks"]
    assert c["trunk_identical_to_v66"] and c["trunk_identical_to_v63"]
    assert c["checkpoint_meta_ok"] and c["loaded_input_zoom_1_00"] and c["oddness_fp32_eq_0"]
    assert c["training_log_zoom_1_00_zero_dyaw_dlat_rows"], d["check3_training_log"]
    assert (r.returncode == 0) == (d["verdict"] == "PASS")
    assert d["verdict"] == ("PASS" if all(c.values()) else "FAIL")
    hm = d["head_minus10_report"]["head_minus10_h1_ego_deg"]
    assert [x[0] for x in hm] == [40, 100, 200, 350, 450, 540] and all(x[1] is not None for x in hm)
    # thresholds are applied as specified
    ev = d["renders_eval"]
    assert c["median_abs_kap_over_road_le_1_45"] == (ev["median_abs_kap_over_road"] <= 1.45)
    assert c["lat_slope_le_minus_0_0345"] == (ev["lat_slope"] <= -0.0345)
    assert c["lat_slope_not_positive"] == (not ev["lat_slope"] > 0)
    assert c["median_plan_x4_v4_le_21_871"] == (ev["median_plan_x4_v4"] <= 21.871309280395508)
    # missing training results / log -> check 3 fails
    out2 = base / "pre2.json"
    subprocess.run([PY, str(V68 / "cpu_precheck_v68.py"), "--head", str(sm["head"]), "--out", str(out2)],
                   capture_output=True, text=True, timeout=1800)
    d2 = json.loads(out2.read_text())
    assert d2["checks"]["training_log_zoom_1_00_zero_dyaw_dlat_rows"] is False and d2["verdict"] == "FAIL"
    # a log that reports dyaw rows -> check 3 fails
    bad_log = base / "bad_log.txt"
    bad_log.write_text(Path(sm["log"]).read_text().replace("dyaw rows 0", "dyaw rows 3"))
    out3 = base / "pre3.json"
    subprocess.run([PY, str(V68 / "cpu_precheck_v68.py"), "--head", str(sm["head"]), "--results", str(sm["results"]),
                    "--log", str(bad_log), "--out", str(out3)], capture_output=True, text=True, timeout=1800)
    d3 = json.loads(out3.read_text())
    assert d3["check3_training_log"]["log_zoom_1_00_zero_dyaw_dlat_rows"] is False and d3["verdict"] == "FAIL"
    # v6.7 head (zoom 1.00 but ablation B2v6.6 metadata, no v6.8 training log) is not a v6.8 checkpoint
    if HEAD67.is_file():
        out4 = base / "pre4.json"
        subprocess.run([PY, str(V68 / "cpu_precheck_v68.py"), "--head", str(HEAD67), "--out", str(out4)],
                       capture_output=True, text=True, timeout=1800)
        d4 = json.loads(out4.read_text())
        assert d4["checks"]["checkpoint_meta_ok"] is False and d4["verdict"] == "FAIL"
        assert abs(d4["renders_eval"]["median_plan_x4_v4"] - 21.871309280395508) < 1e-6
        assert d4["checks"]["median_plan_x4_v4_le_21_871"] is True  # equal to v6.7 is not longer than v6.7
    print(f"  cpu_precheck_v68 on smoke head: verdict {d['verdict']} (fake-data head; render checks "
          f"kap {ev['median_abs_kap_over_road']:.3f}, slope {ev['lat_slope']:.4f}, x4 v4 {ev['median_plan_x4_v4']:.3f}); "
          f"trunk 0 diffs vs v6.6 and v6.3; check 3 passes with results+log, fails when missing or dyaw rows logged; "
          f"head -10 h1 reported {hm}")


def _gates(probe_rows, kink: Path, pre: dict | None, work: Path):
    d = Path(tempfile.mkdtemp(prefix="g_", dir=work))
    (d / "full_memzero.json").write_text(json.dumps(probe_rows))
    args = [PY, str(V68 / "gates_v68.py"), str(d), str(kink)]
    if pre is not None:
        pp = d / "pre.json"
        pp.write_text(json.dumps(pre))
        args.append(str(pp))
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((d / "gates_b2v68_stage2.json").read_text())


def _lat_plus_pairs(rows):
    idx = {(float(r["s_req"]), float(r["lat_req"]), float(r["head_deg"]), r["cmd"], float(r["v"])): r for r in rows}
    out = []
    for k, r in idx.items():
        if k[1] == 4.0 and k[2] == 0.0:
            b = idx.get((k[0], 0.0, 0.0, k[3], k[4]))
            if b is not None:
                out.append((r, b, -(float(r["plan_y4_m"]) - float(b["plan_y4_m"])) / 4.0))
    return out


def _set_sign(rows, positive: bool, pick):
    """Flip the lat+ y4 response of the chosen pair by mirroring plan_y4 of the lat+ row about its baseline."""
    for r, b, resp in _lat_plus_pairs(rows):
        if pick(r, b, resp) and ((resp > 0) != positive):
            r["plan_y4_m"] = 2.0 * float(b["plan_y4_m"]) - float(r["plan_y4_m"])
            return True
    return False


def test_v68_gates_launch_rule():
    if not (PROBE67.is_file() and KINK67.is_file()):
        print("  SKIP gates test: v6.7 Stage 2 probe output not present")
        return
    work = Path(tempfile.mkdtemp(prefix="b2v68_g_", dir="/tmp"))
    base = json.loads(PROBE67.read_text())
    pre_pass, pre_fail = {"verdict": "PASS"}, {"verdict": "FAIL"}

    def clone():
        return json.loads(json.dumps(base))

    # v6.7 probe: 6/7, only g2_lat+ fails at sign 0.500 -> v6.8 exception -> GO
    g = _gates(base, KINK67, pre_pass, work)
    assert g["failed_gates"] == ["g2_lat+"] and g["g2_lat_plus_sign"] == 0.5, (g["failed_gates"], g["g2_lat_plus_sign"])
    assert g["launch_ok"] is True and g["g2_lat_plus_exception_used"] is True
    assert g["diagnostic_head_minus10_h1_ego_deg"] and g["diagnostic_head_plus10_h1_ego_deg"]
    assert g["diagnostic_lat_slope_mean"] is not None
    # precheck FAIL or missing -> NO-GO
    assert _gates(base, KINK67, pre_fail, work)["launch_ok"] is False
    assert _gates(base, KINK67, None, work)["launch_ok"] is False

    # g2 sign just below 0.500 (flip one positive lat+ response: 17/36 = 0.472) and still the only failure -> NO-GO
    rows = clone()["rows"]
    flipped = [False]

    def pick_pos(r, b, resp):
        if resp > 0 and not flipped[0]:
            flipped[0] = True
            return True
        return False
    assert _set_sign(rows, False, pick_pos)
    gl = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert gl["g2_lat_plus_sign"] < 0.5 and gl["gates"]["g2_lat+"]["pass"] is False
    assert gl["failed_gates"] == ["g2_lat+"], gl["failed_gates"]
    assert gl["launch_ok"] is False and gl["g2_lat_plus_exception_used"] is False

    # g2 passes (make every lat+ response positive, keep median > 0) and all others pass -> GO, exception not used
    rows = clone()["rows"]
    while _set_sign(rows, True, lambda r, b, resp: resp <= 0):
        pass
    gp = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert gp["gates"]["g2_lat+"]["pass"] is True, gp["gates"]["g2_lat+"]
    assert gp["all_7_pass"] is True and gp["launch_ok"] is True and gp["g2_lat_plus_exception_used"] is False

    # g2 at 0.500 but another gate fails -> NO-GO
    rows = clone()["rows"]
    for r in rows:
        if r["cmd"] == "STRAIGHT" and float(r["v"]) == 4.0 and float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0:
            r["kappa_mean_deg_per_m"] = 1.6 * float(r["road_kappa_deg_per_m"])
    g4 = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert g4["gates"]["g4_straight"]["pass"] is False and g4["launch_ok"] is False

    rows = clone()["rows"]
    for r in rows:
        if float(r["v"]) == 4.0:
            r["arc2s_m"] = 0.9 * 2.0 * 4.0
    g6 = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert g6["gates"]["g6_speed"]["pass"] is False and g6["launch_ok"] is False

    k = json.loads(KINK67.read_text())
    k["stage2_kink_guard"]["RIGHT"]["median"] = 1.9
    kp = work / "kink_bad.json"
    kp.write_text(json.dumps(k))
    g7 = _gates(base, kp, pre_pass, work)
    assert g7["gates"]["g7_kink"]["pass"] is False and g7["launch_ok"] is False

    # kill: RIGHT donut median |kappa| > 1.50
    rows = clone()["rows"]
    for r in rows:
        if r["cmd"] == "RIGHT" and float(r["v"]) == 4.0 and float(r["lat_req"]) == 0.0 and float(r["head_deg"]) == 0.0:
            r["kappa_mean_deg_per_m"] = 1.6
    gk = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert gk["any_kill"] is True and gk["launch_ok"] is False

    # g2 passes but gate 1 fails -> NO-GO
    rows = clone()["rows"]
    while _set_sign(rows, True, lambda r, b, resp: resp <= 0):
        pass
    idx = {(float(r["s_req"]), float(r["lat_req"]), float(r["head_deg"]), r["cmd"], float(r["v"])): r for r in rows}

    def y4_road(q):
        p = math.radians(float(q["head_deg"]))
        return -float(q["plan_x4_m"]) * math.sin(p) + float(q["plan_y4_m"]) * math.cos(p)
    flipped = 0
    for k, r in idx.items():
        if k[2] == 10.0 and flipped < 12:
            b = idx.get((k[0], k[1], 0.0, k[3], k[4]))
            if b is None:
                continue
            resp = -(y4_road(r) - y4_road(b)) / 10.0
            if resp > 0:
                target = 2.0 * y4_road(b) - y4_road(r)
                p = math.radians(10.0)
                r["plan_y4_m"] = (target + float(r["plan_x4_m"]) * math.sin(p)) / math.cos(p)
                flipped += 1
    g1 = _gates({"rows": rows}, KINK67, pre_pass, work)
    assert g1["gates"]["g1_yaw"]["pass"] is False, g1["gates"]["g1_yaw"]
    assert g1["launch_ok"] is False

    # g2_lat+ sign reported as 0.499 (167/335 after adding synthetic lat+ pairs at unused speeds v >= 8, which no gate
    # reads), the only failed gate -> NO-GO; the same construction at 168/335 = 0.501 -> GO by the exception
    def with_pairs(n_total, n_pos):
        d = clone()
        rows = d["rows"]
        pairs = _lat_plus_pairs(rows)
        pos = [pr for pr in pairs if pr[2] > 0]
        neg = [pr for pr in pairs if pr[2] <= 0]
        assert len(pairs) == 36 and len(pos) == 18
        extra = n_total - 36
        extra_pos = n_pos - 18
        v_new = 8.0
        for i in range(extra):
            src_r, src_b, _ = (pos[i % len(pos)] if i < extra_pos else neg[i % len(neg)])
            for src in (src_r, src_b):
                c = json.loads(json.dumps(src))
                c["v"] = v_new
                rows.append(c)
            v_new += 1.0
        return d
    g499 = _gates(with_pairs(335, 167), KINK67, pre_pass, work)
    assert g499["g2_lat_plus_sign"] == 0.499, g499["g2_lat_plus_sign"]
    assert g499["failed_gates"] == ["g2_lat+"], g499["failed_gates"]
    assert g499["launch_ok"] is False
    g501 = _gates(with_pairs(335, 168), KINK67, pre_pass, work)
    assert g501["g2_lat_plus_sign"] == 0.501, g501["g2_lat_plus_sign"]
    assert g501["failed_gates"] == ["g2_lat+"], g501["failed_gates"]
    assert g501["launch_ok"] is True and g501["g2_lat_plus_exception_used"] is True

    print(f"  gates_v68: v6.7 probe g2 0.500 only miss -> GO (exception); g2 {gl['g2_lat_plus_sign']} only miss -> NO-GO; "
          f"7/7 -> GO; precheck FAIL/missing, gate 4, gate 6, gate 7, kill -> NO-GO; gate 1 fail -> NO-GO; g2 0.499 only miss -> NO-GO; g2 0.501 only miss -> GO")


if __name__ == "__main__":
    order = ["test_v68_training_config_matches_spec", "test_v68_zero_perturbation_rows",
             "test_v68_trunk_frozen_bit_identical_after_steps", "test_v68_kernel_build_current_and_metadata",
             "test_v68_smoke_kernel_clean_rows_frozen_trunk_zoom_1_roundtrip_resume",
             "test_v68_cpu_precheck_thresholds", "test_v68_gates_launch_rule"]
    fails = 0
    for name in order:
        print(name, flush=True)
        try:
            r = globals()[name]()
            if name.endswith("roundtrip_resume") and r is not None:
                globals()["_SMOKE"] = r
            print("  PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            fails += 1
            print("  FAIL", repr(e), flush=True)
    print(f"{len(order) - fails}/{len(order)} passed")
    raise SystemExit(1 if fails else 0)
