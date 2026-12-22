#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v7.1 (Idea Creator's range_iter/r11_visual_b2_v7_1_20261222.md): two-stage schedule (Stage A
epochs 1-4 frozen fresh pretrained DINOv2 + fresh random head seed 71; Stage B epochs 5-8 blocks 8-11 + norm unfrozen), Z 1.15,
dlat (-2.0, -1.5, +1.5, +2.0) m. Synthetic data, no downloads. Outputs head_B2v7_1_ep4.pt and head_B2v7_1.pt (format visual_b2-v7,
arm B2v7, ablation B2v7.1), deployed as ROVER visual_b2.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b2_v6 as T  # noqa: E402

PY = sys.executable
TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file():
    TRUNK = Path("/workspace/d1_scratch/trunk.safetensors")
V71 = JOB / "kaggle_b2_v6" / "kernel_v71"
torch.set_num_threads(2)


def _load_v71():
    spec = importlib.util.spec_from_file_location("train_b2_v7_1", V71 / "train_b2_v7_1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _top(k):
    return k.startswith("vit.norm.") or any(k.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))


def test_v71_defaults_schedule_and_grid():
    W = _load_v71()
    assert W.HEAD_FORMAT_V7 == "visual_b2-v7" and W.ARM_V7 == "B2v7" and W.ABLATION_NAME == "B2v7.1"
    assert W.HEAD_NAME == "head_B2v7_1.pt" and W.HEAD_NAME_STAGE_A == "head_B2v7_1_ep4.pt"
    assert W.ZOOM == 1.15 and W.HEAD_INIT_SEED == 71
    assert W.EPOCHS == int(os.environ.get("V71_EPOCHS", 8)) and W.STAGE_A_EPOCHS == int(os.environ.get("V71_STAGE_A_EPOCHS", 4))
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (3e-4, 0.01) and (W.LR_TRUNK, W.WD_TRUNK, W.LR_HEAD_B, W.WD_HEAD_B) == (1e-5, 0.05, 1e-4, 0.01)
    assert (W.W_PAIR, W.W_PAIR_DLAT, W.W_PAIR_DYAW, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == \
        (1.0, 1.0, 1.0, 0.5, 1.0, 0.05, 0.5, 0.0)
    assert (W.VX_ZERO_P, W.VX_JITTER_P) == (0.05, 0.35) and W.TARGET_MODE == "v5"
    assert len(W.PERTURB) == 8 and W.HELD_PERTURB == list(W.PERTURB) and W.N_PERT == 2
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-2.0, -1.5, 1.5, 2.0]
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-8, -5, 5, 8]
    src = inspect.getsource(W.main)
    assert 'held_epoch_report(m0, d, loader, "cpu")' not in src and "if resume is not None:" in src
    assert "held_epoch_report(m0, d, loader, device)" in src
    assert "rep = held_epoch_report(model, d, loader, device)" in inspect.getsource(W.train)
    print("  v7.1 defaults: Stage A 4 ep frozen head-only lr 3e-4; Stage B lr_trunk 1e-5 / lr_head 1e-4; dlat +-2/+-1.5 m; "
          "dyaw +-5/+-8 deg; seed 71; resume skips initial held report; reports on device")


def test_v71_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v71", V71 / "build_kernel_v71.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = V71 / "train_b2_v7_1_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v71/build_kernel_v71.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((V71 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v7-1" and meta["code_file"] == "train_b2_v7_1_kernel.py"
    assert meta["dataset_sources"] == [] and meta["is_private"] == "true"
    print("  v7.1 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def test_v71_earlier_kernels_and_adapter_untouched():
    repo = JOB.parent.parent
    for rel in ("kaggle_b2_v6/kernel_v7", "kaggle_b2_v6/kernel_v63", "kaggle_b2_v6/kernel_v64", "adapters/visual_b2.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    print("  kernel_v7 / kernel_v63 / kernel_v64 / adapters/visual_b2.py unchanged vs HEAD")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V71_OUT=str(out), V6_TMP=str(tmp), B2_TRUNK=str(TRUNK),
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="", V71_STAGE_A_EPOCHS="1", V71_EPOCHS="2")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V7_OUT", "V71_RESUME", "V71_RESUME_CKPT", "V71_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V71 / "train_b2_v7_1_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads((Path(out) / "results.json").read_text())


def _adapter_file(path, cache):
    from adapters.base import make_adapter
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


def _odd_brake(model):
    e = T.cpu_eval_model(model)
    g = torch.Generator().manual_seed(7)
    dd = {"a": torch.randn(16, 324, 384, generator=g).half(), "b": torch.randn(16, 324, 384, generator=g).half(),
          "u": torch.zeros(16, 8)}
    dd["u"][torch.arange(16), torch.arange(16) % 3] = 1
    dd["u"][:, 4] = 5.0
    dd["u"][:, 6] = -1.0
    ids = torch.arange(16)
    p = T.predict_cached(e, dd, ids)
    odd = float((T.predict_cached(e, dd, ids, flip=True) - MT.mirror_plan(p)).abs().max())
    brake = max(float((T.predict_cached(e, dd, ids, u_set={6: -2.0}) - p).abs().max()),
                float((T.predict_cached(e, dd, ids, u_set={6: 0.0}) - p).abs().max()))
    return odd, brake


def test_v71_smoke_two_stage_and_resume_across_boundary():
    if not TRUNK.is_file():
        print("  SKIP v7.1 smoke")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v71_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    pre = B2.TrainableTrunk(str(TRUNK), k=0).state_dict()
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v7-1" and res["stage1_skipped"] is True and res["ablation"] == "B2v7.1"
    assert [h["stage"] for h in res["history"]] == ["A", "B"]
    assert res["history"][0]["lr_trunk"] == 0.0
    for h in res["history"]:
        assert "pair_loss_dlat" in h and "pair_loss_dyaw" in h
    assert len(res["pair_loss_split_by_epoch"]) == 2
    logtxt = (ref / "log.txt").read_text()
    assert "pair_loss_dlat" in logtxt and "pair_loss_dyaw" in logtxt
    ea = torch.load(ref / "head_B2v7_1_ep4.pt", weights_only=True)
    ef = torch.load(ref / "head_B2v7_1.pt", weights_only=True)
    for ck in (ea, ef):
        assert ck["format"] == "visual_b2-v7" and ck["arm"] == "B2v7" and ck["ablation"] == "B2v7.1"
        assert ck["input_zoom"] == 1.15 and ck["mask_accel"] is True and ck["init"]["head_init_seed"] == 71
        assert len(ck["trunk_state_dict"]) == 174
        assert sorted(round(p[1], 3) for p in ck["perturbations"] if p[0] == 0.0) == [-2.0, -1.5, 1.5, 2.0]
    cha = [k for k in pre if not torch.equal(ea["trunk_state_dict"][k].float(), pre[k].float())]
    chf = [k for k in pre if not torch.equal(ef["trunk_state_dict"][k].float(), pre[k].float())]
    assert len(cha) == 0, f"Stage A must leave all 174 trunk tensors unchanged, changed {len(cha)}"
    assert len(chf) == 58 and all(_top(k) for k in chf), (len(chf), [k for k in chf if not _top(k)])
    assert any(not torch.equal(ea["state_dict"][k], ef["state_dict"][k]) for k in ef["state_dict"])
    stats = {}
    for nm in ("head_B2v7_1_ep4.pt", "head_B2v7_1.pt"):
        ad = _adapter_file(ref / nm, base / ("cache_" + nm))
        assert ad.info["format"] == "visual_b2-v7" and ad.info["arm"] == "B2v7" and ad.input_zoom == 1.15
        assert ad.model.mask_accel is True
        odd, brake = _odd_brake(ad.model)
        assert odd == 0.0 and brake == 0.0, (nm, odd, brake)
        stats[nm] = (odd, brake)

    # resume across the Stage A -> Stage B boundary: stop after epoch 1 (end of Stage A), resume for epoch 2 (Stage B)
    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(rs, base / "tmp_res", {"V71_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "head_B2v7_1_ep4.pt").is_file()
    r2 = _run(rs, base / "tmp_res", {"V71_RESUME": "1"})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    assert r2.get("held_curvature_gain_initial_skipped") == "resume"
    assert [h["stage"] for h in r2["history"]] == ["A", "B"]
    same = {}
    for nm in ("head_B2v7_1_ep4.pt", "head_B2v7_1.pt"):
        a = torch.load(ref / nm, weights_only=True)
        b = torch.load(rs / nm, weights_only=True)
        same[nm] = all(torch.equal(a[k][n], b[k][n]) for k in ("state_dict", "trunk_state_dict") for n in a[k])
        assert same[nm], nm
    for k in ("train_loss", "pair_loss_dlat", "pair_loss_dyaw"):
        assert res["history"][1][k] == r2["history"][1][k], k
    print(f"  v7.1 smoke (Stage A 1 ep, total 2 ep): Stage A end head_B2v7_1_ep4.pt trunk changed {len(cha)}/174; final "
          f"head_B2v7_1.pt trunk changed {len(chf)} (all blocks 8-11 + norm), frozen changed "
          f"{len([k for k in chf if not _top(k)])}/116; adapter loads both at zoom 1.15, odd/brake {stats}; resume across the "
          f"boundary bit-identical {same}")
