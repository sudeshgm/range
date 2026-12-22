#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.5 (Z = 1.30, warm start head_B2v6_3.pt trunk + head, blocks 8-11 + norm unfrozen, 6 epochs,
seed 65, horizon-clamped dlat +-1.0/+-1.5 m, dyaw +-5/+-10 deg). Synthetic data, no downloads. Output head_B2v6_5.pt (format
visual_b2-v6, arm B2v6, ablation B2v6.5, input_zoom 1.30).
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

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

import cv2  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402
import train_b2_v6 as T  # noqa: E402

PY = sys.executable
V65 = JOB / "kaggle_b2_v6" / "kernel_v65"
SRC63 = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
SRC63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load_v65():
    return _load(V65 / "train_b2_v6_5.py", "train_b2_v6_5")


def _top(k):
    return k.startswith("vit.norm.") or any(k.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))


def _stack(seed=1):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (810, 480, 3), dtype=np.uint8), (0, 0), 2)


def _cam(stack, cam):
    k = B1.CAMS.index(cam)
    return np.ascontiguousarray(stack[k * 270:(k + 1) * 270])


def _unclamped_cam(stack, cam, dlat):
    return cv2.warpPerspective(_cam(stack, cam), B1.perturb_homography(cam, 0.0, dlat), (480, 270),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _clamped_cam(W, stack, cam, dlat):
    a = W._HORIZON_ALPHA[cam]
    return (1.0 - a) * _cam(stack, cam).astype(np.float32) + a * _unclamped_cam(stack, cam, dlat)


def test_v65_defaults_schedule_and_grid():
    W = _load_v65()
    assert W.HEAD_FORMAT_V6 == "visual_b2-v6" and W.ARM_V6 == "B2v6" and W.ABLATION_NAME == "B2v6.5"
    assert W.HEAD_NAME == "head_B2v6_5.pt" and W.VERDICT_NAME == "verdict_B2v6_5.json"
    assert W.CKPT_LATEST == "ckpt_v65_latest.pt" and W.CKPT_PREFIX == "ckpt_v65_epoch"
    assert W.ZOOM == 1.30 and W.T5.ZOOM == 1.30 and W.TRAIN_SEED == 65
    assert W.EPOCHS == int(os.environ.get("V65_EPOCHS", 6)) and W.STAGE_A_EPOCHS == 0 and W.UNFREEZE_K == 4
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_TRUNK, W.WD_TRUNK, W.LR_HEAD_B, W.WD_HEAD_B) == (1e-5, 0.05, 1e-4, 0.01)
    assert (W.W_PAIR, W.W_PAIR_DLAT, W.W_PAIR_DYAW, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == \
        (1.0, 1.0, 1.0, 0.5, 1.0, 0.05, 0.5, 0.0)
    assert W.CONSIST_MARGIN_Y == 0.25
    assert (W.VX_ZERO_P, W.VX_JITTER_P) == (0.05, 0.35) and W.TARGET_MODE == "v5"
    assert (W.GAIN_MIN_ARC_M, W.GAIN_MIN_VX, W.KAPPA_GAIN_MIN) == (6.0, 1.5, 0.10)
    assert os.environ.get("V6_SKIP_STAGE1") == "1"
    assert len(W.PERTURB) == 8 and W.HELD_PERTURB == list(W.PERTURB) and W.N_PERT == 2
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-1.5, -1.0, 1.0, 1.5]
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-10, -5, 5, 10]
    src = inspect.getsource(W.main)
    assert 'held_epoch_report(m0, d, loader, "cpu")' not in src and "if resume is not None:" in src
    assert "held_epoch_report(m0, d, loader, device)" in src
    assert "seed: int = TRAIN_SEED" in inspect.getsource(W.train)
    cfg = W.train_config()
    assert cfg["variant"] == "v6.5" and cfg["zoom"] == 1.30 and cfg["dlat_warp"] == "horizon_clamped"
    assert W.HORIZON_QUARTER["CAM_L0"] == W.HORIZON_QUARTER["CAM_R0"]
    assert abs(W.HORIZON_QUARTER["CAM_F0"] - 130.2230) < 1e-3 and abs(W.HORIZON_QUARTER["CAM_L0"] - 135.7864) < 1e-3
    assert W.HORIZON_FEATHER_PX == 8.0
    print("  v6.5 defaults: Z 1.30, 6 ep, seed 65, lr_trunk 1e-5 / lr_head 1e-4, dlat +-1/+-1.5 m clamped, dyaw +-5/+-10 deg, "
          "arm B2v6 ablation B2v6.5")


def test_v65_preflight_geometry_and_smear_at_zoom_1_30():
    W = _load_v65()
    st = _stack()
    hf = W.HORIZON_HALF_FEATHER_PX
    for cam in B1.CAMS:
        clean = _cam(st, cam).astype(np.float32)
        yh = W.HORIZON_QUARTER[cam]
        sky = [r for r in range(270) if r < yh - hf]
        road = [r for r in range(270) if r > yh + hf]
        for dl in (1.5, -1.5, 1.0, -1.0):
            c = _clamped_cam(W, st, cam, dl)
            assert float(np.abs(c[sky] - clean[sky]).max()) == 0.0, (cam, dl)
            assert float(np.abs(c[road] - _unclamped_cam(st, cam, dl)[road]).max()) == 0.0, (cam, dl)
        a = W._HORIZON_ALPHA[cam][:, 0, 0]
        da = np.diff(a)
        assert np.all(da >= 0) and da.max() <= 1.0 / 8.0 + 1e-6
    assert np.array_equal(W._HORIZON_ALPHA["CAM_L0"], W._HORIZON_ALPHA["CAM_R0"])
    for dl in (1.5, -1.5, 1.0, -1.0):
        assert not np.array_equal(W.perturb_stack_v65(st, 0.0, dl), W._PERTURB_STACK_V71(st, 0.0, dl))
    for dy in (-10, -5, 5, 10):
        a = W.perturb_stack_v65(st, math.radians(dy), 0.0)
        b = W._PERTURB_STACK_V71(st, math.radians(dy), 0.0)
        assert a.dtype == b.dtype and np.array_equal(a, b), dy
    assert np.array_equal(W.perturb_stack_v65(st, 0.0, 0.0), W._PERTURB_STACK_V71(st, 0.0, 0.0))
    smear = {}
    for dy, dl in W.PERTURB:
        fr = {}
        for cam in B1.CAMS:
            sx, sy = T5.zoom_source_samples(cam, dy, dl, 1.30)
            fr[cam] = float(((sx < 0) | (sx > 479) | (sy < 0) | (sy > 269)).mean())
        key = (round(math.degrees(dy)), round(dl, 2))
        smear[key] = fr
        if dl != 0.0:
            if abs(dl) == 1.0:
                assert max(fr.values()) == 0.0, (key, fr)
            else:
                assert max(fr.values()) <= 0.015, (key, fr)
    print("  v6.5 preflight Z 1.30: sky diff 0.0 above y_h-4, road diff 0.0 below y_h+4, dyaw +-5/+-10 and clean bit-identical "
          "to unclamped, L0/R0 alpha identical; border smear % per camera " + "; ".join(
              f"dyaw {k[0]:+d} dlat {k[1]:+.1f}: " + "/".join(f"{100 * v:.3f}" for v in fr.values())
              for k, fr in smear.items()) + " (L0/F0/R0)")


def test_v65_kernel_build_current_and_metadata():
    Bk = _load(V65 / "build_kernel_v65.py", "bk_v65")
    built = V65 / "train_b2_v6_5_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v65/build_kernel_v65.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((V65 / "kernel-metadata.json").read_text())
    ref = json.loads((JOB / "kaggle_b2_v6" / "kernel_v64" / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-5" and meta["code_file"] == "train_b2_v6_5_kernel.py"
    assert meta["dataset_sources"] == ref["dataset_sources"] and meta["is_private"] == "true"
    print("  v6.5 kernel build current; dataset", meta["dataset_sources"], "; sha256",
          hashlib.sha256(built.read_bytes()).hexdigest())


def test_v65_earlier_kernels_and_adapter_untouched():
    repo = JOB.parent.parent
    for rel in ("kaggle_b2_v6/kernel_v63", "kaggle_b2_v6/kernel_v64", "kaggle_b2_v6/kernel_v7", "kaggle_b2_v6/kernel_v71",
                "kaggle_b2_v6/kernel_v72", "kaggle_b2/train_b2_v5.py", "kaggle_b1/train_b1.py", "adapters/visual_b2.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    print("  kernel_v63 / kernel_v64 / kernel_v7 / kernel_v71 / kernel_v72 / shared loaders / adapters/visual_b2.py unchanged")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V65_OUT=str(out), V6_TMP=str(tmp), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V65_EPOCHS="2", V65_WARM_START_HEAD=str(SRC63))
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V65_RESUME", "V65_RESUME_CKPT", "V65_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V65 / "train_b2_v6_5_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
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


def test_v65_smoke_warm_start_and_resume():
    if not SRC63.is_file():
        print("  SKIP v6.5 smoke: head_B2v6_3.pt not present")
        return
    assert hashlib.sha256(SRC63.read_bytes()).hexdigest() == SRC63_SHA
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v65_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    src = torch.load(SRC63, map_location="cpu", weights_only=True)
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-5" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.5"
    wc = res["warm_start_check"]
    assert wc["trunk_tensors_equal_source"] == 174 and wc["head_tensors_equal_source"] == 46, wc
    assert wc["trainable_trunk_tensors"] == 58 and res["warm_start"]["sha256"] == SRC63_SHA
    for h in res["history"]:
        assert "pair_loss_dlat" in h and "pair_loss_dyaw" in h and h["lr_trunk"] >= 0.0
    logtxt = (ref / "log.txt").read_text()
    assert "pair_loss_dlat" in logtxt and "pair_loss_dyaw" in logtxt
    assert (ref / "verdict_B2v6_5.json").is_file() and (ref / "ckpt_v65_epoch01.pt").is_file()
    ef = torch.load(ref / "head_B2v6_5.pt", weights_only=True)
    assert ef["format"] == "visual_b2-v6" and ef["arm"] == "B2v6" and ef["ablation"] == "B2v6.5" and ef["variant"] == "v6.5"
    assert ef["input_zoom"] == 1.30 and ef["mask_accel"] is True and ef["source_head"]["sha256"] == SRC63_SHA
    assert len(ef["trunk_state_dict"]) == 174 and len(ef["state_dict"]) == 46
    ch = [k for k in src["trunk_state_dict"]
          if not torch.equal(ef["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float())]
    assert len(ch) == 58 and all(_top(k) for k in ch), (len(ch), [k for k in ch if not _top(k)])
    frozen_changed = [k for k in ch if not _top(k)]
    head_changed = sum(1 for k in src["state_dict"] if not torch.equal(ef["state_dict"][k], src["state_dict"][k]))
    assert head_changed > 0
    ad = _adapter_file(ref / "head_B2v6_5.pt", base / "cache_ad")
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.30
    assert ad.model.mask_accel is True
    odd, brake = _odd_brake(ad.model)
    assert odd == 0.0 and brake == 0.0, (odd, brake)

    # resume from ckpt_v65_epoch01.pt
    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(rs, base / "tmp_res", {"V65_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "ckpt_v65_epoch01.pt").is_file()
    r2 = _run(rs, base / "tmp_res", {"V65_RESUME_CKPT": str(rs / "ckpt_v65_epoch01.pt")})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    assert r2.get("held_curvature_gain_initial_skipped") == "resume"
    a = torch.load(ref / "head_B2v6_5.pt", weights_only=True)
    b = torch.load(rs / "head_B2v6_5.pt", weights_only=True)
    same = all(torch.equal(a[k][n], b[k][n]) for k in ("state_dict", "trunk_state_dict") for n in a[k])
    assert same
    for k in ("train_loss", "pair_loss_dlat", "pair_loss_dyaw"):
        assert res["history"][1][k] == r2["history"][1][k], k
    print(f"  v6.5 smoke (2 ep): warm start {wc}; final trunk changed {len(ch)}/174 vs head_B2v6_3.pt (blocks 8-11 + norm), "
          f"frozen changed {len(frozen_changed)}/116; head tensors changed {head_changed}/46; adapter format "
          f"{ad.info['format']} zoom {ad.input_zoom}; oddness {odd} braking {brake}; resume from epoch01 bit-identical {same}")
