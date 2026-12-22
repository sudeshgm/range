#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v7.2 (Horizon-Clamped dlat Warp; Idea Creator audit audit_v71/, 23 Dec 2026): the exact v7.1
recipe (two-stage schedule, Z 1.15, dlat +-1.5/+-2.0 m, dyaw +-5/+-8 deg) with fresh random head seed 72, plus the horizon clamp
on pure dlat warps. Synthetic data, no downloads. Outputs head_B2v7_2_ep4.pt and head_B2v7_2.pt (format visual_b2-v7, arm B2v7,
ablation B2v7.2).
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
import visual_b2_model as B2  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v6 as T  # noqa: E402

PY = sys.executable
TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file():
    TRUNK = Path("/workspace/d1_scratch/trunk.safetensors")
V72 = JOB / "kaggle_b2_v6" / "kernel_v72"
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load_v72():
    return _load(V72 / "train_b2_v7_2.py", "train_b2_v7_2")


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


def _mirror_stack(s):
    p = [s[k * 270:(k + 1) * 270] for k in range(3)]
    return np.ascontiguousarray(np.concatenate([p[2][:, ::-1], p[1][:, ::-1], p[0][:, ::-1]], 0))


def _mirror_conj(cam, dl):
    """Homography (dst -> src convention of cv2) whose warp of the horizontally mirrored image is the mirror of the
    dlat warp of this camera: inv(M H M)."""
    M = np.array([[-1.0, 0, 479.0], [0, 1.0, 0], [0, 0, 1.0]])
    return np.linalg.inv(M @ B1.perturb_homography(cam, 0.0, dl) @ M)


def test_v72_defaults_schedule_and_grid():
    W = _load_v72()
    assert W.HEAD_FORMAT_V7 == "visual_b2-v7" and W.ARM_V7 == "B2v7" and W.ABLATION_NAME == "B2v7.2"
    assert W.HEAD_NAME == "head_B2v7_2.pt" and W.HEAD_NAME_STAGE_A == "head_B2v7_2_ep4.pt"
    assert W.CKPT_LATEST == "ckpt_v72_latest.pt" and W.CKPT_PREFIX == "ckpt_v72_epoch"
    assert W.ZOOM == 1.15 and W.T5.ZOOM == 1.15 and W.HEAD_INIT_SEED == 72
    assert W.EPOCHS == int(os.environ.get("V72_EPOCHS", 8)) and W.STAGE_A_EPOCHS == int(os.environ.get("V72_STAGE_A_EPOCHS", 4))
    assert (W.MICRO, W.ACCUM, W.GRAD_CLIP) == (16, 4, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (3e-4, 0.01) and (W.LR_TRUNK, W.WD_TRUNK, W.LR_HEAD_B, W.WD_HEAD_B) == (1e-5, 0.05, 1e-4, 0.01)
    assert (W.W_PAIR, W.W_PAIR_DLAT, W.W_PAIR_DYAW, W.W_AUX, W.W_CONSIST, W.W_SMOOTH, W.W_CURV, W.W_HINGE) == \
        (1.0, 1.0, 1.0, 0.5, 1.0, 0.05, 0.5, 0.0)
    assert (W.VX_ZERO_P, W.VX_JITTER_P) == (0.05, 0.35) and W.TARGET_MODE == "v5"
    assert len(W.PERTURB) == 8 and W.HELD_PERTURB == list(W.PERTURB) and W.N_PERT == 2
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-2.0, -1.5, 1.5, 2.0]
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-8, -5, 5, 8]
    assert all(dy == 0.0 or dl == 0.0 for dy, dl in W.PERTURB), "perturbations are pure"
    src = inspect.getsource(W.main)
    assert 'held_epoch_report(m0, d, loader, "cpu")' not in src and "if resume is not None:" in src
    assert "held_epoch_report(m0, d, loader, device)" in src
    assert "rep = held_epoch_report(model, d, loader, device)" in inspect.getsource(W.train)
    cfg = W.train_config()
    assert cfg["variant"] == "v7.2" and cfg["dlat_warp"] == "horizon_clamped" and cfg["head_init_seed"] == 72
    assert W.T5.perturb_stack is W.perturb_stack_v72
    print("  v7.2 defaults = v7.1 recipe, seed 72, names head_B2v7_2*, ckpt_v72_*, recipe records horizon-clamped dlat warp")


def test_v72_horizon_rows_from_rig():
    W = _load_v72()
    h = W.HORIZON_QUARTER
    assert h["CAM_L0"] == h["CAM_R0"]
    assert abs(h["CAM_F0"] - 130.2230) < 1e-3
    assert abs(W.RIG_HORIZON_QUARTER["CAM_L0"] - 134.3369) < 1e-3 and abs(W.RIG_HORIZON_QUARTER["CAM_R0"] - 137.2360) < 1e-3
    assert h["CAM_L0"] == 0.5 * (W.RIG_HORIZON_QUARTER["CAM_L0"] + W.RIG_HORIZON_QUARTER["CAM_R0"])
    # horizon row is where the ground homography has zero horizontal displacement (vanishing line), f0 dlat +2
    H = B1.perturb_homography("CAM_F0", 0.0, 2.0)
    p = H @ np.array([240.0, h["CAM_F0"], 1.0])
    assert abs(p[0] / p[2] - 240.0) < 1e-6
    # Idea Creator's audit numbers, quarter-scale rows, content displacement H p - p
    got = {}
    for row in (40, 130, 180, 240):
        p = H @ np.array([240.0, float(row), 1.0])
        got[row] = round(float(p[0] / p[2] - 240.0), 1)
    assert got == {40: -96.3, 130: -0.2, 180: 53.1, 240: 117.2}, got
    assert 6.0 <= W.HORIZON_FEATHER_PX <= 8.0
    print(f"  y_horizon (quarter-scale rows): F0 {h['CAM_F0']:.4f}, L0 {h['CAM_L0']:.4f} == R0 {h['CAM_R0']:.4f} "
          f"(rig L0 {W.RIG_HORIZON_QUARTER['CAM_L0']:.4f}, R0 {W.RIG_HORIZON_QUARTER['CAM_R0']:.4f}); f0 dlat +2 du {got}")


def test_v72_preflight_clamp_geometry():
    W = _load_v72()
    st = _stack()
    hf = W.HORIZON_HALF_FEATHER_PX
    rep = {}
    for cam in B1.CAMS:
        clean = _cam(st, cam).astype(np.float32)
        yh = W.HORIZON_QUARTER[cam]
        sky = [r for r in range(270) if r < yh - hf]
        road = [r for r in range(270) if r > yh + hf]
        for dl in (2.0, -2.0, 1.5, -1.5):
            c = _clamped_cam(W, st, cam, dl)
            w = _unclamped_cam(st, cam, dl)
            sky_d = float(np.abs(c[sky] - clean[sky]).max())
            road_d = float(np.abs(c[road] - w[road]).max())
            assert sky_d == 0.0 and road_d == 0.0, (cam, dl, sky_d, road_d)
            # the clamped camera equals the corresponding rows of the rendered stitch before crop/zoom: check via re-render below
            rep[(cam, dl)] = (sky_d, road_d, sky[-1], road[0])
        a = W._HORIZON_ALPHA[cam][:, 0, 0]
        band = np.where((a > 0) & (a < 1))[0]
        da = np.diff(a)
        assert np.all(da >= 0) and da.max() <= 1.0 / W.HORIZON_FEATHER_PX + 1e-6, "feather must be monotone with no hard step"
        assert 5 <= len(band) <= 9, len(band)
        assert abs(float(np.interp(yh, np.arange(270), a)) - 0.5) < 1e-5
        rep[(cam, "band")] = (int(band[0]), int(band[-1]), len(band))
    # the stitched render: clamped dlat differs from v7.1 only above the road, dyaw / clean bit-identical to v7.1
    for dl in (2.0, -2.0, 1.5, -1.5):
        assert not np.array_equal(W.perturb_stack_v72(st, 0.0, dl), W._PERTURB_STACK_V71(st, 0.0, dl))
    for dy in (-8, -5, 5, 8):
        a = W.perturb_stack_v72(st, math.radians(dy), 0.0)
        b = W._PERTURB_STACK_V71(st, math.radians(dy), 0.0)
        assert a.dtype == b.dtype and np.array_equal(a, b), dy
    assert np.array_equal(W.perturb_stack_v72(st, 0.0, 0.0), W._PERTURB_STACK_V71(st, 0.0, 0.0))
    # Loader path uses the patched function
    print(f"  preflight: {rep}; dyaw +-5/+-8 and clean views bit-identical to v7.1")


def test_v72_road_shift_matches_unclamped():
    """Road content below the feather moves exactly as the unclamped warp: phase correlation on the lower part of f0."""
    W = _load_v72()
    st = _stack(3)
    cam = "CAM_F0"
    clean = _cam(st, cam)
    c = np.clip(np.rint(_clamped_cam(W, st, cam, 2.0)), 0, 255).astype(np.uint8)
    w = _unclamped_cam(st, cam, 2.0).astype(np.uint8)
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)  # noqa: E731
    win = cv2.createHanningWindow((480, 90), cv2.CV_32F)
    (dxc, _), _ = cv2.phaseCorrelate(g(clean)[180:], g(c)[180:], win)
    (dxw, _), _ = cv2.phaseCorrelate(g(clean)[180:], g(w)[180:], win)
    assert abs(dxc - dxw) < 1e-3
    H = B1.perturb_homography(cam, 0.0, 2.0)
    p = H @ np.array([240.0, 180.0, 1.0])
    du = float(p[0] / p[2] - 240.0)
    assert abs(du - 53.1) < 0.1
    print(f"  f0 dlat +2 road (rows >= 180): clamped phase shift {dxc:+.3f} px == unclamped {dxw:+.3f} px; homography du at row 180 {du:+.2f}")


def test_v72_mirror_symmetry():
    W = _load_v72()
    assert np.array_equal(W._HORIZON_ALPHA["CAM_L0"], W._HORIZON_ALPHA["CAM_R0"])
    st = _stack(5)
    ms = _mirror_stack(st)
    out = {}
    for dl in (2.0, 1.5):
        # (a) actual rig: the clamp must not add mirror error beyond the pre-existing L0/R0 rig asymmetry of the unclamped warp
        ec = float(np.abs(np.flip(W.perturb_stack_v72(st, 0.0, dl), axis=1) - W.perturb_stack_v72(ms, 0.0, -dl)).mean())
        eu = float(np.abs(np.flip(W._PERTURB_STACK_V71(st, 0.0, dl), axis=1) - W._PERTURB_STACK_V71(ms, 0.0, -dl)).mean())
        assert ec <= eu + 1e-6, (dl, ec, eu)
        # (b) exact equivariance of the clamp under the ideal horizontal mirror: mirroring the clamped +dlat image of a
        #     camera equals clamping (same horizon row) the mirrored image warped by the mirror-conjugated homography
        worst = 0.0
        for cam in B1.CAMS:
            img = _cam(st, cam)
            mimg = np.ascontiguousarray(img[:, ::-1])
            al = W._HORIZON_ALPHA[cam]
            wc = cv2.warpPerspective(img, B1.perturb_homography(cam, 0.0, dl), (480, 270), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            cl = (1 - al) * img.astype(np.float32) + al * wc
            wm = cv2.warpPerspective(mimg, _mirror_conj(cam, -dl), (480, 270), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            cm = (1 - al) * mimg.astype(np.float32) + al * wm
            worst = max(worst, float(np.abs(cl[:, ::-1] - cm).max()))
        assert worst <= 1.0, worst  # <= 1 gray level: cv2 fixed-point interpolation rounding on the mirrored sampling

        out[dl] = (ec, eu, worst)
    print(f"  mirror: L0/R0 alpha identical; ideal-mirror equivariance max diff <= 1 gray level; actual-rig mean mirror diff "
          f"(clamped, unclamped) {out}")


def test_v72_kernel_build_current_and_metadata():
    Bk = _load(V72 / "build_kernel_v72.py", "bk_v72")
    built = V72 / "train_b2_v7_2_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v72/build_kernel_v72.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((V72 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v7-2" and meta["code_file"] == "train_b2_v7_2_kernel.py"
    assert meta["dataset_sources"] == [] and meta["is_private"] == "true"
    print("  v7.2 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def test_v72_earlier_kernels_and_adapter_untouched():
    repo = JOB.parent.parent
    for rel in ("kaggle_b2_v6/kernel_v71", "kaggle_b2_v6/kernel_v7", "kaggle_b2_v6/kernel_v63", "kaggle_b2_v6/kernel_v64",
                "kaggle_b2/train_b2_v5.py", "kaggle_b1/train_b1.py", "adapters/visual_b2.py"):
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", f"gpu_jobs/mars-three/{rel}"])
        assert r.returncode == 0, rel
    print("  kernel_v71 / kernel_v7 / kernel_v63 / kernel_v64 / train_b2_v5 / train_b1 / adapters/visual_b2.py unchanged vs HEAD")


def _run(out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V72_OUT=str(out), V6_TMP=str(tmp), B2_TRUNK=str(TRUNK),
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="", V72_STAGE_A_EPOCHS="1", V72_EPOCHS="2")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_OUT", "V7_OUT", "V71_OUT", "V72_RESUME", "V72_RESUME_CKPT", "V72_STOP_AFTER_EPOCH"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, str(V72 / "train_b2_v7_2_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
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


def test_v72_smoke_two_stage_and_resume_across_boundary():
    if not TRUNK.is_file():
        print("  SKIP v7.2 smoke")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v72_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    pre = B2.TrainableTrunk(str(TRUNK), k=0).state_dict()
    ref = base / "ref"
    res = _run(ref, base / "tmp", {})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v7-2" and res["stage1_skipped"] is True and res["ablation"] == "B2v7.2"
    assert [h["stage"] for h in res["history"]] == ["A", "B"]
    assert res["history"][0]["lr_trunk"] == 0.0
    for h in res["history"]:
        assert "pair_loss_dlat" in h and "pair_loss_dyaw" in h
    assert len(res["pair_loss_split_by_epoch"]) == 2
    logtxt = (ref / "log.txt").read_text()
    assert "pair_loss_dlat" in logtxt and "pair_loss_dyaw" in logtxt
    assert (ref / "ckpt_v72_latest.pt").is_file() and (ref / "ckpt_v72_epoch02.pt").is_file()
    ea = torch.load(ref / "head_B2v7_2_ep4.pt", weights_only=True)
    ef = torch.load(ref / "head_B2v7_2.pt", weights_only=True)
    for ck in (ea, ef):
        assert ck["format"] == "visual_b2-v7" and ck["arm"] == "B2v7" and ck["ablation"] == "B2v7.2"
        assert ck["variant"] == "v7.2"
        assert ck["input_zoom"] == 1.15 and ck["mask_accel"] is True and ck["init"]["head_init_seed"] == 72
        assert len(ck["trunk_state_dict"]) == 174
        assert sorted(round(p[1], 3) for p in ck["perturbations"] if p[0] == 0.0) == [-2.0, -1.5, 1.5, 2.0]
    cha = [k for k in pre if not torch.equal(ea["trunk_state_dict"][k].float(), pre[k].float())]
    chf = [k for k in pre if not torch.equal(ef["trunk_state_dict"][k].float(), pre[k].float())]
    assert len(cha) == 0, f"Stage A must leave all 174 trunk tensors unchanged, changed {len(cha)}"
    assert len(chf) == 58 and all(_top(k) for k in chf), (len(chf), [k for k in chf if not _top(k)])
    assert any(not torch.equal(ea["state_dict"][k], ef["state_dict"][k]) for k in ef["state_dict"])
    stats = {}
    for nm in ("head_B2v7_2_ep4.pt", "head_B2v7_2.pt"):
        ad = _adapter_file(ref / nm, base / ("cache_" + nm))
        assert ad.info["format"] == "visual_b2-v7" and ad.info["arm"] == "B2v7" and ad.input_zoom == 1.15
        assert ad.model.mask_accel is True
        odd, brake = _odd_brake(ad.model)
        assert odd == 0.0 and brake == 0.0, (nm, odd, brake)
        stats[nm] = (odd, brake)

    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(rs, base / "tmp_res", {"V72_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "head_B2v7_2_ep4.pt").is_file()
    r2 = _run(rs, base / "tmp_res", {"V72_RESUME": "1"})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    assert r2.get("held_curvature_gain_initial_skipped") == "resume"
    assert [h["stage"] for h in r2["history"]] == ["A", "B"]
    same = {}
    for nm in ("head_B2v7_2_ep4.pt", "head_B2v7_2.pt"):
        a = torch.load(ref / nm, weights_only=True)
        b = torch.load(rs / nm, weights_only=True)
        same[nm] = all(torch.equal(a[k][n], b[k][n]) for k in ("state_dict", "trunk_state_dict") for n in a[k])
        assert same[nm], nm
    for k in ("train_loss", "pair_loss_dlat", "pair_loss_dyaw"):
        assert res["history"][1][k] == r2["history"][1][k], k
    print(f"  v7.2 smoke (Stage A 1 ep, total 2 ep): Stage A end head_B2v7_2_ep4.pt trunk changed {len(cha)}/174; final "
          f"head_B2v7_2.pt trunk changed {len(chf)} (all blocks 8-11 + norm), frozen changed "
          f"{len([k for k in chf if not _top(k)])}/116; adapter loads both at zoom 1.15, odd/brake {stats}; resume across the "
          f"boundary bit-identical {same}")
