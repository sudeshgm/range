#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v7 (Idea Creator's range_iter/r10_visual_b2_v7_20261221.md): fresh pretrained DINOv2 trunk with
blocks 8-11 + norm unfrozen, fresh random KinematicHead (seed 70), centred zoom 1.15, memory-free. Synthetic data, no downloads.
Checkpoint head_B2v7.pt (format visual_b2-v7, arm B2v7, input_zoom 1.15, mask_accel True), deployed as ROVER visual_b2.
"""
from __future__ import annotations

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
import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b2_v5 as T5  # noqa: E402
import train_b2_v6 as T  # noqa: E402

PY = sys.executable
TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file():
    TRUNK = Path("/workspace/d1_scratch/trunk.safetensors")
SRC_V5 = Path("/workspace/gpubot/b2-visual-first-v5/kout/head_B2v5.pt")
V7 = JOB / "kaggle_b2_v6" / "kernel_v7"
torch.manual_seed(0)
torch.set_num_threads(2)


def _load_v7():
    spec = importlib.util.spec_from_file_location("train_b2_v7", V7 / "train_b2_v7.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _labels(n=12, seed=3, v_lo=2.0, v_hi=7.0):
    g = torch.Generator().manual_seed(seed)
    y = torch.zeros(n, 8, 3)
    v = v_lo + (v_hi - v_lo) * torch.rand(n, generator=g)
    kap = (torch.rand(n, generator=g) - 0.5) * math.radians(1.2)
    for i in range(n):
        s = v[i] * 0.5 * torch.arange(1, 9)
        k = float(kap[i])
        if abs(k) < 1e-6:
            y[i, :, 0] = s
        else:
            y[i, :, 0] = torch.sin(k * s) / k
            y[i, :, 1] = (1 - torch.cos(k * s)) / k
            y[i, :, 2] = k * s
    return y


def _smear(dy, dl, zoom):
    fr = []
    for cam in T5.B1.CAMS:
        sx, sy = T5.zoom_source_samples(cam, dy, dl, zoom)
        fr.append(float(((sx < 0) | (sx > 479) | (sy < 0) | (sy > 269)).mean()))
    return float(np.mean(fr)), float(np.max(fr))


def test_v7_smear_bounds_at_zoom_1_15():
    W = _load_v7()
    assert W.ZOOM == 1.15 and T5.ZOOM == 1.15, "v7 process renders views at Z 1.15"
    out = {}
    for dy, dl in W.PERTURB:
        st, mx = _smear(dy, dl, 1.15)
        deg, lat = round(math.degrees(dy)), round(dl, 2)
        out[(deg, lat)] = (st, mx)
        if abs(deg) == 8:
            lim = 0.035
        elif abs(lat) == 1.5:
            lim = 0.025
        else:
            lim = 0.015
        assert st <= lim + 1e-12, (deg, lat, st, lim)
    print("  v7 stitch smear at Z 1.15 (stitch %, max cam %): " + "; ".join(
        f"dyaw {k[0]:+d} dlat {k[1]:+.1f}: {100 * v[0]:.2f} ({100 * v[1]:.2f})" for k, v in out.items()))


def test_v7_defaults_perturbations_and_zoom_rendering():
    W = _load_v7()
    assert W.HEAD_FORMAT_V7 == "visual_b2-v7" and W.ARM_V7 == "B2v7" and W.HEAD_NAME == "head_B2v7.pt"
    assert W.EPOCHS == int(os.environ.get("V7_EPOCHS", 8)) and (W.MICRO, W.ACCUM) == (16, 4)
    assert (W.LR_TRUNK, W.WD_TRUNK, W.LR_HEAD, W.WD_HEAD, W.UNFREEZE_K, W.HEAD_INIT_SEED) == (2e-5, 0.05, 3e-4, 0.01, 4, 70)
    assert W.GRAD_CLIP == 1.0 and os.environ.get("V6_SKIP_STAGE1") == "1"
    assert (W.W_PAIR, W.W_PAIR_DLAT, W.W_PAIR_DYAW, W.W_AUX, W.W_CONSIST, W.CONSIST_MARGIN_Y, W.W_SMOOTH, W.W_CURV,
            W.W_HINGE) == (1.0, 1.0, 1.0, 0.5, 1.0, 0.25, 0.05, 0.5, 0.0)
    assert abs(W.SIGMA_J - math.radians(1.0)) < 1e-12
    assert (W.VX_ZERO_P, W.VX_JITTER_P, W.VX_KEEP_P) == (0.05, 0.35, 0.60) and W.TARGET_MODE == "v5"
    assert len(W.PERTURB) == 8 and W.N_PERT == 2 and W.HELD_PERTURB == list(W.PERTURB)
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-8, -5, 5, 8]
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-1.5, -1.0, 1.0, 1.5]
    assert (W.GAIN_MIN_ARC_M, W.GAIN_MIN_VX, W.KAPPA_GAIN_MIN) == (6.0, 1.5, 0.10)
    # loader zoom: the v7 process renders at 1.15 (compare with a hand-made zoom), and the v5 file on disk still says 1.30
    g = np.random.default_rng(0)
    stack = g.integers(0, 256, (3 * 270, 480, 3), dtype=np.uint8)
    v = T5.perturb_stack(stack, math.radians(5), 0.0)
    st = T5.stitch_of(stack)
    ref = B2.centered_zoom_stitch(torch.from_numpy(np.ascontiguousarray(
        _pert_nozoom(stack, math.radians(5), 0.0))).permute(2, 0, 1)[None].float(), 1.15)[0].permute(1, 2, 0).numpy()
    assert np.array_equal(v, ref.astype(np.float32)), "rendered view uses centred zoom 1.15"
    assert "ZOOM = 1.30" in (JOB / "kaggle_b2" / "train_b2_v5.py").read_text()
    print("  v7 defaults: Z 1.15, 8 epochs, lr 2e-5/3e-4, W_CURV 0.5, W_SMOOTH 0.05, dyaw +-5/+-8 deg, dlat +-1/+-1.5 m; "
          "loader renders at 1.15")


def _pert_nozoom(stack, dyaw, dlat):
    import cv2
    outs = []
    for k, cam in enumerate(T5.B1.CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        img = cv2.warpPerspective(img, T5.B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = T5.B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    return np.ascontiguousarray(np.concatenate(outs, 1))


def test_v7_fresh_init_unfrozen_set_and_head_seed():
    if not TRUNK.is_file():
        print("  SKIP v7 init (no trunk file)")
        return
    W = _load_v7()
    model, n = W.make_model(TRUNK, "cpu")
    trunk = model.trunk
    got = {nm for nm, p in trunk.named_parameters() if p.requires_grad}
    want = {nm for nm, _ in trunk.named_parameters()
            if nm.startswith("vit.norm.") or any(nm.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))}
    assert got == want and len(got) == 58
    rep = W.unfrozen_report(model)
    assert rep["exact"] and rep["frozen_trunk_tensors"] == 116
    # trunk equals the fresh pretrained weights
    ref = B2.TrainableTrunk(str(TRUNK), k=0).state_dict()
    assert all(torch.equal(v, ref[k]) for k, v in trunk.state_dict().items())
    torch.manual_seed(70)
    h70 = B2.KinematicHead().state_dict()
    assert all(torch.equal(v, h70[k]) for k, v in model.head.state_dict().items()), "head = fresh random seed 70"
    assert model.mask_accel is True
    src = "\n".join(p.read_text() for p in (V7 / "train_b2_v7.py",))
    assert "head_B2v6_3.pt" not in src.split('"""', 2)[2] and "load_source_head" not in src
    print(f"  v7 fresh init: trunk == pretrained DINOv2, 58 unfrozen / 116 frozen trunk tensors; head == seed 70 init; "
          f"mask_accel {model.mask_accel}")


def _adapter(ck, name, base):
    from adapters.base import make_adapter
    cache = base / name
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    torch.save(ck, cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


def test_v7_adapter_loads_v7_at_1_15_and_old_formats_at_1_30():
    import adapters.visual_b2 as AV
    assert AV.HEAD_FORMAT_V7 == "visual_b2-v7" and AV.INPUT_ZOOM_V7 == 1.15
    assert AV.INPUT_ZOOM_V4 == 1.30 and AV.INPUT_ZOOM_V5 == 1.30
    if not SRC_V5.is_file():
        print("  SKIP v7 adapter (no head_B2v5.pt)")
        return
    src = torch.load(SRC_V5, map_location="cpu", weights_only=True)
    base = Path(tempfile.mkdtemp())
    v7 = {**src, "format": "visual_b2-v7", "arm": "B2v7", "input_zoom": 1.15, "mask_accel": True}
    ad7 = _adapter(v7, "v7", base)
    assert ad7.info["format"] == "visual_b2-v7" and ad7.info["arm"] == "B2v7" and ad7.input_zoom == 1.15
    assert ad7.model.mask_accel is True and isinstance(ad7.model, B2.VisualB2Kinematic)
    g = torch.Generator().manual_seed(2)
    st = torch.rand(1, 3, 256, 1024, generator=g)
    u = torch.tensor([[0.0, 1.0, 0.0, 0.0, 5.0, 0.1, -2.0, 0.3]])
    p7 = ad7.forward({"stitch": st, "status": u})[0]
    with torch.no_grad():
        ref = ad7.model(MT.stitch_to_trunk_input(B2.centered_zoom_stitch(st, 1.15)), u)
    assert torch.equal(p7, ref)
    for bad in ({**v7, "input_zoom": 1.30}, {**v7, "arm": "B2v6"}, {k: v for k, v in v7.items() if k != "input_zoom"}):
        try:
            _adapter(bad, "bad" + str(len(os.listdir(base))), base)
            raise AssertionError(f"accepted {bad.get('arm')} {bad.get('input_zoom')}")
        except RuntimeError:
            pass
    # v5 / v6 unchanged at 1.30; a v6 checkpoint claiming 1.15 is refused
    ad5 = _adapter(src, "v5", base)
    ad6 = _adapter({**src, "format": "visual_b2-v6", "arm": "B2v6"}, "v6", base)
    assert ad5.input_zoom == 1.3 and ad6.input_zoom == 1.3 and ad5.info["format"] == "visual_b2-v5"
    assert torch.equal(ad5.forward({"stitch": st, "status": u})[0], ad6.forward({"stitch": st, "status": u})[0])
    try:
        _adapter({**src, "format": "visual_b2-v6", "arm": "B2v6", "input_zoom": 1.15}, "v6bad", base)
        raise AssertionError("v6 accepted zoom 1.15")
    except RuntimeError:
        pass
    for fmt, arm in (("visual_b2-v4", "B2v4"),):
        ad4 = _adapter({**src, "format": fmt, "arm": arm, "input_zoom": 1.30}, "v4", base)
        assert ad4.input_zoom == 1.3 and ad4.mask_accel is False
    print("  adapter: visual_b2-v7 loads at input_zoom 1.15 (mask_accel True); v7 with 1.30 / wrong arm / no zoom refused; "
          "v4 / v5 / v6 stay at 1.30")


def test_v7_curvature_loss_and_held_out_gain_filter():
    W = _load_v7()
    y = _labels(12, 9)
    p = y.clone()
    p[..., 2] = 1.5 * y[..., 2]
    clean = torch.tensor([True] * 6 + [False] * 6)
    lc = W.curvature_match_loss(p, y, clean)
    exp = (W.kap4_deg_per_m(p[:6]) - W.kap4_deg_per_m(y[:6])).abs().mean()
    assert torch.allclose(lc, exp) and lc > 0
    pm, ym = p.clone(), y.clone()
    pm[..., 1:] *= -1
    ym[..., 1:] *= -1
    assert torch.allclose(W.curvature_match_loss(pm, ym, clean), lc)
    # filter: arc_gt >= 6 AND vx >= 1.5 AND |kap4_gt| >= 0.10
    n = 12
    yy = _labels(n, 4)
    yy_stop = yy.clone()
    yy_stop[:3] *= 0.001  # stopped frames: arc_gt ~ 0
    pp = yy_stop.clone()
    vx = torch.full((n,), 5.0)
    vx[3:5] = 0.5  # slow frames
    yy_stop[5, :, 2] = 0.0
    yy_stop[5, :, 1] = 0.0  # straight: |kap4_gt| ~ 0
    r = W.curvature_gain(pp, yy_stop, vx=vx)
    arc = B2.plan_step_lengths(yy_stop).sum(1)
    kg = W.kap4_deg_per_m(yy_stop)
    want = (arc >= 6.0) & (vx >= 1.5) & (kg.abs() >= 0.10)
    assert r["n"] == int(want.sum()), (r, want)
    assert r["rows_excluded_not_moving"] >= 5
    assert r["min_arc_gt_m_used"] >= 6.0 and r["min_vx_mps_used"] >= 1.5
    assert not bool(want[:5].any())
    print(f"  v7 L_curv deg/m mirror-exact; held-out curvature gain keeps n {r['n']} of {n} "
          f"(excluded not moving {r['rows_excluded_not_moving']}, small kap4 {r['rows_excluded_small_kap4_gt']})")


def test_v7_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v7", V7 / "build_kernel_v7.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = V7 / "train_b2_v7_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v7/build_kernel_v7.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((V7 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v7" and meta["code_file"] == "train_b2_v7_kernel.py"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == []
    print("  v7 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def _run(kern, out, tmp, extra):
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(tmp), B2_TRUNK=str(TRUNK),
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_VARIANT", "V6_TARGET", "V6_SKIP_STAGE1", "V6_EPOCHS", "V7_EPOCHS",
              "V7_RESUME", "V7_RESUME_CKPT", "V7_STOP_AFTER_EPOCH", "V7_OUT"):
        env.pop(k, None)
    env.update(extra)
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads((Path(out) / "results.json").read_text())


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


def test_v7_built_kernel_end_to_end_fake_shards_2_epochs_and_resume():
    if not TRUNK.is_file():
        print("  SKIP v7 e2e")
        return
    import test_visual_b2 as T2
    kern = str(V7 / "train_b2_v7_kernel.py")
    base = Path(tempfile.mkdtemp(prefix="b2v7_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    # reference: 2 epochs uninterrupted
    out = base / "ref"
    res = _run(kern, out, base / "tmp", {"V7_EPOCHS": "2"})
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v7" and res["stage1_skipped"] is True and res["ablation"] == "B2v7"
    assert res["input_zoom"] == 1.15 and len(res["history"]) == 2
    assert res["trunk_init"]["sha256"] == "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
    assert res["loss_weights"]["smooth"] == 0.05 and res["loss_weights"]["curv"] == 0.5
    assert all("train_curv" in h for h in res["history"])
    tu = res["trunk_unfrozen"]
    assert tu["exact"] is True and tu["unfrozen_trunk_tensors"] == 58 and tu["frozen_trunk_tensors"] == 116
    tc = res["trunk_change"]
    assert tc["changed_tensors"] == 58 and tc["frozen_tensors_changed"] == 0 and tc["changed_blocks"] == [8, 9, 10, 11]
    ck = torch.load(out / "head_B2v7.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v7" and ck["arm"] == "B2v7" and ck["input_zoom"] == 1.15 and ck["mask_accel"] is True
    assert ck["init"]["warm_start"] is None and ck["init"]["head_init_seed"] == 70
    pre = B2.TrainableTrunk(str(TRUNK), k=0).state_dict()
    changed = [k for k in pre if not torch.equal(ck["trunk_state_dict"][k].float(), pre[k].float())]
    frozen_changed = [k for k in changed if not (k.startswith("vit.norm.") or
                                                 any(k.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11)))]
    frozen_total = sum(1 for k in pre if not (k.startswith("vit.norm.") or
                                              any(k.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))))
    assert len(changed) == 58 and not frozen_changed, (len(changed), frozen_changed)
    for ep in (1, 2):
        assert (out / f"ckpt_v7_epoch{ep:02d}.pt").is_file()
    assert (out / "ckpt_v7_latest.pt").is_file()
    ad = _adapter_file(out / "head_B2v7.pt", base / "cache_ref")
    assert ad.info["format"] == "visual_b2-v7" and ad.input_zoom == 1.15
    odd, brake = _odd_brake(ad.model)
    assert odd == 0.0 and brake == 0.0, (odd, brake)

    # resume: stop after epoch 1, then resume from ckpt_v7_latest.pt
    rs = base / "res"
    shutil.copytree(base / "tmp", base / "tmp_res")
    r1 = _run(kern, rs, base / "tmp_res", {"V7_EPOCHS": "2", "V7_STOP_AFTER_EPOCH": "1"})
    assert r1["status"] == "STOPPED_AFTER_EPOCH_1" and (rs / "ckpt_v7_epoch01.pt").is_file()
    r2 = _run(kern, rs, base / "tmp_res", {"V7_EPOCHS": "2", "V7_RESUME": "1"})
    assert r2["status"] == "complete" and r2["resume"]["epoch"] == 1 and r2["train"]["resumed_from_epoch"] == 1
    assert [h["epoch"] for h in r2["history"]] == [1, 2]
    ck2 = torch.load(rs / "head_B2v7.pt", weights_only=True)
    same = all(torch.equal(ck[k][n], ck2[k][n]) for k in ("state_dict", "trunk_state_dict") for n in ck[k])
    assert same, "resumed run must reproduce the uninterrupted run bit-identically"
    for k in ("train_loss", "train_curv"):
        assert res["history"][1][k] == r2["history"][1][k]
    print(f"  v7 kernel e2e on fake shards: rc 0, 2 epochs; trunk changed {len(changed)} tensors (blocks 8-11 + norm), frozen "
          f"changed {len(frozen_changed)} of {frozen_total}; adapter loads head_B2v7.pt at zoom 1.15; oddness_fp32 {odd}, "
          f"braking_immunity {brake}; resume from epoch-1 checkpoint bit-identical to uninterrupted ({same})")


def _adapter_file(path, cache):
    from adapters.base import make_adapter
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


EP3_CKPT = Path("/workspace/gpubot/b2-v7/train_out/out/ckpt_v7_latest.pt")


def test_v7_resume_skips_initial_held_report_and_report_runs_on_device():
    import inspect
    W = _load_v7()
    src = inspect.getsource(W.main)
    assert 'held_epoch_report(m0, d, loader, "cpu")' not in src
    assert "held_epoch_report(m0, d, loader, device)" in src
    i_if = src.index("if resume is not None:\n            # resume")
    i_else = src.index("else:", i_if)
    i_rep = src.index("held_epoch_report(m0, d, loader, device)")
    assert i_if < i_else < i_rep, "initial held-out report must be in the non-resume branch"
    assert "cpu_eval_model(model).to(device).eval()" in src
    assert "torch.set_rng_state(rng_state)" in src
    tsrc = inspect.getsource(W.train)
    assert "rep = held_epoch_report(model, d, loader, device)" in tsrc and '"cpu"' not in tsrc
    built = (V7 / "train_b2_v7_kernel.py").read_text()
    assert 'held_epoch_report(m0, d, loader, "cpu")' not in built and "held_epoch_report(m0, d, loader, device)" in built
    note = ""
    if EP3_CKPT.is_file():
        ck = W.load_resume_ckpt(EP3_CKPT)  # raises on recipe mismatch
        assert ck["config"] == W.train_config()
        note = f"; epoch-{ck['epoch']} checkpoint {EP3_CKPT.name} passes recipe validation"
    print("  v7 resume skips the initial held-out report; initial + per-epoch held_epoch_report run on device" + note)
