#!/usr/bin/env python3
"""CPU tests for Visual-First B2 v3 (Idea Creator's range_iter/r7_visual_b2_v3_20261219.md): visual_b2_model.py additions,
adapters/visual_b2.py format dispatch, kaggle_b2/train_b2_v3.py + kernel_v3. Synthetic data, no downloads.

  Fix 1  kinematic unicycle head: mirror oddness <= 1e-5 fp32 on random weights (biased trunk, real trunk), also after the centred
         zoom + flip and after one optimiser step; y is the midpoint integral of the tied (ds, dpsi); ds >= 0; symmetric scene
  Fix 2  no hinge / consistency loss in the v3 loss; class-balanced sampler rules; Stage 1 criterion 5 report-only
  Fix 3  centred zoom commutes with the flip; 0 replicated border pixels for 3 cameras x 8 perturbations at Z = 1.60 (analytic +
         empirical warp with a marker border); v3 perturbation set has no +-4 m
  Fix 4  400-frame stratified Stage 1 subset; 5 min timeout guard -> STAGE1_TIMEOUT rc 0; stream_metadata download + early stop
  adapter  v3 checkpoint roundtrip + zoom; v1 (head_B2.pt) backward compatible, bit-identical to the pre-v3 adapter output
  kernel_v3 build current; built kernel end to end on fake shards -> head_B2v3.pt -> adapter
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_b2"))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ.setdefault("B2_OUT", tempfile.mkdtemp())
os.environ.setdefault("B2_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v3 as T3  # noqa: E402
import test_visual_b2 as T2  # noqa: E402  (helpers: BiasedTrunk, fake shards, _status)

TRUNK = T2.TRUNK
V1_HEAD = Path("/workspace/gpubot/b2-visual-first-v2/kout/head_B2.pt")
torch.manual_seed(0)
torch.set_num_threads(2)
PY = sys.executable


def _rand_head(scale=1.0):
    h = B2.KinematicHead()
    with torch.no_grad():
        for p in h.parameters():
            p.add_(torch.randn_like(p) * 0.1 * scale)
        h.out.weight.mul_(5.0 * scale)  # sizeable headings / steps so the oddness check is meaningful
        h.out.bias.add_(torch.tensor([1.0, 0.3]))
    return h


def _odd(m, x, u):
    m.eval()
    with torch.no_grad():
        p = m(x, u)
        pm = m(torch.flip(x, [-1]), MT.mirror_status(u))
    return (pm - MT.mirror_plan(p)).abs().max().item(), p


def test_kinematic_mirror_oddness_random_weights():
    worst, scale_seen = 0.0, 0.0
    for seed in range(5):
        torch.manual_seed(seed)
        m = B2.VisualB2Kinematic(T2.BiasedTrunk(), _rand_head()).eval()
        x = torch.rand(4, 3, 252, 1008)
        u = T2._status()
        e, p = _odd(m, x, u)
        worst = max(worst, e)
        scale_seen = max(scale_seen, p[..., 1:].abs().max().item())
        # after centred zoom + flip: zoom the stitch, resize/normalise, then the model
        st = torch.rand(4, 3, 256, 1024)
        xz = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(st, 1.6))
        e2, _ = _odd(m, xz, u)
        worst = max(worst, e2)
        # symmetric scene
        xs = torch.rand(1, 3, 252, 504)
        xs = torch.cat([xs, torch.flip(xs, [-1])], -1)
        with torch.no_grad():
            ps = m(xs, torch.tensor([[0.0, 1, 0, 0, 4.0, 0, 0, 0]]))
        worst = max(worst, ps[..., 1].abs().max().item(), ps[..., 2].abs().max().item())
    assert worst <= 1e-5, worst
    assert scale_seen > 0.05, scale_seen
    print(f"  kinematic head, random weights (5 seeds, biased trunk): max mirror oddness {worst:.2e} incl. centred zoom 1.60 + flip "
          f"and symmetric scene; max |y|,|heading| {scale_seen:.3f}")


def test_kinematic_consistency():
    torch.manual_seed(3)
    m = B2.VisualB2Kinematic(T2.BiasedTrunk(), _rand_head()).eval()
    x = torch.rand(6, 3, 252, 1008)
    u = T2._status(6) if True else None
    with torch.no_grad():
        a, b = m.tokens(x)
        ds, dpsi = m.tied_steps(a, b, u)
        p = m.combine(a, b, u)
        pf = m(x, u)
    assert torch.equal(p, pf) and p.shape == (6, 8, 3) and p.dtype == torch.float32
    assert (ds >= 0).all()
    psi = torch.cumsum(dpsi, 1)
    mid = psi - 0.5 * dpsi
    xi = torch.cumsum(ds * torch.cos(mid), 1)
    yi = torch.cumsum(ds * torch.sin(mid), 1)
    err = max((p[..., 0] - xi).abs().max().item(), (p[..., 1] - yi).abs().max().item(), (p[..., 2] - psi).abs().max().item())
    step = B2.plan_step_lengths(p)
    err_step = (step - ds).abs().max().item()
    # heading straight + lateral offset is impossible: if all dpsi = 0 then y = 0
    z = B2.unicycle_integrate(torch.rand(3, 8) + 0.1, torch.zeros(3, 8))
    assert z[..., 1].abs().max() == 0 and torch.equal(z[..., 2], torch.zeros(3, 8))
    # sign: positive heading increments -> y > 0 (left), negative -> y < 0
    assert (B2.unicycle_integrate(torch.ones(1, 8), torch.full((1, 8), 0.05))[..., 1] > 0).all()
    assert (B2.unicycle_integrate(torch.ones(1, 8), torch.full((1, 8), -0.05))[..., 1] < 0).all()
    assert err <= 1e-6 and err_step <= 1e-5, (err, err_step)
    # aux loss zero on identical plan/label, positive otherwise
    assert B2.kinematic_aux_loss(p, p).item() == 0.0 and B2.kinematic_aux_loss(p, p + 0.1).item() > 0
    print(f"  kinematic consistency: plan == midpoint integral of tied (ds, dpsi), max err {err:.1e}; step lengths == ds, err "
          f"{err_step:.1e}; ds >= 0; straight heading -> y = 0 exactly")


def test_real_trunk_v3_oddness_after_step():
    if not TRUNK.is_file():
        print("  SKIP real trunk (absent)")
        return
    trunk = B2.TrainableTrunk(str(TRUNK), k=4)
    m = B2.VisualB2Kinematic(trunk, _rand_head())
    x = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(torch.rand(2, 3, 256, 1024)))
    u = T2._status(2)
    e0 = _odd(m, x, u)[0]
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    loss = B2.kinematic_aux_loss(m(x, u), torch.zeros(2, 8, 3)) + (m(x, u)[..., :2] - 1).abs().mean()
    loss.backward()
    opt.step()
    e1 = _odd(m, x, u)[0]
    assert e0 <= 1e-5 and e1 <= 1e-5, (e0, e1)
    print(f"  real DINOv2 trunk (K=4) + zoomed input: oddness {e0:.2e} before, {e1:.2e} after one optimiser step")


def test_centered_zoom_and_flip():
    x = torch.rand(2, 3, 256, 1024)
    z = B2.centered_zoom_stitch(x, 1.6)
    d = (torch.flip(z, [-1]) - B2.centered_zoom_stitch(torch.flip(x, [-1]), 1.6)).abs().max().item()
    assert d <= 5e-5, d  # fp32 grid_sample rounding on noise (~2e-5); the plan oddness test covers the model
    assert B2.centered_zoom_stitch(x, 1.0) is x
    # equals crop-then-resize (cv2) up to interpolation rounding on a smooth image
    import cv2

    im = cv2.GaussianBlur((np.random.rand(256, 1024, 3) * 255).astype(np.uint8), (0, 0), 4)
    t = torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255
    outs = []
    for c0, c1 in B2.CAM_COLS:
        cr = im[:, c0:c1]
        h, w = cr.shape[:2]
        nh, nw = int(round(h / 1.6)), int(round(w / 1.6))
        t0, l0 = (h - nh) // 2, (w - nw) // 2
        outs.append(cv2.resize(cr[t0:t0 + nh, l0:l0 + nw], (w, h), interpolation=cv2.INTER_LINEAR))
    cv = np.concatenate(outs, 1).astype(float)
    zz = B2.centered_zoom_stitch(t, 1.6)[0].permute(1, 2, 0).numpy() * 255
    dm = np.abs(cv - zz).mean()
    assert dm < 1.0, dm
    print(f"  centred zoom 1.60 commutes with the horizontal flip (max diff {d:.1e}); matches cv2 crop + resize (mean diff "
          f"{dm:.3f} uint8 levels); window sizes 160x170 (l0/r0) and 160x300 (f0) of 256x272 / 256x480")


def test_border_smear_zero():
    import cv2

    assert len(T3.D1_PERTURB) == 8 and all(abs(dl) <= 2.0 for _, dl in T3.D1_PERTURB)
    assert sorted(round(math.degrees(dy)) for dy, dl in T3.D1_PERTURB if dl == 0) == [-10, -5, 5, 10]
    assert sorted(dl for dy, dl in T3.D1_PERTURB if dy == 0) == [-2, -1, 1, 2]
    res = T3.border_smear_check()
    assert res["pass"] and res["replicated_px_total"] == 0, res
    worst_emp, per = 0, {}
    # empirical: warp the source-coordinate images (x and y of each source pixel, INTER_LINEAR, BORDER_REPLICATE), crop and zoom
    # exactly as the training pipeline does, and read where each zoomed crop pixel comes from.
    for dy, dl in T3.D1_PERTURB:
        for cam in B1.CAMS:
            yy, xx = np.mgrid[0:270, 0:480].astype(np.float32)
            Hm = B1.perturb_homography(cam, dy, dl)
            wx = cv2.warpPerspective(xx, Hm, (480, 270), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wy = cv2.warpPerspective(yy, Hm, (480, 270), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            k = B1.CAMS.index(cam)
            c_a, c_b = B2.CAM_COLS[k]
            r0, r1, c0, c1 = B1.CROP[cam]
            full = np.zeros((256, 1024, 3), np.float32)
            full[:, c_a:c_b, 0] = wx[r0:r1, c0:c1]
            full[:, c_a:c_b, 1] = wy[r0:r1, c0:c1]
            zc = T3.zoom_np(full)[:, c_a:c_b]
            bad = (zc[..., 0] < -0.01) | (zc[..., 0] > 479.01) | (zc[..., 1] < -0.01) | (zc[..., 1] > 269.01)
            n = int(bad.sum())
            per[(cam, round(math.degrees(dy)), dl)] = n
            worst_emp += n
    # unzoomed reference: v2 smear exists
    ref = T3.border_smear_check(zoom=1.0)
    assert worst_emp == 0, per
    assert ref["replicated_px_total"] > 0
    print(f"  border smear at Z=1.60: {res['replicated_px_total']} replicated px over 3 cameras x 8 perturbations "
          f"({100 * res['replicated_frac']:.2f} %), min distance of any source sample to the image border "
          f"{res['min_border_margin_px']:.2f} px; empirical coordinate-map warp through crop + zoom: {worst_emp} px from outside; without zoom "
          f"{ref['replicated_px_total']} px ({100 * ref['replicated_frac']:.2f} %)")
    for key, v in res["per_case"].items():
        print("    ", key, {c[-2:]: (d["replicated_px"], round(d["border_margin_px"], 2)) for c, d in v.items()})


def test_fix2_losses_and_sampler():
    src = (JOB / "kaggle_b2" / "train_b2_v3.py").read_text()
    assert "command_order_hinge" not in src and "consistency_hinge" not in src
    assert (T3.W_HINGE, T3.W_CONSIST, T3.W_PAIR, T3.W_AUX) == (0.0, 0.0, 1.0, 0.5)
    # v2 untouched
    v2 = (JOB / "kaggle_b2" / "train_b2.py").read_text()
    assert "HINGE_MARGIN, W_PAIR, W_HINGE, W_CONSIST = 1.5, 1.0, 0.5, 0.5" in v2
    # sampler
    def cls(n_l, n_s, n_r, n_u):
        return [0] * n_l + [1] * n_s + [2] * n_r + [3] * n_u
    a = B2.class_balance_weights(cls(125, 739, 47, 89))  # mini proxy ~ 4.7 % RIGHT
    assert a["resample"] and a["boosted"] == ["RIGHT"] and abs(a["target_fractions"]["RIGHT"] - 0.10) < 1e-12, a
    b = B2.class_balance_weights(cls(125, 739, 60, 76))  # both >= 5 %
    assert not b["resample"] and all(abs(w - 1) < 1e-12 for w in b["weights"].values()), b
    c = B2.class_balance_weights(cls(20, 900, 30, 50))
    assert c["boosted"] == ["LEFT", "RIGHT"] and abs(sum(c["target_fractions"].values()) - 1) < 1e-12
    assert abs(c["target_fractions"]["LEFT"] - 0.1) < 1e-12 and abs(c["target_fractions"]["RIGHT"] - 0.1) < 1e-12
    # resample reaches ~10 %
    classes = cls(125, 739, 47, 89)
    fids = list(range(len(classes)))
    by = dict(zip(fids, classes))
    out = []
    for ep in range(400):
        out += B2.balanced_epoch_frames(fids, by, a, np.random.default_rng([0, 2000 + ep]))
    fr = np.mean([by[f] == 2 for f in out])
    assert len(out) == 400 * len(fids) and 0.095 < fr < 0.105, fr
    assert B2.balanced_epoch_frames(fids, by, b, np.random.default_rng(0)) == fids
    print(f"  Fix 2: hinge/consistency removed from v3 (W 0 / 0), v2 file keeps them; sampler: RIGHT 4.7 % -> boosted to "
          f"{100 * fr:.2f} % of sampled frames; both >= 5 % -> no resampling; both rare -> each 10 %")


def _checks(cmd=0.5):
    return T2._checks(cmd=cmd)


def test_stage1_v3_report_only_and_subset():
    v = B2.stage1_verdict_v3(_checks(cmd=0.2))
    assert v["verdict"] == "GO" and len(v["criteria"]) == 4 and v["report_only"]["order_pass_frac"] == 0.2, v
    assert B2.stage1_verdict(_checks(cmd=0.2))["verdict"] == "NO-GO"  # v2 still gates on it
    assert B2.stage1_verdict_v3(T2._checks(ade=1.3))["verdict"] == "NO-GO"
    rng = np.random.default_rng(1)
    rows, fid = [], 0
    logs = [f"held{i}" for i in range(7)]
    for li, lg in enumerate(logs):
        for k in range(340):
            cmd = int(rng.choice(4, p=[0.12, 0.74, 0.05, 0.09]))
            u = [0.0] * 4
            u[cmd] = 1.0
            ns = cmd == 1 and rng.random() < 0.6
            rows.append({"fid": fid, "log": lg, "u": u + [4.0, 0, 0, 0], "near_straight": bool(ns)})
            fid += 1
    s1 = B2.stratified_stage1_subset(rows, 400, 200, seed=0)
    s2 = B2.stratified_stage1_subset(rows, 400, 200, seed=0)
    assert s1 == s2 and len(s1) == 400 and len(set(s1)) == 400
    byid = {r["fid"]: r for r in rows}
    nn = sum(byid[f]["near_straight"] for f in s1)
    assert nn >= 200, nn
    per_log = {lg: sum(byid[f]["log"] == lg for f in s1) for lg in logs}
    assert max(per_log.values()) - min(per_log.values()) <= 8, per_log
    cmds = {B2.CMD_NAMES[k]: sum(B2.command_class(byid[f]["u"]) == k for f in s1) for k in range(4)}
    assert all(cmds[c] > 0 for c in ("LEFT", "STRAIGHT", "RIGHT")), cmds
    few = [dict(r, near_straight=r["fid"] < 30) for r in rows]
    s3 = B2.stratified_stage1_subset(few, 400, 200, seed=0)
    assert len(s3) == 400 and sum(few[f]["near_straight"] for f in s3) == 30
    small = rows[:120]
    assert len(B2.stratified_stage1_subset(small, 400, 200, seed=0)) == 120
    print(f"  Stage 1 v3: criterion 5 report-only (GO with order_pass_frac 0.2; v2 verdict still NO-GO); subset 400 frames, "
          f"{nn} near-straight, per-log {sorted(per_log.values())}, commands {cmds}, deterministic; fewer near-straight / small held set OK")


def test_stage1_timeout_guard():
    import time as _t

    def slow():
        _t.sleep(5)
        return 1
    t = _t.time()
    try:
        T3.run_stage1_guarded(slow, 0.5)
        raise AssertionError("no timeout")
    except T3.Stage1Timeout:
        pass
    assert _t.time() - t < 3
    assert T3.run_stage1_guarded(lambda: 7, 5) == 7
    import signal
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    print("  Stage 1 timeout guard: SIGALRM fires inside a long call, normal calls unaffected, timer cleared afterwards")


def test_metadata_download_and_early_stop_v3():
    import tarfile

    base = Path(tempfile.mkdtemp())
    src = base / "src"
    md = src / "openscene-v1.1" / "meta_datas" / "trainval"
    md.mkdir(parents=True)
    for i, lg in enumerate(T3.LOGS):
        pickle.dump([{"log": lg, "i": i}], open(md / f"{lg}.pkl", "wb"))
    for i in range(5):
        pickle.dump([{"unwanted": i}], open(md / f"zz_unwanted_{i}.pkl", "wb"))
    tgz = base / "meta.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(src / "openscene-v1.1", arcname="openscene-v1.1")
    old_tmp, old_url, old_open = T3.TMP, T3.META_URL, tarfile.open
    reads = {"members": 0}

    class Counting:
        def __init__(self, tf):
            self.tf = tf

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.tf.close()

        def __iter__(self):
            for m in self.tf:
                reads["members"] += 1
                yield m

        def extractfile(self, m):
            return self.tf.extractfile(m)

    try:
        T3.TMP = base / "tmp"
        T3.TMP.mkdir()
        T3.META_URL = tgz.resolve().as_uri()
        tarfile.open = lambda *a, **k: Counting(old_open(*a, **k))
        kept = T3.stream_metadata()
    finally:
        tarfile.open = old_open
        T3.TMP, T3.META_URL = old_tmp, old_url
    assert sorted(kept) == T3.LOGS
    assert not (base / "tmp" / "openscene_metadata_trainval.tgz").exists()
    with old_open(tgz, "r:gz") as tf:
        n_all = sum(1 for _ in tf)
    assert reads["members"] < n_all
    print(f"  v3 stream_metadata: 49/49 logs kept, stopped after {reads['members']} of {n_all} members, archive deleted")


def test_kernel_v3_build_current():
    spec = importlib.util.spec_from_file_location("build_kernel_v3", JOB / "kaggle_b2" / "build_kernel_v3.py")
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    built = JOB / "kaggle_b2" / "kernel_v3" / "train_b2_v3_kernel.py"
    assert built.read_text() == Bm.build()
    meta = json.loads((JOB / "kaggle_b2" / "kernel_v3" / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "train_b2_v3_kernel.py" and meta["is_private"] == "true"
    # v2 files unchanged vs HEAD
    r = subprocess.run(["git", "-C", str(JOB), "diff", "--quiet", "HEAD", "--", "kaggle_b2/train_b2.py",
                        "kaggle_b2/build_kernel.py"], capture_output=True)
    assert r.returncode == 0, "B2 v2 kernel files changed"
    print("  kernel_v3 build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(), "; v2 train_b2.py untouched")


def _adapter(cache):
    from adapters.base import make_adapter

    return make_adapter("visual_b2", cache).open()


def _frames():
    import cv2

    out = []
    for t in ("00", "232", "240"):
        fr = {}
        for c, size in (("l0", (272, 256)), ("f0", (480, 256)), ("r0", (272, 256))):
            im = cv2.imread(f"/workspace/gpubot/b2-mars-lap/frames/visual_b2_openscene_v3_step{t}_cam_{c}.png")[:, :, ::-1]
            fr["cam_" + c] = np.ascontiguousarray(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR))
        out.append(fr)
    return out


def test_v1_backward_compatible():
    if not V1_HEAD.is_file() or not (JOB / "..").exists():
        print("  SKIP v1 head absent")
        return
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(V1_HEAD, cache / "weights" / "visual_b2" / "head.pt")
    a = _adapter(cache)
    assert type(a.model).__name__ == "VisualB2" and type(a.model.head).__name__ == "Head" and a.input_zoom == 1.0
    assert "format" not in a.info
    outs = []
    for fr in _frames():
        for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
            ego = {"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
            a.reset()
            p, e, _ = a.step([fr], ego)
            assert e["mirror_tied"] is True
            outs.append(p.trajectory.clone())
    P = torch.cat(outs)
    # reference: the adapter as committed at HEAD (pre-v3), run in a subprocess from a git export
    ref_dir = Path(tempfile.mkdtemp())
    subprocess.run(f"git -C {JOB.parents[1]} archive HEAD:gpu_jobs/mars-three | tar -x -C {ref_dir}", shell=True, check=True)
    script = ref_dir / "ref.py"
    script.write_text(f'''
import sys, shutil
from pathlib import Path
sys.path.insert(0, {str(ref_dir)!r})
import numpy as np, torch, cv2
from adapters.base import make_adapter
a = make_adapter("visual_b2", Path({str(cache)!r})).open()
outs = []
for t in ("00", "232", "240"):
    fr = {{}}
    for c, size in (("l0", (272, 256)), ("f0", (480, 256)), ("r0", (272, 256))):
        im = cv2.imread(f"/workspace/gpubot/b2-mars-lap/frames/visual_b2_openscene_v3_step{{t}}_cam_{{c}}.png")[:, :, ::-1]
        fr["cam_" + c] = np.ascontiguousarray(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR))
    for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
        ego = {{"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}}
        a.reset()
        p, e, _ = a.step([fr], ego)
        outs.append(p.trajectory.clone())
torch.save(torch.cat(outs), {str(ref_dir / "ref.pt")!r})
''')
    r = subprocess.run([PY, str(script)], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.returncode == 0, r.stderr[-2000:]
    R = torch.load(ref_dir / "ref.pt")
    assert torch.equal(P, R), (P - R).abs().max()
    print(f"  v1 head_B2.pt (sha {hashlib.sha256(V1_HEAD.read_bytes()).hexdigest()[:8]}): loads as VisualB2/MT.Head, zoom 1.0; "
          f"{len(outs)} plans on 3 Mars frames x 3 commands bit-identical to the HEAD adapter output")


def test_fake_shard_e2e_v3_and_adapter():
    if not TRUNK.is_file():
        print("  SKIP e2e (trunk absent)")
        return
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, B2_FAKE="1", B2_OUT=str(out), B2_TMP=str(base / "tmp"), B2_TRUNK=str(TRUNK), B2_TIMING_FRAMES="2",
               B2_WARMUP_FRAMES="1", B2_MICRO="2", B2_EPOCHS_FORCE="1", B2_WORKERS="2", CUDA_VISIBLE_DEVICES="")
    kern = str(JOB / "kaggle_b2" / "kernel_v3" / "train_b2_v3_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete" and (out / "rc").read_text().strip() == "0", res.get("status")
    assert res["border_smear"]["pass"] and res["command_counts"]["train"]["RIGHT"] == 4
    v = json.loads((out / "verdict_B2v3.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO") and len(v["criteria"]) == 4 and "report_only" in v
    assert res["stage1"]["oddness_fp32"] <= 1e-5 and res["stage1"]["kinematic_y_vs_heading_max_abs_m"] <= 1e-5
    ck = torch.load(out / "head_B2v3.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v3" and ck["arm"] == "B2v3" and ck["symmetric"] is True and ck["input_zoom"] == 1.6
    assert ck["state_dict"]["out.weight"].shape == (2, 256) and len(ck["trunk_state_dict"]) == 174
    assert not (out / "head_B2.pt").exists()
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v3.pt", cache / "weights" / "visual_b2" / "head.pt")
    a = _adapter(cache)
    assert type(a.model).__name__ == "VisualB2Kinematic" and type(a.model.head).__name__ == "KinematicHead"
    assert a.input_zoom == 1.6 and a.info["input_zoom"] == 1.6
    s = a.single()
    assert s["state"] == "loaded" and s["poses"] == 8, s
    worst = 0.0
    for fr in _frames():
        for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
            ego = {"command": [float(q) for q in cmd], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
            inp = a.preprocess([fr], ego)
            x = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(inp["stitch"], 1.6))
            with torch.no_grad():
                p = a.model(x, inp["status"])
                pm = a.model(torch.flip(x, [-1]), MT.mirror_status(inp["status"]))
            worst = max(worst, (pm - MT.mirror_plan(p)).abs().max().item())
            a.reset()
            pl, _, _ = a.step([fr], ego)
            assert torch.allclose(pl.trajectory, p, atol=0, rtol=0)
            ds = B2.plan_step_lengths(pl.trajectory)
            assert (ds >= 0).all()
    assert worst <= 1e-5, worst
    # timeout path: cap ~0 -> STAGE1_TIMEOUT, rc 0, head kept
    out2 = base / "out_to"
    env2 = dict(env, B2_OUT=str(out2), B2_TMP=str(base / "tmp2"), B2_EVAL_CAP_S="0.001")
    shutil.copytree(base / "tmp" / "fake", base / "tmp2" / "fake")
    r = subprocess.run([PY, kern], env=env2, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    v2 = json.loads((out2 / "verdict_B2v3.json").read_text())
    assert v2["verdict"] == "STAGE1_TIMEOUT" and (out2 / "rc").read_text().strip() == "0" and (out2 / "head_B2v3.pt").is_file(), v2
    assert (out2 / "results.json").is_file()
    print(f"  kernel_v3 end to end on fake shards: {res['status']}, Stage 1 {v['verdict']}, oddness "
          f"{res['stage1']['oddness_fp32']:.1e}, kinematic y-vs-heading {res['stage1']['kinematic_y_vs_heading_max_abs_m']:.1e}; "
          f"adapter loads v3 (zoom {a.input_zoom}), forward == zoomed manual path, mirror oddness {worst:.1e}; timeout run -> "
          f"{v2['verdict']}, rc 0, completed checks {v2.get('completed_checks')}")


def test_mars_frame_zoom_sanity():
    import cv2

    im = cv2.imread("/workspace/gpubot/b2-mars-lap/frames/visual_b2_openscene_v3_step00_cam_f0.png")
    assert im is not None
    print(f"  Mars step00 cam_f0 saved frame {im.shape[1]}x{im.shape[0]} (display copy; the model crop is 480x256)")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK", t.__name__)
