#!/usr/bin/env python3
"""CPU tests for Visual-First B2 v5 (Idea Creator's range_iter/r7_visual_b2_v5_20261220.md): kaggle_b2/train_b2_v5.py + kernel_v5,
visual_b2_model.py mask_accel gate, adapters/visual_b2.py format visual_b2-v5. Synthetic data, no downloads.

  1  mask_accel=True: exact braking immunity and exact fp32 mirror oddness; default False leaves v1 / v3 models unchanged
  2  moving-frame training filter (vx >= 1.5 and x4_gt >= 6.0, train only; held-out unfiltered; held_ade_moving_m)
  3  mirror-safe vx jitter / zero-speed dropout
  4  Stage 1 speed checks, caps, 25-frame restoring subset, verdict_B2v5.json
  5  backward compatibility of visual_b2-v1, v3, v4 (real checkpoints) and synthetic ones; mask_accel False
  6  kernel_v5 build current, compiles, self-contained; v2 / v3 / v4 kernels bit-identical; built kernel_v5 end to end on fake shards
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import py_compile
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
import train_b1 as B1  # noqa: E402,F401
import train_b2_v5 as T5  # noqa: E402
import train_b2_v4 as T4  # noqa: E402
import test_visual_b2 as T2  # noqa: E402

TRUNK = T2.TRUNK
V1_HEAD = Path("/workspace/gpubot/b2-visual-first-v2/kout/head_B2.pt")
V3_HEAD = Path("/workspace/gpubot/b2-visual-first-v3/kout/head_B2v3.pt")
V4_HEAD = Path("/workspace/gpubot/b2-visual-first-v4/kout/head_B2v4.pt")
PREV5 = JOB / "kaggle_b2" / "visual_b2_model_prev5.py"
torch.manual_seed(0)
torch.set_num_threads(2)
PY = sys.executable


def _rand_head(kind="kin"):
    h = B2.KinematicHead() if kind == "kin" else MT.Head()
    with torch.no_grad():
        for p in h.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        h.out.weight.mul_(5.0)
    return h


def _model(seed=1, mask=True, kind="kin"):
    torch.manual_seed(seed)
    trunk = T2.BiasedTrunk()
    if kind == "kin":
        return B2.VisualB2Kinematic(trunk, _rand_head("kin"), mask_accel=mask).eval()
    return B2.VisualB2(trunk, _rand_head("v1"), mask_accel=mask).eval()


def _odd(m, x, u):
    with torch.no_grad():
        p = m(x, u)
        pm = m(torch.flip(x, [-1]), MT.mirror_status(u))
    return (pm - MT.mirror_plan(p)).abs().max().item()


def _prev5_module():
    spec = importlib.util.spec_from_file_location("visual_b2_model_prev5", PREV5)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_mask_accel_braking_immunity_and_oddness():
    worst_odd, sens_unmasked = 0.0, 0.0
    for kind in ("kin", "v1"):
        for seed in range(3):
            m = _model(seed, True, kind)
            assert m.mask_accel is True
            x = torch.rand(6, 3, 252, 1008)
            u = torch.zeros(6, 8)
            u[:, 1] = 1
            u[:, 4] = torch.linspace(0, 8, 6)
            u[:, 5] = torch.linspace(-0.4, 0.4, 6)
            u[:, 6] = torch.linspace(-3, 2, 6)
            u[:, 7] = torch.linspace(1.5, -1.5, 6)
            u0 = u.clone()
            u0[:, 6:8] = 0
            ub = u.clone()
            ub[:, 6], ub[:, 7] = -2.0, 1.0
            with torch.no_grad():
                p_ref = m(x, u0)
                p_b = m(x, ub)
                p_any = m(x, u)
            d = max((p_b - p_ref).abs().max().item(), (p_any - p_ref).abs().max().item())
            assert d == 0.0, (kind, seed, d)
            assert torch.equal(u[:, 6], torch.linspace(-3, 2, 6)), "caller status modified"
            worst_odd = max(worst_odd, _odd(m, x, u), _odd(m, x, ub))
            mu = _model(seed, False, kind)
            with torch.no_grad():
                sens_unmasked = max(sens_unmasked, (mu(x, ub) - mu(x, u0)).abs().max().item())
    assert worst_odd == 0.0, worst_odd
    assert sens_unmasked > 0, "unmasked model should react to ax"
    # default is False and equals the pre-v5 class bit-for-bit
    P = _prev5_module()
    for kind in ("kin", "v1"):
        torch.manual_seed(5)
        trunk = T2.BiasedTrunk()
        head = _rand_head(kind)
        new = (B2.VisualB2Kinematic(trunk, head) if kind == "kin" else B2.VisualB2(trunk, head)).eval()
        old = (P.VisualB2Kinematic(trunk, head) if kind == "kin" else P.VisualB2(trunk, head)).eval()
        assert new.mask_accel is False
        x = torch.rand(5, 3, 252, 1008)
        u = torch.randn(5, 8)
        u[:, :4] = 0
        u[:, 1] = 1
        with torch.no_grad():
            assert torch.equal(new(x, u), old(x, u)), kind
    tm = T5.make_model(None, 1, "cpu") if not TRUNK.is_file() else None
    print(f"  mask_accel=True: max |plan(ax=-2, ay=1) - plan(ax=0, ay=0)| = 0.0 and any-accel diff = 0.0 (fp32, kinematic + v1 heads); "
          f"fp32 mirror oddness {worst_odd}; unmasked sensitivity to ax {sens_unmasked:.3g}; default False == pre-v5 model bit-identical")
    del tm


class _Tab:
    pass


def _row(fid, held, vx, x4, cmd=1, log="L"):
    u = [0.0] * 8
    u[cmd] = 1.0
    u[4] = vx
    y = np.zeros((8, 3), np.float32)
    y[:, 0] = np.linspace(x4 / 8, x4, 8)
    return {"fid": fid, "held": held, "u": np.array(u, np.float32), "y": y, "log": log, "near_straight": True, "t": 0.0,
            "perts": []}


def test_moving_frame_filter():
    tb = _Tab()
    rows = [_row(0, False, 5.0, 20.0), _row(1, False, 1.0, 20.0), _row(2, False, 5.0, 3.0), _row(3, False, 1.5, 6.0),
            _row(4, False, 1.49, 6.0), _row(5, False, 3.0, 5.99), _row(6, True, 0.0, 0.0), _row(7, True, 6.0, 24.0)]
    tb.rows = rows
    keep, info = T5.moving_filter(tb)
    assert keep == [0, 3], keep
    assert info["train_frames_before"] == 6 and info["train_frames_after"] == 2
    assert info["held_frames"] == 2 and info["held_moving_frames"] == 1
    assert (T5.MOVE_VX_MIN, T5.MOVE_X4_MIN) == (1.5, 6.0)
    src = (JOB / "kaggle_b2" / "train_b2_v5.py").read_text()
    assert 'c["held_ade_moving_m"]' in src and "train_fids, mf = moving_filter(table)" in src
    assert "choose_budget_v5(timing, n_train)" in src
    print(f"  moving filter: kept {keep} of train fids 0..5 (vx>=1.5 and x4>=6, inclusive), held-out fids untouched; "
          f"counts {info['train_frames_before']} -> {info['train_frames_after']}")


def test_vx_jitter_mirror_safe():
    n = 4000
    u = torch.zeros(n, 8)
    u[:, 1] = 1
    u[:, 4] = torch.rand(n) * 3.0  # some low speeds so the clamp is exercised
    u[:, 5] = torch.randn(n) * 0.2
    u[:, 6] = torch.randn(n)
    fids = list(range(n))
    a, modes = T5.vx_jitter(u, fids, 1)
    b, modes2 = T5.vx_jitter(u, fids, 1)
    assert torch.equal(a, b) and modes == modes2
    assert torch.equal(a[:, [0, 1, 2, 3, 5, 6, 7]], u[:, [0, 1, 2, 3, 5, 6, 7]])
    assert (a[:, 4] >= 0).all()
    fz, fj, fk = (modes.count(m) / n for m in ("zero", "jitter", "keep"))
    assert abs(fz - 0.15) < 0.025 and abs(fj - 0.35) < 0.03 and abs(fk - 0.5) < 0.03, (fz, fj, fk)
    assert (a[[m == "zero" for m in modes], 4] == 0).all()
    d = (a[:, 4] - u[:, 4])[[m == "jitter" for m in modes]]
    assert d.min() >= -2.5 - 1e-6 and d.max() <= 1.5 + 1e-6
    assert torch.equal(a[[m == "keep" for m in modes], 4], u[[m == "keep" for m in modes], 4])
    clamped = sum(1 for i, m in enumerate(modes) if m == "jitter" and a[i, 4] == 0 and u[i, 4] > 0)
    # mirror: mirror_status keeps vx, so the mirrored branch sees the identical jittered vx
    assert torch.equal(MT.mirror_status(a)[:, 4], a[:, 4])
    # a different epoch redraws
    c, _ = T5.vx_jitter(u, fids, 2)
    assert not torch.equal(a, c)
    # subset of frames gets the same per-frame draw (per fid, independent of batch composition)
    sub = [7, 3, 100]
    e, _ = T5.vx_jitter(u[sub], sub, 1)
    assert torch.equal(e[:, 4], a[sub, 4])
    print(f"  vx jitter: zero {fz:.3f} / jitter {fj:.3f} / keep {fk:.3f} (targets 0.15 / 0.35 / 0.50); clamped-to-0 jitters {clamped}; "
          "deterministic per (epoch, fid); mirrored vx identical; other status columns unchanged")


def test_vx_jitter_in_frame_loss_shared():
    """The jittered status is built once per micro-batch and fed to every view slot and both branches through model.combine."""
    src = (JOB / "kaggle_b2" / "train_b2_v5.py").read_text()
    assert "if train and vx_aug is not None:" in src and "u, _ = vx_jitter(u, fids, vx_aug[0], vx_aug[1])" in src
    assert src.index("u, _ = vx_jitter") < src.index("plans.append(model.combine(a.float(), b.float(), u))")
    assert "vx_aug=(ep + 1, seed)" in src


def test_stage1_caps_subset_speed_checks_constants():
    assert T5.TRAIN_CAP_MIN == 76.0 and T5.EVAL_CAP_S == 420.0 and T5.RESTORE_FRAMES == 25
    assert T5.EVAL_CAP_MIN == 7.0 and T5.ABORT_MIN == 108.0
    assert (T5.ZOOM, T5.W_CONSIST, T5.CONSIST_MARGIN, T5.W_HINGE, T5.MASK_ACCEL) == (1.30, 0.5, 0.5, 0.0, True)
    assert T4.TRAIN_CAP_MIN == 80.0 and T4.RESTORE_FRAMES == 60
    b = T5.size_for_k_v5(0.05, 5000)
    assert b["epochs"] == min(int(math.floor(76 * 60 / (0.05 * 5000))), 8) and not b["rotating_subset"], b
    rng = np.random.default_rng(1)
    rows, fid = [], 0
    for lg in [f"held{i}" for i in range(7)]:
        for k in range(60):
            r = _row(fid, True, 5.0, 20.0, log=lg)
            r["near_straight"] = bool(rng.random() < 0.6)
            rows.append(r)
            fid += 1
    tb = _Tab()
    tb.rows = rows
    subset = B2.stratified_stage1_subset(rows, 400, 200, seed=0)
    r1 = T5.restoring_subset(tb, subset)
    assert r1 == T5.restoring_subset(tb, subset) and len(r1) == 25 and set(r1) <= set(subset)
    assert all(rows[f]["near_straight"] for f in r1)
    # verdict: v4 criteria + speed checks
    base = {"oddness_fp32": 0.0, "held_ade_xy_m": 0.5,
            "clean": {s: {"sign_correct_frac": 1.0} for s in B2.SIDES},
            "ood": {nm: {s: {"sign_correct_frac": 1.0} for s in B2.SIDES} for nm in B2.OOD_NAMES},
            "command_onset": {"order_pass_frac": 0.0}}
    good = {**base, "speed_checks": {"zero_speed_escape": {"pass": True}, "braking_immunity": {"pass": True}}}
    v = T5.stage1_verdict_v5(good)
    assert v["verdict"] == "GO" and len(v["criteria"]) == 6, v
    bad = {**base, "speed_checks": {"zero_speed_escape": {"pass": False}, "braking_immunity": {"pass": True}}}
    assert T5.stage1_verdict_v5(bad)["verdict"] == "NO-GO"
    assert T5.stage1_verdict_v5(base)["verdict"] == "NO-GO"
    print(f"  caps TRAIN {T5.TRAIN_CAP_MIN} min, EVAL {T5.EVAL_CAP_S} s; restoring subset {len(r1)} frames; verdict criteria "
          f"{sorted(v['criteria'])}")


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


def _plans(a, accels=((0.0, 0.0),)):
    outs = []
    for fr in _frames():
        for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
            for acc in accels:
                ego = {"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [float(acc[0]), float(acc[1])]}
                a.reset()
                p, e, _ = a.step([fr], ego)
                outs.append(p.trajectory.clone())
    return torch.cat(outs)


def _head_adapter(head: Path):
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(head, cache / "weights" / "visual_b2" / "head.pt")
    return cache, _adapter(cache)


def test_backward_compatible_v1_v3_v4():
    ref_dir = Path(tempfile.mkdtemp())
    subprocess.run(f"git -C {JOB.parents[1]} archive f19ffcb:gpu_jobs/mars-three | tar -x -C {ref_dir}", shell=True, check=True)
    report = []
    accels = ((0.0, 0.0), (-2.0, 1.0), (1.5, -0.7))
    for label, head in (("v1", V1_HEAD), ("v3", V3_HEAD), ("v4", V4_HEAD)):
        if not head.is_file():
            report.append(f"{label}: SKIP (absent)")
            continue
        cache, a = _head_adapter(head)
        assert a.model.mask_accel is False and a.mask_accel is False, label
        P = _plans(a, accels)
        script = ref_dir / f"ref_{label}.py"
        script.write_text(f'''
import sys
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
        for acc in {accels!r}:
            ego = {{"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [float(acc[0]), float(acc[1])]}}
            a.reset()
            p, e, _ = a.step([fr], ego)
            outs.append(p.trajectory.clone())
torch.save(torch.cat(outs), {str(ref_dir / f"ref_{label}.pt")!r})
''')
        r = subprocess.run([PY, str(script)], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert r.returncode == 0, r.stderr[-2000:]
        R = torch.load(ref_dir / f"ref_{label}.pt")
        assert torch.equal(P, R), (label, (P - R).abs().max())
        report.append(f"{label} ({type(a.model).__name__}, zoom {a.input_zoom}, mask_accel {a.model.mask_accel}, head sha "
                      f"{hashlib.sha256(head.read_bytes()).hexdigest()[:8]}): {len(P)} plans incl. nonzero accel bit-identical to f19ffcb")
    print("  backward compatibility: " + "; ".join(report))


def test_synthetic_checkpoints_dispatch():
    src = V4_HEAD if V4_HEAD.is_file() else None
    if src is None:
        print("  SKIP synthetic dispatch (v4 head absent)")
        return
    ck4 = torch.load(src, map_location="cpu", weights_only=True)
    cache = Path(tempfile.mkdtemp())
    wd = cache / "weights" / "visual_b2"
    wd.mkdir(parents=True)
    ck5 = dict(ck4)
    ck5.update({"format": "visual_b2-v5", "arm": "B2v5", "mask_accel": True})
    torch.save(ck5, wd / "v5.pt")
    os.environ["VISUAL_B2_HEAD"] = "v5.pt"
    try:
        a = _adapter(cache)
        assert a.model.mask_accel is True and a.input_zoom == 1.3 and a.info["format"] == "visual_b2-v5"
        p0 = _plans(a, ((0.0, 0.0),))
        pb = _plans(a, ((-2.0, 1.0),))
        assert torch.equal(p0, pb)
        ck5b = dict(ck5)
        ck5b["input_zoom"] = 1.6
        torch.save(ck5b, wd / "v5bad.pt")
        os.environ["VISUAL_B2_HEAD"] = "v5bad.pt"
        try:
            _adapter(cache)
            raise AssertionError("v5 zoom mismatch accepted")
        except RuntimeError:
            pass
        # a v4 checkpoint that carries mask_accel True is still unmasked (format decides)
        ck4b = dict(ck4)
        ck4b["mask_accel"] = True
        torch.save(ck4b, wd / "v4m.pt")
        os.environ["VISUAL_B2_HEAD"] = "v4m.pt"
        b = _adapter(cache)
        assert b.model.mask_accel is False
    finally:
        os.environ.pop("VISUAL_B2_HEAD", None)
    print("  synthetic v5 checkpoint: loads, mask_accel True, zoom 1.3, plan independent of (ax, ay); v5 zoom 1.6 refused; "
          "v4 checkpoint with mask_accel True stays unmasked")


def _load_build(name):
    spec = importlib.util.spec_from_file_location(name, JOB / "kaggle_b2" / f"{name}.py")
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    return Bm


def test_kernel_v5_build_and_syntax():
    built = JOB / "kaggle_b2" / "kernel_v5" / "train_b2_v5_kernel.py"
    assert built.read_text() == _load_build("build_kernel_v5").build()
    py_compile.compile(str(built), doraise=True, cfile=tempfile.mktemp())
    txt = built.read_text()
    assert "mask_status_accel" in txt and "def vx_jitter" in txt and "def moving_filter" in txt
    meta = json.loads((JOB / "kaggle_b2" / "kernel_v5" / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "train_b2_v5_kernel.py" and meta["is_private"] == "true"
    for b, k in (("build_kernel_v4", "kernel_v4/train_b2_v4_kernel.py"), ("build_kernel_v3", "kernel_v3/train_b2_v3_kernel.py"),
                 ("build_kernel", "kernel/train_b2_kernel.py")):
        assert (JOB / "kaggle_b2" / k).read_text() == _load_build(b).build(), b
    r = subprocess.run(["git", "-C", str(JOB), "diff", "--quiet", "f19ffcb", "--", "kaggle_b2/train_b2.py", "kaggle_b2/train_b2_v3.py",
                        "kaggle_b2/train_b2_v4.py", "kaggle_b2/kernel", "kaggle_b2/kernel_v3", "kaggle_b2/kernel_v4"],
                       capture_output=True)
    assert r.returncode == 0, "v2 / v3 / v4 training files or kernels changed"
    print("  kernel_v5 build current, compiles; v2 / v3 / v4 kernels rebuild bit-identical and unchanged since f19ffcb; kernel_v5 sha256",
          hashlib.sha256(built.read_bytes()).hexdigest())


def test_fake_shard_e2e_v5_and_adapter():
    if not TRUNK.is_file():
        print("  SKIP e2e (trunk absent)")
        return
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, B2_FAKE="1", B2_OUT=str(out), B2_TMP=str(base / "tmp"), B2_TRUNK=str(TRUNK), B2_TIMING_FRAMES="2",
               B2_WARMUP_FRAMES="1", B2_MICRO="2", B2_EPOCHS_FORCE="1", B2_WORKERS="2", CUDA_VISIBLE_DEVICES="")
    kern = str(JOB / "kaggle_b2" / "kernel_v5" / "train_b2_v5_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete" and (out / "rc").read_text().strip() == "0", res.get("status")
    assert res["kernel"] == "b2-visual-first-v5" and res["mask_accel"] is True and "moving_filter" in res
    v = json.loads((out / "verdict_B2v5.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO") and v["format"] == "visual_b2-v5" and v["mask_accel"] is True
    assert v["head"] == "head_B2v5.pt" and "moving_filter" in v
    s1 = res["stage1"]
    assert s1["restoring_subset_frames"] <= 25 and "speed_checks" in s1 and "held_ade_moving_m" in s1
    assert "speed_checks" in s1["eval_seconds"]
    assert s1["speed_checks"]["braking_immunity"]["pass"] is True
    ck = torch.load(out / "head_B2v5.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v5" and ck["arm"] == "B2v5" and ck["input_zoom"] == 1.3 and ck["mask_accel"] is True
    assert ck["head_type"] == "kinematic_unicycle" and "trunk_state_dict" in ck
    assert ck["train"]["w_consist"] == 0.5 and ck["train"]["w_hinge"] == 0.0 and "moving_filter" in ck["train"]
    cache, a = _head_adapter(out / "head_B2v5.pt")
    assert type(a.model).__name__ == "VisualB2Kinematic" and a.input_zoom == 1.3 and a.model.mask_accel is True
    assert torch.equal(_plans(a, ((0.0, 0.0),)), _plans(a, ((-2.0, 1.0),)))
    out2 = base / "out_to"
    shutil.copytree(base / "tmp" / "fake", base / "tmp2" / "fake")
    r = subprocess.run([PY, kern], env=dict(env, B2_OUT=str(out2), B2_TMP=str(base / "tmp2"), B2_EVAL_CAP_S="0.001"),
                       capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    v2 = json.loads((out2 / "verdict_B2v5.json").read_text())
    assert v2["verdict"] == "STAGE1_TIMEOUT" and (out2 / "head_B2v5.pt").is_file()
    print(f"  kernel_v5 end to end on fake shards: {res['status']}, moving filter {json.dumps(res['moving_filter'])}, Stage 1 "
          f"{v['verdict']}, restoring frames {s1['restoring_subset_frames']}, held_ade {s1['held_ade_xy_m']:.4f} / moving "
          f"{s1['held_ade_moving_m']}, speed checks {json.dumps(s1['speed_checks'])}; adapter mask_accel True and accel-invariant; "
          f"timeout run -> {v2['verdict']}")


if __name__ == "__main__":
    for t in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        t()
        print("OK", t.__name__)
