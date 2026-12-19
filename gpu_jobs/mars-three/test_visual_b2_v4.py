#!/usr/bin/env python3
"""CPU tests for Visual-First B2 v4 (Idea Creator's range_iter/r7_visual_b2_v4_20261219.md): kaggle_b2/train_b2_v4.py + kernel_v4,
adapters/visual_b2.py format visual_b2-v4. Synthetic data, no downloads.

  Change 1  consistency loss W 0.5 / margin 0.5 m on logged-STRAIGHT frames only; zero on non-STRAIGHT; mirror symmetric; no hinge
  Change 2  zoom 1.30 smear bounds (0 at +-1 m / +-5 deg, <= 2 % at +-2 m, <= 4 % at +-10 deg) over 3 cameras x 8 perturbations;
            zoom 1.30 commutes with the flip; kinematic mirror oddness with zoom 1.30
  Change 3  60-frame deterministic log-stratified restoring subset, same frames for clean and OOD; eval seconds logged
  adapter   v4 checkpoint roundtrip + zoom 1.30 (mismatch refused); v1 and v3 backward compatible (bit-identical to HEAD adapter)
  kernels   kernel_v4 build current; v2 / v3 kernels current; built kernel_v4 end to end on fake shards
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
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_b2"))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ.setdefault("B2_OUT", tempfile.mkdtemp())
os.environ.setdefault("B2_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v4 as T4  # noqa: E402
import test_visual_b2 as T2  # noqa: E402

TRUNK = T2.TRUNK
V1_HEAD = Path("/workspace/gpubot/b2-visual-first-v2/kout/head_B2.pt")
V3_HEAD = Path("/workspace/gpubot/b2-visual-first-v3/kout/head_B2v3.pt")
torch.manual_seed(0)
torch.set_num_threads(2)
PY = sys.executable


def _rand_head():
    h = B2.KinematicHead()
    with torch.no_grad():
        for p in h.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        h.out.weight.mul_(5.0)
        h.out.bias.add_(torch.tensor([1.0, 0.3]))
    return h


def _model(seed=1):
    torch.manual_seed(seed)
    return B2.VisualB2Kinematic(T2.BiasedTrunk(), _rand_head()).eval()


def _odd(m, x, u):
    with torch.no_grad():
        p = m(x, u)
        pm = m(torch.flip(x, [-1]), MT.mirror_status(u))
    return (pm - MT.mirror_plan(p)).abs().max().item()


class CmdStub:
    """Stands in for the tied model: y4 depends on the queried command (LEFT +1.2 m, RIGHT -1.5 m vs STRAIGHT, plus a status
    term), and mirrors exactly: y4(F, M u, M cmd) = -y4(u, cmd). Enough to exercise selection, value and mirror symmetry of the
    consistency loss without relying on random weights producing command spread above the 0.5 m margin."""

    def combine(self, a, b, u):
        base = 0.3 * u[:, 5]
        y4 = base + 1.2 * u[:, 0] - 1.5 * u[:, 2] + 0.4 * u[:, 3] * torch.sign(u[:, 5])
        p = torch.zeros(u.shape[0], 8, 3)
        p[:, 7, 1] = y4
        return p


def test_consistency_straight_only_and_mirror():
    m = CmdStub()
    n = 8
    a = b = torch.zeros(n, 1)
    dev = "cpu"
    vy = torch.linspace(-0.3, 0.3, n)
    vy[vy == 0] = 0.1
    losses = {}
    for name, cmd in (("LEFT", 0), ("STRAIGHT", 1), ("RIGHT", 2), ("unknown", 3)):
        u = torch.zeros(n, 8)
        u[:, cmd] = 1
        u[:, 4] = 5
        u[:, 5] = vy
        losses[name] = T4.consistency_straight_loss(m, a, b, u, dev).item()
        if name != "STRAIGHT":
            assert losses[name] == 0.0, (name, losses[name])
    assert losses["STRAIGHT"] > 0, losses
    # expected value on STRAIGHT: 0.5 * (relu(1.2 - 0.5) + relu(1.5 - 0.5)) = 0.85
    assert abs(losses["STRAIGHT"] - 0.85) < 1e-6, losses
    # mixed batch: only STRAIGHT rows count -> equals loss on the STRAIGHT subset
    u = torch.zeros(n, 8)
    u[:, 1] = 1
    u[:3, :4] = 0
    u[:3, 2] = 1
    u[:, 4] = 5
    u[:, 5] = vy
    lm = T4.consistency_straight_loss(m, a, b, u, dev).item()
    ls = T4.consistency_straight_loss(m, a[3:], b[3:], u[3:], dev).item()
    assert abs(lm - ls) < 1e-6, (lm, ls)
    # mirror: mirror_status swaps LEFT/RIGHT and negates vy; the stub mirrors exactly, so the loss is unchanged
    us = u[3:]
    l0 = T4.consistency_straight_loss(m, a[3:], b[3:], us, dev).item()
    lmir = T4.consistency_straight_loss(m, a[3:], b[3:], MT.mirror_status(us), dev).item()
    assert abs(l0 - lmir) <= 1e-6, (l0, lmir)
    # real kinematic model: the loss is mirror symmetric too (value may be 0 with random weights)
    rm = _model()
    x = torch.rand(n, 3, 252, 1008)
    with torch.no_grad():
        ta, tb = rm.tokens(x)
    r0 = T4.consistency_straight_loss(rm, ta[3:], tb[3:], us, dev).item()
    r1 = T4.consistency_straight_loss(rm, tb[3:], ta[3:], MT.mirror_status(us), dev).item()
    assert abs(r0 - r1) <= 1e-6, (r0, r1)
    assert (T4.W_CONSIST, T4.CONSIST_MARGIN, T4.W_HINGE) == (0.5, 0.5, 0.0)
    src = (JOB / "kaggle_b2" / "train_b2_v4.py").read_text()
    assert "command_order_hinge" not in src and "W_CONSIST * l_cons" in src
    print(f"  consistency: logged STRAIGHT loss {losses['STRAIGHT']:.4f} (= 0.5 * (0.7 + 1.0)), LEFT/RIGHT/unknown "
          f"{losses['LEFT']}/{losses['RIGHT']}/{losses['unknown']}; mixed batch equals STRAIGHT subset; mirror {l0:.6f} vs "
          f"{lmir:.6f} (stub), real kinematic model {r0:.6f} vs {r1:.6f}; W 0.5, margin 0.5, no hinge")


def test_zoom130_flip_and_oddness():
    x = torch.rand(2, 3, 256, 1024)
    z = B2.centered_zoom_stitch(x, 1.3)
    d = (torch.flip(z, [-1]) - B2.centered_zoom_stitch(torch.flip(x, [-1]), 1.3)).abs().max().item()
    assert d <= 5e-5, d
    worst = 0.0
    for seed in range(4):
        m = _model(seed)
        u = T2._status()
        xz = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(torch.rand(4, 3, 256, 1024), 1.3))
        worst = max(worst, _odd(m, xz, u), _odd(m, torch.rand(4, 3, 252, 1008), u))
    assert worst <= 1e-5, worst
    print(f"  zoom 1.30 commutes with the flip (pixel max diff {d:.1e}); kinematic mirror oddness with zoom 1.30: {worst:.1e}")


def test_smear_bounds_zoom130():
    assert T4.ZOOM == 1.30
    res = T4.border_smear_check()
    fr = res["per_perturbation_frac"]
    assert res["pass"], res["bound_checks"]
    for k, f in fr.items():
        if "dlat -1" in k or "dlat +1" in k or "dyaw -5" in k or "dyaw +5" in k:
            assert f == 0.0, (k, f)
        elif "dlat -2" in k or "dlat +2" in k:
            assert f <= 0.02, (k, f)
        else:
            assert f <= 0.04, (k, f)
    # the v3 zoom still has zero smear; a too-small zoom fails the bounds
    assert T4.border_smear_check(zoom=1.6)["zero_smear"]
    assert not T4.border_smear_check(zoom=1.0)["pass"]
    print("  smear at Z=1.30, share of the 256x1024 stitch: " + ", ".join(f"{k}: {100 * f:.2f} %" for k, f in fr.items())
          + f"; bounds pass = {res['pass']}")


def test_restoring_subset_60():
    rng = np.random.default_rng(1)
    rows, fid = [], 0
    logs = [f"held{i}" for i in range(7)]
    for lg in logs:
        for k in range(60):
            ns = rng.random() < 0.6
            u = [0.0, 1.0, 0.0, 0.0] if ns else [0.0, 0.0, 1.0, 0.0]
            rows.append({"fid": fid, "log": lg, "u": u + [4.0, 0, 0, 0], "near_straight": bool(ns), "held": True})
            fid += 1

    class Tab:
        pass
    tb = Tab()
    tb.rows = rows
    subset = B2.stratified_stage1_subset(rows, 400, 200, seed=0)
    r1 = T4.restoring_subset(tb, subset)
    r2 = T4.restoring_subset(tb, subset)
    n_near = sum(rows[f]["near_straight"] for f in subset)
    assert r1 == r2 and len(r1) == min(60, n_near) and set(r1) <= set(subset)
    assert all(rows[f]["near_straight"] for f in r1)
    per = [sum(rows[f]["log"] == lg for f in r1) for lg in logs]
    exp = [sum(r["log"] == lg and r["near_straight"] and r["fid"] in set(subset) for r in rows) for lg in logs]
    assert max(per) - min(per) <= 2 or min(exp) < min(per) + 1, (per, exp)
    small = [r["fid"] for r in rows if r["near_straight"]][:20]
    assert len(T4.restoring_subset(tb, small)) <= 20
    print(f"  restoring subset: {len(r1)} of {n_near} near-straight frames of the {len(subset)}-frame Stage 1 subset, per log {per}, "
          "deterministic, all near-straight")


def _load_build(name):
    spec = importlib.util.spec_from_file_location(name, JOB / "kaggle_b2" / f"{name}.py")
    Bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bm)
    return Bm


def test_kernel_builds_current():
    for b, k in (("build_kernel_v4", "kernel_v4/train_b2_v4_kernel.py"), ("build_kernel_v3", "kernel_v3/train_b2_v3_kernel.py"),
                 ("build_kernel", "kernel/train_b2_kernel.py")):
        built = JOB / "kaggle_b2" / k
        assert built.read_text() == _load_build(b).build(), f"run kaggle_b2/{b}.py"
    r = subprocess.run(["git", "-C", str(JOB), "diff", "--quiet", "HEAD", "--", "kaggle_b2/train_b2.py", "kaggle_b2/train_b2_v3.py",
                        "visual_b2_model.py", "kaggle_b2/kernel", "kaggle_b2/kernel_v3"], capture_output=True)
    assert r.returncode == 0, "v2 / v3 files or visual_b2_model.py changed"
    meta = json.loads((JOB / "kaggle_b2" / "kernel_v4" / "kernel-metadata.json").read_text())
    assert meta["code_file"] == "train_b2_v4_kernel.py" and meta["is_private"] == "true"
    print("  kernel_v4 / kernel_v3 / kernel builds current; v2, v3 training files and visual_b2_model.py unchanged; kernel_v4 sha256",
          hashlib.sha256((JOB / "kaggle_b2" / "kernel_v4" / "train_b2_v4_kernel.py").read_bytes()).hexdigest())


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


def _plans(a):
    outs = []
    for fr in _frames():
        for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
            ego = {"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
            a.reset()
            p, e, _ = a.step([fr], ego)
            outs.append(p.trajectory.clone())
    return torch.cat(outs)


def _head_adapter(head: Path):
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(head, cache / "weights" / "visual_b2" / "head.pt")
    return cache, _adapter(cache)


def test_v1_v3_backward_compatible():
    ref_dir = Path(tempfile.mkdtemp())
    subprocess.run(f"git -C {JOB.parents[1]} archive HEAD:gpu_jobs/mars-three | tar -x -C {ref_dir}", shell=True, check=True)
    report = []
    for label, head in (("v1", V1_HEAD), ("v3", V3_HEAD)):
        if not head.is_file():
            report.append(f"{label}: SKIP (absent)")
            continue
        cache, a = _head_adapter(head)
        P = _plans(a)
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
        ego = {{"command": [float(v) for v in cmd], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}}
        a.reset()
        p, e, _ = a.step([fr], ego)
        outs.append(p.trajectory.clone())
torch.save(torch.cat(outs), {str(ref_dir / f"ref_{label}.pt")!r})
print(type(a.model).__name__, a.input_zoom)
''')
        r = subprocess.run([PY, str(script)], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        assert r.returncode == 0, r.stderr[-2000:]
        R = torch.load(ref_dir / f"ref_{label}.pt")
        assert torch.equal(P, R), (label, (P - R).abs().max())
        report.append(f"{label} ({type(a.model).__name__}, zoom {a.input_zoom}, head sha {hashlib.sha256(head.read_bytes()).hexdigest()[:8]}): "
                      "9 plans bit-identical to the HEAD adapter")
    print("  backward compatibility: " + "; ".join(report))


def test_fake_shard_e2e_v4_and_adapter():
    if not TRUNK.is_file():
        print("  SKIP e2e (trunk absent)")
        return
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, B2_FAKE="1", B2_OUT=str(out), B2_TMP=str(base / "tmp"), B2_TRUNK=str(TRUNK), B2_TIMING_FRAMES="2",
               B2_WARMUP_FRAMES="1", B2_MICRO="2", B2_EPOCHS_FORCE="1", B2_WORKERS="2", CUDA_VISIBLE_DEVICES="")
    kern = str(JOB / "kaggle_b2" / "kernel_v4" / "train_b2_v4_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete" and (out / "rc").read_text().strip() == "0", res.get("status")
    assert res["border_smear"]["pass"] and res["input_zoom"] == 1.3
    assert "train_consist" in res["history"][0]
    v = json.loads((out / "verdict_B2v4.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO") and len(v["criteria"]) == 4
    s1 = res["stage1"]
    assert s1["restoring_subset_frames"] <= 60 and "eval_seconds" in s1 and "clean_restoring" in s1["eval_seconds"]
    assert s1["oddness_fp32"] <= 1e-5
    ck = torch.load(out / "head_B2v4.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v4" and ck["arm"] == "B2v4" and ck["input_zoom"] == 1.3 and ck["symmetric"] is True
    assert ck["train"]["w_consist"] == 0.5 and ck["train"]["w_hinge"] == 0.0
    cache, a = _head_adapter(out / "head_B2v4.pt")
    assert type(a.model).__name__ == "VisualB2Kinematic" and a.input_zoom == 1.3 and a.info["format"] == "visual_b2-v4"
    worst = 0.0
    for fr in _frames():
        ego = {"command": [0.0, 1.0, 0.0, 0.0], "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
        inp = a.preprocess([fr], ego)
        x = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(inp["stitch"], 1.3))
        with torch.no_grad():
            p = a.model(x, inp["status"])
        a.reset()
        pl, _, _ = a.step([fr], ego)
        assert torch.equal(pl.trajectory, p)
        worst = max(worst, _odd(a.model, x, inp["status"]))
    assert worst <= 1e-5, worst
    # zoom mismatch refused
    bad = dict(ck)
    bad["input_zoom"] = 1.6
    torch.save(bad, cache / "weights" / "visual_b2" / "bad.pt")
    os.environ["VISUAL_B2_HEAD"] = "bad.pt"
    try:
        _adapter(cache)
        raise AssertionError("zoom mismatch accepted")
    except RuntimeError:
        pass
    finally:
        os.environ.pop("VISUAL_B2_HEAD", None)
    # timeout path
    out2 = base / "out_to"
    shutil.copytree(base / "tmp" / "fake", base / "tmp2" / "fake")
    r = subprocess.run([PY, kern], env=dict(env, B2_OUT=str(out2), B2_TMP=str(base / "tmp2"), B2_EVAL_CAP_S="0.001"),
                       capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    v2 = json.loads((out2 / "verdict_B2v4.json").read_text())
    assert v2["verdict"] == "STAGE1_TIMEOUT" and (out2 / "rc").read_text().strip() == "0" and (out2 / "head_B2v4.pt").is_file()
    print(f"  kernel_v4 end to end on fake shards: {res['status']}, Stage 1 {v['verdict']}, restoring frames "
          f"{s1['restoring_subset_frames']}, eval_seconds {json.dumps({k: round(x, 2) for k, x in s1['eval_seconds'].items()})}; "
          f"adapter loads v4 at zoom {a.input_zoom}, forward == manual zoom-1.30 path, oddness {worst:.1e}; zoom 1.6 in a v4 "
          f"checkpoint refused; timeout run -> {v2['verdict']}, rc 0")


if __name__ == "__main__":
    for t in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        t()
        print("OK", t.__name__)
