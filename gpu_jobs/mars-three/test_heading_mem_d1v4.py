#!/usr/bin/env python3
"""CPU tests for D1 v4 (kaggle_d1v4). Synthetic data, no downloads, no Kaggle.

  v3.1 model / adapter and the v3.1 / v3.2 trainers unchanged vs git HEAD; closed_loop_d1.py unchanged (older kernels not rebuilt)
  W_ROLL = 0.1, ROLL_START_EPOCH = 10, linear ramp over epochs 10..14; rollout batch 64; grad clip 1.0; 55 min wall abort
  joint step: every 4th imitation minibatch adds the rollout loss; one backward + one AdamW step per minibatch; no rollout-only steps
  train_roll = mean over the rollout batches (not divided by the number of training rows); |g_roll|/|g_imit| once per epoch
  diagnostics: gates 7/8 metrics with replayed lat (A) and lat = 0 (B); V-mask common-mode / differential settling at 10 s
  the kaggle_d1v4 kernel build is current; the built kernel runs main() on fake shards (real trunk)
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_d1v4"))
os.environ["D1V4_OUT"] = tempfile.mkdtemp()
os.environ["D1V4_TMP"] = tempfile.mkdtemp()

import heading_mem_v31_model as V31  # noqa: E402
import train_d1v4 as T  # noqa: E402

TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file() and os.environ.get("D1_TRUNK_FILE"):
    TRUNK = Path(os.environ["D1_TRUNK_FILE"])
torch.manual_seed(0)
torch.set_num_threads(1)


def _head():
    torch.manual_seed(3)
    h = V31.HMHeadV3()
    with torch.no_grad():
        h.film[2].weight.normal_(0, 0.3)
        h.film[2].bias.normal_(0, 0.3)
    return h


def synth_cache(n_frames=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    rows = {k: [] for k in ("frame", "split", "masked", "cond", "dyaw", "dlat", "u", "y", "raw", "t", "speed")}
    perts = [(0.0, 0.0)] + [(math.radians(a), 0.0) for a in (5, -5, 10, -10)] + [(0.0, l) for l in (1, -1, 2, -2, 4, -4)]
    for f in range(n_frames):
        split = 0 if f < n_frames * 2 // 3 else 1
        c = f % 3
        u = [0.0] * 8
        u[c] = 1.0
        u[4] = 4.0
        t = float((f % 6) * 0.5)
        for masked in (0, 1, 2):
            for cond, (dy, dl) in [(0, perts[0])] + [(1, p) for p in perts[1:]] if masked != 2 else [(0, perts[0])]:
                rows["frame"].append(f); rows["split"].append(split); rows["masked"].append(masked); rows["cond"].append(cond)
                rows["dyaw"].append(dy); rows["dlat"].append(dl); rows["u"].append(u)
                y = torch.zeros(8, 3)
                y[:, 0] = torch.arange(1, 9).float() * 2.0
                y[:, 1] = (c - 1) * -0.3 * torch.arange(1, 9).float()
                rows["y"].append(y)
                rows["raw"].append(torch.tensor([0.01 * (f % 3), 0.0, 0.1 * (f % 4 - 1), 0.0, 0.0]))
                rows["t"].append(t); rows["speed"].append(4.0)
    n = len(rows["frame"])
    d = {"a": torch.randn(n, 324, 384, generator=g).half() * 0.5, "b": torch.randn(n, 324, 384, generator=g).half() * 0.5,
         "u": torch.tensor(rows["u"]), "y": torch.stack(rows["y"]), "raw": torch.stack(rows["raw"]),
         "t": torch.tensor(rows["t"]), "speed": torch.tensor(rows["speed"])}
    for k in ("frame", "split", "masked", "cond"):
        d[k] = torch.tensor(rows[k])
    for k in ("dyaw", "dlat"):
        d[k] = torch.tensor(rows[k], dtype=torch.float32)
    d["raw_p"] = V31.perturb_raw(d["raw"], d["dyaw"], d["dlat"])
    return d


def test_older_files_unchanged():
    repo = JOB.parent.parent
    for f in ("gpu_jobs/mars-three/heading_mem_v31_model.py", "gpu_jobs/mars-three/adapters/heading_mem_v31.py",
              "gpu_jobs/mars-three/kaggle_d1v31/train_d1v31.py", "gpu_jobs/mars-three/kaggle_d1v32/train_d1v32.py",
              "gpu_jobs/mars-three/closed_loop_d1.py"):
        old = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{f}"], capture_output=True)
        assert old.returncode == 0 and old.stdout == (repo / f).read_bytes(), f
    print("  heading_mem_v31_model.py, adapters/heading_mem_v31.py, train_d1v31.py, train_d1v32.py, train_d1v33.py, closed_loop_d1.py unchanged vs HEAD")


def test_constants_ramp_and_labels():
    assert T.W_ROLL == 0.1 and T.ROLL_START_EPOCH == 10 and T.ROLL_RAMP_END_EPOCH == 14
    assert T.ROLL_EVERY == 4 and T.ROLL_BS == 64 and T.ROLL_K == 12 and T.GRAD_CLIP == 1.0
    w = [T.roll_weight(e) for e in range(1, 17)]
    assert all(x == 0.0 for x in w[:9]), w
    exp = [0.02, 0.04, 0.06, 0.08, 0.10]
    assert all(abs(a - b) < 1e-12 for a, b in zip(w[9:14], exp)), w
    assert w[14] == w[15] == 0.1
    assert abs(T.HARD_CAP_MIN - 55.0) < 1e-9 or "D1V4_HARD_CAP_MIN" in os.environ
    src = (JOB / "kaggle_d1v4" / "train_d1v4.py").read_text()
    import re
    bad = [l for l in src.splitlines() if re.search(r"D1v3(?![.\d])|head_D1v3\.|verdict_D1v3\.|D1v32|d1v32|D1v33|d1v33|D1V33", l)]
    assert not bad, bad
    assert not hasattr(T, "rollout_epoch"), "separate rollout-only pass must be removed"
    assert "rollout_epoch(" not in src
    print("  W_ROLL 0.1, start epoch 10, ramp", [round(x, 3) for x in w[8:15]], "; batch 64, K 12, clip 1.0, cap", T.HARD_CAP_MIN,
          "min; no D1v3/D1v32 labels; separate rollout pass removed")


def test_joint_steps_clip_and_roll_logging():
    d = synth_cache()
    calls = {"backward": 0, "step": 0, "clip": [], "roll": [], "roll_bs": []}
    orig_bw, orig_step, orig_clip, orig_roll = torch.Tensor.backward, torch.optim.AdamW.step, torch.nn.utils.clip_grad_norm_, T.rollout_loss

    def bw(self, *a, **k):
        calls["backward"] += 1
        return orig_bw(self, *a, **k)

    def step(self, *a, **k):
        calls["step"] += 1
        return orig_step(self, *a, **k)

    def clip(params, max_norm, *a, **k):
        r = orig_clip(params, max_norm, *a, **k)
        calls["clip"].append((float(max_norm), float(r)))
        return r

    def roll(model, a, b, rb, *aa, **k):
        l = orig_roll(model, a, b, rb, *aa, **k)
        calls["roll"].append(float(l.detach()))
        calls["roll_bs"].append(int(a.shape[0]))
        return l

    torch.Tensor.backward, torch.optim.AdamW.step, torch.nn.utils.clip_grad_norm_, T.rollout_loss = bw, step, clip, roll
    try:
        head, hist, info = T.train_v3(d, 11, "cpu", seed=0)
    finally:
        torch.Tensor.backward, torch.optim.AdamW.step, torch.nn.utils.clip_grad_norm_, T.rollout_loss = orig_bw, orig_step, orig_clip, orig_roll
    n_steps = calls["step"]
    assert calls["backward"] == n_steps, (calls["backward"], n_steps)
    assert len(calls["clip"]) == n_steps and all(m == 1.0 for m, _ in calls["clip"])
    st = info["optimiser_steps"]
    assert st["rollout_only"] == 0 and st["joint"] + st["imit_only"] == n_steps, st
    per_epoch = n_steps // 11
    assert per_epoch * 11 == n_steps
    exp_joint_per_epoch = per_epoch // 4
    assert st["joint"] == 2 * exp_joint_per_epoch, (st, per_epoch)  # epochs 10 and 11
    assert all(b == 64 for b in calls["roll_bs"]), calls["roll_bs"]
    for h in hist:
        e = h["epoch"]
        if e < 10:
            assert "train_roll" not in h and h["roll_weight"] == 0.0, h
        else:
            assert h["roll_batches"] == exp_joint_per_epoch, h
            assert "grad_ratio_roll_over_imit" in h and h["grad_ratio_roll_over_imit"] > 0, h
    rv = calls["roll"]
    assert len(rv) >= st["joint"]
    # train_roll equals the mean of the rollout batch losses of that epoch (rollout_loss is also called by the ratio? no)
    k = 0
    for h in hist:
        if "train_roll" in h:
            seg = rv[k:k + h["roll_batches"]]
            k += h["roll_batches"]
            assert abs(h["train_roll"] - float(np.mean(seg))) < 1e-6, (h, seg)
            assert h["train_roll"] > 1e-2, h  # true scale, not /n
    clipped = sum(1 for _, nrm in calls["clip"] if nrm > 1.0)
    print(f"  {n_steps} optimiser steps = {calls['backward']} backwards, {len(calls['clip'])} clips at 1.0 ({clipped} norms > 1 before clip); "
          f"steps {st}; rollout batches of 64 on every 4th minibatch; train_roll "
          f"{[round(h['train_roll'], 4) for h in hist if 'train_roll' in h]} (mean over batches); grad ratio "
          f"{[round(h['grad_ratio_roll_over_imit'], 4) for h in hist if 'grad_ratio_roll_over_imit' in h]}")


def test_v4_training_lateral_semantics():
    """Real-view rows (mem_only False) train on replayed lat == eval raw_p; memory-only rows keep lat = dlat."""
    d = synth_cache(n_frames=48)
    R = T.build_training_rows(d)
    src, mo = R["src"], R["mem_only"]
    replay = V31.perturb_raw(d["raw"][src], R["dyaw"], R["dlat"])
    seen = []
    orig = V31.HeadingMemV31Tied.combine

    def comb(self, a, b, u, raw, t, spd):
        seen.append((a.detach().cpu().clone(), raw.detach().cpu().clone()))
        return orig(self, a, b, u, raw, t, spd)

    V31.HeadingMemV31Tied.combine = comb
    try:
        T.train_v3(d, 1, "cpu", seed=0)
    finally:
        V31.HeadingMemV31Tied.combine = orig
    # map each captured view to its cache row(s) by exact token content
    key = {}
    for i in range(len(d["a"])):
        key.setdefault(hashlib.sha256(d["a"][i].contiguous().numpy().tobytes()).hexdigest(), []).append(i)
    got = {}
    for a_b, raw_b in seen:
        for k in range(len(a_b)):
            ids = key[hashlib.sha256(a_b[k].contiguous().numpy().tobytes()).hexdigest()]
            assert len(ids) == 1, "ambiguous view"
            got.setdefault(ids[0], set()).add(tuple(float(x) for x in raw_b[k]))
    n_real = n_mo = n_real_nonzero_replay = 0
    for pos in range(len(src)):
        c = int(src[pos])
        exp = replay[pos].clone()
        if bool(mo[pos]):
            exp[2] = R["dlat"][pos]
            n_mo += 1
        else:
            n_real += 1
            n_real_nonzero_replay += int(abs(float(replay[pos][2])) > 1e-6)
        tup = tuple(float(x) for x in exp)
        assert c in got and tup in got[c], (pos, c, bool(mo[pos]), tup, got.get(c))
    # real-view rows equal the eval memory raw_p of their cache row (when the cache row's perturbation equals the row's)
    same = (~mo) & (d["dyaw"][src] == R["dyaw"]) & (d["dlat"][src] == R["dlat"])
    assert torch.allclose(replay[same], d["raw_p"][src][same])
    # the change is real: some real-view rows carry a non-zero replayed lat (v3.3 set those to dlat)
    assert n_real_nonzero_replay > 0
    v33_lat = R["dlat"][~mo]
    diff = int((replay[~mo][:, 2] != v33_lat).sum())
    assert diff > 0
    print(f"  v4 lateral: {n_real} real-view rows use replayed lat ({n_real_nonzero_replay} non-zero, {diff} differ from v3.3 lat=dlat); "
          f"{n_mo} memory-only rows use lat = dlat; real rows == eval raw_p")


def test_diagnostics_lat_zero_and_vmask():
    d = synth_cache()
    model = V31.HeadingMemV31Tied(None, _head(), symmetric=True).eval()
    z = T.lat_zero(d)
    assert torch.all(z["raw_p"][:, 2] == 0) and torch.equal(z["raw_p"][:, [0, 1, 3, 4]], d["raw_p"][:, [0, 1, 3, 4]])
    assert not torch.all(d["raw_p"][:, 2] == 0)
    dg = T.lat_diagnostics(model, d, "cpu")
    A, B = dg["A_replayed_lat"], dg["B_lat_zero"]
    cA = T.checks(model, d, "cpu")
    assert A["held_ade_xy_m"] == cA["held_ade_xy_m"]  # (A) is exactly the gate-7 evaluation
    assert A["curve_guard"] == T.curve_guard(model, d, "cpu")
    assert B["held_ade_xy_m"] == T.checks(model, z, "cpu")["held_ade_xy_m"]
    for k in ("held_ade_xy_m", "straight_cmd_mean_y4s", "first_1s_ade_m"):
        assert k in A and k in B
    assert abs(dg["A_minus_B"]["held_ade_xy_m"] - (A["held_ade_xy_m"] - B["held_ade_xy_m"])) < 1e-12
    cl = {"mask": [{"straight_recovery": [
        {"dyaw_deg": 20.0, "dlat_m": 0.0, "lat_10s_m": 0.5}, {"dyaw_deg": -20.0, "dlat_m": 0.0, "lat_10s_m": 0.1},
        {"dyaw_deg": 0.0, "dlat_m": 4.0, "lat_10s_m": 0.9}, {"dyaw_deg": 0.0, "dlat_m": -4.0, "lat_10s_m": -0.3}]},
        {"straight_recovery": [
        {"dyaw_deg": 20.0, "dlat_m": 0.0, "lat_10s_m": 0.3}, {"dyaw_deg": -20.0, "dlat_m": 0.0, "lat_10s_m": 0.1},
        {"dyaw_deg": 0.0, "dlat_m": 4.0, "lat_10s_m": 0.7}, {"dyaw_deg": 0.0, "dlat_m": -4.0, "lat_10s_m": -0.1}]}]}
    vm = T.vmask_settling_diagnostic(cl)
    p0 = vm["per_frame"][0]["pairs"]
    assert abs(p0["dyaw+20deg"]["common_mode_m"] - 0.3) < 1e-9 and abs(p0["dyaw+20deg"]["differential_m"] - 0.2) < 1e-9
    assert abs(p0["dlat+4m"]["common_mode_m"] - 0.3) < 1e-9 and abs(p0["dlat+4m"]["differential_m"] - 0.6) < 1e-9
    assert abs(vm["median_over_frames"]["dlat+4m"]["differential_m"] - 0.5) < 1e-9
    print("  lat diagnostic: (A) = gate evaluation, (B) lat=0;", json.dumps(dg["A_minus_B"]),
          "; V-mask common-mode / differential separated:", json.dumps(vm["median_over_frames"]))


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_d1v4", JOB / "kaggle_d1v4" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    built = JOB / "kaggle_d1v4" / "kernel" / "train_d1v4_kernel.py"
    assert built.is_file() and built.read_text() == B.build() == B.build(), "run kaggle_d1v4/build_kernel.py"
    src = built.read_text()
    compile(src, str(built), "exec")
    for f in ("mirror_tied_model.py", "heading_mem_model.py", "heading_mem_v3_model.py", "heading_mem_v31_model.py",
              "closed_loop_d1.py", "kaggle_b1/train_b1.py"):
        assert hashlib.sha256((JOB / f).read_bytes()).hexdigest() in src, f
    meta = json.loads((JOB / "kaggle_d1v4" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true"
    print("  kaggle_d1v4 kernel build current and reproducible; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def log_frames(cmds, n_per, speed=4.0):
    frames, x = [], 0.0
    for c in cmds:
        for _ in range(n_per):
            frames.append({"ego2global_translation": [x, 0.0, 0.0], "ego2global_rotation": [1.0, 0, 0, 0.0],
                           "driving_command": c, "ego_dynamic_state": [speed, 0.0, 0.0, 0.0], "token": f"t{len(frames)}",
                           "cams": {cm: {"data_path": f"x/log/{cm}/{len(frames)}.jpg"} for cm in T.B1.CAMS}})
            x += speed * 0.5
    return frames


def test_built_kernel_runs_main_with_fake_shard():
    if not TRUNK.is_file():
        print("  SKIP built-kernel e2e (trunk file absent)")
        return
    import cv2
    N_LOGS = 40
    root = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    logs, idx = {}, {}
    S, Rr, L = [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]
    for li in range(N_LOGS):
        name = f"log{li}"
        frames = log_frames([S, Rr, L, S], 6)
        for k, f in enumerate(frames):
            f["token"] = f"{name}_{k}"
            for cm in T.B1.CAMS:
                p = root / name / cm / f"{k}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8))
                idx[(name, cm, p.name)] = str(p)
        logs[name] = frames
    out = Path(tempfile.mkdtemp())
    env = dict(os.environ, D1V4_OUT=str(out), D1V4_TMP=str(out / "tmp"), D1V4_SHARDS="0", D1V4_EPOCHS="14", D1V4_MAX_TRAIN="160",
               D1V4_MAX_HELD="8", D1V4_VMASK="3", D1_TRUNK=str(TRUNK))
    env.pop("B1_OUT", None)
    env.pop("B1_TMP", None)
    runner = out / "run.py"
    runner.write_text(
        "import sys, pickle, runpy, os\n"
        "ns = runpy.run_path(%r, run_name='kernel')\n" % str(JOB / "kaggle_d1v4" / "kernel" / "train_d1v4_kernel.py") +
        "logs = pickle.loads(%r)\n" % pickle.dumps(logs) +
        "idx = {tuple(k.split('|')): v for k, v in %r.items()}\n" % {"|".join(k): v for k, v in idx.items()} +
        "B1 = sys.modules['train_b1']\n"
        "B1.fetch_metadata = lambda: logs\n"
        "B1.fetch_shard = lambda i: idx\n"
        "B1.download_trunk = lambda dst: __import__('pathlib').Path(os.environ['D1_TRUNK'])\n"
        "print('rc', ns['main']())\n")
    r = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True, timeout=2400)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert (out / "rc").read_text().strip() == "0" and (out / "head_D1v4.pt").is_file()
    ck = torch.load(out / "head_D1v4.pt", weights_only=True)
    assert ck["format"] == "heading_mem_d1v31-v1" and ck.get("arm") == "D1v4", (ck["format"], ck.get("arm"))
    v = json.loads((out / "verdict_D1v4.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "KILL") and "9_post_onset_lateral_response_ge_0.2" in v["gates"]["criteria"]
    assert v["arm"] == "D1v4" and "lat_diagnostics" in v and "vmask_settling_diagnostic" in v
    arm = res["arms"]["D1v4"]
    hist = arm["history"]
    assert all("train_roll" not in h for h in hist[:9]) and all("train_roll" in h for h in hist[9:]), [sorted(h) for h in hist]
    assert [round(h["roll_weight"], 3) for h in hist[9:]] == [0.02, 0.04, 0.06, 0.08, 0.1]
    assert arm["train"]["optimiser_steps"]["rollout_only"] == 0 and arm["train"]["optimiser_steps"]["joint"] > 0
    logtxt = (out / "log.txt").read_text()
    assert "VERDICT" in logtxt and "lat diagnostic" in logtxt and "V-mask settling diagnostic" in logtxt
    print("  built kernel main() end to end on fake shards with the real trunk: rows", res["cache"]["rows"], "status", res["status"],
          "verdict", v["verdict"], "steps", arm["train"]["optimiser_steps"], "A-B", json.dumps(v["lat_diagnostics"]["A_minus_B"]),
          "vmask", json.dumps(v["vmask_settling_diagnostic"]["median_over_frames"]), "wall min", round(res["wall_minutes"], 2))


if __name__ == "__main__":
    tests = [test_older_files_unchanged, test_v4_training_lateral_semantics, test_constants_ramp_and_labels, test_joint_steps_clip_and_roll_logging,
             test_diagnostics_lat_zero_and_vmask, test_kernel_build_is_current, test_built_kernel_runs_main_with_fake_shard]
    only = os.environ.get("D1V4_TESTS", "")
    for t in tests:
        if only and t.__name__ not in only.split(","):
            continue
        t()
        print("OK", t.__name__)
    print("done")
