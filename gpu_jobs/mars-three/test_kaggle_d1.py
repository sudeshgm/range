#!/usr/bin/env python3
"""CPU tests of kaggle_d1/train_d1.py with synthetic data (no download, no Kaggle, no GPU). Nothing here launches the kernel.

Checks: the heading memory replayed over an OpenScene-like log (reset at command changes, long constant commands kept), the D1 job list
(original + D1 perturbations + B1 S1 perturbations), the three arms and all held-out checks end to end on a synthetic cache (heads saved,
strict-loadable by the adapter's head class, odd, verdict computed), the kernel build is current and byte-reproducible, and main() end to
end on fake shards of random JPEGs through the real DINOv2 trunk (skipped if the trunk file is absent; D1_TRUNK_FILE can point at a copy).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_d1"))
os.environ["D1_OUT"] = tempfile.mkdtemp()
os.environ["D1_TMP"] = tempfile.mkdtemp()
os.environ["B1_OUT"] = os.environ["D1_OUT"]
os.environ["B1_TMP"] = os.environ["D1_TMP"]

import heading_mem_model as HM  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import train_d1 as T  # noqa: E402

TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file() and os.environ.get("D1_TRUNK_FILE"):
    TRUNK = Path(os.environ["D1_TRUNK_FILE"])


def log_frames(cmds, n_per, speed=4.0, yaw_step=0.0):
    frames, h, x, y = [], 0.0, 0.0, 0.0
    for c in cmds:
        for _ in range(n_per):
            frames.append({"ego2global_translation": [x, y, 0.0], "ego2global_rotation": [math.cos(h / 2), 0, 0, math.sin(h / 2)],
                           "driving_command": c, "ego_dynamic_state": [speed, 0.0, 0.0, 0.0], "token": f"t{len(frames)}",
                           "cams": {cm: {"data_path": f"x/log/{cm}/{len(frames)}.jpg"} for cm in T.B1.CAMS}})
            x, y, h = x + speed * 0.5 * math.cos(h), y + speed * 0.5 * math.sin(h), h + yaw_step
    return frames


def test_log_memory():
    S, R = [0, 1, 0, 0], [0, 0, 1, 0]
    fr = log_frames([S, R], 30, yaw_step=-0.01)
    m = T.log_memory(fr)
    assert m["t0"][1] == 0.0 and m["t29"][1] == 14.5
    assert m["t30"][1] == 0.0 and m["t30"][0] == [0.0] * 5  # command change -> reset
    assert abs(m["t59"][1] - 14.5) < 1e-9
    assert m["t59"][0][0] < 0  # turned right
    fr2 = log_frames([R], 400, yaw_step=0.0)  # constant RIGHT for 200 s, driving straight
    m2 = T.log_memory(fr2)
    raw, t, sp = m2["t399"]
    tok = HM.memory_token(torch.tensor(raw), torch.tensor(t), torch.tensor(sp), torch.tensor([0.0, 0, 1, 0]))
    assert abs(t - 199.5) < 1e-6 and abs(math.degrees(float(tok[0])) + 22.5) < 1e-3, (t, math.degrees(float(tok[0])))
    print("  log memory: reset at the command change; constant RIGHT for 200 s -> bounded heading error -22.5 deg")


def test_jobs():
    rng = np.random.default_rng(0)
    ss = []
    for i in range(8):
        ss.append({"log": "L", "fid": i, "u": np.array([0, 1, 0, 0, 4, 0, 0, 0], np.float32),
                   "plan": np.stack([np.arange(1, 9) * 2.0, np.zeros(8), np.zeros(8)], -1).astype(np.float32)})
    held = T.B1.is_held_out("L")
    jobs = T.build_jobs(ss, rng, 2)
    conds = [j[4] for j in jobs]
    if held:
        assert conds.count(0) == 8 and conds.count(1) == 80 and conds.count(2) == 0
    else:
        assert conds.count(0) == 8 and conds.count(1) == 16 and conds.count(2) == 16
        pert = {(round(j[2], 6), j[3]) for j in jobs if j[4] == 1}
        assert pert <= {(round(a, 6), b) for a, b in T.D1_PERTURB}
    print(f"  job list ok ({'held-out' if held else 'train'} log)")


def synthetic_cache(n: int = 240) -> dict:
    g = torch.Generator().manual_seed(0)
    rng = np.random.default_rng(0)
    c = T.D1Cache(n * 22)
    for i in range(n):
        z = float(torch.rand(1, generator=g) * 2 - 1)
        ci = int(torch.randint(0, 3, (1,), generator=g))
        split = int(i % 4 == 0)
        conds = [(0, 0.0, 0.0)]
        if split == 0:
            conds += [(1, *T.D1_PERTURB[int(rng.integers(len(T.D1_PERTURB)))]) for _ in range(2)]
            conds += [(2, float(rng.uniform(-3, 3)) * math.pi / 180, float(rng.uniform(-1, 1))) for _ in range(2)]
        elif ci == 1 and abs(z) < 0.5:
            conds += [(1, dy, dl) for dy, dl in T.D1_PERTURB]
        t = float(rng.uniform(0, 20))
        mem = ([float(rng.normal(0, 0.2)), float(rng.uniform(0, 20)), float(rng.normal(0, 1)), float(rng.uniform(0, 20)),
                float(rng.normal(0, 1))], t, 3.0)
        u = np.concatenate([np.eye(4, dtype=np.float32)[ci], [3.0, 0, 0, 0]]).astype(np.float32)
        tt = np.arange(1, 9, dtype=np.float32)
        y = np.stack([1.5 * tt, (0.3 * z + 0.1 * (u[0] - u[2])) * tt, 0.05 * z * tt], -1).astype(np.float32)
        for cond, dy, dl in conds:
            for masked in ((0, 1) if cond != 2 else (0,)):
                a = torch.randn(324, 384, generator=g) * 0.1
                a[:, 0] += z - 0.3 * dl - 2.0 * dy
                if masked:
                    a = a * 0.5
                b = torch.randn(324, 384, generator=g) * 0.1
                b[:, 0] -= z - 0.3 * dl - 2.0 * dy
                c.add(a.half(), b.half(), {"u": u, "plan": y, "fid": i}, split, dy, dl, masked, cond, mem)
    return c.tensors()


def test_training_and_checks():
    d = synthetic_cache()
    out = Path(os.environ["D1_OUT"])
    hb, _ = T.train_b_arm(d, 1, "cpu")
    cb = T.checks(MT.MirrorTied(None, hb).eval(), d, "cpu")
    for arm, drop in (("D1", True), ("ND", False)):
        h, hist, info = T.train_d1_arm(arm, d, drop, 2, "cpu")
        T.save(out / f"head_{arm}.pt", h, "heading_mem_d1-v1", arm, {"road_cue_dropout": drop})
        assert (info["degraded_rows"] > 0) == drop, info
        c = T.checks(HM.HeadingMemTied(None, h).eval(), d, "cpu")
        assert c["oddness_cached"] < 1e-4
        assert set(c["road_visible"]) == {"yaw+", "yaw-", "lat+", "lat-"} and set(c["road_masked"]) == {"yaw+", "yaw-", "lat+", "lat-"}
        v = T.verdict(c, cb["held_ade_xy_m"])
        assert v["verdict"] in ("GO", "NO-GO", "KILL") and len(v["criteria"]) == 7
        ck = torch.load(out / f"head_{arm}.pt", map_location="cpu", weights_only=True)
        HM.HMHead().load_state_dict(ck["state_dict"], strict=True)
        assert ck["memory"]["prior_cap_rad"] == HM.PRIOR_CAP
    print("  arms B / D1 / ND train on a synthetic cache; checks + verdict computed; heads strict-loadable; D1 odd")


MEM_PROBE = r"""
import gc, os, sys, json
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np, torch
import train_d1 as T
def rss():
    st = {l.split(':')[0]: int(l.split()[1]) * 1024 for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM'))}
    return st['VmRSS'], st['VmHWM']
n, bs = int(sys.argv[3]), 24
torch.set_num_threads(1)
cap = int(n * 1.6)                     # reservation larger than what is filled, as in the kernel
gc.collect()
base, _ = rss()
c = T.D1Cache(cap)
after_reserve, _ = rss()
s = {"u": np.zeros(8, np.float32), "plan": np.zeros((8, 3), np.float32), "fid": 0}
mem = ([0.0] * 5, 0.0, 1.0)
k = 0
while k < n:
    m = min(bs, n - k)
    a = torch.randn(m, 324, 384).half()    # a fresh batch per step, like Featurizer.tokens(...).cpu()
    b = torch.randn(m, 324, 384).half()
    for i in range(m):
        c.add(a[i], b[i], s, 0, 0.0, 0.0, 0, 0, mem)
    del a, b
    k += m
d = c.tensors()
gc.collect()
end, peak = rss()
final = d["a"].numel() * 2 + d["b"].numel() * 2
print(json.dumps({"base": base, "after_reserve": after_reserve, "end": end, "peak": peak, "final_token_bytes": final,
                  "reserved_bytes": 2 * cap * 324 * 384 * 2, "is_view": d["a"].data_ptr() == c.A.data_ptr()}))
"""


def test_cache_peak_memory_scaling():
    """The feature cache's peak resident memory, filling it batch by batch and calling tensors(), is under 1.3x the final token tensors
    (v1's list + stack doubled it and was OOM-killed on Kaggle). Fresh process, so the peak is this test's alone."""
    import subprocess

    n = 1600  # ~0.8 GB of tokens
    out = subprocess.run([sys.executable, "-c", MEM_PROBE, str(JOB), str(JOB / "kaggle_d1"), str(n)], capture_output=True, text=True,
                         env=dict(os.environ, D1_OUT=tempfile.mkdtemp(), D1_TMP=tempfile.mkdtemp()), timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    grow = r["peak"] - r["base"]
    assert r["is_view"], r
    assert r["after_reserve"] - r["base"] < 0.05 * r["reserved_bytes"], r  # the reservation is not resident
    assert grow < 1.3 * r["final_token_bytes"], (grow / r["final_token_bytes"], r)
    print(f"  cache peak growth {grow / 1e9:.2f} GB = {grow / r['final_token_bytes']:.2f}x the final tokens "
          f"({r['final_token_bytes'] / 1e9:.2f} GB); reservation {r['reserved_bytes'] / 1e9:.2f} GB, resident after reserve "
          f"{(r['after_reserve'] - r['base']) / 1e6:.0f} MB; tensors() returns views")


def test_capacity_bound_and_paths():
    rng = np.random.default_rng(0)
    assert T.rows_per_frame(False, False, 2) == 8 and T.rows_per_frame(True, False, 2) == 2 and T.rows_per_frame(True, True, 2) == 22
    ss = {}
    for li in range(8):
        name = f"log{li}"
        ss[name] = [{"log": name, "u": np.array([0, 1, 0, 0, 4, 0, 0, 0], np.float32),
                     "plan": np.stack([np.arange(1, 9) * 2.0, np.zeros(8) + (0 if k % 2 else 2.0), np.zeros(8)], -1).astype(np.float32)}
                    for k in range(40)]
    cap = T.cache_capacity(ss, 50, 30, 2)
    c = T.D1Cache(cap)
    jobs_rows = 0
    n_tr = n_he = 0
    for lg, s_list in ss.items():
        held = T.B1.is_held_out(lg)
        for s in s_list:
            if (held and n_he >= 30) or (not held and n_tr >= 50):
                continue
            n_he += held
            n_tr += not held
            jobs_rows += sum(2 if j[4] != 2 else 1 for j in T.build_jobs([s], rng, 2))
    assert jobs_rows <= cap, (jobs_rows, cap)
    assert T.TMP == T.B1.TMP and T.WORK == T.B1.WORK  # B1's download helpers write where D1 says
    assert str(T.TMP) == os.environ["D1_TMP"]
    print(f"  capacity bound {cap} >= rows actually produced {jobs_rows}; B1 helpers use the D1 temp / work dirs")


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_d1", JOB / "kaggle_d1" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)

    built = JOB / "kaggle_d1" / "kernel" / "train_d1_kernel.py"
    assert built.is_file() and built.read_text() == B.build() == B.build(), "run kaggle_d1/build_kernel.py"
    src = built.read_text()
    compile(src, str(built), "exec")
    for f in ("mirror_tied_model.py", "heading_mem_model.py", "kaggle_b1/train_b1.py"):
        assert hashlib.sha256((JOB / f).read_bytes()).hexdigest() in src, f
    meta = json.loads((JOB / "kaggle_d1" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true" and meta["dataset_sources"] == []
    urls = set(re.findall(r"https?://[^\s'\"}]+", src))
    assert urls and all(u.startswith("https://huggingface.co/") for u in urls), urls
    print("  kernel single-file build current and reproducible; private, GPU, internet, no dataset sources; only public HF URLs")


def test_built_kernel_runs_main_with_fake_shard():
    if not TRUNK.is_file():
        print("  SKIP built-kernel e2e (trunk file absent)")
        return
    import cv2

    root = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    logs, idx = {}, {}
    S, R, L = [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]
    for li in range(12):
        name = f"log{li}"
        frames = log_frames([S, R, L, S], 6, yaw_step=0.0)
        for k, f in enumerate(frames):
            f["token"] = f"{name}_{k}"
            for cm in T.B1.CAMS:
                p = root / name / cm / f"{k}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8))
                idx[(name, cm, p.name)] = str(p)
        logs[name] = frames
    out = Path(tempfile.mkdtemp())
    env = dict(os.environ, D1_OUT=str(out), D1_TMP=str(out / "tmp"), B1_OUT=str(out), B1_TMP=str(out / "tmp"), D1_SHARDS="0",
               D1_EPOCHS="1", D1_MAX_TRAIN="16", D1_MAX_HELD="8", D1_TRUNK=str(TRUNK), FAKE_ROOT=str(root))
    # as on Kaggle: no B1_* variables, so the embedded train_b1 falls back to its own /tmp/b1_tmp; D1 must still use D1_TMP
    env.pop("B1_OUT")
    env.pop("B1_TMP")
    runner = out / "run.py"
    runner.write_text(
        "import sys, pickle, runpy\n"
        f"sys.argv = ['k']\n"
        "ns = runpy.run_path(%r, run_name='kernel')\n" % str(JOB / "kaggle_d1" / "kernel" / "train_d1_kernel.py") +
        "import os\n"
        "T = ns\n"
        "logs = pickle.loads(%r)\n" % pickle_logs(logs) +
        "idx = {tuple(k.split('|')): v for k, v in %r.items()}\n" % {"|".join(k): v for k, v in idx.items()} +
        "B1 = sys.modules['train_b1']\n"
        "B1.fetch_metadata = lambda: logs\n"
        "B1.fetch_shard = lambda i: idx\n"
        "B1.download_trunk = lambda dst: __import__('pathlib').Path(os.environ['D1_TRUNK'])\n"
        "rc = ns['main']()\n"
        "print('rc', rc)\n")
    import subprocess

    r = subprocess.run([sys.executable, str(runner)], env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", res.get("status")
    assert (out / "rc").read_text().strip() == "0"
    for arm in ("D1", "ND", "B"):
        assert (out / f"head_{arm}.pt").is_file()
    logtxt = (out / "log.txt").read_text()
    assert "VERDICT" in logtxt and "RAM after shard 0" in logtxt and "RAM after tensors()" in logtxt and "done rc 0" in logtxt
    assert res["env"]["tmp"] == str(out / "tmp")
    assert res["cache"]["rows"] <= res["cache_capacity_rows"]
    print("  built kernel main() end to end on fake shards with the real trunk: rows", res["cache"]["rows"], "status", res["status"],
          "verdict D1", res["arms"]["D1"]["verdict"]["verdict"], "wall min", round(res["wall_minutes"], 2))


def pickle_logs(logs) -> bytes:
    import pickle

    return pickle.dumps(logs)


def main():
    tests = [test_log_memory, test_jobs, test_cache_peak_memory_scaling, test_capacity_bound_and_paths, test_training_and_checks,
             test_kernel_build_is_current, test_built_kernel_runs_main_with_fake_shard]
    for t in tests:
        t()
        print("OK", t.__name__)
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
