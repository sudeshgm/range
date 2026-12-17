#!/usr/bin/env python3
"""CPU tests for D1 v3 (heading_mem_v3_model.py, adapters/heading_mem_v3.py, kaggle_d1v3). Synthetic data, no downloads, no Kaggle.

  mirror symmetry of the v3 model <= 1e-3 (and of the v3 memory token / replay)
  FiLM zero-init: at init the head equals the same head without memory (any memory token)
  the v3 reference stays bounded (long RIGHT, spin, large yaw rates) and has no wrap
  memory-only rows are 30 % of the training rows; command losses follow the onset-intent rules
  probe_grid reset / PROBE_MEM_MODE support of the v3 adapter
  the kaggle_d1v3 kernel build is current and byte-reproducible; the built kernel runs main() on fake shards (real trunk)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))
sys.path.insert(0, str(JOB / "kaggle_d1v3"))
os.environ["D1V3_OUT"] = tempfile.mkdtemp()
os.environ["D1V3_TMP"] = tempfile.mkdtemp()

import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import train_d1v3 as T  # noqa: E402
from adapters import base  # noqa: E402

TRUNK = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
if not TRUNK.is_file() and os.environ.get("D1_TRUNK_FILE"):
    TRUNK = Path(os.environ["D1_TRUNK_FILE"])
torch.manual_seed(0)


def _rand_inputs(n=6):
    g = torch.Generator().manual_seed(1)
    a = torch.randn(n, 324, 384, generator=g)
    b = torch.randn(n, 324, 384, generator=g)
    cmd = torch.eye(4)[torch.randint(0, 3, (n,), generator=g)]
    u = torch.cat([cmd, torch.rand(n, 2, generator=g) * 6, torch.randn(n, 2, generator=g)], -1)
    raw = torch.zeros(n, 5)
    raw[:, 0] = torch.randn(n, generator=g) * 0.5
    raw[:, 1] = torch.randn(n, generator=g) * 0.3
    raw[:, 2] = torch.randn(n, generator=g) * 3
    t = torch.rand(n, generator=g) * 40
    sp = torch.rand(n, generator=g) * 8
    return a, b, u, raw, t, sp


def _trained_like_head():
    """A head whose FiLM output is NOT zero (as after training), so the memory path is exercised."""
    torch.manual_seed(3)
    h = V3.HMHeadV3()
    with torch.no_grad():
        h.film[2].weight.normal_(0, 0.3)
        h.film[2].bias.normal_(0, 0.3)
    return h.eval()


def test_mirror_symmetry():
    head = _trained_like_head()
    m = V3.HeadingMemV3Tied(None, head, symmetric=True)
    a, b, u, raw, t, sp = _rand_inputs()
    p = m.combine(a, b, u, raw, t, sp)
    pm = m.combine(b, a, MT.mirror_status(u), V3.mirror_raw(raw), t, sp)
    err = float((pm - MT.mirror_plan(p)).abs().max())
    assert err <= 1e-3, err
    tok = V3.memory_token(raw, t, sp)
    terr = float((V3.memory_token(V3.mirror_raw(raw), t, sp) - V3.mirror_token(tok)).abs().max())
    assert terr < 1e-6, terr
    # replay: mirrored commands / yaw rates give the mirrored state
    R, L = [0, 0, 1, 0], [1, 0, 0, 0]
    m1, m2 = V3.HeadingMemoryV3(), V3.HeadingMemoryV3()
    for k in range(60):
        m1.update(R, -0.05 + 0.01 * math.sin(k), 4.0)
        m2.update(L, 0.05 - 0.01 * math.sin(k), 4.0)
    r1, r2 = V3.mirror_raw(torch.tensor(m1.raw())), torch.tensor(m2.raw())
    assert float((r1 - r2).abs().max()) < 1e-9
    print(f"  mirror: plan oddness {err:.2e} (<= 1e-3), token mirror {terr:.1e}, replay mirror exact")


def test_film_zero_init_equals_no_memory():
    torch.manual_seed(5)
    head = V3.HMHeadV3().eval()
    assert float(head.film[2].weight.abs().max()) == 0 and float(head.film[2].bias.abs().max()) == 0
    a, b, u, raw, t, sp = _rand_inputs()
    m0 = V3.memory_token(torch.zeros_like(raw), torch.zeros_like(t), sp)
    m1 = V3.memory_token(raw, t, sp) * 3
    with torch.no_grad():
        p0, p1 = head(a, u, m0), head(a, u, m1)
        # the no-memory head: same weights, queries unmodulated
        mem = torch.cat([head.stat(u)[:, None], head.proj(a) + head.pos], 1)
        pn = torch.cumsum(head.out(head.dec(head.q.expand(len(a), -1, -1), mem)), 1)
    e = max(float((p0 - pn).abs().max()), float((p1 - pn).abs().max()))
    assert e <= 1e-6, e
    tied = V3.HeadingMemV3Tied(None, head, symmetric=True)
    q = tied.combine(a, b, u, raw, t, sp)
    q0 = tied.combine(a, b, u, torch.zeros_like(raw), torch.zeros_like(t), sp)
    assert float((q - q0).abs().max()) <= 1e-6
    print(f"  FiLM zero-init: head output independent of the memory and equal to the no-memory head (max diff {e:.1e})")


def test_reference_bounded():
    R = [0, 0, 1, 0]
    worst = {}
    for name, rate_fn, speed in (("constant RIGHT, straight driving 600 s", lambda k: 0.0, 4.0),
                                 ("RIGHT, turning right 10 deg/s, 600 s", lambda k: -math.radians(10), 6.0),
                                 ("RIGHT, spinning 60 deg/s alternating", lambda k: math.radians(60) * (1 if (k // 20) % 2 else -1), 6.0),
                                 ("RIGHT, extreme 200 deg/s", lambda k: math.radians(200), 10.0)):
        mem = V3.HeadingMemoryV3()
        mx_e = mx_lat = mx_tok = 0.0
        prev_tok = None
        jumps = 0
        for k in range(1200):
            mem.update(R, rate_fn(k), speed)
            st = mem.state(speed)
            tok = st["token"]
            mx_e = max(mx_e, abs(mem.ref - mem.dpsi))
            mx_lat = max(mx_lat, abs(mem.lat))
            mx_tok = max(mx_tok, abs(tok[0]), abs(tok[1]))
            if prev_tok is not None and abs(tok[2] - prev_tok) > 1.5:
                jumps += 1
            prev_tok = tok[2]
            assert all(math.isfinite(x) for x in mem.raw())
        bound = (math.radians(200) + V3.REF_RATE) * V3.TAU
        assert mx_e <= bound + 1e-6, (name, mx_e, bound)
        assert mx_tok < 1.0 + 1e-9 and jumps == 0
        worst[name] = (round(math.degrees(mx_e), 1), round(mx_lat, 2))
    # constant RIGHT, straight driving: heading error settles at -r * tau = -30 deg during the onset window, then decays to ~0
    mem = V3.HeadingMemoryV3()
    errs = []
    for k in range(200):
        mem.update(R, 0.0, 4.0)
        errs.append(math.degrees(mem.ref - mem.dpsi))
    assert -30.0 < errs[8] < -15.0, errs[8]  # onset intent pulls the reference right, bounded by r * tau = 30 deg
    assert abs(errs[-1]) < 1.0, errs[-1]
    print(f"  reference bounded: max |ref - dpsi| deg / max |lat| m per case {worst}; constant RIGHT straight: error at 4.5 s "
          f"{errs[8]:.1f} deg (settles near -30), after 100 s {errs[-1]:.2f} deg (damps to 0); no wrap")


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
        elif ci == 1 and abs(z) < 0.5:
            conds += [(1, dy, dl) for dy, dl in T.D1_PERTURB]
        t = float(rng.uniform(0, 20))
        mem = ([float(rng.normal(0, 0.2)), float(rng.normal(0, 0.2)), float(rng.normal(0, 1)), 0.0, 0.0], t, 3.0)
        u = np.concatenate([np.eye(4, dtype=np.float32)[ci], [3.0, 0, 0, 0]]).astype(np.float32)
        tt = np.arange(1, 9, dtype=np.float32)
        y = np.stack([1.5 * tt, (0.3 * z + 0.1 * (u[0] - u[2])) * tt, 0.05 * z * tt], -1).astype(np.float32)
        for cond, dy, dl in conds:
            for masked in (0, 1):
                a = torch.randn(324, 384, generator=g) * 0.1
                a[:, 0] += z - 0.3 * dl - 2.0 * dy
                b = torch.randn(324, 384, generator=g) * 0.1
                b[:, 0] -= z - 0.3 * dl - 2.0 * dy
                c.add((a * (0.5 if masked else 1)).half(), (b * (0.5 if masked else 1)).half(), {"u": u, "plan": y, "fid": i},
                      split, dy, dl, masked, cond, mem)
    return c.tensors()


def test_training_rows_and_training():
    d = synthetic_cache()
    R = T.build_training_rows(d)
    frac = R["n_mem"] / (R["n_base"] + R["n_mem"])
    assert abs(frac - 0.30) < 0.01, frac
    mo = R["mem_only"]
    src = R["src"][mo]
    assert bool((d["masked"][src] == 1).all()) and bool((d["cond"][src] == 0).all())  # degraded, unperturbed view
    perts = {(round(a, 6), b) for a, b in T.D1_PERTURB}
    assert all((round(float(a), 6), float(b)) in perts for a, b in zip(R["dyaw"][mo], R["dlat"][mo]))
    assert bool((R["pair"][mo] < 0).all())
    head, hist, info = T.train_v3(d, 2, "cpu")
    out = Path(os.environ["D1V3_OUT"])
    T.save(out / "head_D1v3.pt", head, V3.HEAD_FORMAT, "D1v3", {})
    ck = torch.load(out / "head_D1v3.pt", weights_only=True)
    assert ck["format"] == "heading_mem_d1v3-v1" and ck["memory"]["version"] == "v3"
    assert info["onset_hinge_rows"] > 0 and info["consistency_rows_t_ge_6s"] > 0
    m = V3.HeadingMemV3Tied(None, head, symmetric=True).eval()
    c = T.checks(m, d, "cpu")
    on = T.command_metrics(m, d, "cpu", 0, t_max=6.0)
    print(f"  training rows: base {R['n_base']}, memory-only {R['n_mem']} = {frac:.3f} of the training rows; 2 epochs on CPU ok; "
          f"info {info}; held ADE {c['held_ade_xy_m']:.3f}; onset-window command frames {on['frames']}")


def test_adapter_reset_and_probe_modes():
    if not TRUNK.is_file():
        print("  SKIP adapter (trunk absent)")
        return
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "heading_mem_d1v3").mkdir(parents=True)
    (cache / "weights" / "mirror_tied").mkdir(parents=True)
    os.symlink(TRUNK.resolve(), cache / "weights" / "mirror_tied" / TRUNK.name)
    torch.manual_seed(0)
    head = _trained_like_head()
    torch.save({"format": "heading_mem_d1v3-v1", "state_dict": head.state_dict(), "symmetric": True, "arm": "test",
                "trunk": {"sha256": dict(base.registry.get("mirror_tied").weights[0].known_sha256)[TRUNK.name]},
                "memory": V3.memory_params()}, cache / "weights" / "heading_mem_d1v3" / "head.pt")
    g = np.linspace(30, 220, 480)[None, :, None]
    img = lambda w: np.repeat(np.repeat(g[:, :w], 256, 0), 3, 2).astype(np.uint8)
    frames = [{"cam_l0": img(272), "cam_f0": img(480), "cam_r0": img(272)}]
    ego = lambda cmd: {"command": cmd, "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0], "can_bus_frames": [{"yaw_rate": 0.05}]}
    a = base.make_adapter("heading_mem_d1v3", cache).open()
    assert type(a).__name__ == "HeadingMemV3Adapter" and base.registry.get("heading_mem_d1v3").ego_can_bus
    R = [0, 0, 1, 0]
    for _ in range(5):
        a.step(frames, ego(R))
    assert a.mem.t > 0
    a.reset()
    assert a.mem.cmd is None and a.mem.t == 0
    p1, e1, _ = a.step(frames, ego(R))
    fresh = base.make_adapter("heading_mem_d1v3", cache).open()
    p0, _, _ = fresh.step(frames, ego(R))
    assert e1["heading_mem"]["reset"] and torch.equal(p1.trajectory, p0.trajectory)
    a.reset()
    a.inject_memory(math.radians(10), 3.0)
    _, e2, _ = a.step(frames, ego(R))
    hm = e2["heading_mem"]
    assert abs(hm["heading_change_deg"] - 10) < 1e-3 and abs(hm["lateral_offset_m"] - 3.0) < 1e-4, hm
    assert hm["heading_error_deg"] < 0  # yawed left: reference - measured < 0
    src = (JOB / "probe_grid.py").read_text()
    assert 'ROVER not in ("heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31")' in src
    print("  adapter heading_mem_d1v3: reset -> onset, plan = fresh adapter; injected +10 deg / +3 m -> dpsi +10 deg, lat +3 m; "
          "probe_grid accepts PROBE_MEM_MODE for heading_mem_d1v3")


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_d1v3", JOB / "kaggle_d1v3" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    built = JOB / "kaggle_d1v3" / "kernel" / "train_d1v3_kernel.py"
    assert built.is_file() and built.read_text() == B.build() == B.build(), "run kaggle_d1v3/build_kernel.py"
    src = built.read_text()
    compile(src, str(built), "exec")
    for f in ("mirror_tied_model.py", "heading_mem_model.py", "heading_mem_v3_model.py", "closed_loop_d1.py", "kaggle_b1/train_b1.py"):
        assert hashlib.sha256((JOB / f).read_bytes()).hexdigest() in src, f
    meta = json.loads((JOB / "kaggle_d1v3" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true"
    print("  kaggle_d1v3 kernel build current and reproducible; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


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
    import pickle
    import subprocess

    import cv2

    root = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    logs, idx = {}, {}
    S, Rr, L = [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]
    for li in range(12):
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
    env = dict(os.environ, D1V3_OUT=str(out), D1V3_TMP=str(out / "tmp"), D1V3_SHARDS="0", D1V3_EPOCHS="1", D1V3_MAX_TRAIN="16",
               D1V3_MAX_HELD="8", D1V3_VMASK="3", D1_TRUNK=str(TRUNK))
    env.pop("B1_OUT", None)
    env.pop("B1_TMP", None)
    runner = out / "run.py"
    runner.write_text(
        "import sys, pickle, runpy, os\n"
        "ns = runpy.run_path(%r, run_name='kernel')\n" % str(JOB / "kaggle_d1v3" / "kernel" / "train_d1v3_kernel.py") +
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
    assert (out / "rc").read_text().strip() == "0" and (out / "head_D1v3.pt").is_file()
    v = json.loads((out / "verdict_D1v3.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "KILL")
    assert res["env"]["tmp"] == str(out / "tmp")
    logtxt = (out / "log.txt").read_text()
    assert "VERDICT" in logtxt and "RAM after tensors()" in logtxt
    print("  built kernel main() end to end on fake shards with the real trunk: rows", res["cache"]["rows"], "status", res["status"],
          "verdict", v["verdict"], "gates", json.dumps(v["gates"]["criteria"]), "wall min", round(res["wall_minutes"], 2))


if __name__ == "__main__":
    tests = [test_mirror_symmetry, test_film_zero_init_equals_no_memory, test_reference_bounded, test_training_rows_and_training,
             test_adapter_reset_and_probe_modes, test_kernel_build_is_current, test_built_kernel_runs_main_with_fake_shard]
    only = os.environ.get("D1V3_TESTS", "")
    for t in tests:
        if only and t.__name__ not in only.split(","):
            continue
        t()
        print("OK", t.__name__)
    print("done")
