"""CPU tests for D1 v3.1 (heading_mem_v31_model.py, adapters/heading_mem_v31.py, kaggle_d1v31). Synthetic data, no downloads, no Kaggle.

  mirror symmetry of the v3.1 model <= 1e-3 (plan, token, replay incl. ref_lat)
  FiLM zero-init: at init the head equals the same head without memory
  v3.1 dynamics: ref_lat from the onset pulse only, lateral without leak clipped to +-12 m, slow 30 s reference clamped +-60 deg,
  raw [dpsi, ref, lat, ref_lat, 0], token and perturb_raw unchanged from v3
  1/3 of the memory-only rows use the full_flatten view
  curve non-regression guard (gate 8) logic
  probe_grid reset / PROBE_MEM_MODE support of the v3.1 adapter; heading_mem_d1v3 unchanged
  the kaggle_d1v31 kernel build is current; the built kernel runs main() on fake shards (real trunk)"""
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
sys.path.insert(0, str(JOB / "kaggle_d1v31"))
os.environ["D1V31_OUT"] = tempfile.mkdtemp()
os.environ["D1V31_TMP"] = tempfile.mkdtemp()

import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import heading_mem_v31_model as V31  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import train_d1v31 as T  # noqa: E402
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
    m = V31.HeadingMemV31Tied(None, head, symmetric=True)
    a, b, u, raw, t, sp = _rand_inputs()
    p = m.combine(a, b, u, raw, t, sp)
    pm = m.combine(b, a, MT.mirror_status(u), V31.mirror_raw(raw), t, sp)
    err = float((pm - MT.mirror_plan(p)).abs().max())
    assert err <= 1e-3, err
    tok = V31.memory_token(raw, t, sp)
    terr = float((V31.memory_token(V31.mirror_raw(raw), t, sp) - V31.mirror_token(tok)).abs().max())
    assert terr < 1e-6, terr
    # replay: mirrored commands / yaw rates give the mirrored state
    R, L = [0, 0, 1, 0], [1, 0, 0, 0]
    m1, m2 = V31.HeadingMemoryV31(), V31.HeadingMemoryV31()
    for k in range(60):
        m1.update(R, -0.05 + 0.01 * math.sin(k), 4.0)
        m2.update(L, 0.05 - 0.01 * math.sin(k), 4.0)
    r1, r2 = V31.mirror_raw(torch.tensor(m1.raw())), torch.tensor(m2.raw())
    assert float((r1 - r2).abs().max()) < 1e-9
    print(f"  mirror: plan oddness {err:.2e} (<= 1e-3), token mirror {terr:.1e}, replay mirror exact")


def test_film_zero_init_equals_no_memory():
    torch.manual_seed(5)
    head = V3.HMHeadV3().eval()
    assert float(head.film[2].weight.abs().max()) == 0 and float(head.film[2].bias.abs().max()) == 0
    a, b, u, raw, t, sp = _rand_inputs()
    m0 = V31.memory_token(torch.zeros_like(raw), torch.zeros_like(t), sp)
    m1 = V31.memory_token(raw, t, sp) * 3
    with torch.no_grad():
        p0, p1 = head(a, u, m0), head(a, u, m1)
        # the no-memory head: same weights, queries unmodulated
        mem = torch.cat([head.stat(u)[:, None], head.proj(a) + head.pos], 1)
        pn = torch.cumsum(head.out(head.dec(head.q.expand(len(a), -1, -1), mem)), 1)
    e = max(float((p0 - pn).abs().max()), float((p1 - pn).abs().max()))
    assert e <= 1e-6, e
    tied = V31.HeadingMemV31Tied(None, head, symmetric=True)
    q = tied.combine(a, b, u, raw, t, sp)
    q0 = tied.combine(a, b, u, torch.zeros_like(raw), torch.zeros_like(t), sp)
    assert float((q - q0).abs().max()) <= 1e-6
    print(f"  FiLM zero-init: head output independent of the memory and equal to the no-memory head (max diff {e:.1e})")


def test_v31_dynamics():
    R, S = [0, 0, 1, 0], [0, 1, 0, 0]
    dt = V31.DT_CALL
    pulse = V31.REF_RATE * dt
    m = V31.HeadingMemoryV31()
    assert m.update(R, 0.0, 5.0) and m.raw() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # RIGHT onset, straight driving, no yaw: ref_lat follows only the onset pulse (-5 deg per onset call, 9 calls -> -45 deg)
    m = V31.HeadingMemoryV31(); m.update(R, 0.0, 5.0)
    for k in range(40):
        m.update(R, 0.0, 5.0)
        exp = -pulse * sum(1 for j in range(k + 1) if j * dt < V31.T_ON - 1e-9)
        assert abs(m.ref_lat - exp) < 1e-12, (k, m.ref_lat, exp)
    assert abs(math.degrees(m.ref_lat) + 45.0) < 1e-9, math.degrees(m.ref_lat)
    # ref_lat ignores the measured heading: yaw the rover, ref_lat unchanged after onset
    m = V31.HeadingMemoryV31(); m.update(R, 0.0, 5.0)
    for k in range(9):
        m.update(R, 0.0, 5.0)
    rl = m.ref_lat
    for k in range(30):
        m.update(R, math.radians(3.0), 5.0)
    assert abs(m.ref_lat - rl) < 1e-12
    # slow reference: after the onset window the heading error decays with tau 30 s: (1 - 0.5/30)^6 = 0.904 over 3 s
    m2 = V31.HeadingMemoryV31(); m2.update(R, 0.0, 5.0)
    for k in range(9):
        m2.update(R, 0.0, 5.0)
    e_on = m2.ref - m2.dpsi
    for k in range(6):
        m2.update(R, 0.0, 5.0)
    ratio = (m2.ref - m2.dpsi) / e_on
    assert abs(ratio - (1 - dt / 30.0) ** 6) < 1e-9, ratio
    # no leak: STRAIGHT (ref_lat stays 0), dpsi stays 0, a lateral offset is kept
    m3 = V31.HeadingMemoryV31(); m3.update(S, 0.0, 5.0)
    m3.lat = 3.0
    for k in range(60):
        m3.update(S, 0.0, 5.0)
        assert abs(m3.lat - 3.0) < 1e-12 and m3.ref_lat == 0.0
    # lateral integrates against ref_lat (0 on STRAIGHT), not against the slowly chasing ref
    m4 = V31.HeadingMemoryV31(); m4.update(S, 0.0, 5.0)
    lat = 0.0
    for k in range(20):
        m4.update(S, math.radians(1.0), 5.0)
        lat += 5.0 * dt * math.sin(m4.dpsi)
        assert abs(m4.lat - lat) < 1e-9, (k, m4.lat, lat)
    assert abs(m4.ref) > 0
    # clip +-12 m
    m5 = V31.HeadingMemoryV31(); m5.update(S, 0.0, 10.0)
    for k in range(9):
        m5.update(S, math.radians(20.0), 10.0)  # dpsi -> 90 deg
    for k in range(10):
        m5.update(S, 0.0, 10.0)  # keeps adding ~5 m per call until the +-12 m clip
    assert abs(m5.lat - 12.0) < 1e-9, m5.lat
    # clamp |ref - dpsi| <= 60 deg under extreme alternating spin
    mx = 0.0
    m6 = V31.HeadingMemoryV31(); m6.update(R, 0.0, 6.0)
    for k in range(1200):
        m6.update(R, math.radians(200.0) * (1 if (k // 20) % 2 else -1), 6.0)
        mx = max(mx, abs(m6.ref - m6.dpsi))
        assert abs(m6.lat) <= 12.0 + 1e-12 and all(math.isfinite(x) for x in m6.raw())
    assert mx <= V31.REF_CLAMP + 1e-12, math.degrees(mx)
    # raw layout, mirror negates the first four, token identical to the v3 token, perturb leaves ref and ref_lat
    raw = m4.raw()
    assert len(raw) == 5 and raw[3] == m4.ref_lat and raw[4] == 0.0
    rr = torch.tensor([[0.3, -0.2, 1.5, 0.4, 0.0]])
    assert torch.allclose(V31.mirror_raw(rr), torch.tensor([[-0.3, 0.2, -1.5, -0.4, 0.0]]))
    tt, sp = torch.tensor([3.0]), torch.tensor([5.0])
    assert torch.equal(V31.memory_token(rr, tt, sp), V3.memory_token(rr, tt, sp))
    pr = V31.perturb_raw(rr, torch.tensor([0.1]), torch.tensor([2.0]))
    assert torch.allclose(pr, torch.tensor([[0.4, -0.2, 3.5, 0.4, 0.0]]))
    par = V31.memory_params()
    assert par["version"] == "v31" and par["tau_s"] == 30.0 and par["lat_clip_m"] == 12.0
    assert abs(par["ref_clamp_rad"] - math.radians(60)) < 1e-12
    print(f"  v3.1 dynamics: ref_lat onset-only (-45.0 deg after RIGHT onset, unchanged by yaw), slow ref retention over 3 s "
          f"{ratio:.3f}, no lateral leak, lat against ref_lat, lat clip 12 m, max |ref - dpsi| under 200 deg/s spin "
          f"{math.degrees(mx):.1f} deg (<= 60); token = v3 token; perturb leaves ref, ref_lat")


def test_flatten_memory_only_rows():
    d = synthetic_cache()
    R = T.build_training_rows(d)
    frac = R["n_mem"] / (R["n_base"] + R["n_mem"])
    assert abs(frac - 0.30) < 0.01, frac
    mo = torch.nonzero(R["mem_only"]).flatten()
    src = R["src"][mo]
    fl = R["flattened"][mo]
    assert bool(((d["masked"][src] == 1) | (d["masked"][src] == 2)).all()) and bool((d["cond"][src] == 0).all())
    assert bool((d["masked"][src[fl]] == 2).all()) and bool((d["masked"][src[~fl]] == 1).all())
    ff = float(fl.float().mean())
    assert abs(ff - 1 / 3) < 0.02, ff
    for n, r in zip(mo.tolist(), src.tolist()):
        partner = -int(R["pair"][n]) - 1
        assert int(d["frame"][partner]) == int(d["frame"][r]) and int(d["masked"][partner]) == int(d["masked"][r])
    img = np.random.default_rng(0).integers(0, 255, (256, 1024, 3), dtype=np.uint8)
    f = T.full_flatten(img)
    assert f.shape == img.shape and (f == f[0, 0]).all()
    assert np.abs(f[0, 0].astype(float) - img.reshape(-1, 3).mean(0)).max() < 1.0
    print(f"  memory-only rows {R['n_mem']} = {frac:.3f} of training rows; full_flatten share of memory-only rows {ff:.3f} (1/3); "
          "pair partners share the view")


def test_curve_guard_logic():
    y = torch.zeros(10, 8, 3)
    y[:, :, 0] = torch.arange(1, 9) * 3.0
    y[:, 7, 2] = math.radians(15)
    g = T.curve_guard_from_preds(y.clone(), y.clone(), y)
    assert g["pass"] and g["n"] == 10
    bad = y.clone(); bad[..., 1] += 0.5
    g = T.curve_guard_from_preds(bad, y.clone(), y)
    assert not g["pass"] and not g["ade_ok"]
    hb = y.clone(); hb[:, 7, 2] += math.radians(4.0)
    g = T.curve_guard_from_preds(hb, y.clone(), y)
    assert not g["pass"] and not g["h4_ok"] and g["ade_ok"]
    ok = y.clone(); ok[..., 1] += 0.1; ok[:, 7, 2] += math.radians(2.0)
    assert T.curve_guard_from_preds(ok, y.clone(), y)["pass"]
    assert not T.curve_guard_from_preds(torch.zeros(0, 8, 3), torch.zeros(0, 8, 3), torch.zeros(0, 8, 3))["pass"]
    go = {"verdict": "GO", "criteria": {"6_mirror_le_1e-3": True}}
    assert T.apply_curve_guard(go, {"pass": False})["verdict"] == "NO-GO"
    assert T.apply_curve_guard(go, {"pass": True})["verdict"] == "GO"
    assert T.apply_curve_guard({"verdict": "KILL", "criteria": {}}, {"pass": True})["verdict"] == "KILL"
    print("  curve guard: passes within +0.15 m ADE / +3 deg h4, fails beyond either, fails with no curve frames; GO needs the guard")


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
            if split == 0 and cond == 0:
                c.add((a * 0.0).half(), (b * 0.0).half(), {"u": u, "plan": y, "fid": i}, split, 0.0, 0.0, 2, 0, mem)
    return c.tensors()


def test_training_rows_and_training():
    d = synthetic_cache()
    R = T.build_training_rows(d)
    frac = R["n_mem"] / (R["n_base"] + R["n_mem"])
    assert abs(frac - 0.30) < 0.01, frac
    mo = R["mem_only"]
    src = R["src"][mo]
    assert bool(((d["masked"][src] == 1) | (d["masked"][src] == 2)).all()) and bool((d["cond"][src] == 0).all())  # degraded or full_flatten, unperturbed
    perts = {(round(a, 6), b) for a, b in T.D1_PERTURB}
    assert all((round(float(a), 6), float(b)) in perts for a, b in zip(R["dyaw"][mo], R["dlat"][mo]))
    assert bool((R["pair"][mo] < 0).all())
    head, hist, info = T.train_v3(d, 2, "cpu")
    out = Path(os.environ["D1V31_OUT"])
    T.save(out / "head_D1v31.pt", head, V31.HEAD_FORMAT, "D1v31", {})
    ck = torch.load(out / "head_D1v31.pt", weights_only=True)
    assert ck["format"] == "heading_mem_d1v31-v1" and ck["memory"]["version"] == "v31"
    assert info["onset_hinge_rows"] > 0 and info["consistency_rows_t_ge_6s"] > 0
    m = V31.HeadingMemV31Tied(None, head, symmetric=True).eval()
    c = T.checks(m, d, "cpu")
    on = T.command_metrics(m, d, "cpu", 0, t_max=6.0)
    print(f"  training rows: base {R['n_base']}, memory-only {R['n_mem']} = {frac:.3f} of the training rows; 2 epochs on CPU ok; "
          f"info {info}; held ADE {c['held_ade_xy_m']:.3f}; onset-window command frames {on['frames']}")


def test_adapter_reset_and_probe_modes():
    if not TRUNK.is_file():
        print("  SKIP adapter (trunk absent)")
        return
    cache = Path(tempfile.mkdtemp())
    (cache / "weights" / "heading_mem_d1v31").mkdir(parents=True)
    (cache / "weights" / "mirror_tied").mkdir(parents=True)
    os.symlink(TRUNK.resolve(), cache / "weights" / "mirror_tied" / TRUNK.name)
    torch.manual_seed(0)
    head = _trained_like_head()
    torch.save({"format": "heading_mem_d1v31-v1", "state_dict": head.state_dict(), "symmetric": True, "arm": "test",
                "trunk": {"sha256": dict(base.registry.get("mirror_tied").weights[0].known_sha256)[TRUNK.name]},
                "memory": V31.memory_params()}, cache / "weights" / "heading_mem_d1v31" / "head.pt")
    g = np.linspace(30, 220, 480)[None, :, None]
    img = lambda w: np.repeat(np.repeat(g[:, :w], 256, 0), 3, 2).astype(np.uint8)
    frames = [{"cam_l0": img(272), "cam_f0": img(480), "cam_r0": img(272)}]
    ego = lambda cmd: {"command": cmd, "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0], "can_bus_frames": [{"yaw_rate": 0.05}]}
    a = base.make_adapter("heading_mem_d1v31", cache).open()
    assert type(a).__name__ == "HeadingMemV31Adapter" and base.registry.get("heading_mem_d1v31").ego_can_bus
    R = [0, 0, 1, 0]
    for _ in range(5):
        a.step(frames, ego(R))
    assert a.mem.t > 0
    a.reset()
    assert a.mem.cmd is None and a.mem.t == 0
    p1, e1, _ = a.step(frames, ego(R))
    fresh = base.make_adapter("heading_mem_d1v31", cache).open()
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
    print("  adapter heading_mem_d1v31: reset -> onset, plan = fresh adapter; injected +10 deg / +3 m -> dpsi +10 deg, lat +3 m; "
          "probe_grid accepts PROBE_MEM_MODE for heading_mem_d1v31")


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_d1v31", JOB / "kaggle_d1v31" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    built = JOB / "kaggle_d1v31" / "kernel" / "train_d1v31_kernel.py"
    assert built.is_file() and built.read_text() == B.build() == B.build(), "run kaggle_d1v31/build_kernel.py"
    src = built.read_text()
    compile(src, str(built), "exec")
    for f in ("mirror_tied_model.py", "heading_mem_model.py", "heading_mem_v3_model.py", "heading_mem_v31_model.py", "closed_loop_d1.py", "kaggle_b1/train_b1.py"):
        assert hashlib.sha256((JOB / f).read_bytes()).hexdigest() in src, f
    meta = json.loads((JOB / "kaggle_d1v31" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true"
    print("  kaggle_d1v31 kernel build current and reproducible; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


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
    env = dict(os.environ, D1V31_OUT=str(out), D1V31_TMP=str(out / "tmp"), D1V31_SHARDS="0", D1V31_EPOCHS="1", D1V31_MAX_TRAIN="16",
               D1V31_MAX_HELD="8", D1V31_VMASK="3", D1_TRUNK=str(TRUNK))
    env.pop("B1_OUT", None)
    env.pop("B1_TMP", None)
    runner = out / "run.py"
    runner.write_text(
        "import sys, pickle, runpy, os\n"
        "ns = runpy.run_path(%r, run_name='kernel')\n" % str(JOB / "kaggle_d1v31" / "kernel" / "train_d1v31_kernel.py") +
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
    assert (out / "rc").read_text().strip() == "0" and (out / "head_D1v31.pt").is_file()
    v = json.loads((out / "verdict_D1v31.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "KILL")
    assert res["env"]["tmp"] == str(out / "tmp")
    logtxt = (out / "log.txt").read_text()
    assert "VERDICT" in logtxt and "RAM after tensors()" in logtxt
    print("  built kernel main() end to end on fake shards with the real trunk: rows", res["cache"]["rows"], "status", res["status"],
          "verdict", v["verdict"], "gates", json.dumps(v["gates"]["criteria"]), "wall min", round(res["wall_minutes"], 2))


if __name__ == "__main__":
    tests = [test_mirror_symmetry, test_film_zero_init_equals_no_memory, test_v31_dynamics, test_flatten_memory_only_rows, test_curve_guard_logic, test_training_rows_and_training,
             test_adapter_reset_and_probe_modes, test_kernel_build_is_current, test_built_kernel_runs_main_with_fake_shard]
    only = os.environ.get("D1V31_TESTS", "")
    for t in tests:
        if only and t.__name__ not in only.split(","):
            continue
        t()
        print("OK", t.__name__)
    print("done")
