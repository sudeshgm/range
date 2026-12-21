#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6 (Idea Creator's range_iter/r9_visual_b2_v6_20261220.md): frozen B2 v5 seeing trunk, memory-free.
Synthetic data, no downloads. Checkpoint head_B2v6.pt (format visual_b2-v6, arm B2v6), deployed as ROVER visual_b2.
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
sys.path.insert(0, str(JOB / "kaggle_b2_v6"))
sys.path.insert(0, str(JOB / "kaggle_b2"))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b2_v6 as T  # noqa: E402

SRC = Path("/workspace/gpubot/b2-visual-first-v5/kout/head_B2v5.pt")
PY = sys.executable
torch.manual_seed(0)
torch.set_num_threads(2)


def _labels(n=12, seed=3):
    g = torch.Generator().manual_seed(seed)
    y = torch.zeros(n, 8, 3)
    v = 2.0 + 5.0 * torch.rand(n, generator=g)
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


def _model():
    src = torch.load(SRC, map_location="cpu", weights_only=True)
    m, n = T.make_model(src, "cpu")
    return m.eval(), src


def _rand_plans(n=10, seed=5, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    ds = 1.0 + 2.0 * torch.rand(n, 8, generator=g)
    dpsi = scale * (torch.rand(n, 8, generator=g) - 0.5) * 0.2
    return B2.unicycle_integrate(ds, dpsi)


def test_unicycle_consistent_target():
    y = _labels()
    n = len(y)
    z = torch.zeros(n)
    assert torch.equal(T.unicycle_target(y, z, z), y.float()), "unperturbed rows keep the logged label"
    # straight plan 6 m/s, dlat +2: spec example y_t
    ys = torch.zeros(1, 8, 3)
    ys[0, :, 0] = torch.arange(1, 9) * 3.0
    t5 = T.v5_target(ys, torch.zeros(1), torch.tensor([2.0]))[0]
    assert np.allclose(t5[:, 1].numpy(), [-0.15, -0.52, -1.00, -1.48, -1.85, -2.00, -2.00, -2.00], atol=0.01), t5[:, 1]
    assert float(t5[:, 2].abs().max()) == 0.0
    t6 = T.unicycle_target(ys, torch.zeros(1), torch.tensor([2.0]))[0]
    assert torch.equal(t6[:, :2], t5[:, :2]), "positions identical to v5"
    dp = torch.rad2deg(T.dpsi_of(t6[None]))[0]
    assert float(t6[:3, 2].abs().min()) > math.radians(1.0), "pure dlat gives smooth non-zero early heading"
    assert float(dp.abs().max()) > math.radians(0.5)
    assert abs(float(t6[7, 2])) < 1e-6 and abs(float(t6[6, 2])) < 1e-6, "heading returns to the path heading"
    # implied-y violation ~0 for v6, high for v5 on dlat rows
    dlat_ok = 0
    for dl in (-2.0, -1.0, 1.0, 2.0):
        a5 = T.v5_target(y, z, torch.full((n,), dl))
        a6 = T.unicycle_target(y, z, torch.full((n,), dl))
        assert torch.equal(a5[..., :2], a6[..., :2])
        v6 = ((a6[..., 1] - T.heading_implied_y(a6)).abs() > 0.1).any(1).float().mean()
        v5 = ((a5[..., 1] - T.heading_implied_y(a5)).abs() > 0.1).any(1).float().mean()
        assert float(v6) == 0.0 and float(v5) > 0.5, (dl, float(v5), float(v6))
        dlat_ok += 1
    # exact mirror symmetry for random dyaw / dlat incl. pure dlat and pure dyaw
    g = torch.Generator().manual_seed(9)
    dy = (torch.rand(n, generator=g) - 0.5) * math.radians(20)
    dl = (torch.rand(n, generator=g) - 0.5) * 4
    dy[:3] = 0.0
    dl[3:6] = 0.0
    a = T.unicycle_target(y, dy, dl)
    b = T.unicycle_target(MT.mirror_plan(y), -dy, -dl)
    err = float((b - MT.mirror_plan(a)).abs().max())
    assert err == 0.0 or err < 1e-6, err
    # dyaw rows: report max diff vs v5
    yaw = torch.tensor([math.radians(d) for d in (-10, -5, 5, 10)] * 3)
    c5 = T.v5_target(y, yaw, z)
    c6 = T.unicycle_target(y, yaw, z)
    diff = float(torch.rad2deg((c5[..., 2] - c6[..., 2]).abs()).max())
    print(f"  target ok: unperturbed = logged; dlat +2 headings deg {[round(v, 2) for v in torch.rad2deg(t6[:, 2]).tolist()]}; "
          f"mirror err {err}; dyaw rows max |v5 - v6 heading| {diff:.3f} deg")


def test_full_horizon_consistency_and_smoothness():
    S = _rand_plans(6, 1)
    # identical commands -> zero loss
    L, _, _ = T.full_horizon_consistency_loss({0: S, 1: S, 2: S})
    assert float(L) == 0.0
    # a constant offset inside the margin at each step -> zero; outside -> positive
    Tt = torch.arange(1, 9) / 8.0
    Lp = S.clone(); Lp[..., 1] += 0.5 * Tt - 1e-4
    Rp = S.clone(); Rp[..., 1] -= 0.5 * Tt - 1e-4
    assert float(T.full_horizon_consistency_loss({0: Lp, 1: S, 2: Rp})[0]) < 1e-6
    Lp2 = S.clone(); Lp2[:, 0, 1] += 0.5 / 8 + 0.1  # step-1 deviation beyond the small step-1 margin: seen by L_cons6
    l6, ly, lp = T.full_horizon_consistency_loss({0: Lp2, 1: S, 2: S})
    assert float(ly) > 0 and float(l6) > 0
    # v5 form only looked at step 8: a step-1 y deviation leaves y4 unchanged
    assert float((Lp2[:, 7, 1] - S[:, 7, 1]).abs().max()) == 0.0
    # heading term
    Lh = S.clone(); Lh[..., 2] += math.radians(2.0) * Tt + math.radians(1.0)
    _, _, lp2 = T.full_horizon_consistency_loss({0: Lh, 1: S, 2: S})
    exp = 0.5 * math.radians(1.0)
    assert abs(float(lp2) - exp) < 1e-6, (float(lp2), exp)
    # formula check against manual computation
    g = torch.Generator().manual_seed(4)
    P = {c: _rand_plans(5, 10 + c) for c in (0, 1, 2)}
    ly_m = torch.stack([0.5 * (torch.relu((P[0][:, t, 1] - P[1][:, t, 1]).abs() - 0.5 * (t + 1) / 8)
                               + torch.relu((P[2][:, t, 1] - P[1][:, t, 1]).abs() - 0.5 * (t + 1) / 8)).mean() for t in range(8)]).mean()
    lp_m = torch.stack([0.5 * (torch.relu((P[0][:, t, 2] - P[1][:, t, 2]).abs() - math.radians(2) * (t + 1) / 8)
                               + torch.relu((P[2][:, t, 2] - P[1][:, t, 2]).abs() - math.radians(2) * (t + 1) / 8)).mean() for t in range(8)]).mean()
    l6, ly, lp = T.full_horizon_consistency_loss(P)
    assert abs(float(ly) - float(ly_m)) < 1e-6 and abs(float(lp) - float(lp_m)) < 1e-6
    assert abs(float(l6) - 0.5 * (float(ly) + float(lp))) < 1e-7
    # at t = 8 the y term equals the v5 margin term (mean over samples)
    v5_y8 = 0.5 * (torch.relu((P[0][:, 7, 1] - P[1][:, 7, 1]).abs() - 0.5) + torch.relu((P[2][:, 7, 1] - P[1][:, 7, 1]).abs() - 0.5)).mean()
    y8 = 0.5 * (torch.relu((P[0][:, 7, 1] - P[1][:, 7, 1]).abs() - 0.5 * 8 / 8) + torch.relu((P[2][:, 7, 1] - P[1][:, 7, 1]).abs() - 0.5)).mean()
    assert abs(float(v5_y8) - float(y8)) < 1e-7
    # mirror: swap L/R and mirror plans -> same loss
    Pm = {0: MT.mirror_plan(P[2]), 1: MT.mirror_plan(P[1]), 2: MT.mirror_plan(P[0])}
    assert abs(float(T.full_horizon_consistency_loss(Pm)[0]) - float(l6)) < 1e-6
    # smoothness
    ds = torch.full((2, 8), 2.0)
    const = B2.unicycle_integrate(ds, torch.full((2, 8), math.radians(1.5)))
    assert float(T.smoothness_loss(const)) < 1e-10, "constant curvature -> zero jerk"
    kink = torch.zeros(1, 8); kink[0, 0] = math.radians(-6.0)
    pk = B2.unicycle_integrate(torch.full((1, 8), 2.0), kink)
    d = T.dpsi_of(pk)
    man = torch.stack([((d[0, t] - d[0, t - 1]) / math.radians(1.0)) ** 2 for t in range(1, 8)]).mean()
    assert abs(float(T.smoothness_loss(pk)) - float(man)) < 1e-4
    assert float(T.smoothness_loss(pk)) > 1.0
    assert abs(float(T.smoothness_loss(MT.mirror_plan(pk))) - float(T.smoothness_loss(pk))) < 1e-4
    km = T.kink_metrics(pk)
    assert float(km["kink"][0]) > 4.0
    print(f"  L_cons6 formula, margins, step-1 sensitivity, mirror invariance ok; L_smooth ok (kink plan {float(T.smoothness_loss(pk)):.2f}, "
          f"kink ratio {float(km['kink'][0]):.2f})")


def test_vx_dropout_v6():
    assert (T.VX_ZERO_P, T.VX_JITTER_P, T.VX_KEEP_P) == (0.05, 0.35, 0.60)
    n = 40000
    modes = [T.vx_draw_v6(f, 1, 0)[0] for f in range(n)]
    fr = {m: modes.count(m) / n for m in ("zero", "jitter", "keep")}
    assert abs(fr["zero"] - 0.05) < 0.006 and abs(fr["jitter"] - 0.35) < 0.012 and abs(fr["keep"] - 0.60) < 0.012, fr
    dj = [T.vx_draw_v6(f, 1, 0)[1] for f in range(n) if modes[f] == "jitter"]
    assert min(dj) >= -2.5 and max(dj) <= 1.5
    u = torch.zeros(50, 8); u[:, 4] = torch.linspace(0.0, 6.0, 50)
    u1, _ = T.vx_jitter_v6(u, list(range(50)), 3, 0)
    u2, _ = T.vx_jitter_v6(u, list(range(50)), 3, 0)
    assert torch.equal(u1, u2) and float(u1[:, 4].min()) >= 0.0
    assert torch.equal(MT.mirror_status(u1)[:, 4], u1[:, 4])
    print("  vx draw fractions", {k: round(v, 4) for k, v in fr.items()}, "; deterministic, vx >= 0, mirror-safe")


def test_adapter_loads_v6_and_old_formats_bit_identical(tmp_path=None):
    from adapters.base import make_adapter
    src = torch.load(SRC, map_location="cpu", weights_only=True)
    d = Path(tempfile.mkdtemp())

    def load(ck, name):
        cache = d / name
        (cache / "weights" / "visual_b2").mkdir(parents=True)
        torch.save(ck, cache / "weights" / "visual_b2" / "head.pt")
        ad = make_adapter("visual_b2", cache)
        ad.open()
        return ad

    v6 = dict(src); v6["format"] = "visual_b2-v6"; v6["arm"] = "B2v6"
    ad6 = load(v6, "v6")
    assert ad6.info["format"] == "visual_b2-v6" and ad6.info["arm"] == "B2v6" and ad6.input_zoom == 1.3
    assert ad6.info["mask_accel"] is True and ad6.model.mask_accel is True and isinstance(ad6.model, B2.VisualB2Kinematic)
    ad5 = load(src, "v5")
    assert ad5.info["format"] == "visual_b2-v5" and ad5.input_zoom == 1.3 and ad5.model.mask_accel is True
    g = torch.Generator().manual_seed(2)
    st = torch.rand(1, 3, 256, 1024, generator=g)
    u = torch.tensor([[0.0, 1.0, 0.0, 0.0, 5.0, 0.1, -2.0, 0.3]])
    p6 = ad6.forward({"stitch": st, "status": u})[0]
    p5 = ad5.forward({"stitch": st, "status": u})[0]
    assert torch.equal(p6, p5), "v6 checkpoint with B2 v5 weights gives the B2 v5 plan"
    # wrong arm / zoom refused
    for bad in ({**v6, "arm": "B2v5"}, {**v6, "input_zoom": 1.6}, {k: v for k, v in v6.items() if k != "input_zoom"}):
        try:
            load(bad, "bad" + str(len(os.listdir(d))))
            raise AssertionError(f"accepted {bad.get('arm')} {bad.get('input_zoom')}")
        except RuntimeError:
            pass
    # existing checkpoints bit-identical to the pre-v6 adapter (baseline recorded before the v6 commit)
    base = Path("/workspace/b2v6-work")
    note = "baseline not available"
    if (base / "base_b2v5.npy").is_file():
        import cv2
        FR = Path("/workspace/gpubot/b2v5-film-stage3/mars_lap_full/kout/allframes")
        import re
        steps = sorted({re.search(r"_(step\d+)_cam", p.name).group(1) for p in FR.glob("*_cam_f0.png")})
        plans = []
        for s in steps:
            frames = [{c: cv2.resize(cv2.imread(str(FR / f"visual_b2_mem_openscene_v3_{s}_{c}.png")),
                                     (480 if c == "cam_f0" else 272, 256))[:, :, ::-1].copy() for c in ("cam_l0", "cam_f0", "cam_r0")}]
            for cmd in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]):
                ad5.reset()
                p, _, _ = ad5.step(frames, {"command": cmd, "velocity": [5.0, 0.0], "acceleration": [0.3, -0.2]})
                plans.append(p.trajectory.numpy())
        arr = np.stack(plans)
        diff = float(np.abs(arr - np.load(base / "base_b2v5.npy")).max())
        assert diff == 0.0, diff
        note = f"head_B2v5.pt adapter plans on {len(steps)} lap frames x 3 commands: max abs diff {diff}"
    print("  adapter: visual_b2-v6 loads via the v5 path (zoom 1.30, mask_accel True); bad arm/zoom refused;", note)


def test_stage1_cpu_checks_and_device_assertions():
    m, src = _model()
    e = T.cpu_eval_model(m)
    assert T.module_devices(e) == {torch.device("cpu")}
    g = torch.Generator().manual_seed(7)
    a = torch.randn(16, 324, 384, generator=g).half()
    b = torch.randn(16, 324, 384, generator=g).half()
    u = torch.zeros(16, 8)
    u[torch.arange(16), torch.arange(16) % 3] = 1
    u[:, 4] = 5.0
    u[:, 6] = -1.0
    d = {"a": a, "b": b, "u": u}
    ids = torch.arange(16)
    p = T.predict_cached(e, d, ids)
    pm = T.predict_cached(e, d, ids, flip=True)
    odd = float((pm - MT.mirror_plan(p)).abs().max())
    assert odd == 0.0, odd
    pb = T.predict_cached(e, d, ids, u_set={6: -2.0})
    p0 = T.predict_cached(e, d, ids, u_set={6: 0.0})
    brake = max(float((pb - p).abs().max()), float((pb - p0).abs().max()))
    assert brake == 0.0, brake
    # untrained v6 == B2 v5 head
    with torch.no_grad():
        ref = m.combine(a, b, u)
    assert torch.equal(ref, p)
    # device assertion catches a mismatch
    assert T.assert_same_device("t", e, a.float(), expect="cpu") == "cpu"
    try:
        T.assert_same_device("t", e, torch.zeros(1, device="meta"))
        raise AssertionError("mismatch not caught")
    except AssertionError as ex:
        assert "mixed devices" in str(ex)
    if torch.cuda.is_available():
        try:
            T.assert_same_device("t", e.cuda())
            raise AssertionError("cuda model not caught")
        except AssertionError as ex:
            assert "expected cpu" in str(ex)
        e = e.cpu()
    ks = T.kink_summary(p, min_frames=1)
    # stage 2 guard helper
    guard = T.stage2_kink_guard({"RIGHT": p[:6], "STRAIGHT": p[6:12]})
    assert set(guard) >= {"RIGHT", "STRAIGHT", "pass", "kill_right_gt_4"}
    print(f"  Stage 1 CPU: oddness_fp32 {odd}, braking_immunity {brake}, untrained v6 == B2 v5; device assertions ok; "
          f"kink summary {json.dumps({k: v for k, v in ks.items() if k != 'per_frame_kink'})}; guard pass {guard['pass']}")


V6_KERNEL_SHA256 = "6f5613532fdab09b6ad09fcf13d3fbc0b58989319b14b023d35a4871fecbed34"  # B2 v6 kernel at 36b25d1


def test_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v6", JOB / "kaggle_b2_v6" / "build_kernel.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = JOB / "kaggle_b2_v6" / "kernel" / "train_b2_v6_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/build_kernel.py"
    assert hashlib.sha256(built.read_bytes()).hexdigest() == V6_KERNEL_SHA256, "B2 v6 kernel must stay bit-identical"
    frozen = JOB / "kaggle_b2_v6" / "train_b2_v6_frozen_v6.py"
    orig = subprocess.run(["git", "-C", str(JOB.parent.parent), "show", "36b25d1:gpu_jobs/mars-three/kaggle_b2_v6/train_b2_v6.py"],
                          capture_output=True)
    assert orig.returncode == 0 and frozen.read_bytes() == orig.stdout, "frozen v6 source == train_b2_v6.py at 36b25d1"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((JOB / "kaggle_b2_v6" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["hiddenslave/b2v5-head-private"] and meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true" and meta["code_file"] == "train_b2_v6_kernel.py"
    p, _ = T.find_source_head()
    assert T.sha256_file(p) == T.SOURCE_SHA256
    print("  kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(), "; slug", meta["id"])


def test_protected_files_unchanged():
    repo = JOB.parent.parent
    for f in ("kaggle_b2/train_b2_v5.py", "kaggle_b2v5_mem/train_b2v5_mem.py", "visual_b2_mem_model.py",
              "adapters/visual_b2_mem.py", "visual_b2_model.py", "infer.py", "closed_loop_d1.py", "probe_grid.py", "registry.py"):
        old = subprocess.run(["git", "-C", str(repo), "show", f"37b8230:gpu_jobs/mars-three/{f}"], capture_output=True)
        assert old.returncode == 0 and old.stdout == (JOB / f).read_bytes(), f
    print("  protected files unchanged vs 37b8230")


def test_built_kernel_end_to_end_fake_shards():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not SRC.is_file() or not trunk.is_file():
        print("  SKIP e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(base / "tmp"), B2_TRUNK=str(trunk), V6_EPOCHS="3",
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE"):
        env.pop(k, None)
    kern = str(JOB / "kaggle_b2_v6" / "kernel" / "train_b2_v6_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / "rc").read_text().strip() == "0"
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["source_head"]["sha256"] == T.SOURCE_SHA256
    ck = torch.load(out / "head_B2v6.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["symmetric"] is True
    assert ck["input_zoom"] == 1.3 and ck["mask_accel"] is True and ck["head_type"] == "kinematic_unicycle"
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    assert ck["train"]["target"] == "unicycle_consistent_v6"
    assert ck["source_head"] == {"name": "head_B2v5.pt", "sha256": T.SOURCE_SHA256}
    src = torch.load(SRC, map_location="cpu", weights_only=True)
    assert all(torch.equal(ck["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float()) for k in src["trunk_state_dict"]), \
        "frozen trunk unchanged"
    v = json.loads((out / "verdict_B2v6.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "STAGE1_TIMEOUT") and v["checks"]["oddness_fp32"] == 0.0
    assert v["checks"]["speed_checks"]["braking_immunity"]["max_abs_diff_vs_native_m"] == 0.0
    assert v["checks"]["device"] == "cpu" and "kink_sanity" in v["checks"]
    assert "label_check" in res
    # the saved head loads through the adapter
    from adapters.base import make_adapter
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v6.pt", cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6"
    print(f"  built kernel e2e on fake shards: {res['status']}, train rows {res['train']['train_rows']}, cache rows "
          f"{res['cache']['rows']}, Stage 1 {v['verdict']} (device {v['checks']['device']}), adapter loads head_B2v6.pt")


# ------------------------------------------------------------------------------------------------------ B2 v6.1 ablation
def _load_v61(env_extra):
    """Import train_b2_v6.py fresh in a subprocess-free way with given env (module-level knobs are read at import)."""
    import importlib
    saved = {k: os.environ.get(k) for k in ("V6_TARGET", "V6_VARIANT")}
    for k in saved:
        os.environ.pop(k, None)
    os.environ.update(env_extra)
    try:
        spec = importlib.util.spec_from_file_location("train_b2_v6_probe", JOB / "kaggle_b2_v6" / "train_b2_v6.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return m


def test_v61_target_labels_are_v5_perturbed_labels():
    y = _labels(24, 11)
    g = torch.Generator().manual_seed(12)
    pool = T.PERTURB
    pick = torch.randint(0, len(pool), (len(y),), generator=g)
    dy = torch.tensor([float(pool[i][0]) for i in pick.tolist()])  # PERTURB_V3 dyaw already in radians
    dl = torch.tensor([float(pool[i][1]) for i in pick.tolist()])
    # default (no env) = exact v6
    assert T.TARGET_MODE == "v6" and T.VARIANT == "v6" and not T.ABLATION
    assert T.EPOCHS == int(os.environ.get("V6_EPOCHS", 20))
    assert T.HEAD_NAME == "head_B2v6.pt" and T.TRAIN_TARGET == "unicycle_consistent_v6"
    assert torch.equal(T.training_target(y, dy, dl), T.unicycle_target(y, dy, dl))
    T61 = _load_v61({"V6_TARGET": "v5", "V6_VARIANT": "v6.1"})
    assert T61.TARGET_MODE == "v5" and T61.ABLATION and T61.HEAD_NAME == "head_B2v6_1.pt"
    assert T61.VERDICT_NAME == "verdict_B2v6_1.json" and T61.TRAIN_TARGET == "v5_perturbed_labels_v61"
    lab = T61.training_target(y, dy, dl)
    # bit-for-bit the B2 v5 label: MT.perturb_target on perturbed rows, logged label otherwise
    ref = torch.stack([MT.perturb_target(y[i], T61.T5.DT, float(dy[i]), float(dl[i])) if (float(dy[i]) or float(dl[i])) else y[i]
                       for i in range(len(y))]).float()
    assert torch.equal(lab, ref) and torch.equal(lab, T61.v5_target(y, dy, dl))
    for i in range(len(y)):  # exactly the B2 v5 training label function
        assert torch.equal(lab[i], T61.T5.label_for(y[i].numpy(), float(dy[i]), float(dl[i])).float())
    t6 = T.unicycle_target(y, dy, dl)
    assert torch.equal(lab[..., :2], t6[..., :2]), "v6.1 keeps the v5 / v6 target positions"
    dlat_rows = (dl != 0) & (dy == 0)
    dyaw_rows = dy != 0
    assert dlat_rows.any() and dyaw_rows.any()
    assert not torch.equal(lab[dlat_rows][..., 2], t6[dlat_rows][..., 2]), "dlat rows: v6.1 headings differ from v6 atan2 headings"
    # curved labels keep their path heading under a pure dlat shift in v5; the difference v5 vs v6 is what matters
    assert float((lab[dlat_rows][..., 2] - t6[dlat_rows][..., 2]).abs().max()) > math.radians(0.5)
    # unchanged v6 pieces
    for k in ("W_PAIR", "W_AUX", "W_CONSIST", "W_HINGE", "W_SMOOTH", "VX_ZERO_P", "VX_JITTER_P", "VX_KEEP_P", "ZOOM"):
        assert getattr(T61, k) == getattr(T, k), k
    print(f"  v6.1 labels == perturb_target bit-for-bit; dlat rows {int(dlat_rows.sum())}: max |v5 - v6 heading| "
          f"{float(torch.rad2deg(t6[dlat_rows][..., 2].abs()).max()):.2f} deg")


def test_v61_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v61", JOB / "kaggle_b2_v6" / "kernel_v61" / "build_kernel_v61.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = JOB / "kaggle_b2_v6" / "kernel_v61" / "train_b2_v6_1_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v61/build_kernel_v61.py"
    compile(built.read_text(), str(built), "exec")
    for k, v in (("V6_VARIANT", "v6.1"), ("V6_TARGET", "v5"), ("V6_EPOCHS", "10"), ("V6_SKIP_STAGE1", "1")):
        assert f"_os.environ.setdefault({k!r}, {v!r})" in built.read_text()
    meta = json.loads((JOB / "kaggle_b2_v6" / "kernel_v61" / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-1" and meta["title"] == "b2-visual-v6-1"
    assert meta["code_file"] == "train_b2_v6_1_kernel.py" and meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v5-head-private"]
    print("  v6.1 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


def test_v61_built_kernel_end_to_end_fake_shards():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not SRC.is_file() or not trunk.is_file():
        print("  SKIP v6.1 e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(base / "tmp"), B2_TRUNK=str(trunk), V6_EPOCHS="2",
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_VARIANT", "V6_TARGET", "V6_SKIP_STAGE1"):
        env.pop(k, None)
    kern = str(JOB / "kaggle_b2_v6" / "kernel_v61" / "train_b2_v6_1_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / "rc").read_text().strip() == "0"
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-1" and res["stage1_skipped"] is True and res["train_target"] == "v5_perturbed_labels_v61"
    assert len(res["history"]) == 2, "runs the requested epochs (V6_EPOCHS override of the kernel default 10)"
    assert "Stage 1" not in "".join(l for l in (out / "log.txt").read_text().splitlines() if "timeout" in l)
    assert not (out / "verdict_B2v6.json").exists() and not (out / "head_B2v6.pt").exists()
    ck = torch.load(out / "head_B2v6_1.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["ablation"] == "B2v6.1"
    assert ck["train_target"] == "v5_perturbed_labels_v61" and ck["epochs"] == 2 and ck["train"]["epochs"] == 2
    assert ck["train"]["target"] == "v5_perturbed_labels_v61"
    assert ck["symmetric"] is True and ck["input_zoom"] == 1.3 and ck["mask_accel"] is True
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    src = torch.load(SRC, map_location="cpu", weights_only=True)
    assert all(torch.equal(ck["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float()) for k in src["trunk_state_dict"])
    v = json.loads((out / "verdict_B2v6_1.json").read_text())
    assert v["stage1_skipped"] is True and v["verdict"] == "STAGE1_SKIPPED" and v["head"] == "head_B2v6_1.pt"
    assert v["head_sha256"] == hashlib.sha256((out / "head_B2v6_1.pt").read_bytes()).hexdigest()
    # loads through the unmodified adapter; mirror oddness and braking immunity exact
    from adapters.base import make_adapter
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v6_1.pt", cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.3
    e = T.cpu_eval_model(ad.model)
    assert T.module_devices(e) == {torch.device("cpu")}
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
    assert odd == 0.0 and brake == 0.0, (odd, brake)
    # default kernel epochs: the built kernel sets V6_EPOCHS default 10
    print(f"  v6.1 kernel e2e on fake shards: {res['status']}, {len(res['history'])} epochs, Stage 1 skipped, "
          f"head_B2v6_1.pt format {ck['format']} arm {ck['arm']} ablation {ck['ablation']}; adapter loads it; "
          f"oddness_fp32 {odd}, braking_immunity {brake}")


if __name__ == "__main__":
    for t in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        t()
        print("OK", t.__name__)


# ------------------------------------------------------------------------------------------------------ B2 v6.2 ablation
def _load_v62():
    spec = importlib.util.spec_from_file_location("train_b2_v6_2", JOB / "kaggle_b2_v6" / "kernel_v62" / "train_b2_v6_2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _smear_frac_z130(dl, dyaw=0.0):
    import train_b2_v5 as T5
    import train_b1 as B1
    px = 0
    for cam in B1.CAMS:
        sx, sy = T5.zoom_source_samples(cam, dyaw, dl, 1.30)
        px += int(((sx < 0) | (sx > 479) | (sy < 0) | (sy > 269)).sum())
    return px / (256 * 1024)


def test_v62_defaults_and_perturbation_set():
    V = _load_v62()
    assert V.TARGET_MODE == "v5" and V.ABLATION and V.EPOCHS == int(os.environ.get("V6_EPOCHS", 10))
    assert V.HEAD_NAME == "head_B2v6_2.pt" and V.VERDICT_NAME == "verdict_B2v6_2.json"
    assert V.TRAIN_TARGET == "v5_perturbed_labels_v62" and V.ABLATION_NAME == "B2v6.2"
    assert (V.W_CONSIST, V.CONSIST_MARGIN_Y, V.W_SMOOTH, V.W_AUX, V.W_HINGE, V.VX_ZERO_P) == (1.0, 0.25, 0.1, 0.5, 0.0, 0.05)
    assert abs(V.SIGMA_J - math.radians(1.0)) < 1e-12 and (V.W_PAIR_DLAT, V.W_PAIR_DYAW) == (2.0, 1.0)
    fr = {dl: _smear_frac_z130(dl) for dl in (-3.5, 3.5, -3.0, 3.0)}
    cand35_ok = max(fr[-3.5], fr[3.5]) <= 0.05
    want = (-3.5, -2.0, 2.0, 3.5) if cand35_ok else (-3.0, -2.0, 2.0, 3.0)
    P = V.PERTURB
    assert len(P) == 8
    dl = sorted(p[1] for p in P if p[0] == 0.0)
    dy = sorted(round(math.degrees(p[0]), 6) for p in P if p[1] == 0.0)
    assert len(dl) == 4 and len(dy) == 4 and tuple(dl) == want, (dl, want)
    assert dy == [-10, -5, 5, 10]
    assert all((-a, -b) in [(x, y) for x, y in P] for a, b in P), "mirror-paired"
    assert V.HELD_PERTURB == list(B2.PERTURB_V3), "held-out views keep the v5 set"
    print("  v6.2 Z=1.30 smear: " + ", ".join(f"dlat {k:+.1f} {100 * v:.3f} %" for k, v in fr.items())
          + f" -> PERTURB dlat {dl}; dyaw {dy}")


def test_v62_endpoint_consistency_loss():
    V = _load_v62()
    S = _rand_plans(6, 21)
    same = V.consistency_straight_loss_y8({0: S, 1: S, 2: S})
    assert float(same) == 0.0
    # inside +-0.25 m at y_8 -> zero; deviations at earlier steps only -> zero (endpoint form)
    L = S.clone(); L[:, 7, 1] += 0.25 - 1e-4
    R = S.clone(); R[:, 7, 1] -= 0.25 - 1e-4
    R[:, :7, 1] += 1.0
    assert float(V.consistency_straight_loss_y8({0: L, 1: S, 2: R})) < 1e-6
    L2 = S.clone(); L2[:, 7, 1] += 0.25 + 0.3
    R2 = S.clone(); R2[:, 7, 1] -= 0.25 + 0.1
    l = V.consistency_straight_loss_y8({0: L2, 1: S, 2: R2})
    assert abs(float(l) - 0.5 * (0.3 + 0.1)) < 1e-5, float(l)
    # matches the B2 v5 form with margin 0.25
    import heading_mem_v3_model as V3
    ref = 0.5 * (V3.consistency_hinge(L2[:, 7, 1], S[:, 7, 1], 0.25) + V3.consistency_hinge(R2[:, 7, 1], S[:, 7, 1], 0.25))
    assert abs(float(l) - float(ref)) < 1e-6
    # gradient non-zero on y_8 (L and R), zero on earlier steps
    L3 = L2.clone().requires_grad_(True)
    V.consistency_straight_loss_y8({0: L3, 1: S, 2: R2}).backward()
    g = L3.grad
    assert float(g[:, 7, 1].abs().min()) > 0 and float(g[:, :7].abs().max()) == 0.0
    # mirror invariance
    Pm = {0: MT.mirror_plan(R2), 1: MT.mirror_plan(S), 2: MT.mirror_plan(L2)}
    assert abs(float(V.consistency_straight_loss_y8(Pm)) - float(l)) < 1e-6
    print(f"  v6.2 y8 endpoint consistency: inside margin 0, outside {float(l):.4f} (= v5 form), grad on y_8 only, mirror ok")


def test_v62_pair_loss_row_weights():
    import heading_mem_model as HM
    V = _load_v62()
    pp, po = _rand_plans(8, 31), _rand_plans(8, 32)
    yp, yo = _rand_plans(8, 33), _rand_plans(8, 34)
    rows = V.pairwise_gain_rows(pp, po, yp, yo)
    assert abs(float(rows.mean()) - float(HM.pairwise_gain_loss(pp, po, yp, yo))) < 1e-6
    dlat = torch.tensor([3.0, 0.0, -2.0, 0.0, 2.0, 0.0, -3.0, 0.0])
    got = float(V.weighted_pair_loss(rows, dlat))
    w = torch.where(dlat != 0, torch.full_like(rows, 2.0), torch.full_like(rows, 1.0))
    assert abs(got - float((w * rows).sum() / len(rows))) < 1e-6
    assert abs(float(V.weighted_pair_loss(rows, torch.zeros(8))) - float(rows.mean())) < 1e-6, "all dyaw rows -> weight 1"
    assert abs(float(V.weighted_pair_loss(rows, torch.full((8,), 2.0))) - 2.0 * float(rows.mean())) < 1e-6, "all dlat -> weight 2"
    only_dlat = float(V.weighted_pair_loss(rows[:1], dlat[:1]))
    assert abs(only_dlat - 2.0 * float(rows[0])) < 1e-6
    print(f"  v6.2 L_pair weighted {got:.4f} (unweighted mean {float(rows.mean()):.4f}); dlat rows x2.0, dyaw rows x1.0")


def test_v62_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v62", JOB / "kaggle_b2_v6" / "kernel_v62" / "build_kernel_v62.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = JOB / "kaggle_b2_v6" / "kernel_v62" / "train_b2_v6_2_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v62/build_kernel_v62.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((JOB / "kaggle_b2_v6" / "kernel_v62" / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-2" and meta["code_file"] == "train_b2_v6_2_kernel.py"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v5-head-private"]
    for rel, want in (("kernel/train_b2_v6_kernel.py", V6_KERNEL_SHA256),
                      ("kernel_v61/train_b2_v6_1_kernel.py",
                       "18a281adc1ac6cfa7ab60672aa6d6b07c24bdac9cb10ea8c70b3e1bd7c1481c2")):
        assert hashlib.sha256((JOB / "kaggle_b2_v6" / rel).read_bytes()).hexdigest() == want, rel
    print("  v6.2 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(), "; v6 / v6.1 kernels unchanged")


def test_v62_built_kernel_end_to_end_fake_shards_10_epochs():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not SRC.is_file() or not trunk.is_file():
        print("  SKIP v6.2 e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(base / "tmp"), B2_TRUNK=str(trunk),
               V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_VARIANT", "V6_TARGET", "V6_SKIP_STAGE1", "V6_EPOCHS"):
        env.pop(k, None)
    kern = str(JOB / "kaggle_b2_v6" / "kernel_v62" / "train_b2_v6_2_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / "rc").read_text().strip() == "0"
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-2" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.2"
    assert res["train_target"] == "v5_perturbed_labels_v62" and len(res["history"]) == 10
    assert res["loss_weights"]["consist"] == 1.0 and res["consist_margins"]["y_m"] == 0.25
    assert not (out / "verdict_B2v6.json").exists() and not (out / "head_B2v6_1.pt").exists()
    ck = torch.load(out / "head_B2v6_2.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["ablation"] == "B2v6.2"
    assert ck["train_target"] == "v5_perturbed_labels_v62" and ck["epochs"] == 10 and ck["train"]["epochs"] == 10
    assert ck["train"]["target"] == "v5_perturbed_labels_v62"
    assert sorted(round(p[1], 3) for p in ck["perturbations"] if p[0] == 0.0) == [-3.0, -2.0, 2.0, 3.0]
    assert ck["symmetric"] is True and ck["input_zoom"] == 1.3 and ck["mask_accel"] is True
    src = torch.load(SRC, map_location="cpu", weights_only=True)
    assert all(torch.equal(ck["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float()) for k in src["trunk_state_dict"])
    v = json.loads((out / "verdict_B2v6_2.json").read_text())
    assert v["stage1_skipped"] is True and v["head"] == "head_B2v6_2.pt" and v["ablation"] == "B2v6.2"
    from adapters.base import make_adapter
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v6_2.pt", cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.3
    e = T.cpu_eval_model(ad.model)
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
    assert odd == 0.0 and brake == 0.0, (odd, brake)
    hist = res["history"]
    print(f"  v6.2 kernel e2e on fake shards: {res['status']}, {len(hist)} epochs, Stage 1 skipped, head_B2v6_2.pt format "
          f"{ck['format']} arm {ck['arm']} ablation {ck['ablation']}; adapter loads it; oddness_fp32 {odd}, braking_immunity {brake}; "
          f"train_consist ep1 {hist[0]['train_consist']:.4f} -> ep10 {hist[-1]['train_consist']:.4f}; train_pair ep1 "
          f"{hist[0]['train_pair']:.4f} -> ep10 {hist[-1]['train_pair']:.4f}; consist rows "
          f"{res['train']['consistency_rows_clean_logged_straight']}")



# ------------------------------------------------------------------------------------------------------ B2 v6.3
V62_HEAD = Path("/workspace/gpubot/b2-visual-v6-2/kout/head_B2v6_2.pt")


def _load_v63():
    spec = importlib.util.spec_from_file_location("train_b2_v6_3", JOB / "kaggle_b2_v6" / "kernel_v63" / "train_b2_v6_3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v63_defaults_unfrozen_set_and_optimizer_groups():
    W = _load_v63()
    assert W.TARGET_MODE == "v5" and W.ABLATION and W.EPOCHS == int(os.environ.get("V63_EPOCHS", 6))
    assert W.HEAD_NAME == "head_B2v6_3.pt" and W.VERDICT_NAME == "verdict_B2v6_3.json" and W.KERNEL_NAME == "b2-visual-v6-3"
    assert W.ABLATION_NAME == "B2v6.3" and W.TRAIN_TARGET == "v5_perturbed_labels_v63"
    assert os.environ.get("V6_SKIP_STAGE1") == "1"
    assert (W.W_CONSIST, W.CONSIST_MARGIN_Y, W.W_SMOOTH, W.W_AUX, W.W_HINGE, W.VX_ZERO_P) == (1.0, 0.25, 0.1, 0.5, 0.0, 0.05)
    assert abs(W.SIGMA_J - math.radians(1.0)) < 1e-12 and (W.W_PAIR_DLAT, W.W_PAIR_DYAW) == (1.0, 1.0)
    assert (W.LR_TRUNK, W.WD_TRUNK, W.LR_HEAD, W.WD_HEAD, W.UNFREEZE_K) == (2e-5, 0.05, 1e-4, 0.01, 4)
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-2.0, -1.0, 1.0, 2.0] and len(W.PERTURB) == 8
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-10, -5, 5, 10]
    assert W.HELD_PERTURB == list(B2.PERTURB_V3)
    if not V62_HEAD.is_file():
        print("  SKIP v6.3 model checks (no head_B2v6_2.pt)")
        return
    src = torch.load(V62_HEAD, map_location="cpu", weights_only=True)
    model, n = W.make_model(src, "cpu")
    trunk = model.trunk
    assert len(trunk.vit.blocks) == 12
    got = {nm for nm, p in trunk.named_parameters() if p.requires_grad}
    want = {nm for nm, _ in trunk.named_parameters()
            if nm.startswith("vit.norm.") or any(nm.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))}
    assert got == want and len(got) == 58
    for nm, p in trunk.named_parameters():
        if nm not in want:
            assert not p.requires_grad, nm
    for i in range(8):
        assert all(not p.requires_grad for p in trunk.vit.blocks[i].parameters())
    for pre in ("vit.patch_embed", "vit.pos_embed", "vit.cls_token"):
        assert all(not p.requires_grad for nm, p in trunk.named_parameters() if nm.startswith(pre)), pre
    assert all(p.requires_grad for p in model.head.parameters())
    # warm start equals head_B2v6_2.pt exactly
    assert all(torch.equal(v.float(), src["trunk_state_dict"][k].float()) for k, v in trunk.state_dict().items())
    assert all(torch.equal(v, src["state_dict"][k]) for k, v in model.head.state_dict().items())
    rep = W.unfrozen_report(model)
    assert rep["exact"] and rep["unfrozen_blocks"] == [8, 9, 10, 11] and rep["unfrozen_trunk_params"] == 7101696
    # optimizer groups as built in train(): same construction
    tp, hp = trunk.unfrozen_parameters(), list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": tp, "lr": W.LR_TRUNK, "weight_decay": W.WD_TRUNK},
                             {"params": hp, "lr": W.LR_HEAD, "weight_decay": W.WD_HEAD}])
    assert [(g["lr"], g["weight_decay"]) for g in opt.param_groups] == [(2e-5, 0.05), (1e-4, 0.01)]
    assert {id(p) for p in opt.param_groups[0]["params"]} == {id(p) for nm, p in trunk.named_parameters() if nm in want}
    import inspect
    tsrc = inspect.getsource(W.train)
    assert '{"params": trunk_params, "lr": LR_TRUNK, "weight_decay": WD_TRUNK}' in tsrc
    assert '{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}' in tsrc
    print(f"  v6.3 defaults: epochs {W.EPOCHS}, dlat +-2/+-1, pair 1.0/1.0; unfrozen exactly blocks 8-11 + norm "
          f"({rep['unfrozen_trunk_tensors']} tensors, {rep['unfrozen_trunk_params']} params), {rep['frozen_trunk_tensors']} trunk "
          f"tensors frozen; groups (2e-5, 0.05) trunk / (1e-4, 0.01) head")


def test_v63_appearance_randomization_shared_across_pairs():
    import train_b2_v5 as T5
    W = _load_v63()
    # same draw as B2 v5 frame_augs
    for fid in (0, 3, 17):
        for ep in (1, 2):
            assert W.frame_aug(fid, ep, 0) == T5.frame_augs([fid], ep, 0)[0]
    # find frames / epochs with non-identity and with directional parts
    augs = {(f, e): W.frame_aug(f, e, 0) for f in range(40) for e in (1, 2)}
    non_id = [k for k, a in augs.items() if not a.get("identity")]
    assert len(non_id) > 10
    assert any(augs[k].get("erase_on") or augs[k].get("illum_on") or augs[k].get("noise_on") for k in non_id)
    # deterministic: repeated call identical (clean view, perturbation, partner computed in another micro-batch -> same A)
    assert all(W.frame_aug(f, e, 0) == augs[(f, e)] for (f, e) in augs)
    g = torch.Generator().manual_seed(5)
    clean = torch.rand(2, 256, 1024, 3, generator=g) * 255.0
    pert = torch.rand(2, 256, 1024, 3, generator=g) * 255.0
    sts_c = [clean[i].numpy() for i in range(2)]
    sts_p = [pert[i].numpy() for i in range(2)]
    keys = non_id[:2]
    aa = [augs[k] for k in keys]
    xc, fc = W.trunk_inputs(sts_c, aa, "cpu")
    xp, fp = W.trunk_inputs(sts_p, aa, "cpu")
    # mirror branch = flip of the augmented S branch (F(A(S)) = A(F(S)))
    assert torch.equal(fc, torch.flip(xc, dims=[-1])) and torch.equal(fp, torch.flip(xp, dims=[-1]))
    # the same A is applied to the clean and the perturbed view: re-applying A by hand matches
    for i in range(2):
        ref = MT.stitch_to_trunk_input(B2.apply_aug(T5.to_tensor01([sts_p[i]]), aa[i]))
        assert torch.allclose(xp[i], ref[0], atol=0, rtol=0)
        refc = MT.stitch_to_trunk_input(B2.apply_aug(T5.to_tensor01([sts_c[i]]), aa[i]))
        assert torch.equal(xc[i], refc[0])
    # augmentation actually changes the input for non-identity draws
    x0, _ = W.trunk_inputs(sts_c, None, "cpu")
    assert not torch.equal(x0, xc)
    # identity draws leave the view unchanged
    idk = [k for k, a in augs.items() if a.get("identity")][:1]
    if idk:
        xi, _ = W.trunk_inputs(sts_c[:1], [augs[idk[0]]], "cpu")
        assert torch.equal(xi, x0[:1])
    print(f"  v6.3 appearance randomization: B2 v5 draws ({len(non_id)}/80 non-identity), deterministic per (frame, epoch), same A "
          f"on clean + perturbed views, mirror branch = flip(A(S))")


def test_v63_curvature_gain_metric():
    W = _load_v63()
    y = _labels(12, 9)
    kg = W.kink_metrics(y)["kap4"]
    p = y.clone()
    # scale headings by 2 -> kap4 doubles where arc unchanged (arc depends on positions only)
    p[..., 2] = 2.0 * y[..., 2]
    r = W.curvature_gain(p, y)
    use = kg.abs() >= 0.10
    assert r["n"] == int(use.sum()) and r["rows"] == 12
    if r["n"]:
        assert abs(r["median_abs_kap4_pred_over_gt"] - 2.0) < 1e-4, r
    # guard: rows with |kap4_gt| < 0.10 excluded
    y2 = y.clone(); y2[:6, :, 2] = 0.0; y2[:6, :, 1] = 0.0
    r2 = W.curvature_gain(p, y2)
    assert r2["n"] == int((W.kink_metrics(y2)["kap4"].abs() >= 0.10).sum()) and r2["n"] < 12
    print(f"  v6.3 curvature gain: heading x2 -> median ratio {r['median_abs_kap4_pred_over_gt']}, n {r['n']}; guard keeps n "
          f"{r2['n']} of 12")


def test_v63_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v63", JOB / "kaggle_b2_v6" / "kernel_v63" / "build_kernel_v63.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = JOB / "kaggle_b2_v6" / "kernel_v63" / "train_b2_v6_3_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v63/build_kernel_v63.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((JOB / "kaggle_b2_v6" / "kernel_v63" / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-3" and meta["code_file"] == "train_b2_v6_3_kernel.py"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v62-head-private"]
    for rel, want in (("kernel/train_b2_v6_kernel.py", "6f5613532fdab09b6ad09fcf13d3fbc0b58989319b14b023d35a4871fecbed34"),
                      ("kernel_v61/train_b2_v6_1_kernel.py", "18a281adc1ac6cfa7ab60672aa6d6b07c24bdac9cb10ea8c70b3e1bd7c1481c2"),
                      ("kernel_v62/train_b2_v6_2_kernel.py", "fb8cf645ca2490f632ce2327e783a20294833d9cfdf5fb6f5da03723181931ec"),
                      ("kernel_v62/train_b2_v6_2.py", "890361ee200276f95cc909417817b3f443c5b9df0c71cb11567c1fd515e74c3b"),
                      ("../adapters/visual_b2.py", "8eceff01365c8379687e803cfc4f2085e3b9da99db65e06ad6b7bbc3cf2c71d6")):
        assert hashlib.sha256((JOB / "kaggle_b2_v6" / rel).read_bytes()).hexdigest() == want, rel
    print("  v6.3 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(),
          "; v6 / v6.1 / v6.2 kernels and adapters/visual_b2.py unchanged")


def test_v63_built_kernel_end_to_end_fake_shards_2_epochs():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not V62_HEAD.is_file() or not trunk.is_file():
        print("  SKIP v6.3 e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(base / "tmp"), B2_TRUNK=str(trunk),
               V63_EPOCHS="2", V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_VARIANT", "V6_TARGET", "V6_SKIP_STAGE1", "V6_EPOCHS"):
        env.pop(k, None)
    kern = str(JOB / "kaggle_b2_v6" / "kernel_v63" / "train_b2_v6_3_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / "rc").read_text().strip() == "0"
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-3" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.3"
    assert len(res["history"]) == 2 and res["source_head"]["sha256"] == W_SHA
    assert res["trunk_unfrozen"]["exact"] is True
    assert res["trunk_change"]["frozen_tensors_changed"] == 0 and res["trunk_change"]["changed_tensors"] > 0
    assert "curvature gain: median(|kap4_pred| / |kap4_gt|)" in (out / "log.txt").read_text()
    assert len(res["held_curvature_gain_by_epoch"]) == 2 and all("n" in h for h in res["held_curvature_gain_by_epoch"])
    assert all("curvature_gain" in h["held_report"] for h in res["history"])
    ck = torch.load(out / "head_B2v6_3.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["ablation"] == "B2v6.3"
    assert ck["symmetric"] is True and ck["input_zoom"] == 1.3 and ck["mask_accel"] is True
    assert sorted(round(p[1], 3) for p in ck["perturbations"] if p[0] == 0.0) == [-2.0, -1.0, 1.0, 2.0]
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    src = torch.load(V62_HEAD, map_location="cpu", weights_only=True)
    changed = [k for k in src["trunk_state_dict"]
               if not torch.equal(ck["trunk_state_dict"][k].float(), src["trunk_state_dict"][k].float())]
    assert changed and all(k.startswith("vit.norm.") or any(k.startswith(f"vit.blocks.{i}.") for i in (8, 9, 10, 11))
                           for k in changed), "only blocks 8-11 + norm change"
    from adapters.base import make_adapter
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v6_3.pt", cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.3
    lt = ad.model.trunk.state_dict()
    assert all(torch.equal(lt[k].float().cpu(), ck["trunk_state_dict"][k].float()) for k in ck["trunk_state_dict"])
    assert any(not torch.equal(lt[k].float().cpu(), src["trunk_state_dict"][k].float()) for k in changed), \
        "adapter must load the UPDATED trunk"
    e = T.cpu_eval_model(ad.model)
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
    assert odd == 0.0 and brake == 0.0, (odd, brake)
    print(f"  v6.3 kernel e2e on fake shards: rc 0, {len(res['history'])} epochs, trunk changed tensors {len(changed)} (frozen "
          f"changed 0); adapter loads head_B2v6_3.pt with the updated trunk; oddness_fp32 {odd}, braking_immunity {brake}")


W_SHA = "07a2b1300150ad1ec58a36bba8c3c35edfe35bab0d8979d33951d64f1b8b5ed1"


# ------------------------------------------------------------------------------------------------------ B2 v6.4
V63_HEAD = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
V63_SHA = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"


def _load_v64():
    spec = importlib.util.spec_from_file_location("train_b2_v6_4", JOB / "kaggle_b2_v6" / "kernel_v64" / "train_b2_v6_4.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_v64_defaults():
    W = _load_v64()
    assert W.TARGET_MODE == "v5" and W.ABLATION
    assert W.EPOCHS == int(os.environ.get("V64_EPOCHS", os.environ.get("V6_EPOCHS", 10)))
    assert W.HEAD_NAME == "head_B2v6_4.pt" and W.VERDICT_NAME == "verdict_B2v6_4.json" and W.KERNEL_NAME == "b2-visual-v6-4"
    assert W.ABLATION_NAME == "B2v6.4" and W.TRAIN_TARGET == "v5_perturbed_labels_v64"
    assert os.environ.get("V6_SKIP_STAGE1") == "1"
    assert (W.W_CONSIST, W.CONSIST_MARGIN_Y, W.W_SMOOTH, W.W_AUX, W.W_HINGE, W.VX_ZERO_P) == (1.0, 0.25, 0.05, 0.5, 0.0, 0.05)
    assert W.W_CURV == 0.5
    assert abs(W.SIGMA_J - math.radians(1.0)) < 1e-12 and (W.W_PAIR_DLAT, W.W_PAIR_DYAW) == (1.0, 1.0)
    assert (W.LR_HEAD, W.WD_HEAD) == (3e-4, 0.01) and W.ZOOM == 1.30
    assert sorted(round(p[1], 3) for p in W.PERTURB if p[0] == 0.0) == [-2.0, -1.0, 1.0, 2.0] and len(W.PERTURB) == 8
    assert sorted(round(math.degrees(p[0]), 6) for p in W.PERTURB if p[1] == 0.0) == [-10, -5, 5, 10]
    assert W.HELD_PERTURB == list(B2.PERTURB_V3)
    assert W.SOURCE_SHA256 == V63_SHA
    _, tried = None, None
    import inspect
    fsrc = inspect.getsource(W.find_source_head)
    assert "V64_TRUNK_CKPT" in fsrc and "/kaggle/input/datasets/hiddenslave/b2v63-head-private/head_B2v6_3.pt" in fsrc
    print(f"  v6.4 defaults: epochs {W.EPOCHS}, W_SMOOTH {W.W_SMOOTH}, W_CURV {W.W_CURV}, dlat +-2/+-1, pair 1.0/1.0, "
          f"head init seed {W.HEAD_INIT_SEED}, source head_B2v6_3.pt")


def test_v64_curvature_loss_deg_per_m_and_mirror_invariance():
    W = _load_v64()
    # analytic: constant-radius arc, psi_8 = 0.2 rad over arc 20 m -> kap4 = degrees(0.2) / 20
    n = 10
    p = torch.zeros(n, 8, 3)
    for t in range(8):
        p[:, t, 0] = 2.5 * (t + 1)
    p[:, 7, 2] = 0.2
    k = W.kap4_deg_per_m(p)
    arc = B2.plan_step_lengths(p).sum(1)
    assert torch.allclose(k, torch.rad2deg(p[:, 7, 2]) / arc, atol=1e-6)
    assert abs(float(k[0]) - math.degrees(0.2) / float(arc[0])) < 1e-5
    assert torch.allclose(k, W.kink_metrics(p)["kap4"], atol=1e-6)  # same definition as the kink metrics
    g = torch.Generator().manual_seed(11)
    y = torch.randn(n, 8, 3, generator=g)
    y[..., 0] = torch.cumsum(torch.rand(n, 8, generator=g) + 0.5, 1)
    y[..., 2] *= 0.3
    pp = y + 0.05 * torch.randn(n, 8, 3, generator=g)
    clean = torch.tensor([True, False] * (n // 2))
    lc = W.curvature_match_loss(pp, y, clean)
    ref = (W.kap4_deg_per_m(pp[clean]) - torch.rad2deg(y[clean][:, 7, 2]) / B2.plan_step_lengths(y[clean]).sum(1)).abs().mean()
    assert torch.allclose(lc, ref, atol=1e-6)
    # in deg/m, not rad/m: the rad/m version would be 57.3x smaller
    ref_rad = (pp[clean][:, 7, 2] / B2.plan_step_lengths(pp[clean]).sum(1)
               - y[clean][:, 7, 2] / B2.plan_step_lengths(y[clean]).sum(1)).abs().mean()
    assert abs(float(lc) / float(ref_rad) - math.degrees(1.0)) < 1e-3
    lm = W.curvature_match_loss(MT.mirror_plan(pp), MT.mirror_plan(y), clean)
    assert torch.equal(lm, lc) or abs(float(lm) - float(lc)) < 1e-6, (float(lm), float(lc))
    km = W.kap4_deg_per_m(MT.mirror_plan(pp))
    assert torch.allclose(km, -W.kap4_deg_per_m(pp), atol=1e-6)
    assert float(W.curvature_match_loss(pp, y, torch.zeros(n, dtype=torch.bool))) == 0.0
    # gradient flows to the plan
    pp2 = pp.clone().requires_grad_(True)
    W.curvature_match_loss(pp2, y, clean).backward()
    assert pp2.grad is not None and float(pp2.grad.abs().sum()) > 0
    print(f"  v6.4 L_curv: {float(lc):.5f} deg/m (rad/m form {float(ref_rad):.5f}, ratio {float(lc) / float(ref_rad):.4f}); "
          f"mirrored {float(lm):.5f}; analytic kap4 {float(k[0]):.5f} deg/m")


def test_v64_held_out_gain_units_deg_per_m():
    W = _load_v64()
    W3 = _load_v63()
    y = _labels(12, 9)
    p = y.clone()
    p[..., 2] = 0.5 * y[..., 2]
    r = W.curvature_gain(p, y, thr=0.0)
    r3 = W3.curvature_gain(p, y, thr=0.0)
    assert r["n"] == 12
    assert abs(r["median_abs_kap4_pred_over_gt"] - r3["median_abs_kap4_pred_over_gt"]) < 1e-9
    assert abs(r["deg_over_rad_check_pred"] - math.degrees(1.0)) < 1e-3
    assert abs(r["deg_over_rad_check_gt"] - math.degrees(1.0)) < 1e-3
    assert abs(r["median_abs_psi8_pred_deg"] - math.degrees(r["median_abs_psi8_pred_rad"])) < 1e-5
    assert abs(r["median_abs_psi8_gt_deg"] - math.degrees(r["median_abs_psi8_gt_rad"])) < 1e-5
    assert r["units"] == "kap4_pred and kap4_gt in deg/m"
    print(f"  v6.4 held-out gain: ratio {r['median_abs_kap4_pred_over_gt']:.4f} (v6.3 code {r3['median_abs_kap4_pred_over_gt']:.4f}), "
          f"median |kap4_pred| {r['median_abs_kap4_pred_deg_per_m']:.4f} deg/m, |kap4_gt| {r['median_abs_kap4_gt_deg_per_m']:.4f} "
          f"deg/m, deg/rad check {r['deg_over_rad_check_pred']:.4f}/{r['deg_over_rad_check_gt']:.4f}")


def test_v64_fresh_head_init_and_frozen_trunk():
    if not V63_HEAD.is_file():
        print("  SKIP v6.4 model checks (no head_B2v6_3.pt)")
        return
    W = _load_v64()
    src = torch.load(V63_HEAD, map_location="cpu", weights_only=True)
    model, n = W.make_model(src, "cpu")
    assert not any(p.requires_grad for p in model.trunk.parameters())
    assert all(torch.equal(v.float(), src["trunk_state_dict"][k].float()) for k, v in model.trunk.state_dict().items())
    torch.manual_seed(W.HEAD_INIT_SEED)
    fresh = B2.KinematicHead().state_dict()
    hs = model.head.state_dict()
    assert all(torch.equal(hs[k], fresh[k]) for k in hs), "head must be the fresh random init of HEAD_INIT_SEED"
    assert all(not torch.equal(hs[k], src["state_dict"][k]) for k in hs), "head must not be copied from head_B2v6_3.pt"
    assert all(p.requires_grad for p in model.head.parameters())
    rep = W.head_init_report(model, src)
    assert rep["head_tensors_differing_from_source_head"] == 46 and rep["trunk_equals_source_trunk_at_init"]
    assert rep["trunk_frozen"] and n == 46
    model2, _ = W.make_model(src, "cpu")
    assert all(torch.equal(model2.head.state_dict()[k], hs[k]) for k in hs), "deterministic init"
    print(f"  v6.4 init: trunk = head_B2v6_3.pt trunk (frozen, 174 tensors), head fresh random seed {W.HEAD_INIT_SEED} "
          f"(46/46 tensors differ from the v6.3 head), deterministic")


def test_v64_kernel_build_current_and_metadata():
    spec = importlib.util.spec_from_file_location("bk_v64", JOB / "kaggle_b2_v6" / "kernel_v64" / "build_kernel_v64.py")
    Bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Bk)
    built = JOB / "kaggle_b2_v6" / "kernel_v64" / "train_b2_v6_4_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build(), "run kaggle_b2_v6/kernel_v64/build_kernel_v64.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((JOB / "kaggle_b2_v6" / "kernel_v64" / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-4" and meta["code_file"] == "train_b2_v6_4_kernel.py"
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["dataset_sources"] == ["hiddenslave/b2v63-head-private"]
    for rel, want in (("kernel/train_b2_v6_kernel.py", "6f5613532fdab09b6ad09fcf13d3fbc0b58989319b14b023d35a4871fecbed34"),
                      ("kernel_v61/train_b2_v6_1_kernel.py", "18a281adc1ac6cfa7ab60672aa6d6b07c24bdac9cb10ea8c70b3e1bd7c1481c2"),
                      ("kernel_v62/train_b2_v6_2_kernel.py", "fb8cf645ca2490f632ce2327e783a20294833d9cfdf5fb6f5da03723181931ec"),
                      ("kernel_v62/train_b2_v6_2.py", "890361ee200276f95cc909417817b3f443c5b9df0c71cb11567c1fd515e74c3b"),
                      ("../adapters/visual_b2.py", "8eceff01365c8379687e803cfc4f2085e3b9da99db65e06ad6b7bbc3cf2c71d6")):
        assert hashlib.sha256((JOB / "kaggle_b2_v6" / rel).read_bytes()).hexdigest() == want, rel
    print("  v6.4 kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(),
          "; v6 / v6.1 / v6.2 kernels and adapters/visual_b2.py unchanged")


def test_v64_built_kernel_end_to_end_fake_shards_2_epochs():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not V63_HEAD.is_file() or not trunk.is_file():
        print("  SKIP v6.4 e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v64_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V6_OUT=str(out), V6_TMP=str(base / "tmp"), B2_TRUNK=str(trunk),
               V64_EPOCHS="2", V6_MICRO="2", V6_ACCUM="1", CUDA_VISIBLE_DEVICES="")
    for k in ("B2_TMP", "B2_OUT", "B2_FAKE", "V6_VARIANT", "V6_TARGET", "V6_SKIP_STAGE1", "V6_EPOCHS", "V64_TRUNK_CKPT"):
        env.pop(k, None)
    kern = str(JOB / "kaggle_b2_v6" / "kernel_v64" / "train_b2_v6_4_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out / "rc").read_text().strip() == "0"
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["kernel"] == "b2-visual-v6-4" and res["stage1_skipped"] is True and res["ablation"] == "B2v6.4"
    assert len(res["history"]) == 2 and res["source_head"]["sha256"] == V63_SHA
    assert res["loss_weights"]["smooth"] == 0.05 and res["loss_weights"]["curv"] == 0.5
    assert all("train_curv" in h and h["w_smooth"] == 0.05 for h in res["history"])
    assert res["head_init"]["head_init"] == "fresh_random" and res["head_init"]["head_tensors_differing_from_source_head"] == 46
    assert res["trunk_check"]["saved_trunk_bit_identical_to_source"] is True
    assert res["head_change"]["head_tensors_changed_vs_fresh_init"] == 46
    assert len(res["held_curvature_gain_by_epoch"]) == 2
    logtxt = (out / "log.txt").read_text()
    assert "curvature gain: median(|kap4_pred| / |kap4_gt|)" in logtxt and "deg/m, median |kap4_gt| =" in logtxt
    ck = torch.load(out / "head_B2v6_4.pt", weights_only=True)
    assert ck["format"] == "visual_b2-v6" and ck["arm"] == "B2v6" and ck["ablation"] == "B2v6.4"
    assert ck["symmetric"] is True and ck["input_zoom"] == 1.3 and ck["mask_accel"] is True
    assert ck["head_type"] == "kinematic_unicycle" and ck["head_init"]["init"] == "fresh_random"
    assert sorted(round(p[1], 3) for p in ck["perturbations"] if p[0] == 0.0) == [-2.0, -1.0, 1.0, 2.0]
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    src = torch.load(V63_HEAD, map_location="cpu", weights_only=True)
    assert all(ck["trunk_state_dict"][k].dtype == src["trunk_state_dict"][k].dtype
               and torch.equal(ck["trunk_state_dict"][k], src["trunk_state_dict"][k]) for k in src["trunk_state_dict"])
    W = _load_v64()
    torch.manual_seed(W.HEAD_INIT_SEED)
    h0 = B2.KinematicHead().state_dict()
    assert all(not torch.equal(ck["state_dict"][k], h0[k]) for k in h0), "head trained away from its fresh init"
    assert all(not torch.equal(ck["state_dict"][k], src["state_dict"][k]) for k in h0)
    from adapters.base import make_adapter
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(out / "head_B2v6_4.pt", cache / "weights" / "visual_b2" / "head.pt")
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6" and ad.input_zoom == 1.3
    lt = ad.model.trunk.state_dict()
    assert all(torch.equal(lt[k].float().cpu(), src["trunk_state_dict"][k].float()) for k in src["trunk_state_dict"])
    e = T.cpu_eval_model(ad.model)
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
    assert odd == 0.0 and brake == 0.0, (odd, brake)
    print(f"  v6.4 kernel e2e on fake shards: rc 0, {len(res['history'])} epochs, trunk bit-identical to head_B2v6_3.pt, head "
          f"fresh-init then trained (46/46 changed); adapter loads head_B2v6_4.pt; oddness_fp32 {odd}, braking_immunity {brake}")
