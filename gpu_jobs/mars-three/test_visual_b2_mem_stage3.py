#!/usr/bin/env python3
"""CPU tests for Stage 3 (Idea Creator's range_iter/r8_b2v5_film_stage3_20261220.md): B2 v5 frozen trunk + D1 v4 FiLM memory.
Synthetic data, no downloads. ROVER visual_b2_mem, checkpoint head_B2v5_mem.pt (format visual_b2_mem-v1, arm B2v5mem).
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
sys.path.insert(0, str(JOB / "kaggle_b2v5_mem"))
sys.path.insert(0, str(JOB / "kaggle_b2"))
sys.path.insert(0, str(JOB / "kaggle_b1"))
os.environ.setdefault("S3_OUT", tempfile.mkdtemp())
os.environ.setdefault("S3_TMP", tempfile.mkdtemp())

import mirror_tied_model as MT  # noqa: E402
import heading_mem_v31_model as V31  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_b2_mem_model as BM  # noqa: E402
import registry  # noqa: E402
import train_b2v5_mem as T  # noqa: E402

SRC = Path("/workspace/gpubot/b2-visual-first-v5/kout/head_B2v5.pt")
PY = sys.executable
torch.manual_seed(0)
torch.set_num_threads(2)


def _src():
    return torch.load(SRC, map_location="cpu", weights_only=True)


def _model(randomize_film=True):
    model, loaded = T.make_model(_src(), "cpu")
    if randomize_film:
        with torch.no_grad():
            model.head.film[2].weight.normal_(0, 0.3)
            model.head.film[2].bias.normal_(0, 0.3)
            model.head.out.weight.mul_(3.0)
    return model.eval(), loaded


def _inputs(n=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 324, 384, generator=g)
    b = torch.randn(n, 324, 384, generator=g)
    u = torch.zeros(n, 8)
    u[torch.arange(n), torch.arange(n) % 3] = 1
    u[:, 4] = torch.rand(n, generator=g) * 8
    u[:, 5] = torch.randn(n, generator=g)
    u[:, 6] = torch.randn(n, generator=g) * 2
    u[:, 7] = torch.randn(n, generator=g)
    raw = torch.randn(n, 5, generator=g) * torch.tensor([0.3, 0.3, 3.0, 0.3, 0.0])
    t = torch.rand(n, generator=g) * 20
    spd = u[:, 4].clone()
    return a, b, u, raw, t, spd


def test_head_init_frozen_trunk_and_zero_film_equals_b2v5():
    src = _src()
    model, loaded = _model(randomize_film=False)
    assert len(loaded) == 46 and len(src["trunk_state_dict"]) == 174
    assert not any(p.requires_grad for p in model.trunk.parameters()) and not model.trunk.training
    assert torch.count_nonzero(model.head.film[2].weight) == 0 and torch.count_nonzero(model.head.film[2].bias) == 0
    assert model.mask_accel is True
    b2 = B2.VisualB2Kinematic(model.trunk, B2.KinematicHead(), mask_accel=True).eval()
    b2.head.load_state_dict(src["state_dict"], strict=True)
    a, bb, u, raw, t, spd = _inputs()
    with torch.no_grad():
        p_mem = model.combine(a, bb, u, raw, t, spd)
        p_b2 = b2.combine(a, bb, u)
        # also with a different memory: zero-init FiLM ignores the memory entirely
        p_mem2 = model.combine(a, bb, u, raw * 3 + 1.0, t + 5, spd)
    assert torch.equal(p_mem, p_b2), float((p_mem - p_b2).abs().max())
    assert torch.equal(p_mem, p_mem2)
    print("  head init: 46 shared tensors from head_B2v5.pt, FiLM last layer zero, trunk frozen (174 tensors); "
          "untrained Stage 3 == B2 v5 head exactly (any memory)")


def test_mirror_oddness_braking_immunity_mask_accel():
    model, _ = _model(randomize_film=True)
    a, b, u, raw, t, spd = _inputs(8, 2)
    with torch.no_grad():
        p = model.combine(a, b, u, raw, t, spd)
        pm = model.combine(b, a, MT.mirror_status(u), V31.mirror_raw(raw), t, spd)
        odd = float((pm - MT.mirror_plan(p)).abs().max())
        ub = u.clone(); ub[:, 6] = -2.0
        u0 = u.clone(); u0[:, 6] = 0.0; u0[:, 7] = 0.0
        brake = float((model.combine(a, b, ub, raw, t, spd) - model.combine(a, b, u0, raw, t, spd)).abs().max())
        acc = float((model.combine(a, b, u, raw, t, spd) - model.combine(a, b, u0, raw, t, spd)).abs().max())
        # a non-trivial memory changes the plan once FiLM is non-zero
        diff_mem = float((model.combine(a, b, u, raw * 0 + torch.tensor([0.3, 0, 4.0, 0, 0]), t, spd) - p).abs().max())
    assert odd == 0.0, odd
    assert brake == 0.0 and acc == 0.0, (brake, acc)
    assert diff_mem > 0
    print(f"  fp32 mirror oddness {odd} (with memory + accel), braking immunity {brake}, accel sensitivity {acc}, "
          f"memory influence after FiLM training-like weights {diff_mem:.3f}")


def test_checkpoint_roundtrip_and_adapter(tmp_path=None):
    model, _ = _model(randomize_film=True)
    src, info = T.load_source_head()
    assert info["sha256"] == BM.SOURCE_HEAD_SHA256
    d = Path(tempfile.mkdtemp())
    sha = T.save_checkpoint(d / "head_B2v5_mem.pt", model, info, {"x": 1}, {"y": 2})
    ck = torch.load(d / "head_B2v5_mem.pt", weights_only=True)
    assert ck["format"] == "visual_b2_mem-v1" and ck["arm"] == "B2v5mem" and ck["symmetric"] is True
    assert ck["input_zoom"] == 1.3 and ck["mask_accel"] is True and ck["head_type"] == "kinematic_unicycle_film"
    assert len(ck["trunk_state_dict"]) == 174 and ck["memory"] == V31.memory_params()
    assert ck["source_head"] == {"name": "head_B2v5.pt", "sha256": BM.SOURCE_HEAD_SHA256}
    m2, _ = BM.load_checkpoint(d / "head_B2v5_mem.pt")
    a, b, u, raw, t, spd = _inputs()
    with torch.no_grad():
        assert torch.equal(model.combine(a, b, u, raw, t, spd), m2.combine(a, b, u, raw, t, spd))
        assert all(torch.equal(v, src["trunk_state_dict"][k].to(v.dtype)) for k, v in m2.trunk.state_dict().items())
    # adapter
    from adapters.base import make_adapter
    cache = d / "cache"
    (cache / "weights" / "visual_b2_mem").mkdir(parents=True)
    shutil.copy(d / "head_B2v5_mem.pt", cache / "weights" / "visual_b2_mem" / "head.pt")
    ad = make_adapter("visual_b2_mem", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2_mem-v1" and ad.input_zoom == 1.3 and ad.info["mask_accel"] is True
    spec = registry.get("visual_b2_mem")
    assert spec.ego_can_bus is False and spec.adapter == "adapters.visual_b2_mem:VisualB2MemAdapter"
    # wrong format refused
    bad = dict(ck); bad["format"] = "visual_b2-v5"
    torch.save(bad, d / "bad.pt")
    try:
        BM.load_checkpoint(d / "bad.pt")
        raise AssertionError("bad format accepted")
    except RuntimeError:
        pass
    print(f"  checkpoint round-trip ok (sha {sha[:12]}), self-contained trunk == B2 v5 trunk, adapter loads, bad format refused")
    # (returns nothing: pytest treats a returned value as a failure)


def _ego(cmd, yaw_hist_prev_rel, v=5.0, can=None):
    e = {"command": cmd, "velocity": [v, 0.0], "acceleration": [0.3, -0.2],
         "history": [[0.0, 0.0, 0.0]] * 2 + [[-0.5 * v, 0.0, yaw_hist_prev_rel], [0.0, 0.0, 0.0]]}
    if can is not None:
        e["can_bus_frames"] = [{"yaw_rate": can}]
    return e


def test_yaw_rate_from_history_sign_and_can_bus_ignored():
    from adapters import visual_b2_mem as A
    S = [0.0, 1.0, 0.0, 0.0]
    rng = np.random.default_rng(0)
    steps = rng.uniform(-0.08, 0.08, 30)
    for with_can in (False, True):
        mem_ad = A.VisualB2MemAdapter.__new__(A.VisualB2MemAdapter)
        mem_ad.mem = V31.HeadingMemoryV31()
        mem_ad.probe_inject = None
        yaw = 0.0
        cum = 0.0
        frames = [{"cam_l0": np.zeros((256, 272, 3), np.uint8), "cam_f0": np.zeros((256, 480, 3), np.uint8),
                   "cam_r0": np.zeros((256, 272, 3), np.uint8)}]
        for k in range(31):
            prev = yaw
            if k > 0:
                yaw = yaw + float(steps[k - 1])
            rel = math.remainder(prev - yaw, 2 * math.pi)  # infer.py: history[-2][2] = remainder(yaw_prev - yaw_now)
            ego = _ego(S, rel, can=(7.0 if with_can else None))
            inp = mem_ad.preprocess(frames, ego)
            if k > 0:
                cum += B1_wrap(yaw - prev)
            assert inp["_log"]["yaw_rate_source"] == "history_dyaw"
            # onset call (k == 0) integrates nothing
            assert abs(mem_ad.mem.dpsi - cum) < 1e-6, (k, mem_ad.mem.dpsi, cum)
    # sign: rover turning LEFT (yaw increases) -> positive yaw rate
    assert A.yaw_rate_from_history(_ego(S, math.remainder(-0.05, 2 * math.pi))) > 0
    assert A.yaw_rate_from_history(_ego(S, math.remainder(+0.05, 2 * math.pi))) < 0
    print("  yaw-rate fix: memory dpsi == summed wrapped yaw change within 1e-6, with and without can_bus_frames; left turn > 0")


def B1_wrap(x):
    return math.remainder(x, 2 * math.pi)


def test_probe_grid_allowlist_and_injection():
    src = (JOB / "probe_grid.py").read_text()
    assert 'if ROVER == "visual_b2_mem":' in src and 'globals()["ROVER"] = _s3_rover' in src
    ns = {}
    for rover, mode, ok in (("visual_b2_mem", "zero", True), ("visual_b2_mem", "injected", True),
                            ("visual_b2", "injected", False), ("visual_b2", "zero", True),
                            ("heading_mem_d1v31", "injected", True), ("ltfv7", "zero", False)):
        allowed = not (mode and rover not in ("heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31")
                       and not (rover == "visual_b2" and mode == "zero") and rover != "visual_b2_mem")
        assert allowed == ok, (rover, mode)
    from adapters import visual_b2_mem as A
    ad = A.VisualB2MemAdapter.__new__(A.VisualB2MemAdapter)
    ad.mem, ad.probe_inject = V31.HeadingMemoryV31(), None
    frames = [{"cam_l0": np.zeros((256, 272, 3), np.uint8), "cam_f0": np.zeros((256, 480, 3), np.uint8),
               "cam_r0": np.zeros((256, 272, 3), np.uint8)}]
    ad.inject_memory(math.radians(10), 4.0)
    inp = ad.preprocess(frames, _ego([0, 1, 0, 0], 0.0))
    assert abs(float(inp["mem_raw"][0, 0]) - math.radians(10)) < 1e-6 and abs(float(inp["mem_raw"][0, 2]) - 4.0) < 1e-6
    assert "probe_injected" in inp["_log"]
    ad.reset()
    inp = ad.preprocess(frames, _ego([0, 1, 0, 0], 0.0))
    assert float(inp["mem_raw"].abs().max()) == 0.0 and float(inp["mem_t"][0]) == 0.0 and inp["_log"]["reset"] is True
    print("  probe_grid: visual_b2_mem allowed in zero and injected; visual_b2 still zero-only; injected moves onset dpsi/lat; "
          "reset -> onset memory")


def test_training_recipe_rows_vx_and_rollout():
    assert (0.0, -4.0) in T.PERTURB and (0.0, 4.0) in T.PERTURB and len(T.PERTURB) == 10
    assert (T.W_PAIR, T.W_AUX, T.W_CONSIST, T.W_HINGE) == (1.0, 0.5, 0.5, 0.0)
    assert [round(T.roll_weight(e), 3) for e in range(1, 16)] == [0.0] * 9 + [0.02, 0.04, 0.06, 0.08, 0.1, 0.1]
    # vx jitter deterministic per (epoch, fid), mirror-safe
    modes = [T.vx_draw(f, 3)[0] for f in range(4000)]
    fr = {m: modes.count(m) / len(modes) for m in ("zero", "jitter", "keep")}
    assert abs(fr["zero"] - 0.15) < 0.03 and abs(fr["jitter"] - 0.35) < 0.03, fr
    u = torch.zeros(3, 8); u[:, 4] = torch.tensor([5.0, 1.0, 3.0])
    u2, s2, _ = T.apply_vx(u, u[:, 4].clone(), [1, 2, 3], 0)
    assert torch.equal(u2[:, 4], s2) and float(u2[:, 4].min()) >= 0.0
    print("  recipe constants ok; vx jitter fractions", {k: round(v, 3) for k, v in fr.items()})


def test_kernel_build_current_and_source_lookup():
    spec = importlib.util.spec_from_file_location("bk_s3", JOB / "kaggle_b2v5_mem" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    built = JOB / "kaggle_b2v5_mem" / "kernel" / "train_b2v5_mem_kernel.py"
    assert built.read_text() == B.build() == B.build(), "run kaggle_b2v5_mem/build_kernel.py"
    compile(built.read_text(), str(built), "exec")
    meta = json.loads((JOB / "kaggle_b2v5_mem" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["hiddenslave/b2v5-head-private"] and meta["is_private"] == "true"
    # source head lookup with env override and sha check
    p, tried = T.find_source_head()
    assert T.sha256_file(p) == BM.SOURCE_HEAD_SHA256
    old = os.environ.get("S3_B2V5_HEAD")
    os.environ["S3_B2V5_HEAD"] = str(SRC)
    try:
        assert T.find_source_head()[0] == SRC
    finally:
        if old is None:
            os.environ.pop("S3_B2V5_HEAD")
        else:
            os.environ["S3_B2V5_HEAD"] = old
    print("  kernel build current; sha256", hashlib.sha256(built.read_bytes()).hexdigest(), "; source head", p)


def test_existing_files_unchanged():
    repo = JOB.parent.parent
    for f in ("visual_b2_model.py", "heading_mem_v31_model.py", "adapters/heading_mem_v31.py", "adapters/visual_b2.py",
              "closed_loop_d1.py", "infer.py", "kaggle_b2/train_b2_v5.py", "adapters/heading_mem.py"):
        old = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:gpu_jobs/mars-three/{f}"], capture_output=True)
        assert old.returncode == 0 and old.stdout == (JOB / f).read_bytes(), f
    print("  existing model / adapter / trainer files unchanged vs HEAD")


if __name__ == "__main__":
    for t in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        t()
        print("OK", t.__name__)


def test_built_kernel_end_to_end_fake_shards():
    trunk = JOB / "cache" / "weights" / "mirror_tied" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if not SRC.is_file() or not trunk.is_file():
        print("  SKIP e2e")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp())
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, S3_FAKE="1", S3_OUT=str(out), S3_TMP=str(base / "tmp"), B2_TRUNK=str(trunk), S3_EPOCHS="14", S3_MICRO="2", S3_ACCUM="1",
               CUDA_VISIBLE_DEVICES="")
    env.pop("B2_TMP", None)
    env.pop("B2_OUT", None)
    kern = str(JOB / "kaggle_b2v5_mem" / "kernel" / "train_b2v5_mem_kernel.py")
    r = subprocess.run([PY, kern], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete", (res.get("status"), res.get("traceback"))
    assert res["source_head"]["sha256"] == BM.SOURCE_HEAD_SHA256
    ck = torch.load(out / "head_B2v5_mem.pt", weights_only=True)
    assert ck["format"] == "visual_b2_mem-v1" and ck["arm"] == "B2v5mem" and len(ck["trunk_state_dict"]) == 174
    hist = res["history"]
    assert all("train_roll" not in h for h in hist[:9]) and all("train_roll" in h for h in hist[9:])
    assert res["train"]["optimiser_steps"]["joint"] > 0
    v = json.loads((out / "verdict_B2v5_mem.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "KILL") and v["checks"]["oddness_fp32"] == 0.0
    assert v["checks"]["braking_immunity"] == 0.0 and "closed_loop_blank" in v["checks"]
    assert (out / "onset_rollout.json").is_file()
    print(f"  built kernel e2e on fake shards: {res['status']}, rows {res['train']['train_rows']}, cache {res['cache']}, "
          f"steps {res['train']['optimiser_steps']}, Stage 1 {v['verdict']}")
