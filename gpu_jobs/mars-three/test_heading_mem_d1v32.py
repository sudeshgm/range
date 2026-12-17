#!/usr/bin/env python3
"""CPU tests for D1 v3.2 (kaggle_d1v32, closed_loop_d1 post-onset gate). Synthetic data, no downloads, no Kaggle.

  deployed v3.1 model / adapter unchanged (files identical to git HEAD~ for heading_mem_v31_model.py, adapters/heading_mem_v31.py)
  training lateral memory: lat = 0 on unperturbed rows, lat = dlat on perturbed and memory-only rows; dpsi, ref, ref_lat unchanged
  differentiable rollout loss: gradients reach FiLM and the decoder; cached decoder K/V = plain combine; mirror balance
  post-onset lateral response gate: pass / fail / KILL logic, and v3 / v3.1 gates unchanged without the opt-in
  the kaggle_d1v32 kernel build is current; the built kernel runs main() on fake shards (real trunk)
"""
from __future__ import annotations

import hashlib
import importlib.util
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
sys.path.insert(0, str(JOB / "kaggle_d1v32"))
os.environ["D1V32_OUT"] = tempfile.mkdtemp()
os.environ["D1V32_TMP"] = tempfile.mkdtemp()

import closed_loop_d1 as CL  # noqa: E402
import heading_mem_v31_model as V31  # noqa: E402
import mirror_tied_model as MT  # noqa: E402
import train_d1v32 as T  # noqa: E402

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


def test_deployed_v31_unchanged():
    repo = JOB.parent.parent
    for f in ("gpu_jobs/mars-three/heading_mem_v31_model.py", "gpu_jobs/mars-three/adapters/heading_mem_v31.py",
              "gpu_jobs/mars-three/kaggle_d1v31/train_d1v31.py"):
        old = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{f}"], capture_output=True)
        if old.returncode == 0:
            assert old.stdout == (repo / f).read_bytes(), f
    print("  deployed heading_mem_v31_model.py, adapters/heading_mem_v31.py and kaggle_d1v31/train_d1v31.py unchanged vs HEAD")


def test_training_lateral():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(12, 5, generator=g)
    raw[:, 4] = 0
    dlat = torch.tensor([0.0, 0.0, 1.0, -2.0, 4.0, -4.0, 2.0, -1.0, 0.0, 3.0, -3.0, 0.0])
    out = T.training_lateral_v32(raw, dlat)
    assert torch.equal(out[:, 2], dlat)
    for c in (0, 1, 3, 4):
        assert torch.equal(out[:, c], raw[:, c])
    # mirror: lat = dlat is odd when dlat flips
    mo = T.training_lateral_v32(V31.mirror_raw(raw), -dlat)
    assert torch.allclose(mo, V31.mirror_raw(out))
    print("  training lateral: lat <- dlat (0 on unperturbed rows), dpsi / ref / ref_lat unchanged, mirror-odd")


def test_rollout_loss_gradients_and_mirror():
    head = _head()
    model = V31.HeadingMemV31Tied(None, head, symmetric=True)
    g = torch.Generator().manual_seed(1)
    B = 16
    a = torch.randn(B, 324, 384, generator=g) * 0.5
    b = torch.randn(B, 324, 384, generator=g) * 0.5
    rb = T.sample_rollout_batch(B, g, "cpu")
    H = B // 2
    # mirror balance: second half mirrors the first (starts, commands), views swapped accordingly
    assert torch.equal(rb["dyaw"][H:], -rb["dyaw"][:H]) and torch.equal(rb["dlat"][H:], -rb["dlat"][:H])
    assert torch.equal(rb["s"][H:], -rb["s"][:H]) and torch.equal(rb["mirror_view"][H:], ~rb["mirror_view"][:H])
    model.eval()
    l = T.rollout_loss(model, a, b, rb, training=False)
    l2 = T.rollout_loss(model, a, b, rb, training=False, use_cache=False)
    assert abs(float(l.detach()) - float(l2.detach())) < 1e-4, (float(l), float(l2))
    head.zero_grad()
    l.backward()
    gf = sum(float(p.grad.norm()) for n, p in head.named_parameters() if n.startswith("film") and p.grad is not None)
    gd = sum(float(p.grad.norm()) for n, p in head.named_parameters() if n.startswith("dec") and p.grad is not None)
    assert gf > 0 and gd > 0, (gf, gd)
    # mirror equivariance of the loss: mirror every start / command and swap the view -> same loss (tied model)
    rb_m = dict(rb)
    rb_m["dyaw"], rb_m["dlat"], rb_m["s"] = -rb["dyaw"], -rb["dlat"], -rb["s"]
    rb_m["mirror_view"] = ~rb["mirror_view"]
    with torch.no_grad():
        lm = T.rollout_loss(model, a, b, rb_m, training=False)
    assert abs(float(lm) - float(l)) < 1e-4, (float(l), float(lm))
    # straight-only batch: a perfectly tracking model would give ~0; loss finite and non-negative
    assert math.isfinite(float(l)) and float(l) >= 0
    print(f"  rollout loss {float(l):.4f} (cached K/V = plain: {float(l2):.4f}); grad norms FiLM {gf:.3g}, decoder {gd:.3g}; "
          f"mirrored batch loss {float(lm):.4f} (mirror-balanced)")


def test_post_onset_gate_logic():
    def post(vals_b, vals_m=()):
        allv = list(vals_b) + list(vals_m)
        return {"pass": all(x >= 0.2 for x in allv), "kill_negative": any(x < 0 for x in allv), "min_response": min(allv)}
    base = {"verdict": "GO", "criteria": {"6_mirror_le_1e-3": True}, "kill": {"mirror_gt_1e-2": False}}
    g = CL.apply_post_onset_gate(base, post([0.5, 0.3, 0.25]))
    assert g["verdict"] == "GO" and g["criteria"]["9_post_onset_lateral_response_ge_0.2"]
    g = CL.apply_post_onset_gate(base, post([0.5, 0.1, 0.25]))
    assert g["verdict"] == "NO-GO"
    g = CL.apply_post_onset_gate(base, post([0.5, -0.52, 0.25]))
    assert g["verdict"] == "KILL" and g["kill"]["post_onset_lateral_response_negative"]
    g = CL.apply_post_onset_gate({**base, "verdict": "KILL"}, post([0.5, 0.3]))
    assert g["verdict"] == "KILL"
    g = CL.apply_post_onset_gate(base, post([0.5, 0.3], [0.4, -0.1]))
    assert g["verdict"] == "KILL"
    assert base["verdict"] == "GO" and "9_post_onset_lateral_response_ge_0.2" not in base["criteria"]
    # the unchanged gate function does not know the new criterion
    import inspect
    assert "post_onset" not in inspect.getsource(CL.gates)
    assert CL.POST_ONSET_T == (5.0, 10.0, 20.0) and CL.POST_ONSET_V == (3.0, 6.0) and CL.POST_ONSET_MIN == 0.2
    print("  post-onset gate: >= 0.2 everywhere -> unchanged verdict; 0..0.2 -> NO-GO if GO; any negative -> KILL; gates() untouched")


def test_kernel_build_is_current():
    spec = importlib.util.spec_from_file_location("build_kernel_d1v32", JOB / "kaggle_d1v32" / "build_kernel.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    built = JOB / "kaggle_d1v32" / "kernel" / "train_d1v32_kernel.py"
    assert built.is_file() and built.read_text() == B.build() == B.build(), "run kaggle_d1v32/build_kernel.py"
    src = built.read_text()
    compile(src, str(built), "exec")
    for f in ("mirror_tied_model.py", "heading_mem_model.py", "heading_mem_v3_model.py", "heading_mem_v31_model.py",
              "closed_loop_d1.py", "kaggle_b1/train_b1.py"):
        assert hashlib.sha256((JOB / f).read_bytes()).hexdigest() in src, f
    meta = json.loads((JOB / "kaggle_d1v32" / "kernel" / "kernel-metadata.json").read_text())
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true" and meta["is_private"] == "true"
    print("  kaggle_d1v32 kernel build current and reproducible; sha256", hashlib.sha256(built.read_bytes()).hexdigest())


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
    # 6 epochs so the rollout loss (from epoch 5) runs
    env = dict(os.environ, D1V32_OUT=str(out), D1V32_TMP=str(out / "tmp"), D1V32_SHARDS="0", D1V32_EPOCHS="6", D1V32_MAX_TRAIN="16",
               D1V32_MAX_HELD="8", D1V32_VMASK="3", D1_TRUNK=str(TRUNK))
    env.pop("B1_OUT", None)
    env.pop("B1_TMP", None)
    runner = out / "run.py"
    runner.write_text(
        "import sys, pickle, runpy, os\n"
        "ns = runpy.run_path(%r, run_name='kernel')\n" % str(JOB / "kaggle_d1v32" / "kernel" / "train_d1v32_kernel.py") +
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
    assert (out / "rc").read_text().strip() == "0" and (out / "head_D1v32.pt").is_file()
    ck = torch.load(out / "head_D1v32.pt", weights_only=True)
    assert ck["format"] == "heading_mem_d1v31-v1", ck["format"]
    v = json.loads((out / "verdict_D1v32.json").read_text())
    assert v["verdict"] in ("GO", "NO-GO", "KILL") and "9_post_onset_lateral_response_ge_0.2" in v["gates"]["criteria"]
    hist = next(iter(res["arms"].values()))["history"]
    assert "train_roll" not in hist[3] and "train_roll" in hist[4], [sorted(h) for h in hist]
    logtxt = (out / "log.txt").read_text()
    assert "VERDICT" in logtxt and "RAM after tensors()" in logtxt
    print("  built kernel main() end to end on fake shards with the real trunk: rows", res["cache"]["rows"], "status", res["status"],
          "verdict", v["verdict"], "post-onset", json.dumps(v["post_onset_lateral"])[:300], "wall min", round(res["wall_minutes"], 2))


if __name__ == "__main__":
    tests = [test_deployed_v31_unchanged, test_training_lateral, test_rollout_loss_gradients_and_mirror, test_post_onset_gate_logic,
             test_kernel_build_is_current, test_built_kernel_runs_main_with_fake_shard]
    only = os.environ.get("D1V32_TESTS", "")
    for t in tests:
        if only and t.__name__ not in only.split(","):
            continue
        t()
        print("OK", t.__name__)
    print("done")
