#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.11 (Idea Creator r17_visual_b2_v6_11_20261228.md).
Recovery dyaw target and full-horizon pair loss on the v6.6 recipe.
Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_11.py
"""
from __future__ import annotations

import ast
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

import torch

JOB = Path(__file__).resolve().parent
for _p in (JOB, JOB / "adapters", JOB / "kaggle_b2_v6", JOB / "kaggle_b2", JOB / "kaggle_b1"):
    sys.path.insert(0, str(_p))
os.environ.setdefault("V6_OUT", tempfile.mkdtemp())
os.environ.setdefault("V6_TMP", tempfile.mkdtemp())

PY = sys.executable
V611 = JOB / "kaggle_b2_v6" / "kernel_v611"
SRC66 = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
PROTO = Path("/workspace/idea_creator/research/range_iter/audit_v611/recovery_v611.py")
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_recovery_target_matches_prototype():
    T = _load(V611 / "train_v611.py", "train_v611_t")
    R = _load(PROTO, "recovery_proto")
    assert T.TRAIN_SEED == 611 and T.T_REC == 2.0
    assert T.TRAIN_TARGET == "recovery_unicycle_v611"
    assert T.ZOOM == 1.30 and T.DEPLOY_ZOOM == 1.00
    assert T.SOURCE_SHA256 == "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
    y = torch.tensor([[2.5 * i, 0, 0] for i in range(1, 9)], dtype=torch.float32)[None]
    for deg in (-10.0, -5.0, 5.0, 10.0):
        dy = torch.tensor([math.radians(deg)])
        dl = torch.zeros(1)
        a = T.recovery_target(y, dy, dl)
        b = R.recovery_target(y, dy, dl)
        assert torch.equal(a, b), deg
    clean = T.recovery_target(y, torch.zeros(1), torch.zeros(1))
    assert torch.equal(clean, y)
    z = torch.zeros_like(y)
    rt = T.recovery_target(y, torch.tensor([math.radians(-10.0)]), torch.zeros(1))
    assert abs(float(T.pair_profile_rows(z, z, rt, y)) - 0.869) < 0.002
    print("  recovery target matches prototype; clean rows unchanged; pair scale matches 0.869")


def test_kernel_build_and_metadata():
    Bk = _load(V611 / "build_kernel_v611.py", "bk_v611")
    built = V611 / "train_v611_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build()
    compile(built.read_text(), str(built), "exec")
    for f in ("train_v611.py", "cpu_precheck_v611.py", "gates_v611.py", "kink_post_v611.py", "build_kernel_v611.py"):
        ast.parse((V611 / f).read_text())
    meta = json.loads((V611 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-11"
    assert meta["dataset_sources"] == ["hiddenslave/b2v66-head-private"]
    assert meta["code_file"] == "train_v611_kernel.py"
    repo = JOB.parent.parent
    r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "gpu_jobs/mars-three/adapters/visual_b2.py"])
    assert r.returncode == 0, "adapters/visual_b2.py changed"
    print("  kernel rebuild identical; metadata", meta["id"], meta["dataset_sources"])


def test_adapter_accepts_b2v611_zoom_1():
    if not SRC66.is_file():
        print("  SKIP adapter")
        return
    from adapters.base import make_adapter
    src = torch.load(SRC66, map_location="cpu", weights_only=True)
    ck = dict(src)
    ck["ablation"] = "B2v6.11"
    ck["variant"] = "v6.11"
    ck["input_zoom"] = 1.0
    base = Path(tempfile.mkdtemp(prefix="b2v611_ad_"))
    hp = base / "head.pt"
    torch.save(ck, hp)
    cache = base / "cache"
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(hp, cache / "weights" / "visual_b2" / "head.pt")
    os.environ.pop("VISUAL_B2_HEAD", None)
    ad = make_adapter("visual_b2", cache)
    ad.open()
    assert ad.info["format"] == "visual_b2-v6" and ad.info["arm"] == "B2v6"
    assert abs(float(ad.input_zoom) - 1.0) < 1e-9
    assert type(ad.model).__name__ == "VisualB2Kinematic"
    print("  adapter loads ablation B2v6.11 at input_zoom 1.00 as", type(ad.model).__name__)


def test_precheck_reference_lookahead():
    heads = {
        "v67": (Path("/workspace/gpubot/b2-v6-7/head_B2v6_7.pt"), 2.3247),
        "v68": (Path("/workspace/gpubot/b2-v6-8/head_B2v6_8.pt"), 2.0053),
        "v69": (Path("/workspace/gpubot/b2-v6-9/train/kout/head_B2v6_9.pt"), 2.4842),
    }
    outdir = Path("/workspace/gpubot/b2-v6-11/refs")
    outdir.mkdir(parents=True, exist_ok=True)
    for name, (hp, want) in heads.items():
        if not hp.is_file():
            print("  SKIP", name)
            continue
        out = outdir / f"precheck_{name}.json"
        subprocess.run([PY, str(V611 / "cpu_precheck_v611.py"), "--head", str(hp), "--out", str(out)],
                       capture_output=True, text=True, timeout=1800)
        d = json.loads(out.read_text())
        got = round(float(d["lookahead"]["median_abs_lookahead_k_over_road"]), 4)
        assert got == want, (name, got, want)
    d = json.loads((outdir / "precheck_v67.json").read_text())
    ev = d["renders_eval"]
    g = d["yaw_restoration_guard"]
    assert round(ev["median_abs_kap2s_over_road"], 4) == 1.3257
    assert round(ev["lat_slope"], 4) == -0.0805
    assert abs(ev["median_plan_x4_v4"] - 21.871309280395508) < 1e-6
    assert g["restoring_sign"] == "6/6"
    assert round(g["median_dy4_per_deg"], 4) == 0.2223
    assert round(g["median_dh1_per_deg"], 4) == 0.4240
    print("  lookahead references 2.3247 / 2.0053 / 2.4842 and v6.7 gate metrics reproduced")


def test_smoke_cpu():
    if not SRC66.is_file():
        print("  SKIP smoke")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v611_sm_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V611_OUT=str(out), V6_TMP=str(base / "tmp"), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V611_EPOCHS="1", V611_WARM_START_HEAD=str(SRC66))
    for k in ("V611_RESUME", "V611_RESUME_CKPT", "V611_STOP_AFTER_EPOCH", "V6_OUT"):
        env.pop(k, None)
    r = subprocess.run([PY, str(V611 / "train_v611_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete"
    assert res["train_target"] == "recovery_unicycle_v611"
    assert res["input_zoom"] == 1.0 and res["train_zoom"] == 1.3
    assert res["warm_start"]["sha256"] == "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
    assert res["label_check"]["recovery_target"]["clean_rows_unchanged"] is True
    assert abs(res["label_check"]["recovery_target"]["heading_per_deg_1s"] - 0.5) < 1e-5
    hr = res["history"][0]["held_report"]
    assert hr.get("held_recovery_n", 0) > 0
    ef = torch.load(out / "head_B2v6_11.pt", map_location="cpu", weights_only=True)
    assert ef["ablation"] == "B2v6.11" and ef["input_zoom"] == 1.0 and ef["train_zoom"] == 1.3
    assert ef["train_target"] == "recovery_unicycle_v611" and "speed_retime" not in ef
    print("  smoke complete; recovery 1 s heading/deg", res["label_check"]["recovery_target"]["heading_per_deg_1s"],
          "held recovery", hr.get("held_recovery_heading_per_deg_1s"))


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print("ok", len(tests))
