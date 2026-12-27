#!/usr/bin/env python3
"""CPU tests for Visual-Only B2 v6.10 (Idea Creator r16_visual_b2_v6_10_20261228.md):
frozen v6.6 head plus learned path-preserving speed retime at Z 1.00.
Run: /workspace/rcb25-b2-data/bench-venv/bin/python test_visual_b2_v6_10.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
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
V610 = JOB / "kaggle_b2_v6" / "kernel_v610"
SRC66 = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
SRC66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"
MODEL_SHA = "dedfe731d733691b799d8b36b7ad1cf54dac3692ef0e7389b40656766c532d7a"
torch.set_num_threads(2)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_speed_model_matches_prototype_and_base_model_untouched():
    proto = Path("/workspace/idea_creator/research/range_iter/audit_v610/visual_b2_speed_model.py")
    assert (JOB / "visual_b2_speed_model.py").read_bytes() == proto.read_bytes()
    assert _sha(JOB / "visual_b2_model.py") == MODEL_SHA
    import visual_b2_speed_model as SM
    assert SM.SPEED_RETIME == "path_retime_v1"
    h = SM.SpeedKinematicHead()
    assert torch.count_nonzero(h.speed.weight) == 0 and torch.count_nonzero(h.speed.bias) == 0
    assert sum(p.numel() for p in h.speed.parameters()) == 258
    print("  speed module matches prototype; visual_b2_model.py unchanged; speed readout zero-init, 258 params")


def test_fwd_gradients_only_speed():
    if not SRC66.is_file():
        print("  SKIP gradients: head_B2v6_6.pt missing")
        return
    import visual_b2_model as B2
    T = _load(V610 / "train_v610.py", "train_v610_grad")
    src = torch.load(SRC66, map_location="cpu", weights_only=True)
    model, n = T.make_model(src, "cpu")
    assert n == 46
    torch.manual_seed(0)
    a = torch.randn(4, 324, 384)
    b = torch.randn(4, 324, 384)
    u = torch.zeros(4, 8)
    u[:, 1] = 1
    u[:, 4] = 4.0
    p = T.fwd(model, a, b, u, "cpu")
    assert p.shape == (4, 8, 3) and p.requires_grad
    y = (p.detach() * 0.9)
    loss = (B2.plan_step_lengths(p) - B2.plan_step_lengths(y)).abs().mean()
    loss.backward()
    nz = sorted(nm for nm, q in model.named_parameters() if q.grad is not None and float(q.grad.abs().sum()) > 0)
    assert nz == ["head.speed.bias", "head.speed.weight"], nz
    trainable = sorted(nm for nm, q in model.named_parameters() if q.requires_grad)
    assert trainable == ["head.speed.bias", "head.speed.weight"], trainable
    assert model.head.training is False
    print("  fwd plan requires grad; nonzero grads only", nz)


def _adapter(path, cache):
    from adapters.base import make_adapter
    shutil.rmtree(cache, ignore_errors=True)
    (cache / "weights" / "visual_b2").mkdir(parents=True)
    shutil.copy(path, cache / "weights" / "visual_b2" / "head.pt")
    os.environ.pop("VISUAL_B2_HEAD", None)
    ad = make_adapter("visual_b2", cache)
    ad.open()
    return ad


def test_adapter_opt_in_and_absent_key():
    if not SRC66.is_file():
        print("  SKIP adapter: head_B2v6_6.pt missing")
        return
    import visual_b2_speed_model as SM
    import visual_b2_model as B2
    base = Path(tempfile.mkdtemp(prefix="b2v610_ad_"))
    src = torch.load(SRC66, map_location="cpu", weights_only=True)
    ad0 = _adapter(SRC66, base / "c0")
    assert type(ad0.model).__name__ == "VisualB2Kinematic"
    assert "speed_retime" not in ad0.info
    assert abs(float(ad0.input_zoom) - 1.30) < 1e-9

    ck = dict(src)
    ck["state_dict"] = dict(src["state_dict"])
    ck["state_dict"]["speed.weight"] = torch.zeros(1, 257)
    ck["state_dict"]["speed.bias"] = torch.zeros(1)
    ck["input_zoom"] = 1.0
    ck["ablation"] = "B2v6.10"
    ck["speed_retime"] = "path_retime_v1"
    good = base / "good.pt"
    torch.save(ck, good)
    ad = _adapter(good, base / "c1")
    assert isinstance(ad.model, SM.VisualB2Speed)
    assert ad.info["speed_retime"] == "path_retime_v1"
    assert abs(float(ad.input_zoom) - 1.0) < 1e-9

    bad = dict(ck)
    bad["speed_retime"] = "other"
    bp = base / "bad.pt"
    torch.save(bad, bp)
    try:
        _adapter(bp, base / "c2")
    except RuntimeError as e:
        assert "speed_retime" in str(e)
    else:
        raise AssertionError("unknown speed_retime accepted")

    zoom = dict(ck)
    zoom["input_zoom"] = 1.30
    zp = base / "zoom.pt"
    torch.save(zoom, zp)
    try:
        _adapter(zp, base / "c3")
    except RuntimeError as e:
        assert "speed_retime" in str(e) or "input_zoom" in str(e)
    else:
        raise AssertionError("speed_retime at zoom 1.30 accepted")
    print("  adapter: absent key stays VisualB2Kinematic at zoom 1.30; path_retime_v1 loads VisualB2Speed; other value and zoom 1.30 raise")


def test_kernel_build_reproducible_and_metadata():
    Bk = _load(V610 / "build_kernel_v610.py", "bk_v610")
    built = V610 / "train_v610_kernel.py"
    assert built.read_text() == Bk.build() == Bk.build()
    compile(built.read_text(), str(built), "exec")
    for f in ("train_v610.py", "cpu_precheck_v610.py", "gates_v610.py", "kink_post_v610.py", "build_kernel_v610.py"):
        ast.parse((V610 / f).read_text())
    meta = json.loads((V610 / "kernel-metadata.json").read_text())
    assert meta["id"] == "KAGGLE_USER/b2-visual-v6-10" and meta["code_file"] == "train_v610_kernel.py"
    assert meta["dataset_sources"] == ["hiddenslave/b2v66-head-private"]
    text = built.read_text()
    assert "visual_b2_speed_model" in text and "path_retime_v1" in text
    print("  kernel rebuild identical; metadata", meta["id"], meta["dataset_sources"])


def test_gates_reproduce_v67_stage2_references():
    src = Path("/workspace/gpubot/b2-v6-7/stage2-probe/a1")
    if not (src / "out" / "raw_plans.jsonl").is_file():
        print("  SKIP gates: v6.7 Stage 2 plans missing")
        return
    d = Path(tempfile.mkdtemp(prefix="b2v610_g_"))
    shutil.copy(src / "out" / "full_memzero.json", d / "full_memzero.json")
    shutil.copy(src / "out" / "raw_plans.jsonl", d / "raw_plans.jsonl")
    kink = src / "post" / "kink_guard_B2v6_7_post.json"
    pre = d / "pre.json"
    pre.write_text('{"verdict": "PASS"}\n')
    r = subprocess.run([PY, str(V610 / "gates_v610.py"), str(d), str(kink), str(pre)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    g = json.loads((d / "gates_b2v610_stage2.json").read_text())
    assert g["alignment_ok"] is True
    G = g["gates"]
    assert G["g1_yaw10"]["values"]["yaw+"] == [1.0, 0.5564]
    assert G["g1_yaw10"]["values"]["yaw-"] == [1.0, 0.4262]
    assert G["g2_lat10+"]["values"] == [0.667, 0.0208]
    assert G["g3_lat10-"]["values"]["y10"] == [1.0, 0.0567]
    assert G["g3_lat10-"]["values"]["h10"] == [1.0, 0.4963]
    assert G["g4_straight10"]["values"]["sign_match"] == "6/6"
    assert G["g4_straight10"]["values"]["median_abs_k10_over_road"] == 1.5549
    assert G["g5_right10"]["values"]["median_abs_k10"] == 0.7489
    assert G["g5_right10"]["values"]["offset_y10"] == -0.0228
    assert g["all_7_pass"] is True and g["launch_ok"] is True
    print("  gates_v610 reproduces v6.7 Stage 2 references; all 7 pass")


def test_smoke_trainer_cpu():
    if not SRC66.is_file():
        print("  SKIP smoke")
        return
    import test_visual_b2 as T2
    base = Path(tempfile.mkdtemp(prefix="b2v610_sm_", dir="/tmp"))
    T2._make_fake(base / "tmp" / "fake")
    out = base / "out"
    env = dict(os.environ, V6_FAKE="1", V610_OUT=str(out), V6_TMP=str(base / "tmp"), V6_MICRO="2", V6_ACCUM="1",
               CUDA_VISIBLE_DEVICES="", V610_EPOCHS="1", V610_WARM_START_HEAD=str(SRC66))
    for k in ("V610_RESUME", "V610_RESUME_CKPT", "V610_STOP_AFTER_EPOCH", "V6_OUT"):
        env.pop(k, None)
    r = subprocess.run([PY, str(V610 / "train_v610_kernel.py")], env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads((out / "results.json").read_text())
    assert res["status"] == "complete"
    assert res["held_speed_loss_initial"] is not None
    assert res["loss_weights"] == {"speed": 1.0, "pair": 0.0, "aux": 0.0, "consist": 0.0, "smooth": 0.0, "curv": 0.0, "hinge": 0.0}
    assert res["head_change"]["base_head_tensors_changed"] == 0
    ef = torch.load(out / "head_B2v6_10.pt", map_location="cpu", weights_only=True)
    src = torch.load(SRC66, map_location="cpu", weights_only=True)
    assert ef["speed_retime"] == "path_retime_v1" and ef["ablation"] == "B2v6.10" and ef["input_zoom"] == 1.0
    assert all(torch.equal(ef["state_dict"][k], src["state_dict"][k]) for k in src["state_dict"])
    assert set(ef["state_dict"]) - set(src["state_dict"]) == {"speed.weight", "speed.bias"}
    ad = _adapter(out / "head_B2v6_10.pt", base / "cache")
    assert type(ad.model).__name__ == "VisualB2Speed" and ad.info["speed_retime"] == "path_retime_v1"
    print("  smoke: held_speed_loss_initial", res["held_speed_loss_initial"],
          "base changed", res["head_change"]["base_head_tensors_changed"], "adapter", type(ad.model).__name__)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print("ok", len(tests))
