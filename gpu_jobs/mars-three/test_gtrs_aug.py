#!/usr/bin/env python3
"""CPU checks for the GTRS-Aug adapter (adapters/gtrs_aug.py). No checkpoint is downloaded.

  PYTHONPATH=<cv2/einops/timm> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_gtrs_aug.py
  GTRS_AUG_CPU_FORWARD=1 ... test_gtrs_aug.py   # + one random-weight forward on CPU (~5 GB RAM, ~1 min)

Always: registry entry (hydra_mdp's rig and repo, own checkpoint, size, sha256); preprocess is hydra_mdp's byte for byte
and carries only cameras + status; the committed index of the real checkpoint (ckpt_shapes/gtrs_aug_vov.json, read over
HTTP Range from the HF file) has 846 tensors per half. With a GTRS checkout (GTRS_CACHE, cache/ or the range-generic
cache): the model built from the repo code has exactly those 846 names and shapes (strict), both halves load strictly
from an in-memory 1692-tensor checkpoint, the teacher is the default, student is an env switch, an extra / missing /
wrong-shape tensor or a different vocabulary is rejected, and DP_PREDS cannot leak in.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.gtrs_aug as ga  # noqa: E402
import adapters.hydra_mdp as hm  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402


def cache_dir() -> Path:
    for c in (os.environ.get("GTRS_CACHE"), JOB / "cache", "/workspace/range-generic/gpu_jobs/mars-three/cache"):
        if c and (Path(c) / "gtrs-hydra" / hm.MODEL_FILE).exists():
            return Path(c)
    return JOB / "cache"


CACHE = cache_dir()
REPO = CACHE / "gtrs-hydra"
DIGEST = "c1c433be768781f98b16d946b41fae4c4cc31d7b1715ee6b8b683dcf637ddd26"


def have_repo() -> bool:
    return (REPO / ga.MODEL_FILE).exists()


def test_registry_entry():
    s, h = registry.get("gtrs_aug"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.gtrs_aug:GtrsAugAdapter" and issubclass(ga.GtrsAugAdapter, hm.HydraMdpAdapter)
    assert (s.repo, s.repo_sha, s.cams, s.plan, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target) == \
           (h.repo, h.repo_sha, h.cams, h.plan, h.history_frames, h.spawn_back, h.route, h.lidar, h.route_target)
    assert not s.ego_can_bus and (s.plan.poses, s.plan.dt) == (40, 0.1)
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "gtrs_aug", "Zzxxxxxxxx/gtrs", ("gtrs_aug_vov.ckpt",))
    assert dict(w.known_sha256) == {"gtrs_aug_vov.ckpt": DIGEST} and ga.CKPT_SHA256 == DIGEST
    assert (ga.CKPT_BYTES, ga.HALF_TENSORS) == (692_722_574, 846)
    print("  registry: hydra_mdp's repo / rig / 40 x 0.1 s plan, gtrs_aug_vov.ckpt 692,722,574 B + sha256")


def test_preprocess_is_hydras_and_blind_to_targets():
    fr = frames(1, seed=3)
    a, b = make_adapter("gtrs_aug", CACHE), make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    assert ia["camera_feature"].shape == (1, 3, 512, 2048) and ia["status_feature"].shape == (1, 8)
    assert all(torch.equal(ia[k], ib[k]) for k in ia)
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ic = a.preprocess(fr, {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0})
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's, cameras + status(command, velocity, acceleration) only")


def test_remote_index_fixture():
    shapes = ga.expected_shapes()
    assert len(shapes) == ga.HALF_TENSORS == 846
    assert shapes["_trajectory_head.vocab"] == (8192, 40, 3)
    assert shapes["_status_encoding.weight"] == (256, 8) and not any("teacher" in k or "student" in k for k in shapes)
    assert any(k.startswith("_trajectory_offset_head.") for k in shapes)  # the refinement decoder is in the checkpoint
    print("  committed HTTP-Range index: 846 tensors per half, vocab (8192, 40, 3), status Linear(8 -> 256)")


def test_model_matches_checkpoint_index_strictly():
    if not have_repo():
        print(f"  SKIP model/index match: no GTRS checkout ({REPO})")
        return
    shapes = ga.expected_shapes()
    for half in ga.HALVES:
        model, cfg = ga.build_model(REPO, half)
        own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        rep = ga.match_report(own, shapes)
        assert rep == {"missing": [], "unexpected": [], "wrong_shape": []} and len(own) == 846, rep
        assert cfg.inference.model == half and cfg.training is False and cfg.only_ori_input is True
        assert cfg.n_camera == 3 and not cfg.use_back_view and cfg.refinement.use_multi_stage
    # a leaked DP_PREDS must not reach HydraTrajHead (it would pickle.load it)
    with env(DP_PREDS="/nonexistent/dp.pkl"):
        model, _ = ga.build_model(REPO, "teacher")
        assert model._trajectory_head.dp_preds is None and "DP_PREDS" not in os.environ
    print("  repo-built model == remote index: 846/846 names + shapes for both halves; DP_PREDS cannot leak in")


def fake_checkpoint(model_t, model_s) -> dict:
    sd = {}
    for half, m in (("teacher", model_t), ("student", model_s)):
        sd.update({f"agent.model.{half}.model.{k}": v.clone() for k, v in m.state_dict().items()})
    return {"state_dict": sd}


def test_loader_halves_and_rejections():
    if not have_repo():
        print(f"  SKIP loader check: no GTRS checkout ({REPO})")
        return
    torch.manual_seed(0)
    mt, _ = ga.build_model(REPO, "teacher")
    ms_, _ = ga.build_model(REPO, "student")
    for m in (mt, ms_):  # distinct random weights so the two halves are told apart
        for p in m.parameters():
            p.data = torch.randn_like(p)
        m.state_dict()["_trajectory_head.vocab"].copy_(torch.from_numpy(np.load(REPO / ga.VOCAB_FILE)))
    ckpt = fake_checkpoint(mt, ms_)
    real_load = torch.load
    path = Path("/tmp/not-read.ckpt")

    def load_with(blob, half):
        torch.load = lambda *a, **k: blob
        try:
            return ga.load_model(REPO, path, half)
        finally:
            torch.load = real_load

    for half, src in (("teacher", mt), ("student", ms_)):
        m, info = load_with(ckpt, half)
        assert info["weights_half"] == half and info["weights_matched"] == "846/846" and info["other_half_ignored"] == 846
        assert info["checkpoint_tensors"] == 1692 and not m.training
        k = "_trajectory_head.heads.imi.0.weight" if "_trajectory_head.heads.imi.0.weight" in m.state_dict() \
            else next(k for k in m.state_dict() if k.startswith("_status_encoding"))
        assert torch.equal(m.state_dict()[k], src.state_dict()[k]) and not torch.equal(
            m.state_dict()[k], (ms_ if half == "teacher" else mt).state_dict()[k])
    sd = ckpt["state_dict"]
    first = next(k for k in sd if k.startswith("agent.model.teacher.model."))
    bad_cases = {
        "missing": {"state_dict": {k: v for k, v in sd.items() if k != first}},
        "extra": {"state_dict": {**sd, "agent.model.teacher.model.extra": torch.zeros(1)}},
        "stray": {"state_dict": {**sd, "agent.other": torch.zeros(1)}},
        "shape": {"state_dict": {**sd, first: torch.zeros(1)}},
        "vocab": {"state_dict": {**sd, "agent.model.teacher.model._trajectory_head.vocab":
                                 sd["agent.model.teacher.model._trajectory_head.vocab"] + 1e-3}},
    }
    for name, blob in bad_cases.items():
        try:
            load_with(blob, "teacher")
        except RuntimeError:
            continue
        raise AssertionError(f"{name} checkpoint accepted")
    with env(GTRS_AUG_WEIGHTS=None):
        assert ga.weights_half() == "teacher"
    with env(GTRS_AUG_WEIGHTS="student"):
        assert ga.weights_half() == "student"
    with env(GTRS_AUG_WEIGHTS="ema"):
        try:
            ga.weights_half()
        except SystemExit:
            pass
        else:
            raise AssertionError("bad GTRS_AUG_WEIGHTS accepted")
    with env(GTRS_AUG_PLAN=None):
        assert ga.plan_source() == "first_stage"
    with env(GTRS_AUG_PLAN="final"):
        assert ga.plan_source() == "final"
    print("  loader: teacher default / student switch, exactly one half strict, missing / extra / stray / shape / vocab rejected")


def test_cpu_forward_random_weights():
    if os.environ.get("GTRS_AUG_CPU_FORWARD", "") != "1" or not have_repo():
        print("  SKIP random-weight CPU forward (set GTRS_AUG_CPU_FORWARD=1 with a GTRS checkout)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    torch.manual_seed(0)
    model, _ = ga.build_model(REPO, "teacher")
    model.float().eval()
    fr = frames(1, seed=5)
    ad = make_adapter("gtrs_aug", CACHE)
    inputs = ad.preprocess(fr, {**EGO, "command": RIGHT})
    t1, e1 = ga.forward(model, inputs["camera_feature"], inputs["status_feature"], "first_stage")
    t2, e2 = ga.forward(model, inputs["camera_feature"], inputs["status_feature"], "final")
    vocab = model._trajectory_head.vocab.data
    assert t1.shape == (1, 40, 3) and t2.shape == (1, 40, 3) and torch.isfinite(t1).all() and torch.isfinite(t2).all()
    assert torch.equal(t1[0], vocab[e1["selected_index"]]) and e1["selected_index"] == e2["selected_index"]
    assert e1["plan_source"] == "first_stage" and e2["plan_source"] == "final"
    print(f"  random-weight CPU forward: first-stage index {e1['selected_index']}, first-vs-final gap {e1['first_vs_final_end_gap_m']} m")


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_hydras_and_blind_to_targets, test_remote_index_fixture,
             test_model_matches_checkpoint_index_strictly, test_loader_halves_and_rejections,
             test_cpu_forward_random_weights]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
