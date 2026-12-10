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
Vocabulary (the GPU stop at 83f89f6): the teacher's vocab is the EMA of a constant, so it drifts by float32 rounding;
the loader accepts exactly that (student == file bit for bit, teacher within EMA rounding, loaded half's sha256 == the
HTTP-Range read of the real checkpoint, ckpt_shapes/gtrs_aug_vocab.json) and the real Range-read tensors pass when present
(GTRS_AUG_VOCAB_DIR, default /workspace/range-plans/gtrs-aug-vocab).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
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


def ema_of_constant(v: torch.Tensor, steps: int = 300, m: float = 0.99) -> torch.Tensor:
    """AugMetaArch.update_teacher on a parameter the student never changes: tea.mul_(m).add_(stu, alpha=1 - m)."""
    tea = v.clone()
    for _ in range(steps):
        tea.mul_(m).add_(v, alpha=1 - m)
    return tea


class vocab_digests:
    """Point ga.VOCAB_JSON at a temp file holding the digests of in-memory fake vocabularies."""

    def __init__(self, teacher: torch.Tensor, student: torch.Tensor):
        self.d = {"teacher": {"sha256_float32": ga.vocab_sha256(teacher)},
                  "student": {"sha256_float32": ga.vocab_sha256(student)}}

    def __enter__(self):
        self.real = ga.VOCAB_JSON
        self.tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(self.d, self.tmp)
        self.tmp.close()
        ga.VOCAB_JSON = Path(self.tmp.name)

    def __exit__(self, *a):
        ga.VOCAB_JSON = self.real
        os.unlink(self.tmp.name)


def test_vocab_check():
    """The 83f89f6 GPU stop: the real teacher vocab is not bit-equal to traj_final/8192.npy (EMA drift)."""
    ref = json.load(open(ga.VOCAB_JSON))
    assert ref["student"]["sha256_float32"] == ref["file_sha256_float32"] and ref["student"]["equal_to_file"]
    assert not ref["teacher"]["equal_to_file"] and ref["teacher"]["max_abs_diff_vs_file_m"] < 1e-3
    assert ref["bytes"] == ga.CKPT_BYTES and ref["revision"].startswith("ee629749")
    if not have_repo():
        print("  SKIP vocab mechanics: no GTRS checkout")
        return
    f = torch.from_numpy(np.load(REPO / ga.VOCAB_FILE))
    assert ga.vocab_sha256(f) == ref["file_sha256_float32"], "the pinned traj_final/8192.npy is the file the student carries"
    # the mechanism: EMA of a constant in float32 is not the constant
    tea = ema_of_constant(f)
    d = float((tea - f).abs().max())
    assert 0 < d < 1e-3, d
    # the real tensors read over HTTP Range from the published checkpoint
    vdir = Path(os.environ.get("GTRS_AUG_VOCAB_DIR", "/workspace/range-plans/gtrs-aug-vocab"))
    real = ""
    if (vdir / "ckpt_vocab_teacher.npy").exists():
        raw = {f"agent.model.{h}.model._trajectory_head.vocab": torch.from_numpy(np.load(vdir / f"ckpt_vocab_{h}.npy"))
               for h in ga.HALVES}
        for half in ga.HALVES:
            info = ga.check_vocab(raw, half, f.numpy())
            assert info["sha256"] == ref[half]["sha256_float32"]
        assert abs(info["teacher_max_abs_drift_m"] - ref["teacher"]["max_abs_diff_vs_file_m"]) < 1e-6
        real = f"; the real Range-read halves pass (teacher drift {info['teacher_max_abs_drift_m']} m)"
    print(f"  vocab: student == 8192.npy bit for bit, teacher = EMA of it (simulated drift {d:.1e} m, real 7.1e-4 m){real}")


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
    file_vocab = torch.from_numpy(np.load(REPO / ga.VOCAB_FILE))
    mt.state_dict()["_trajectory_head.vocab"].copy_(ema_of_constant(file_vocab))  # as in the real teacher
    ckpt = fake_checkpoint(mt, ms_)
    digests = vocab_digests(mt.state_dict()["_trajectory_head.vocab"], file_vocab)
    digests.__enter__()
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
        "teacher vocab beyond EMA rounding": {"state_dict": {**sd, "agent.model.teacher.model._trajectory_head.vocab":
                                                             sd["agent.model.teacher.model._trajectory_head.vocab"] + 1e-2}},
        "teacher vocab digest": {"state_dict": {**sd, "agent.model.teacher.model._trajectory_head.vocab":
                                                ema_of_constant(file_vocab, steps=7)}},
        "student vocab": {"state_dict": {**sd, "agent.model.student.model._trajectory_head.vocab": file_vocab + 1e-6}},
        "vocab shape": {"state_dict": {**sd, "agent.model.student.model._trajectory_head.vocab": file_vocab[:4096]}},
    }
    for name, blob in bad_cases.items():
        try:
            load_with(blob, "teacher")
        except RuntimeError:
            continue
        raise AssertionError(f"{name} checkpoint accepted")
    m, info = load_with(ckpt, "teacher")
    assert torch.equal(m._trajectory_head.vocab.data, mt.state_dict()["_trajectory_head.vocab"])  # the checkpoint's own
    assert info["vocab"]["student_equals_file"] and info["vocab"]["teacher_max_abs_drift_m"] > 0
    digests.__exit__()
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
    print("  loader: teacher default / student switch, exactly one half strict, missing / extra / stray / shape / vocab (beyond EMA drift, digest, student, shape) rejected; the teacher runs its own EMA-drifted vocab")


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
    tests = [test_registry_entry, test_preprocess_is_hydras_and_blind_to_targets, test_remote_index_fixture, test_vocab_check,
             test_model_matches_checkpoint_index_strictly, test_loader_halves_and_rejections,
             test_cpu_forward_random_weights]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
