#!/usr/bin/env python3
"""CPU checks for the DiffusionDrive nuScenes adapter (adapters/diffusiondrive_nusc.py). SparseDrive's rig, inputs,
projection and stand-ins are checked in test_sparsedrive.py; this file checks what DiffusionDrive adds.

  PYTHONPATH=<cv2/einops/timm + diffusers deps> python gpu_jobs/mars-three/test_diffusiondrive_nusc.py
  DDNUSC_CPU_FORWARD=1 ... test_diffusiondrive_nusc.py   # + the real checkpoint on CPU (1.1 GB file)

Always: registry entry (sparsedrive's rig / plan / history, own repo + branch nusc sha, checkpoint + digest); preprocess ==
sparsedrive's. With DDNUSC_CPU_FORWARD=1 and the real file: strict 1434/1434 load (k-means placeholders overwritten), the
config is V1SparseDrive + V13MotionPlanningHead, 3 commands -> 3 finite different plans, a repeat call is bit-identical
(seeded diffusion noise), poison in the ego dict / snapshots (target, route, centreline, velocity, ...) is never read and
leaves the plan bit-identical.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import registry  # noqa: E402
import adapters.sparsedrive as S  # noqa: E402
import adapters.diffusiondrive_nusc as DN  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
from test_sparsedrive import ALLOWED_EGO, ALLOWED_SNAP, EGO, GuardedEgo, GuardedSnap, frames, guarded, snap  # noqa: E402

CACHE = JOB / "cache"
DIGEST = "632eb413f24548373f083ef99144467e03aef1d56bf618e90154887d8871f203"


def test_registry_entry():
    s, sd = registry.get("diffusiondrive_nusc"), registry.get("sparsedrive")
    assert s.adapter == "adapters.diffusiondrive_nusc:DiffusionDriveNuscAdapter"
    assert (s.cams, s.plan, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (sd.cams, sd.plan, sd.history_frames, sd.spawn_back, sd.route, "", "", True)
    assert (s.repo, s.repo_sha) == ("https://github.com/hustvl/DiffusionDrive.git", "ae54fd87b32b3762f20e63ffd0af91d343cade85")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "diffusiondrive_nusc", "hustvl/DiffusionDrive",
                                                    ("diffusiondrive_nusc_stage2.pth",))
    assert dict(w.known_sha256) == {"diffusiondrive_nusc_stage2.pth": DIGEST}
    assert (DN.CKPT_BYTES, DN.WEIGHTS_EXPECTED) == (1_104_646_785, 1434)
    print("  registry: sparsedrive's rig / 6 x 0.5 s xy plan / 4-frame replay, DiffusionDrive nusc branch, checkpoint + sha256")


def test_preprocess_is_sparsedrives():
    fr = frames(3)
    a, b = make_adapter("diffusiondrive_nusc", CACHE), make_adapter("sparsedrive", CACHE)
    GuardedEgo.reads, GuardedSnap.reads = set(), set()
    ia, ib = a.preprocess(fr, guarded(EGO)), b.preprocess(fr, guarded(EGO))
    assert set(ia) == set(S.INPUT_KEYS) and GuardedEgo.reads <= ALLOWED_EGO and GuardedSnap.reads <= ALLOWED_SNAP
    for k in ia:
        if k == "images":
            assert all(torch.equal(x, y) for x, y in zip(ia[k], ib[k]))
        else:
            assert torch.equal(ia[k], ib[k]), k
    print("  preprocess == sparsedrive's: 6 cameras x 4 frames, pose-only T_global, timestamps, projection, 3-way command")


def test_real_checkpoint_cpu():
    if os.environ.get("DDNUSC_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set DDNUSC_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("diffusiondrive_nusc", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}, "
          f"anchors {list(ad.info['anchors_from_checkpoint'])}")
    assert ad.info["weights_matched"] == "1434/1434" and ad.info["checkpoint_sha256"] == DIGEST
    assert type(ad.model.net).__name__ == "V1SparseDrive"
    assert type(ad.model.net.head.motion_plan_head).__name__ == "V13MotionPlanningHead"
    fr = frames(0)
    outs, secs = {}, []
    GuardedEgo.reads, GuardedSnap.reads = set(), set()
    for name, cmd in (("left", [1, 0, 0, 0]), ("straight", [0, 1, 0, 0]), ("right", [0, 0, 1, 0])):
        t0 = time.time()
        plan, extra, _ = ad.step(fr, guarded({**EGO, "command": [float(x) for x in cmd]}))
        secs.append(time.time() - t0)
        assert plan.trajectory.shape == (1, 6, 3) and torch.isfinite(plan.trajectory).all()
        outs[name] = plan.trajectory.clone()
        print(f"    {name}: end {[round(v, 3) for v in plan.trajectory[0, -1, :2].tolist()]} m, scores {extra['mode_scores']}")
    assert not torch.allclose(outs["left"], outs["right"])
    p, _, _ = ad.step(fr, guarded({**EGO, "command": [0.0, 1.0, 0.0, 0.0]}))
    assert torch.equal(p.trajectory, outs["straight"]), "repeat call differs (diffusion noise not seeded?)"
    poisoned = guarded({"command": [0.0, 1.0, 0.0, 0.0], "velocity": [30.0, 5.0], "acceleration": [9.0, -9.0],
                        "target_point": [1e6, -1e6], "route": [[1e6, 1e6]] * 8, "centreline_offset": 1e9, "goal": [9e9, 9e9],
                        "lidar": "garbage", "can_bus_frames": [snap(i, vel=[1e7, -1e7], acc=[1e7, 1e7], yaw_rate=1e7)
                                                             for i in range(S.QUEUE)]})
    p2, _, _ = ad.step(fr, poisoned)
    assert torch.equal(p2.trajectory, outs["straight"])
    assert GuardedEgo.reads <= ALLOWED_EGO and GuardedSnap.reads <= ALLOWED_SNAP
    print(f"  real: 3 commands -> 3 finite plans, repeat identical, poison ignored; CPU {min(secs):.1f} s/call "
          f"(4-frame replay, {torch.get_num_threads()} threads)")
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 6


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_sparsedrives, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
