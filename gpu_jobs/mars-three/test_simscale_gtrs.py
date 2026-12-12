#!/usr/bin/env python3
"""CPU checks for the SimScale GTRS-Dense (V2-99) adapter (adapters/simscale_gtrs.py).

  PYTHONPATH=<cv2/einops/timm> python gpu_jobs/mars-three/test_simscale_gtrs.py
  SIMSCALE_GTRS_CPU_FORWARD=1 ... test_simscale_gtrs.py   # + the real checkpoint on CPU (332 MB file)

Always: registry entry (hydra_mdp's rig, stitch and 40 x 0.1 s plan, no LiDAR, SimScale repo at simscale_dd's commit,
dataset checkpoint + digest); preprocess == hydra_mdp's byte for byte, blind to targets. With cache/simscale-repo:
SimScale's gtrs_dense feature builder and inference score are NVlabs' (the lines that matter), the vov yaml values.
With SIMSCALE_GTRS_CPU_FORWARD=1: strict 796/796, deterministic forward on a rendered Hellas spawn for 3 commands.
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

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.simscale_gtrs as sg  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "simscale-repo"
REL = "SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt"
DIGEST = "df64a02c671acc0fef50c3f54976e4c2881df4d8de24d3e46515bd5919091288"
LEFT, STRAIGHT = [1, 0, 0, 0], [0, 1, 0, 0]


def test_registry_entry():
    s, h = registry.get("simscale_gtrs"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.simscale_gtrs:SimscaleGtrsAdapter"
    assert (s.cams, s.history_frames, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (h.cams, h.history_frames, h.route, "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (40, 0.1, "xyh")
    assert (s.repo, s.repo_sha) == (registry.get("simscale_dd").repo, registry.get("simscale_dd").repo_sha)
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.repo_type, w.files) == ("hf", "simscale_gtrs", "OpenDriveLab/SimScale", "dataset", (REL,))
    assert dict(w.known_sha256) == {REL: DIGEST} and sg.CKPT_BYTES == 332_348_155 and sg.WEIGHTS_EXPECTED == 796
    print("  registry: hydra_mdp's rig + 40 x 0.1 s plan, no LiDAR, SimScale @ simscale_dd's commit, dataset ckpt + sha256")


def test_preprocess_is_hydras():
    fr = frames(1, seed=7)
    a, b = make_adapter("simscale_gtrs", CACHE), make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"} and all(torch.equal(ia[k], ib[k]) for k in ia)
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's: 2048x512 stitch + status(command, velocity, acceleration) only")


def test_source():
    if not (REPO / "navsim" / "agents" / "gtrs_dense" / "hydra_model.py").exists():
        print(f"  SKIP source check: no {REPO}")
        return
    d = REPO / "navsim" / "agents" / "gtrs_dense"
    feats, model = (d / "hydra_features.py").read_text(), (d / "hydra_model.py").read_text()
    assert "cv2.resize(stitched_image, (self._config.camera_width, self._config.camera_height))" in feats
    assert "0.03 * result['imi'].softmax(-1).log()" in model and "6.0 * (7.0 * result['time_to_collision_within_bound']" in model
    assert "if 'vov' in config.backbone_type:" in model
    yaml = (REPO / "navsim/planning/script/config/common/agent/gtrs_dense_vov.yaml").read_text()
    assert "camera_width: 2048" in yaml and "vocab_size: 16384" in yaml and "interval_length: 0.1" in yaml
    print("  SimScale source: NVlabs' stitch and inference score, vov switch, 16384 vocab, 0.1 s poses")


def test_real_checkpoint_cpu():
    if os.environ.get("SIMSCALE_GTRS_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set SIMSCALE_GTRS_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("simscale_gtrs", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}")
    assert ad.info["weights_matched"] == "796/796" and ad.info["device"] == "cpu fp32"
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "simscale_gtrs")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("simscale_gtrs")}]
    assert ms.LIDAR_KEY not in fr[0]
    for name, cmd in (("RIGHT", RIGHT), ("LEFT", LEFT), ("STRAIGHT", STRAIGHT)):
        inputs = ad.preprocess(fr, {**EGO, "command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
        t0 = time.time()
        t1, e1 = ad.forward(inputs)
        sec = time.time() - t0
        assert t1.shape == (1, 40, 3) and torch.isfinite(t1).all()
        print(f"  real {name} 4 m/s -> end {[round(v, 3) for v in t1[0, -1].tolist()]}, index {e1['selected_index']}, "
              f"CPU {sec:.2f} s/call ({torch.get_num_threads()} threads)")
    t2, _ = ad.forward(inputs)
    assert torch.equal(t1, t2)


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_hydras, test_source, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
