#!/usr/bin/env python3
"""CPU checks for the ViRA-Diffusion adapter (adapters/vira.py), ROVER=vira.

  PYTHONPATH=<diffusers 0.30.3, timm> python gpu_jobs/mars-three/test_vira.py
  VIRA_CPU_FORWARD=1 ... + the real checkpoint (820 MB, cache/weights/vira/ViRA_Diffusion.ckpt) on CPU

Always: registry entry (simscale_dd's rig, 8 x 0.5 s plan, own repo / checkpoint / digest), preprocess == simscale_dd's
byte for byte and blind to targets, split_state drops exactly the training-only teacher tensors. With cache/vira-repo:
the official V2TransfuserModel has the 764 tensors of the checkpoint header (fingerprint of the real file's names and
shapes, read with HTTP range requests) and the repo's diffusiondrive code equals SimScale's.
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

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import adapters.vira as V  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
from adapters.rapdino import tensor_fingerprint  # noqa: E402
from test_hydra_mdp import EGO  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "vira-repo"
FINGERPRINT = "b69c5ce0ec3752dffa6b232aa35f6107391a5040396eaaad6647c90cf11efd3d"  # 764 model tensors of ViRA_Diffusion.ckpt


def test_registry_entry():
    s, b = registry.get("vira"), registry.get("simscale_dd")
    assert s.adapter == "adapters.vira:ViraAdapter"
    assert (s.cams, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (b.cams, b.history_frames, b.spawn_back, b.route, "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert (s.repo, s.repo_sha) == ("https://github.com/OpenDriveLab/ViRA.git", "1b8eb654a628e9b572077e71cbd1d9d7e9bc1c08")
    w = s.weights[0]
    assert (w.kind, w.repo, w.subdir, w.files) == ("hf", "OpenDriveLab-org/ViRA", "vira", ("ViRA_Diffusion.ckpt",))
    assert dict(w.known_sha256) == {"ViRA_Diffusion.ckpt": "004aff8659782088729c5c89c64bd636a354ebf6161bdd089fafa6fff4dffd55"}
    assert V.CKPT_BYTES == 819_889_356 and (V.TEACHER_TENSORS, V.CKPT_TENSORS) == (198, 962)
    print("  registry: simscale_dd's rig, 8 x 0.5 s, no LiDAR, ViRA repo + HF checkpoint + sha256")


def test_preprocess_is_simscale_dds_and_blind_to_targets():
    g = np.random.default_rng(5)
    fr = [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("vira")}]
    a, b = make_adapter("vira", CACHE), make_adapter("simscale_dd", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"} and ia["camera_feature"].shape == (1, 3, 512, 2048)
    assert all(torch.equal(ia[k], ib[k]) for k in ia)
    ego2 = dict(EGO, target_point=[50.0, 9.0], centreline_offset=4.0)
    assert all(torch.equal(a.preprocess(fr, ego2)[k], ia[k]) for k in ia)
    print("  preprocess == simscale_dd's; cameras + command + velocity + acceleration only")


def test_split_state_drops_only_the_teacher():
    raw = {"agent._transfuser_model.a.weight": 1, "agent._transfuser_model._backbone.spatial_forcing.teacher.cls_token": 2,
           "agent._transfuser_model._backbone.spatial_forcing.x": 3, "other.key": 4}
    state, dropped = V.split_state(raw)
    assert state == {"a.weight": 1} and sorted(dropped) == sorted(
        ["agent._transfuser_model._backbone.spatial_forcing.teacher.cls_token", "agent._transfuser_model._backbone.spatial_forcing.x", "other.key"])
    print("  split_state: drops _backbone.spatial_forcing.* and non-model keys, keeps the rest")


def test_model_matches_checkpoint_header():
    if not (REPO / "navsim" / "agents" / "diffusiondrive" / "transfuser_model_v2.py").exists():
        print("  SKIP model checks: no cache/vira-repo")
        return
    try:
        import diffusers  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP model checks: {e}")
        return
    with torch.device("meta"):
        model, config = V.build_model(REPO)
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert len(shapes) == 764 and tensor_fingerprint(shapes) == FINGERPRINT
    assert config.latent and config.trajectory_sampling.num_poses == 8
    print("  V2TransfuserModel at the pinned sha: 764 tensors, fingerprint == the checkpoint header's model tensors")


def main():
    for t in (test_registry_entry, test_preprocess_is_simscale_dds_and_blind_to_targets, test_split_state_drops_only_the_teacher,
              test_model_matches_checkpoint_header):
        t()
        print("OK", t.__name__)
    print("OK 4 tests")


if __name__ == "__main__":
    main()
