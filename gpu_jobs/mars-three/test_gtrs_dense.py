#!/usr/bin/env python3
"""CPU checks for the GTRS-Dense adapter (adapters/gtrs_dense.py). The model code, preprocess, forward and plan are
hydra_mdp's (checked in test_hydra_mdp.py); this file checks what differs.

  PYTHONPATH=<cv2/einops/timm> /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_gtrs_dense.py
  GTRS_DENSE_CPU_FORWARD=1 ... test_gtrs_dense.py   # + the real checkpoint on CPU (945 MB, ~9 GB RAM, ~2 min)

Always: registry entry == hydra_mdp's rig / plan / repo with its own checkpoint and digest; preprocess is hydra_mdp's
byte for byte and carries only cameras + status (command, velocity, acceleration). With cache/gtrs-hydra: the
gtrs_dense_vov.yaml config differs from hydra_mdp_vov.yaml only in vocab_dropout, and the loader accepts a checkpoint
without the vocabulary buffer (a random-init model saved without it: 796 tensors) and rejects a missing or extra tensor.
With GTRS_DENSE_CPU_FORWARD=1 and the real file: 796 tensors + the repo vocabulary load strictly, deterministic forward.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.gtrs_dense as gd  # noqa: E402
import adapters.hydra_mdp as hm  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "gtrs-hydra"
DIGEST = "8bab5fb86fe9071365e53a18328d5fa1c91000515f9446bcb05eadc34ae5b95d"


def test_registry_entry():
    s, h = registry.get("gtrs_dense"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.gtrs_dense:GtrsDenseAdapter" and issubclass(gd.GtrsDenseAdapter, hm.HydraMdpAdapter)
    assert (s.repo, s.repo_sha, s.cams, s.plan, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target) == \
           (h.repo, h.repo_sha, h.cams, h.plan, h.history_frames, h.spawn_back, h.route, h.lidar, h.route_target)
    assert s.repo_sha == "92a740def80610e4096962d25cc837b21e72ef78" and not s.ego_can_bus
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "gtrs_dense", "Zzxxxxxxxx/gtrs", ("gtrs_dense_vov.ckpt",))
    assert dict(w.known_sha256) == {"gtrs_dense_vov.ckpt": DIGEST}
    assert (gd.CKPT_BYTES, gd.WEIGHTS_EXPECTED) == (945_297_414, 796)
    assert [(c.name, c.width, c.height) for c in s.cams] == [("cam_l0", 544, 512), ("cam_f0", 960, 512), ("cam_r0", 544, 512)]
    print("  registry: hydra_mdp's repo / rig / 40 x 0.1 s plan, gtrs_dense_vov.ckpt 945,297,414 B + sha256")


def test_preprocess_is_hydras_and_blind_to_targets():
    fr = frames(1, seed=3)
    a = make_adapter("gtrs_dense", CACHE)
    b = make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    assert ia["camera_feature"].shape == (1, 3, 512, 2048) and ia["status_feature"].shape == (1, 8)
    for k in ia:
        assert torch.equal(ia[k], ib[k]), k
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    # nothing about a target / goal / route / centreline can enter: the only inputs are the two tensors above
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's, cameras + status(command, velocity, acceleration) only")


def have_repo() -> bool:
    return (REPO / hm.MODEL_FILE).exists()


def test_config_and_loader():
    if not have_repo():
        print(f"  SKIP config / loader check: no {REPO}")
        return
    base = REPO / "navsim/planning/script/config/common/agent"
    h, d = (base / "hydra_mdp_vov.yaml").read_text().splitlines(), (base / "gtrs_dense_vov.yaml").read_text().splitlines()
    diff = [(x, y) for x, y in zip(h, d) if x != y]
    assert len(h) == len(d) and len(diff) == 1 and "vocab_dropout" in diff[0][0], diff
    # a random-init model saved without the vocabulary buffer loads strictly; a missing / extra tensor is rejected
    HydraConfig, HydraModel = hm.import_official(REPO)
    with hm.no_dd3d_init():
        model = HydraModel(HydraConfig(**hm.config_overrides(REPO)))
    sd = {"agent.model." + k: v for k, v in model.state_dict().items() if k != "_trajectory_head.vocab"}
    assert len(sd) == gd.WEIGHTS_EXPECTED
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.ckpt"
        torch.save({"state_dict": sd, "epoch": 1, "global_step": 2}, p)
        m, info = hm.load_model(REPO, p, expected=gd.WEIGHTS_EXPECTED, vocab_in_ckpt=False)
        assert info["vocab_from"].startswith("repo file") and info["weights_matched"] == "797/797"
        for bad in ({k: v for k, v in list(sd.items())[1:]}, {**sd, "agent.model.extra": torch.zeros(1)}):
            torch.save({"state_dict": bad}, p)
            try:
                hm.load_model(REPO, p, expected=gd.WEIGHTS_EXPECTED, vocab_in_ckpt=False)
            except RuntimeError as e:
                assert "matched badly" in str(e)
            else:
                raise AssertionError("bad checkpoint accepted")
        torch.save({"state_dict": sd}, p)
        try:  # hydra_mdp's loader contract (797 with the vocabulary stored) still rejects this one
            hm.load_model(REPO, p)
        except RuntimeError:
            pass
        else:
            raise AssertionError("797-contract accepted 796 tensors")
    print("  config: gtrs_dense_vov.yaml == hydra_mdp_vov.yaml except vocab_dropout; loader: 796 + repo vocab strict")


def test_real_checkpoint_cpu():
    if os.environ.get("GTRS_DENSE_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set GTRS_DENSE_CPU_FORWARD=1; ~9 GB RAM)")
        return
    ckpt = CACHE / "weights" / "gtrs_dense" / gd.CKPT_FILE
    if not ckpt.is_file() or not have_repo():
        print(f"  SKIP real checkpoint: need {ckpt} and {REPO}")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    ad = make_adapter("gtrs_dense", CACHE).open()
    assert ad.info["weights_matched"] == "797/797" and ad.info["device"] == "cpu fp32", ad.info
    assert ad.info["vocab_from"].startswith("repo file") and ad.info["sdpa_backends_enabled"]["flash"] is False
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "gtrs_dense")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("gtrs_dense")}]
    ego = {**EGO, "command": RIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    inputs = ad.preprocess(fr, ego)
    t1, e1 = ad.forward(inputs)
    t2, e2 = ad.forward(inputs)
    assert t1.shape == (1, 40, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    vocab = ad.model._trajectory_head.vocab.data
    assert torch.equal(t1[0], vocab[e1["selected_index"]].cpu())
    print(f"  real: 796 + vocab, rendered spawn RIGHT 4 m/s -> index {e1['selected_index']}, end pose "
          f"{[round(v, 3) for v in t1[0, -1].tolist()]}, p_dac {e1['p_drivable_area_compliance']}")
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 40 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_hydras_and_blind_to_targets, test_config_and_loader,
             test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
