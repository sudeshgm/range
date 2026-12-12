#!/usr/bin/env python3
"""CPU checks for the DriveSuprim adapter (adapters/drivesuprim.py). Hydra's camera stitch, rig and plan are checked in
test_hydra_mdp.py; this file checks what DriveSuprim adds.

  PYTHONPATH=<cv2/einops/timm> python gpu_jobs/mars-three/test_drivesuprim.py
  DRIVESUPRIM_CPU_FORWARD=1 ... test_drivesuprim.py   # + the real checkpoint on CPU (1.37 GB file)

Always: registry entry (hydra_mdp's rig / plan, own repo, checkpoint and digest); preprocess == hydra_mdp's byte for byte,
cameras + status (command, velocity, acceleration) only. With cache/drivesuprim-repo: config == drivesuprim_agent_vov.yaml
(inference block), the model has 846 tensors, the loader takes the teacher half strictly and rejects a missing / extra
tensor or a student vocabulary that is not the file. With DRIVESUPRIM_CPU_FORWARD=1 and the real file: strict 846/846,
deterministic forward on a rendered Hellas spawn, final_traj is one of the top-256 vocabulary trajectories.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.hydra_mdp as hm  # noqa: E402
import adapters.drivesuprim as ds  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "drivesuprim-repo"
DIGEST = "4be6312fc5d7a587ac5edd33723f3c9b3a4d5345196e0bdc7218251b36d59467"
REL = "model_ckpt/drivesuprim_vov.ckpt"


def test_registry_entry():
    s, h = registry.get("drivesuprim"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.drivesuprim:DriveSuprimAdapter"
    assert (s.cams, s.plan, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (h.cams, h.plan, h.history_frames, h.spawn_back, h.route, "", "", False)
    assert (s.repo, s.repo_sha) == ("https://github.com/William-Yao-2000/DriveSuprim.git",
                                    "80fe792d7654a596d92e20d030d1650f6f605c02")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "drivesuprim", "alkaid-2000/DriveSuprim", (REL,))
    assert dict(w.known_sha256) == {REL: DIGEST}
    assert (ds.CKPT_BYTES, ds.HALF_TENSORS, ds.VOCAB_SHAPE) == (1_370_514_646, 846, (8192, 40, 3))
    assert registry.fetch_lines("drivesuprim") == [f"hf\tdrivesuprim\tdrivesuprim\talkaid-2000/DriveSuprim\tmodel\t{REL}"]
    print("  registry: hydra_mdp's rig / 40 x 0.1 s plan, DriveSuprim repo, drivesuprim_vov.ckpt 1,370,514,646 B + sha256")


def test_preprocess_is_hydras_and_blind_to_targets():
    fr = frames(1, seed=5)
    a, b = make_adapter("drivesuprim", CACHE), make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    for k in ia:
        assert torch.equal(ia[k], ib[k]), k
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's: cameras + status(command, velocity, acceleration) only")


def have_repo() -> bool:
    return (REPO / ds.MODEL_FILE).exists()


def _yaml(text: str) -> dict:
    out, block = {}, ""
    for line in text.splitlines():
        m = re.match(r"^(\s*)([a-z_]+):\s*([^\s#]*)\s*$", line)
        if not m:
            continue
        ind, k, v = len(m.group(1)), m.group(2), m.group(3).strip("'\"")
        if ind == 2 and not v:
            block = k
            continue
        if ind == 2:
            block = ""
        key = f"{block}.{k}" if ind == 4 and block else (k if ind == 2 else None)
        if key and v and not v.startswith("$"):
            out[key] = {"True": True, "False": False, "true": True, "false": False}.get(
                v, int(v) if re.fullmatch(r"-?\d+", v) else (float(v) if re.fullmatch(r"-?[\d.]+", v) else v))
    return out


def test_config_and_loader():
    if not have_repo():
        print(f"  SKIP config / loader check: no {REPO}")
        return
    ds.ensure_repo(REPO)
    cfgmod, Model = ds.import_official(REPO)
    cfg = ds.build_config(REPO, cfgmod)
    y = _yaml((REPO / ds.CONFIG_YAML).read_text())
    checked = 0
    for key, v in y.items():
        obj, parts = cfg, key.split(".")
        if parts[0] in ("trajectory_sampling", "ego_perturb") or parts[-1] in ("vov_ckpt", "ckpt_path", "_target_",
                                                                                 "_convert_", "vocab_path", "vit_ckpt", "intern_ckpt",
                                                                                 "ori_vocab_pdm_score_full_path",
                                                                                 "aug_vocab_pdm_score_dir"):  # training-only
            continue
        for p in parts:
            if not hasattr(obj, p):
                obj = None
                break
            obj = getattr(obj, p)
        if obj is None:
            continue
        if key == "training":
            assert obj is False  # inference
            continue
        assert str(obj) == str(v) or obj == v, (key, obj, v)
        checked += 1
    assert checked >= 15, checked
    assert (cfg.inference.model, cfg.refinement.topks, cfg.refinement.use_multi_stage) == ("teacher", "256", True)
    with hm.no_dd3d_init():
        model = Model(cfg)
    sd = model.state_dict()
    assert len(sd) == ds.HALF_TENSORS, len(sd)
    vocab = torch.from_numpy(np.load(REPO / ds.VOCAB_FILE)).float()
    raw = {}
    for half in ds.HALVES:
        raw.update({f"agent.model.{half}.model.{k}": t.clone() for k, t in sd.items()})
    raw["agent.model.student.model._trajectory_head.vocab"] = vocab.clone()
    raw["agent.model.teacher.model._trajectory_head.vocab"] = vocab + 1e-6
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.ckpt"
        torch.save({"state_dict": raw, "epoch": 1, "global_step": 2}, p)
        m, info = ds.load_model(REPO, p)
        assert info["weights_matched"] == "846/846" and info["weights_half"] == "teacher", info
        assert info["other_half_ignored"] == 846
        tk = "agent.model.teacher.model."
        bad_vocab = {**raw, "agent.model.student.model._trajectory_head.vocab": vocab + 0.01}
        for bad, msg in (({k: t for k, t in raw.items() if k != tk + "_status_encoding.bias"}, "matched badly"),
                         ({**raw, tk + "extra": torch.zeros(1)}, "matched badly"),
                         (bad_vocab, "student vocabulary differs")):
            torch.save({"state_dict": bad}, p)
            try:
                ds.load_model(REPO, p)
            except RuntimeError as e:
                assert msg in str(e), e
            else:
                raise AssertionError("bad checkpoint accepted")
    print(f"  config == drivesuprim_agent_vov.yaml ({checked} keys) + inference block; loader strict teacher 846/846")


def test_real_checkpoint_cpu():
    if os.environ.get("DRIVESUPRIM_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set DRIVESUPRIM_CPU_FORWARD=1)")
        return
    ckpt = CACHE / "weights" / "drivesuprim" / REL
    if not ckpt.is_file() or not have_repo():
        print(f"  SKIP real checkpoint: need {ckpt} and {REPO}")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("drivesuprim", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}, "
          f"epoch {ad.info['ckpt_epoch']} step {ad.info['ckpt_global_step']}, vocab {ad.info['vocab']}")
    assert ad.info["weights_matched"] == "846/846" and ad.info["device"] == "cpu fp32", ad.info
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "drivesuprim")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("drivesuprim")}]
    ego = {**EGO, "command": RIGHT, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]}
    inputs = ad.preprocess(fr, ego)
    t0 = time.time()
    t1, e1 = ad.forward(inputs)
    sec = time.time() - t0
    t2, e2 = ad.forward(inputs)
    assert t1.shape == (1, 40, 3) and torch.isfinite(t1).all() and torch.equal(t1, t2) and e1 == e2
    vocab = ad.model._trajectory_head.vocab.data
    assert ((vocab - t1[0]).abs().flatten(1).max(1).values == 0).any()  # refined plan is a vocabulary trajectory
    print(f"  real: rendered spawn RIGHT 4 m/s -> first-stage index {e1['selected_index']}, final end pose "
          f"{[round(v, 3) for v in t1[0, -1].tolist()]}, first-vs-final end gap {e1['first_vs_final_end_gap_m']} m, "
          f"p_dac {e1['p_drivable_area_compliance']}, p_ep {e1['p_ego_progress']}, "
          f"CPU {sec:.1f} s/call ({torch.get_num_threads()} threads)")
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
