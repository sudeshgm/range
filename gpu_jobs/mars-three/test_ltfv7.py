#!/usr/bin/env python3
"""CPU checks for the LTFv7 (BeyondDrive) adapter (adapters/ltfv7.py).

  PYTHONPATH=<cv2/einops/timm> python gpu_jobs/mars-three/test_ltfv7.py
  LTFV7_CPU_FORWARD=1 ... test_ltfv7.py   # + the real checkpoint on CPU (224 MB file)

Always: registry entry (ltf's rig and stitch, 8 x 0.5 s plan, no LiDAR, own repo / checkpoint / digest); preprocess ==
ltf's byte for byte, cameras + status only. With cache/beyonddrive-repo: the official eval script sets latent=True and
use_delta_traj=True, the stitch is resized to 1024x256, the loader is strict (669). With LTFV7_CPU_FORWARD=1: strict
669/669 on the real file, deterministic forward on a rendered Hellas spawn, no LiDAR key.
"""
from __future__ import annotations

import os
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
import adapters.ltfv7 as L  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "beyonddrive-repo"
FILE = "LTFv7-PDMS_89.841.ckpt"
DIGEST = "ae772b368376e137318d0027df75ed3d12349efb2dec9c1854003e43832d3da7"
EXPECTED = 669


def test_registry_entry():
    s, b = registry.get("ltfv7"), registry.get("ltf")
    assert s.adapter == "adapters.ltfv7:Ltfv7Adapter"
    assert (s.cams, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (b.cams, b.history_frames, b.spawn_back, b.route, "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert (s.repo, s.repo_sha) == ("https://github.com/wjl2244/BeyondDrive.git", "f0c6abe74c77c114f6084e528f0fde3c0b79d0f5")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.files) == ("gdrive_file", "ltfv7", (FILE,))
    assert "1ctVDgZf5yAr0oHiUKUe0CSOWWv3fRdZA" in w.url
    assert dict(w.known_sha256) == {FILE: DIGEST} and L.CKPT_BYTES == 223_716_515
    print("  registry: ltf's rig, 8 x 0.5 s, no LiDAR, BeyondDrive repo, Drive checkpoint + sha256")


def test_preprocess_is_ltfs_and_blind_to_targets():
    g = np.random.default_rng(5)
    fr = [{c.name: g.integers(1, 256, (c.height, c.width, 3), dtype=np.uint8) for c in ms.rover_cams("ltf")}]
    a, b = make_adapter("ltfv7", CACHE), make_adapter("ltf", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    for k in ia:
        assert torch.equal(ia[k], ib[k]), k
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == ltf's: 1024x256 stitch + status(command, velocity, acceleration) only")


def test_source_and_loader():
    if not (REPO / "navsim/agents/transfuser/transfuser_model.py").exists():
        print(f"  SKIP source / loader check: no {REPO}")
        return
    L.ensure_repo(REPO)
    sh = (REPO / "scripts/evaluation/run_evaluation_transfuser.sh").read_text()
    assert "agent.config.use_delta_traj=True" in sh and "agent.config.latent=True" in sh
    assert "cv2.resize(stitched_image, (1024, 256))" in (REPO / "navsim/agents/transfuser/transfuser_features.py").read_text()
    import navsim_path
    import adapters.ltf as LTF
    navsim_path.use_navsim(REPO)
    navsim_path.stub_nuplan_for_pad()
    LTF.install_features_module(REPO)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel
    cfg = TransfuserConfig()
    cfg.latent = True
    cfg.use_delta_traj = True
    with LTF.no_pretrained_download():
        model = TransfuserModel(cfg)
    st = {L.CKPT_PREFIX + k: t for k, t in model.state_dict().items()}
    assert len(st) == EXPECTED
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.ckpt"
        torch.save({"state_dict": st}, p)
        _, info = L.load_model(REPO, p)
        assert info["weights_matched"] == f"{EXPECTED}/{EXPECTED}"
        for bad in ({k: t for k, t in st.items() if not k.endswith("lidar_latent")}, {**st, "agent.x": torch.zeros(1)}):
            torch.save({"state_dict": bad}, p)
            try:
                L.load_model(REPO, p)
            except RuntimeError as e:
                assert "matched badly" in str(e)
            else:
                raise AssertionError("bad checkpoint accepted")
    print(f"  BeyondDrive source: eval script latent + delta traj, 1024x256 resize; loader strict {EXPECTED}")


def test_real_checkpoint_cpu():
    if os.environ.get("LTFV7_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set LTFV7_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("ltfv7", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}")
    assert ad.info["weights_matched"] == f"{EXPECTED}/{EXPECTED}" and ad.info["device"] == "cpu fp32"
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "ltfv7")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("ltfv7")}]
    assert ms.LIDAR_KEY not in fr[0]
    for name, cmd in (("RIGHT", RIGHT), ("LEFT", [1, 0, 0, 0]), ("STRAIGHT", [0, 1, 0, 0])):
        inputs = ad.preprocess(fr, {**EGO, "command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
        t0 = time.time()
        t1, e1 = ad.forward(inputs)
        sec = time.time() - t0
        assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all()
        print(f"  real {name} 4 m/s -> end pose {[round(v, 3) for v in t1[0, -1].tolist()]}, "
              f"CPU {sec:.2f} s/call ({torch.get_num_threads()} threads)")
    t2, e2 = ad.forward(inputs)
    assert torch.equal(t1, t2) and e1 == e2
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess_is_ltfs_and_blind_to_targets, test_source_and_loader,
             test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
