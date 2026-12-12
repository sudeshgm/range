#!/usr/bin/env python3
"""CPU checks for the SimScale camera-only LTF adapter (adapters/simscale_ltf.py).

  PYTHONPATH=<cv2/einops/timm> python gpu_jobs/mars-three/test_simscale_ltf.py
  SIMSCALE_LTF_CPU_FORWARD=1 ... test_simscale_ltf.py   # + the real checkpoint on CPU (225 MB file)

Always: registry entry (hydra_mdp's rig and stitch, 8 x 0.5 s plan, no LiDAR, own repo / checkpoint / digest);
preprocess == hydra_mdp's byte for byte, cameras + status only. With cache/simscale-repo: SimScale's feature builder
resizes the stitch to 2048x512 and does not build a lidar_feature, the model is latent (669 tensors, lidar_latent), the
loader is strict. With SIMSCALE_LTF_CPU_FORWARD=1: strict 669/669 on the real file, deterministic forward on a rendered
Hellas spawn, the forward reads no LiDAR key.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
from adapters.base import make_adapter  # noqa: E402
import adapters.simscale_ltf as sd  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env, frames  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "simscale-repo"
REL = "SimScale_ckpts/LTF/ltf_sim_navtest.ckpt"
DIGEST = "9c1a17651bb2cd8e2edf006ea45634432c38554a8f44e0714f64d11ea31f2c69"
EXPECTED = 669


def test_registry_entry():
    s, h = registry.get("simscale_ltf"), registry.get("hydra_mdp")
    assert s.adapter == "adapters.simscale_ltf:SimscaleLtfAdapter"
    assert (s.cams, s.history_frames, s.spawn_back, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (h.cams, h.history_frames, h.spawn_back, h.route, "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert (s.repo, s.repo_sha) == ("https://github.com/OpenDriveLab/SimScale.git", "07c3305c5cd4c4d517ce913749bb6f713b81e9b1")
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.repo_type, w.files) == ("hf", "simscale_ltf", "OpenDriveLab/SimScale", "dataset", (REL,))
    assert dict(w.known_sha256) == {REL: DIGEST} and sd.CKPT_BYTES == 224_560_669
    assert (s.repo, s.repo_sha) == (registry.get("simscale_dd").repo, registry.get("simscale_dd").repo_sha)
    assert registry.fetch_lines("simscale_ltf") == [f"hf\tsimscale_ltf\tsimscale_ltf\tOpenDriveLab/SimScale\tdataset\t{REL}"]
    print("  registry: hydra_mdp's rig, 8 x 0.5 s, no LiDAR, SimScale repo, dataset checkpoint + sha256")


def test_preprocess_is_hydras_and_blind_to_targets():
    fr = frames(1, seed=5)
    a, b = make_adapter("simscale_ltf", CACHE), make_adapter("hydra_mdp", CACHE)
    ia, ib = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    assert set(ia) == {"camera_feature", "status_feature"}
    for k in ia:
        assert torch.equal(ia[k], ib[k]), k
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(ia["status_feature"][0], want)
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    ic = a.preprocess(fr, ego2)
    assert all(torch.equal(ia[k], ic[k]) for k in ia)
    print("  preprocess == hydra_mdp's: 2048x512 stitch + status(command, velocity, acceleration) only")


def have_repo() -> bool:
    return (REPO / sd.FEATURES_FILE).exists()


def test_source_and_loader():
    if not have_repo():
        print(f"  SKIP source / loader check: no {REPO}")
        return
    sd.SD.ensure_repo(REPO)
    feats = (REPO / sd.FEATURES_FILE).read_text()
    assert "resized_image = cv2.resize(stitched_image, (2048, 512))" in feats
    assert 'if not self._config.latent:\n            features["lidar_feature"]' in feats
    assert "latent: True" in (REPO / sd.CONFIG_YAML).read_text()
    model, config, sampling = sd.build_model(REPO)
    assert config.latent and sampling.num_poses == 8 and sampling.interval_length == 0.5
    st = {"agent._transfuser_model." + k: t for k, t in model.state_dict().items()}
    assert len(st) == EXPECTED and "agent._transfuser_model._backbone.lidar_latent" in st
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "c.ckpt"
        torch.save({"state_dict": st}, p)
        _, info = sd.load_model(REPO, p)
        assert info["weights_matched"] == f"{EXPECTED}/{EXPECTED}"
        for bad in ({k: t for k, t in st.items() if not k.endswith("lidar_latent")}, {**st, "agent.x": torch.zeros(1)}):
            torch.save({"state_dict": bad}, p)
            try:
                sd.load_model(REPO, p)
            except RuntimeError as e:
                assert "matched badly" in str(e)
            else:
                raise AssertionError("bad checkpoint accepted")
    print(f"  SimScale source: 2048x512 resize, lidar_feature only when not latent, latent=True; loader strict {EXPECTED}")


def test_real_checkpoint_cpu():
    if os.environ.get("SIMSCALE_LTF_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set SIMSCALE_LTF_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("simscale_ltf", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}")
    assert ad.info["weights_matched"] == f"{EXPECTED}/{EXPECTED}" and ad.info["device"] == "cpu fp32"
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "simscale_ltf")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("simscale_ltf")}]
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
    tests = [test_registry_entry, test_preprocess_is_hydras_and_blind_to_targets, test_source_and_loader,
             test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
