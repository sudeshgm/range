#!/usr/bin/env python3
"""CPU checks for the VeteranAD+ adapter (adapters/veteranad.py).

  PYTHONPATH=<cv2/timm/mmdet deps> python gpu_jobs/mars-three/test_veteranad.py
  VETERANAD_CPU_FORWARD=1 ... test_veteranad.py   # + the real checkpoint on CPU (503 MB file)

Always: registry entry (iPad's 4-camera NAVSIM rig at 768x432, 8 x 0.5 s xyh plan, no LiDAR / target, own repo / file /
digest); preprocess = iPad's camera_feature / ego_status / rig + status_feature + the LSS rig of f0, l0, r0 and a zero
future_egomotion, blind to targets. LSS rig: intrinsics project each camera's own axis to its principal point, the
extrinsic translation is the rendered camera position. With VETERANAD_CPU_FORWARD=1: strict 771/771, deterministic
forward on a rendered Hellas spawn for 3 commands, single() works.
"""
from __future__ import annotations

import os
import sys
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
import adapters.ipad as ip  # noqa: E402
import adapters.veteranad as va  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env  # noqa: E402

CACHE = JOB / "cache"
SHA = "5f4efb5d035c95fc00efd30aaf3567427282213c"
DIGEST = "aedde4a2ed6e5e8a07b444bb9da19669644c1f9388222b82dc0d43e452c6e03d"
LEFT, STRAIGHT = [1, 0, 0, 0], [0, 1, 0, 0]


def test_registry_entry():
    s, i = registry.get("veteranad"), registry.get("ipad")
    assert s.adapter == "adapters.veteranad:VeteranadAdapter"
    assert s.cams == i.cams and (s.history_frames, s.route, s.lidar, s.route_target, s.ego_can_bus) == \
           (1, "navsim4", "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields) == (8, 0.5, "xyh")
    assert (s.repo, s.repo_sha) == ("https://github.com/LogosIntelligenceLab/VeteranAD.git", SHA)
    w = s.weights[0]
    assert (w.kind, w.subdir, w.files) == ("gdrive_file", "veteranad", ("VeteranAD.ckpt",))
    assert "1yCTnnkZeF1oCxNSL8fjV2zcDMCYflLEA" in w.url
    assert dict(w.known_sha256) == {"VeteranAD.ckpt": DIGEST} and va.CKPT_BYTES == 502_575_236
    print("  registry: iPad's rig, 8 x 0.5 s xyh, no LiDAR / target, VeteranAD repo + Drive file + sha256")


def test_preprocess():
    rng = np.random.default_rng(3)
    fr = [{n: rng.integers(0, 256, (432, 768, 3), dtype=np.uint8) for n in va.CAMS}]
    a, b = make_adapter("veteranad", CACHE), make_adapter("ipad", CACHE)
    a.prepare_preprocess(); b.prepare_preprocess()
    x, y = a.preprocess(fr, EGO), b.preprocess(fr, EGO)
    for k in y:
        assert torch.equal(x[k], y[k]), k
    assert set(x) == set(y) | {"status_feature", "intrinsics", "extrinsics", "future_egomotion"}
    want = torch.tensor(RIGHT + EGO["velocity"] + EGO["acceleration"], dtype=torch.float32)
    assert torch.equal(x["status_feature"][0], want) and not x["future_egomotion"].any()
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    z = a.preprocess(fr, ego2)
    assert all(torch.equal(x[k], z[k]) for k in x)
    k, e = x["intrinsics"][0, 0], x["extrinsics"][0, 0]
    assert k.shape == (3, 3, 3) and e.shape == (3, 4, 4)
    poses = dict(zip(ip.IPAD_CAMS, ip.ipad_cam_poses("navsim")))
    for j, name in enumerate(va.LSS_CAMS):
        assert torch.allclose(k[j], torch.tensor([[618.0, 0, 384.0], [0, 618.0, 224.0], [0, 0, 1]]))
        axis = e[j, :3, 2]  # camera z (optical axis) in the lidar frame
        yaw = float(torch.atan2(axis[1], axis[0])) * 180 / np.pi
        assert abs(yaw - poses[name][0]) < 1e-3, (name, yaw)
        assert torch.allclose(e[j, :3, 3], torch.tensor(poses[name][2], dtype=torch.float32), atol=1e-6)
    print("  preprocess: iPad's inputs + status + LSS rig (f0 l0 r0, K x 0.4, sensor2lidar) + zero egomotion")


def test_real_checkpoint_cpu():
    if os.environ.get("VETERANAD_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set VETERANAD_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("veteranad", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}, "
          f"proposals {ad.info['proposal_num']}, refiners {ad.info['ref_num']}")
    assert ad.info["weights_matched"] == "771/771"
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "veteranad")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("veteranad")}]
    assert ms.LIDAR_KEY not in fr[0]
    for name, cmd in (("RIGHT", RIGHT), ("LEFT", LEFT), ("STRAIGHT", STRAIGHT)):
        inputs = ad.preprocess(fr, {**EGO, "command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
        t0 = time.time()
        t1, e1 = ad.forward(inputs)
        sec = time.time() - t0
        assert t1.shape == (1, 8, 3) and torch.isfinite(t1).all()
        print(f"  real {name} 4 m/s -> end {[round(v, 3) for v in t1[0, -1].tolist()]}, {e1}, "
              f"CPU {sec:.2f} s/call ({torch.get_num_threads()} threads)")
    t2, _ = ad.forward(inputs)
    assert torch.equal(t1, t2)
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
