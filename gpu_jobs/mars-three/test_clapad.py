#!/usr/bin/env python3
"""CPU checks for the CLAP-AD (LTFv6, NAVSIM) adapter (adapters/clapad.py).

  PYTHONPATH=<cv2/timm> python gpu_jobs/mars-three/test_clapad.py
  CLAPAD_CPU_FORWARD=1 ... test_clapad.py   # + the real checkpoint on CPU (476 MB file)

Always: registry entry (4-camera NAVSIM rig at 480x270 uncropped, 8 x 0.5 s "xy" plan, no LiDAR, no target point, own
repo / files / digests); preprocess = JPEG q30 1920x270 stitch + command, |velocity|, |acceleration| only. With
cache/clapad-repo: the agent / feature-builder source still does what the adapter mirrors (stitch order, /4, JPEG 30,
y flip), the official traj_from_clapad flips CARLA y-right to NAVSIM y-left. With CLAPAD_CPU_FORWARD=1: strict
1349/1349, deterministic forward on a rendered Hellas spawn, the command changes the plan, single() works.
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
import adapters.clapad as ca  # noqa: E402
from test_hydra_mdp import EGO, RIGHT, env  # noqa: E402

CACHE = JOB / "cache"
REPO = CACHE / "clapad-repo"
SHA = "207cc22af3b6bd0d8458672b7838aea3c2ee7e60"
DIGESTS = {"model_0060.pth": "30bfab05de7c1b0cad79d07a83ed26bf0231da5aaaffddb9a19445e16e7903a1",
           "config.json": "000641828a6c0e3df0e229266caa35066235c16e34bc0e626e3619976503c322"}
LEFT, STRAIGHT = [1, 0, 0, 0], [0, 1, 0, 0]


def rand_frames(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{n: rng.integers(0, 256, (270, 480, 3), dtype=np.uint8) for n in ca.CAMS}]


def test_registry_entry():
    s = registry.get("clapad")
    assert s.adapter == "adapters.clapad:ClapadAdapter"
    assert [c.name for c in s.cams] == ["cam_l0", "cam_f0", "cam_r0", "cam_b0"]
    assert all((c.width, c.height) == (480, 270) for c in s.cams)
    assert all(getattr(c, k, 0) == 0 for c in s.cams for k in ("crop_top", "crop_bottom", "crop_left", "crop_right"))
    assert (s.history_frames, s.route, s.lidar, s.route_target, s.ego_can_bus) == (1, "navsim4", "", "", False)
    assert (s.plan.poses, s.plan.dt, s.plan.fields, s.plan.frame) == (8, 0.5, "xy", "navsim_ego")
    assert (s.repo, s.repo_sha) == ("https://github.com/clap-ad/clap-ad.git", SHA)
    w = s.weights[0]
    assert (w.kind, w.subdir, w.repo, w.files) == ("hf", "clapad", "clap-ad/clap-ad-ltfv6-navsim", ("model_0060.pth", "config.json"))
    assert dict(w.known_sha256) == DIGESTS and ca.CKPT_BYTES == 475_697_248 and ca.WEIGHTS_EXPECTED == 1349
    print("  registry: l0|f0|r0|b0 480x270 uncropped, 8 x 0.5 s xy, no LiDAR / target, clap-ad repo + 2 files")


def test_preprocess_inputs_only():
    fr = rand_frames(5)
    a = make_adapter("clapad", CACHE)
    x = a.preprocess(fr, EGO)
    assert set(x) == {"rgb", "command", "speed", "acceleration", "jpeg_bytes"}
    assert x["rgb"].shape == (1, 3, 270, 1920) and x["rgb"].dtype == torch.float32 and float(x["rgb"].max()) > 1.5
    stitched = np.concatenate([fr[0][n] for n in ca.CAMS], axis=1).astype(np.float32)
    err = float(np.abs(x["rgb"][0].permute(1, 2, 0).numpy() - stitched).mean())
    assert 1.0 < err < 120.0, err  # lossy JPEG q30 of noise: changed, but the same picture
    assert torch.equal(x["command"][0], torch.tensor(EGO["command"], dtype=torch.float32))
    assert abs(float(x["speed"]) - float(np.linalg.norm(EGO["velocity"]))) < 1e-6
    assert abs(float(x["acceleration"]) - float(np.linalg.norm(EGO["acceleration"]))) < 1e-6
    x2 = a.preprocess(fr, EGO)
    assert torch.equal(x["rgb"], x2["rgb"])
    ego2 = {**EGO, "target": [9.0, 9.0], "goal": [1, 2], "route": [[1, 1]], "offset": 3.0, "target_point": [5, 5]}
    x3 = a.preprocess(fr, ego2)
    assert all(torch.equal(x[k], x3[k]) for k in ("rgb", "command", "speed", "acceleration"))
    print(f"  preprocess: JPEG q30 1920x270 stitch (mean |diff| {err:.1f}), command + |v| + |a| only")


def test_source_and_flip():
    if not (REPO / ca.AGENT_FILE).exists():
        print(f"  SKIP source check: no {REPO}")
        return
    ca.ensure_repo(REPO)
    agent = (REPO / ca.AGENT_FILE).read_text()
    f = (REPO / ca.FEATURES_FILE).read_text()
    assert "np.concatenate([l0, f0, r0, b0], axis=1)" in f and "// 4" in f and "IMWRITE_JPEG_QUALITY), 30]" in f
    assert "path[:, 1] = -path[:, 1]" in agent and '"speed": torch.linalg.norm(features["status_feature"][:, 4:6])' in agent
    fn = ca.load_traj_from_clapad(REPO)
    path = torch.stack([torch.arange(1, 49).float(), 0.02 * torch.arange(1, 49).float() ** 2], -1)[None]  # bends to +y
    logits = torch.full((1, 1, 4, 7), 5.0)
    bins = torch.tensor([0.0, 2, 4, 6, 8, 10, 12])
    traj = fn({"sdc_traj": path, "speed_logits": logits}, current_speed=4.0, speed_bins=bins)
    assert traj.shape == (8, 2) and float(traj[-1, 1]) < 0 and float(traj[-1, 0]) > 0
    plan = ca.to_plan_tensor(traj[None])
    assert plan.shape == (1, 8, 3) and float(plan[0, -1, 2]) < 0
    print("  source: l0|f0|r0|b0, /4, JPEG 30, y flip; CARLA y-right bend -> NAVSIM y<0 (right), heading < 0")


class _Stored(torch.nn.Module):
    """Stand-in for the lead modules: remembers the constructor device and re-creates the input on it in forward."""

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.conv = torch.nn.Conv2d(3, 4, 1)
        self.plain = torch.zeros(1)  # plain (non-buffer) tensor attribute: net.to() does not move it

    def forward(self, x):
        return self.conv(x.to(self.device)) + self.plain.sum()


def test_move_net_toy_meta():
    """Simulate the T4 failure without a GPU: constructed on cpu, moved to 'meta' (stands in for cuda)."""
    net = torch.nn.Sequential(_Stored(torch.device("cpu")))
    net.to("meta")
    x = torch.zeros(1, 3, 2, 2, device="meta")
    try:
        net(x)
    except NotImplementedError:
        pass  # the stored cpu device pulled the meta input back to the cpu: the exact bug
    else:
        raise AssertionError("bare .to() should have reproduced the stored-device bug")
    ca.move_net(net, "meta")
    assert set(ca.stored_devices(net).values()) == {"meta"}, ca.stored_devices(net)
    assert net(x).device.type == "meta"
    # on cpu it is a no-op
    cpu = torch.nn.Sequential(_Stored(torch.device("cpu")))
    before = cpu(torch.ones(1, 3, 2, 2))
    ca.move_net(cpu, "cpu")
    assert torch.equal(before, cpu(torch.ones(1, 3, 2, 2)))
    print("  move_net toy: bare .to(meta) reproduces the cpu-bounce, move_net fixes it, cpu is a no-op")


def test_move_net_real_architecture_meta():
    """The real TFv6 (lead repo + config.json, random weights) built on cpu like load_model, moved to meta: every
    stored device attribute / plain tensor / parameter / buffer must follow, and the whole net forward must run there."""
    cfg_file = CACHE / "weights" / "clapad" / "config.json"
    if not (REPO / "lead" / "tfv6" / "tfv6.py").exists() or not cfg_file.exists():
        print("  SKIP real-architecture meta test (needs cache/clapad-repo and cache/weights/clapad/config.json)")
        return
    import json
    import adapters.ltf as ltf
    ca.install_stubs()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from lead.training.config_training import TrainingConfig
    from lead.tfv6.tfv6 import TFv6
    cfg = TrainingConfig(json.loads(cfg_file.read_text()))
    cfg.use_mixed_precision_training = False
    with ltf.no_pretrained_download():
        net = TFv6(torch.device("cpu"), cfg)
    net.float().eval()
    data = {"rgb": torch.zeros(1, 3, ca.CAM_H, ca.CAM_W * 4), "command": torch.tensor([[0.0, 1.0, 0.0, 0.0]]),
            "speed": torch.zeros(1, 1), "acceleration": torch.zeros(1, 1)}
    with torch.inference_mode():
        ref = net(data).pred_clapad["sdc_traj"].clone()  # cpu reference, before move_net
    assert set(ca.stored_devices(net).values()) == {"cpu"}
    ca.move_net(net, "cpu")
    with torch.inference_mode():
        assert torch.equal(ref, net(data).pred_clapad["sdc_traj"]), "move_net must not change cpu outputs"
    net.to("meta")
    stale = [k for k, v in ca.stored_devices(net).items() if v != "meta"]
    assert stale and any(k.endswith("backbone.device") for k in stale), stale  # the bug: stored cpu devices after .to()
    mdata = {k: v.to("meta") for k, v in data.items()}
    try:
        with torch.inference_mode():
            net(mdata)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("bare .to(meta) should have bounced the image back to the cpu")
    ca.move_net(net, "meta")
    left = {k: v for k, v in ca.stored_devices(net).items() if v != "meta"}
    assert not left, left
    with torch.inference_mode():
        out = net(mdata)
    assert out.pred_clapad["sdc_traj"].device.type == "meta"
    print(f"  move_net real TFv6: {len(stale)} stale stored devices/tensors after bare .to(), 0 after move_net; "
          "net forward runs on meta; cpu output bit-identical")


def test_real_checkpoint_cpu():
    if os.environ.get("CLAPAD_CPU_FORWARD", "") != "1":
        print("  SKIP real checkpoint (set CLAPAD_CPU_FORWARD=1)")
        return
    torch.set_num_threads(int(os.environ.get("HYDRA_THREADS", "4")))
    t0 = time.time()
    ad = make_adapter("clapad", CACHE).open()
    print(f"  load {time.time() - t0:.1f} s: {ad.info['weights_matched']}, params {ad.info['params']:,}, "
          f"stubs {ad.info['stubbed_imports']}, speed bins {ad.info['speed_bins']}")
    assert ad.info["weights_matched"] == "1349/1349" and ad.info["device"] == "cpu"
    assert set(ca.stored_devices(ad.net).values()) == {"cpu"}
    world = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(world, "clapad")
    renderer = ms.Renderer(world, CACHE / "mars")
    fr = [{cam.name: renderer.render(car, cam) for cam in ms.rover_cams("clapad")}]
    assert ms.LIDAR_KEY not in fr[0] and set(fr[0]) == set(ca.CAMS)
    out = {}
    for name, cmd in (("RIGHT", RIGHT), ("LEFT", LEFT), ("STRAIGHT", STRAIGHT)):
        inputs = ad.preprocess(fr, {**EGO, "command": cmd, "velocity": [4.0, 0.0], "acceleration": [0.0, 0.0]})
        t0 = time.time()
        t1, e1 = ad.forward(inputs)
        sec = time.time() - t0
        plan = ad.to_plan(t1)
        assert t1.shape == (1, 8, 2) and torch.isfinite(t1).all() and plan.trajectory.shape == (1, 8, 3)
        out[name] = t1
        print(f"  real {name} 4 m/s -> end {[round(v, 3) for v in plan.trajectory[0, -1].tolist()]}, "
              f"safe bins {e1['safe_bin_scores']}, CPU {sec:.2f} s/call ({torch.get_num_threads()} threads)")
    t2, _ = ad.forward(inputs)
    assert torch.equal(out["STRAIGHT"], t2)
    single = ad.single()
    assert single["state"] == "loaded" and single["poses"] == 8 and len(single["command"]) == 3


def main() -> None:
    tests = [test_registry_entry, test_preprocess_inputs_only, test_source_and_flip, test_move_net_toy_meta,
             test_move_net_real_architecture_meta, test_real_checkpoint_cpu]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
