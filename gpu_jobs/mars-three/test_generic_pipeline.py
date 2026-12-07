#!/usr/bin/env python3
"""CPU sanity tests for the generic rover pipeline (registry.py, adapters/, plan.py, route.py, provenance.py).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_generic_pipeline.py

No weights, no GPU, no network. The FROZEN_* functions are verbatim copies of the pre-refactor infer.py / mars_scene.py
code (origin/main ca44752), so "behaviour unchanged" is checked against the old code itself, not against a re-derivation.
The loop tests (EgoTrack command, replay) build the Hellas World and need a fresh hellas.json, like test_mars_finish.py.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import plan as plan_mod  # noqa: E402
import provenance  # noqa: E402
import registry  # noqa: E402
import replay  # noqa: E402
import route  # noqa: E402
from adapters.base import Adapter, adapter_class, legacy_single_command, make_adapter  # noqa: E402

LEFT, STRAIGHT, RIGHT, UNKNOWN = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]


# ---------------------------------------------------------------- frozen pre-refactor code (ca44752)

def FROZEN_route_command(world, car) -> list[float]:
    i = world.project_index(car.x, car.z)
    j = (i + 10) % world.n
    lx, lz = -math.cos(car.yaw), math.sin(car.yaw)
    lateral = (world.sx[j] - car.x) * lx + (world.sz[j] - car.z) * lz
    if lateral > 2.0:
        return [1.0, 0.0, 0.0, 0.0]
    if lateral < -2.0:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 1.0, 0.0, 0.0]


def FROZEN_pose_at(trajectory: torch.Tensor, t: float) -> list[float]:
    traj = trajectory[0].double().tolist()
    times = [0.0] + [0.5 * (k + 1) for k in range(len(traj))]
    poses = [[0.0, 0.0, 0.0]] + traj
    t = min(max(t, 0.0), times[-1])
    for k in range(1, len(times)):
        if t <= times[k] + 1e-9:
            u = (t - times[k - 1]) / (times[k] - times[k - 1])
            return [a + (b - a) * u for a, b in zip(poses[k - 1], poses[k])]
    return poses[-1]


def FROZEN_basis(yaw):
    return -math.sin(yaw), -math.cos(yaw), -math.cos(yaw), math.sin(yaw)


def FROZEN_ego_to_world(anchor, pose):
    fx, fz, lx, lz = FROZEN_basis(anchor[2])
    return [anchor[0] + pose[0] * fx + pose[1] * lx, anchor[1] + pose[0] * fz + pose[1] * lz, anchor[2] + pose[2]]


def FROZEN_world_to_ego(car, target):
    fx, fz, lx, lz = FROZEN_basis(car.yaw)
    dx, dz = target[0] - car.x, target[1] - car.z
    return [dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(target[2] - car.yaw, 2 * math.pi)]


def FROZEN_command(trajectory):
    pose = trajectory[0, 0]
    steer = float(max(-1.0, min(1.0, pose[2].item() / 0.4)))
    speed = float(torch.linalg.norm(pose[:2]).item() / 0.5)
    if speed < 0.4:
        return [round(steer, 3), 0.0, 1.0]
    throttle = float(max(0.0, min(1.0, speed / 6.0)))
    return [round(steer, 3), round(throttle, 3), 0.0]


FROZEN_SPAWN_BACK = {"djepa": 16.0, "ipad": 16.0, "sgdrive": 16.0}  # plant.ts spawnCars since 57d4cb9
FROZEN_HISTORY_FRAMES = {"djepa": 2, "ipad": 1, "sgdrive": 4}
FROZEN_SHAS = {"djepa": "548bb8215e3aae18e162a0f12f1ba83b4d3eb57e", "ipad": "78f990a20cf07d4eebe301399c1161ce7fdb4b59",
               "sgdrive": "d25cdce3f12e2dc8828d5db6a6add2f5dcad87f8"}
FROZEN_DIGESTS = {
    "ipad/navsim.ckpt": "aa0c6eb493c9641070829732df51da0ecfc7ace0b0dc974682f241d2594db82d",
    "sgdrive/stage1/model.safetensors": "0a483311eff40bd6f058c0d6c8d84f467d0faec31f1d2581e03f08f891c5a00f",
    "sgdrive/stage3_rl.ckpt": "028f1e0ba974a890214e3a820790fbb4ac2ebe304f989f14553aacbc6f6cfe98",
}


def FROZEN_rover_cams(rover):
    nc = ms.navsim_cam
    if rover == "djepa":
        return [nc("cam_f0", 512, 256, crop_top=28, crop_bottom=28, forward=1.05)]
    if rover == "ipad":
        return [nc(n, 768, 432, yaw_deg=y) for n, y in (("cam_b0", 180.0), ("cam_f0", 0.0), ("cam_l0", 55.0),
                                                       ("cam_r0", -55.0))]
    if rover == "sgdrive":
        return [nc("cam_f0", 960, 540, forward=1.05)]
    raise ValueError(rover)


def FROZEN_ipad_rig(width=1024, height=256, shape=None):
    sx, sy = width / 1920.0, height / 1080.0
    k = torch.tensor([[1545.0 * sx, 0.0, 960.0 * sx, 0.0], [0.0, 1545.0 * sy, 560.0 * sy, 0.0],
                      [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    mats = []
    for yaw_deg in (180.0, 0.0, 55.0, -55.0):
        yaw = math.radians(yaw_deg)
        fwd = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], dtype=torch.float64)
        right = torch.tensor([math.sin(yaw), -math.cos(yaw), 0.0], dtype=torch.float64)
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        s2l = torch.eye(4, dtype=torch.float64)
        s2l[:3, 0], s2l[:3, 1], s2l[:3, 2] = right, down, fwd
        s2l[:3, 3] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        mats.append(k @ torch.linalg.inv(s2l))
    lidar2img = torch.stack(mats).float()[None]
    img_h, img_w = shape or (height, width)
    return lidar2img, torch.tensor([[img_h, img_w, 3]] * 4, dtype=torch.float32)[None]


def FROZEN_djepa_inputs(frames, ego):
    cmd = torch.tensor(ego["command"], dtype=torch.float32)
    vel = torch.tensor(ego["velocity"], dtype=torch.float32)
    acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
    prev = torch.from_numpy(frames[-2]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
    cur = torch.from_numpy(frames[-1]["cam_f0"].copy()).float().permute(2, 0, 1) / 255.0
    return torch.stack([prev, cur], dim=1)[None], torch.cat([cmd, vel, acc])[None]


def FROZEN_ipad_inputs(frames, ego):
    vel = torch.tensor(ego["velocity"], dtype=torch.float32)
    acc = torch.tensor(ego["acceleration"], dtype=torch.float32)
    cmd = torch.tensor(ego["command"], dtype=torch.float32)
    mean = torch.tensor((123.675, 116.28, 103.53)).view(3, 1, 1)
    std = torch.tensor((58.395, 57.12, 57.375)).view(3, 1, 1)
    out = []
    for name in ("cam_b0", "cam_f0", "cam_l0", "cam_r0"):
        t = torch.from_numpy(frames[-1][name].copy()).float().permute(2, 0, 1).flip(0)
        t = (t - mean) / std
        h, w = t.shape[1:]
        t = torch.nn.functional.pad(t, (0, -(-w // 32) * 32 - w, 0, -(-h // 32) * 32 - h), value=0.0)
        out.append(t)
    return torch.stack(out)[None].contiguous(), torch.cat([torch.zeros(3), vel, acc, cmd])[None, None]


# ---------------------------------------------------------------- helpers

@contextlib.contextmanager
def env(**kwargs):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def rand_traj(rng: random.Random, n: int = 8) -> torch.Tensor:
    return torch.tensor([[[rng.uniform(-5, 20), rng.uniform(-6, 6), rng.uniform(-3.5, 3.5)] for _ in range(n)]],
                        dtype=torch.float32)


def rand_frames(rover: str, n: int, seed: int = 0) -> list[dict]:
    g = np.random.default_rng(seed)
    cams = ms.rover_cams(rover)
    return [{c.name: g.integers(0, 256, (c.height, c.width, 3), dtype=np.uint8) for c in cams} for _ in range(n)]


EGO = {"command": [0.0, 0.0, 1.0, 0.0], "velocity": [1.2345, -0.01], "acceleration": [0.3, 0.02],
       "history": [[-1.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [-0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]}


def car(x, z, yaw):
    return ms.Car(id="djepa", x=x, z=z, yaw=yaw)


# ---------------------------------------------------------------- frame conventions

def test_frame_conventions():
    rng = random.Random(1)
    for _ in range(2000):
        yaw = rng.uniform(-10, 10)
        assert plan_mod.basis(yaw) == FROZEN_basis(yaw) == infer._basis(yaw)
        fx, fz, lx, lz = plan_mod.basis(yaw)
        assert abs(fx * lx + fz * lz) < 1e-12 and abs(math.hypot(fx, fz) - 1) < 1e-12
        anchor = (rng.uniform(-300, 300), rng.uniform(-300, 300), yaw)
        pose = [rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-3, 3)]
        w = plan_mod.ego_to_world(anchor, pose)
        assert w == FROZEN_ego_to_world(anchor, pose) == infer.ego_to_world(anchor, pose)
        c = car(*anchor)
        back = plan_mod.world_to_ego(c, w)
        assert back == FROZEN_world_to_ego(c, w) == infer.world_to_ego(c, w)
        assert all(abs(a - b) < 1e-9 for a, b in zip(back[:2], pose[:2]))
        assert abs(math.remainder(back[2] - pose[2], 2 * math.pi)) < 1e-9
    # NAVSIM ego frame: +x ahead, +y to the LEFT, heading left-positive. The plant turns left when yaw grows.
    c = car(0.0, 0.0, 0.0)  # yaw 0 faces world -z; ego left is world -x
    assert plan_mod.ego_to_world((0.0, 0.0, 0.0), [1.0, 0.0, 0.0])[:2] == [-0.0, -1.0]
    assert plan_mod.ego_to_world((0.0, 0.0, 0.0), [0.0, 1.0, 0.0])[:2] == [-1.0, 0.0]
    assert plan_mod.world_to_ego(c, [-1.0, 0.0, 0.3]) == [0.0, 1.0, 0.3]
    # nuScenes LiDAR planning frame (x right, y forward; VAD, UniAD) -> NAVSIM
    assert plan_mod.nusc_lidar_to_navsim([[0.0, 5.0], [1.0, 0.0], [-1.0, 2.0]]) == [[5.0, -0.0], [0.0, -1.0], [2.0, 1.0]]
    assert plan_mod.offsets_to_absolute([[1, 0], [1, 0.5], [0.5, -0.5]]) == [[1, 0], [2, 0.5], [2.5, 0.0]]
    h = plan_mod.derive_heading([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 1.0]])
    assert [p[2] for p in h] == [0.0, 0.0, math.pi / 2, math.pi / 2]  # left turn = +; zero-length keeps the last


# ---------------------------------------------------------------- command mapping

def test_command_mapping():
    world = ms.World()
    s = world.s
    counts = {"left": 0, "straight": 0, "right": 0}
    for i in range(world.n):
        yaw0 = math.atan2(-s["tx"][i], -s["tz"][i])
        for lat in (-6.0, -2.5, -2.01, -1.99, 0.0, 1.99, 2.01, 2.5, 6.0):
            for dyaw in (0.0, 0.3, -0.3):
                c = ms.Car(id="djepa", x=float(s["x"][i] + s["lx"][i] * lat), z=float(s["z"][i] + s["lz"][i] * lat),
                           yaw=yaw0 + dyaw)
                want = FROZEN_route_command(world, c)
                assert route.navsim4(world, c) == want
                assert route.command("navsim4", world, c) == want
                assert infer.mars_route_command(world, c) == want
                assert infer.EgoTrack(c).status(world, c)["command"] == want
                counts[route.navsim4_name(want)] += 1
    assert all(counts.values()), counts  # the sweep reached every command
    assert route.mirror_navsim4(LEFT) == RIGHT and route.mirror_navsim4(RIGHT) == LEFT
    assert route.mirror_navsim4(STRAIGHT) == STRAIGHT and route.mirror_navsim4(UNKNOWN) == UNKNOWN
    # VAD / nuScenes order is (right, left, straight)
    assert route.navsim4_to_nusc3(RIGHT) == [1.0, 0.0, 0.0]
    assert route.navsim4_to_nusc3(LEFT) == [0.0, 1.0, 0.0]
    assert route.navsim4_to_nusc3(STRAIGHT) == [0.0, 0.0, 1.0] == route.navsim4_to_nusc3(UNKNOWN)
    try:
        route.command("bogus", world, car(0, 0, 0))
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown route kind accepted")
    print(f"  command sweep: {counts}")


# ---------------------------------------------------------------- plan resampling

def test_plan_resampling():
    rng = random.Random(2)
    for _ in range(200):
        traj = rand_traj(rng)
        p = plan_mod.Plan(trajectory=traj, dt=0.5, frame="navsim_ego")
        for k in range(0, 121):
            t = k * 0.05 - 0.5  # includes t < 0 and t > 4 s
            want = FROZEN_pose_at(traj, t)
            assert plan_mod.pose_at(traj, t) == want == infer.pose_at(traj, t) == p.pose_at(t)
        poses = traj[0].double().tolist()
        for k in range(8):  # identity at the grid points, linear at midpoints, clamped beyond the horizon
            assert plan_mod.pose_at(traj, 0.5 * (k + 1)) == poses[k]
        mid = plan_mod.pose_at(traj, 0.75)
        assert all(abs(m - (a + b) / 2) < 1e-12 for m, a, b in zip(mid, poses[0], poses[1]))
        assert plan_mod.pose_at(traj, 9.0) == poses[-1] and plan_mod.pose_at(traj, -1.0) == [0.0, 0.0, 0.0]
    # resample: native grid is the identity; a 0.1 s plan lands on the 0.5 s grid; nothing beyond the last time
    times = [0.5 * (k + 1) for k in range(8)]
    poses = [[float(k), 0.1 * k, 0.05 * k] for k in range(1, 9)]
    t2, p2 = plan_mod.resample(times, poses, 0.5)
    assert t2 == times and all(max(abs(a - b) for a, b in zip(x, y)) < 1e-12 for x, y in zip(p2, poses))
    fine_t = [0.1 * (k + 1) for k in range(32)]  # 3.2 s
    fine_p = [[2.0 * t, 0.0, 0.0] for t in fine_t]
    t3, p3 = plan_mod.resample(fine_t, fine_p, 0.5)
    assert len(t3) == 6 and all(abs(p[0] - 2.0 * t) < 1e-9 for t, p in zip(t3, p3))
    _, p4 = plan_mod.resample([1.0, 2.0], [[1.0, 0.0, 3.0], [2.0, 0.0, -3.0]], 1.0)  # heading wraps through pi
    assert abs(p4[1][2] - (2 * math.pi - 3.0)) < 1e-12
    for bad in ([], [0.0, 1.0], [1.0, 1.0]):
        try:
            plan_mod.resample(bad, [[0, 0, 0]] * len(bad), 0.5)
        except ValueError:
            continue
        raise AssertionError(f"resample accepted times {bad}")


# ---------------------------------------------------------------- provenance

class StubAdapter(Adapter):
    """Adapter contract without a model: forward returns a fixed plan."""

    def __init__(self, traj):
        super().__init__(registry.get("djepa"), Path(tempfile.gettempdir()))
        self.traj = traj

    def setup(self):
        pass

    def load(self):
        pass

    def preprocess(self, frames, ego):
        return {"image": torch.zeros(1, 3, 2, 4, 4), "status": torch.tensor([ego["velocity"]])}

    def forward(self, inputs):
        return self.traj, {"note": "stub"}


def test_provenance():
    rng = random.Random(3)
    traj = rand_traj(rng)
    a = StubAdapter(traj).open()
    plan, extra, rec = a.step([], EGO)
    assert extra == {"note": "stub"} and torch.equal(plan.trajectory, traj)
    assert rec["adapter"] == "StubAdapter" and rec["repo_sha"] == FROZEN_SHAS["djepa"] and rec["forward_index"] == 1
    assert rec["raw"]["shape"] == [1, 8, 3] and rec["inputs"]["image"]["shape"] == [1, 3, 2, 4, 4]
    assert provenance.check_record(rec, a.to_plan) == []
    rt = json.loads(provenance.dumps(rec))  # JSON keeps float32 values exactly
    assert torch.equal(torch.tensor(rt["raw"]["values"], dtype=torch.float32), traj)
    assert provenance.check_record(rt, a.to_plan) == []
    edited = json.loads(json.dumps(rec))
    edited["raw"]["values"][0][3][1] += 1e-3
    assert "raw values do not match the raw sha256" in provenance.check_record(edited, a.to_plan)
    edited = json.loads(json.dumps(rec))
    edited["plan_sha256"] = "0" * 64
    assert "plan is not to_plan(raw)" in provenance.check_record(edited, a.to_plan)
    _, _, rec2 = a.step([], {**EGO, "velocity": [9.0, 0.0]})
    assert rec2["forward_index"] == 2 and rec2["inputs"]["status"] != rec["inputs"]["status"]
    assert rec2["raw"]["sha256"] == rec["raw"]["sha256"]


# ---------------------------------------------------------------- registry == old literals

def check_spawn_slots_vs_plant_ts():
    """registry spawn_back must equal the three-car slots written in src/range/plant.ts, and hellas.json's baked
    spawn must sit that far before the finish posts on the centreline."""
    import re

    text = (JOB.parents[1] / "src" / "range" / "plant.ts").read_text()
    block = re.search(r"order\.length === 3\s*\?\s*\[(.*?)\]\s*:", text, re.S).group(1)
    slots = [(float(b), float(l)) for b, l in re.findall(r"back:\s*([-\d.]+),\s*lat:\s*([-\d.]+)", block)]
    assert len(slots) == 3, slots
    order = list(ms.World().spawn)
    assert order == ["djepa", "ipad", "sgdrive"], order  # slot k is car k in baked order
    for rover, (back, lat) in zip(order, slots):
        assert registry.get(rover).spawn_back == back and lat == 0.0, (rover, back, lat)
    world = ms.World()
    for rover in order:
        with env(SAME_START=None):
            car_ = ms.Car.spawn(world, rover)
        assert abs(car_.prevS - (ms.FINISH_S - registry.get(rover).spawn_back)) < 2.0, (rover, car_.prevS)
        q = world.project(car_.x, car_.z)
        assert q["dist"] < 1.0, (rover, q["dist"])  # on the centreline


def test_registry_matches_old():
    assert registry.names() == ["djepa", "ipad", "sgdrive"]
    assert list(infer.DEFAULT_ROVERS) == ["djepa", "ipad", "sgdrive"]
    assert ms.SPAWN_BACK == FROZEN_SPAWN_BACK
    check_spawn_slots_vs_plant_ts()
    assert infer.HISTORY_FRAMES == FROZEN_HISTORY_FRAMES
    for r in registry.names():
        assert ms.rover_cams(r) == FROZEN_rover_cams(r), r
        spec = registry.get(r)
        assert spec.repo_sha == FROZEN_SHAS[r], r
        assert spec.plan.poses == 8 and spec.plan.dt == 0.5 and spec.route == "navsim4"
        assert issubclass(adapter_class(r), Adapter)
        assert adapter_class(r).single is not Adapter.single, r  # MODE=single kept for every rover
    assert registry.known_digests() == FROZEN_DIGESTS
    import adapters.djepa as dj
    import adapters.ipad as ip
    import adapters.sgdrive as sg
    assert dj.REPO == "https://github.com/linhanwang/Drive-JEPA.git" and dj.HF_REPO == "LinhanWang/Drive-JEPA"
    assert (dj.CKPT_NAME, dj.VITL_NAME) == ("drive_jepa_perception_free_agent_vitl.ckpt", "vitl_merge_3dataset_e50.pt")
    assert ip.IPAD_REPO == "https://github.com/Kguo-cs/iPad.git" and ip.IPAD_CKPT_NAME == "navsim.ckpt"
    assert ip.IPAD_CAMS == ("cam_b0", "cam_f0", "cam_l0", "cam_r0")
    assert ip.IPAD_CAM_YAW_DEG == (180.0, 0.0, 55.0, -55.0)
    assert sg.SG_REPO == "https://github.com/LogosIntelligenceLab/SGDrive.git"
    rng = random.Random(4)
    for _ in range(500):
        traj = rand_traj(rng) * rng.choice([1.0, 0.05])
        assert legacy_single_command(traj) == FROZEN_command(traj)


def test_ipad_rig_flags():
    """The iPad rig is kept exactly as before (Sudesh: do not change it). This test pins it and states the flags."""
    import adapters.ipad as ip

    for args in ((), (768, 432, (448, 768))):
        new = ip.ipad_rig(*args[:2], shape=args[2]) if args else ip.ipad_rig()
        old = FROZEN_ipad_rig(*args[:2], shape=args[2]) if args else FROZEN_ipad_rig()
        assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])
    adapter = make_adapter("ipad", Path(tempfile.gettempdir()))
    adapter.prepare_preprocess()
    assert torch.equal(adapter.rig[0], FROZEN_ipad_rig(768, 432, shape=(448, 768))[0])
    # FLAG 1: every rig camera sits at the lidar origin (translation 0) ...
    l2i, _ = adapter.rig
    for m in l2i[0]:
        assert abs(float(m[2, 3])) < 1e-6  # depth row has no offset: camera centre = lidar origin
    # ... while the renderer puts them 1.45 m up and 0 m forward (NAVSIM's cameras are about 1.5-1.9 m up and
    # offset from the rear-axle lidar origin). FLAG 2: the yaws (b0 180, l0 +55, r0 -55) and f = 1545 px were never
    # checked against a real NAVSIM log's sensor2lidar. Unchanged on purpose; see the step-1 report.
    for c in ms.rover_cams("ipad"):
        assert (c.forward, c.up) == (0.0, 1.45)
    print("  FLAG ipad rig: cameras at the lidar origin (t = 0) vs rendered at up 1.45 m; extrinsics unverified "
          "against NAVSIM (kept unchanged)")


# ---------------------------------------------------------------- adapter preprocess == old inline code

def test_adapter_preprocess_equals_old():
    dj = make_adapter("djepa", Path(tempfile.gettempdir()))
    frames = rand_frames("djepa", 2, seed=5)
    inp = dj.preprocess(frames, EGO)
    img, status = FROZEN_djepa_inputs(frames, EGO)
    assert torch.equal(inp["image"], img) and torch.equal(inp["status"], status) and img.shape == (1, 3, 2, 256, 512)

    ip = make_adapter("ipad", Path(tempfile.gettempdir()))
    ip.prepare_preprocess()
    frames = rand_frames("ipad", 1, seed=6)
    inp = ip.preprocess(frames, EGO)
    cam, ego_t = FROZEN_ipad_inputs(frames, EGO)
    assert torch.equal(inp["camera_feature"], cam) and torch.equal(inp["ego_status"], ego_t)
    assert cam.shape == (1, 4, 3, 448, 768)
    old_rig = FROZEN_ipad_rig(768, 432, shape=(448, 768))
    assert torch.equal(inp["lidar2img"], old_rig[0]) and torch.equal(inp["img_shape"], old_rig[1])

    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        sg = make_adapter("sgdrive", Path(tmp))
        frames = rand_frames("sgdrive", 4, seed=7)
        inp = sg.preprocess(frames, EGO)
        assert inp["ego"] is EGO and [p.name for p in inp["frames"]] == [f"cam_f0_{k}.png" for k in range(4)]
        assert all(p.parent == Path(tmp) / "mars" / "sgdrive_frames" for p in inp["frames"])
        for k, path in enumerate(inp["frames"]):
            old = Path(tmp) / f"old_{k}.png"
            Image.fromarray(frames[k]["cam_f0"]).resize((1920, 1080), Image.BICUBIC).save(old)
            assert path.read_bytes() == old.read_bytes()


# ---------------------------------------------------------------- MODE=single still dispatches

def test_single_dispatch():
    calls = []
    saved = {}
    for r in registry.names():
        cls = adapter_class(r)
        saved[r] = cls.single

        def fake(self, _r=r):
            calls.append((_r, type(self).__name__, self.cache.name))
            return {"state": "loaded", "command": [0.0, 0.0, 1.0], "poses": 8}

        cls.single = fake
    old_job = infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            infer.JOB = Path(tmp)
            for r in registry.names():
                with env(ROVER=r, MODE="single"), contextlib.redirect_stdout(io.StringIO()):
                    infer.main()
                man = json.loads((Path(tmp) / "out" / "manifest.json").read_text())
                assert man["rovers"][r]["state"] == "loaded" and man["mode"] == "single"
                meta = (Path(tmp) / "out" / "run_meta.txt").read_text()
                assert f"sha={registry.get(r).repo_sha}" in meta
            trace = json.loads((Path(tmp) / "out" / "trace.json").read_text())
            assert set(trace["cars"]) == set(registry.names())
    finally:
        infer.JOB = old_job
        for r, fn in saved.items():
            adapter_class(r).single = fn
    assert [c[:2] for c in calls] == [("djepa", "DjepaAdapter"), ("ipad", "IpadAdapter"), ("sgdrive", "SgdriveAdapter")]
    assert all(c[2] == "cache" for c in calls)


# ---------------------------------------------------------------- replay reproducibility

def test_replay_reproducible():
    """A lap through the adapter path logs full-precision provenance; replaying that log reproduces it exactly."""
    rng = random.Random(8)
    plans = [torch.tensor([[[1.0 * (k + 1) + rng.uniform(-0.2, 0.2), rng.uniform(-0.6, 0.6) * (k + 1) / 8,
                             rng.uniform(-0.15, 0.15)] for k in range(8)]], dtype=torch.float32) for _ in range(8)]

    class LapPlanner(replay.AdapterReplayPlanner):
        def __init__(self, cache):
            super().__init__("djepa", [{"raw_plan": p[0].tolist(), "provenance": {"raw": {"values": p.tolist()}}}
                                       for p in plans], cache)

    with env(SAME_START="1", STEPS="32", PLAN_HOLD="8"), tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "trace.json").write_text(json.dumps({"world": "hellas", "dt": 0.5, "cars": {}}))
        with contextlib.redirect_stdout(io.StringIO()):
            infer.run_mars("djepa", cache=out / "cache", out=out, planner=LapPlanner(out / "cache"),
                           renderer=replay.DummyRenderer())
        log = json.loads((out / "mars_djepa.json").read_text())
        rows = json.loads((out / "trace.json").read_text())["cars"]["djepa"]
    assert len(rows) == 32 and len(log["calls"]) == 4 and all("provenance" in c for c in log["calls"])
    assert log["calls"][0]["provenance"]["inputs"]["image"]["shape"] == [1, 3, 2, 256, 512]
    for c, p in zip(log["calls"], plans):
        assert torch.equal(torch.tensor(c["provenance"]["raw"]["values"], dtype=torch.float32), p)
    res = replay.closed_replay(infer, "djepa", log, rows)
    assert res["rows_exact"] == 32 and res["max_pose_diff_m"] == 0.0 and res["world_plan_exact"] == 4, res
    assert res["_steps"] == log["steps"]


def main() -> None:
    tests = [test_frame_conventions, test_command_mapping, test_plan_resampling, test_provenance,
             test_registry_matches_old, test_ipad_rig_flags, test_adapter_preprocess_equals_old, test_single_dispatch,
             test_replay_reproducible]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
