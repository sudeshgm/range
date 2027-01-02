#!/usr/bin/env python3
"""CPU checks for the TCP (Bench2Drive) adapter. No GPU.

  python3 gpu_jobs/mars-three/test_tcp.py            # all checks; the real-checkpoint forward runs if
                                                     # cache/weights/tcp/tcp_b2d.ckpt exists (TCP_CPU_FORWARD=0 skips)
Checks:
  - the registry rig equals the agent's sensors() (parsed from the pinned tcp_b2d_agent.py), CARLA axes converted
  - preprocess image == the agent's own tick() code run verbatim (JPEG q20, crops, stitch, interpolate, byte) and
    torchvision ToTensor + Normalize, bit for bit
  - command map, state layout (speed / 12, target y flipped to CARLA right), to_plan (y flip, tangent heading)
  - route.carla_target_point: spacing / distance range, mirror symmetry, no dependence on ROUTE_CMD
  - replan interval min(4 s, horizon): tcp 4 rows of 0.5 s; PLAN_HOLD past 2 s refused; NAVSIM rovers unchanged
  - real checkpoint: 288/288, finite, and the waypoints follow the target point's side (sign of the frame mapping)
"""

from __future__ import annotations

import ast
import contextlib
import math
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
import sanity  # noqa: E402
import adapters.tcp as T  # noqa: E402
from adapters.base import make_adapter  # noqa: E402

CACHE = JOB / "cache"


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def repo() -> Path:
    return T.ensure_repo(CACHE / "bench2drivezoo-tcp")


def agent_source() -> str:
    return (repo() / "team_code" / "tcp_b2d_agent.py").read_text()


def test_rig_matches_agent():
    tree = ast.parse(agent_source())
    sensors = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sensors":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and getattr(sub.targets[0], "id", "") == "sensors":
                    sensors = ast.literal_eval(sub.value)
    cams = {s["id"]: s for s in sensors if s["type"] == "sensor.camera.rgb"}
    pairs = {"cam_l0": "CAM_FRONT_LEFT", "cam_f0": "CAM_FRONT", "cam_r0": "CAM_FRONT_RIGHT"}
    for c in registry.get("tcp").cams:
        s = cams[pairs[c.name]]
        # CARLA: x forward, y right, yaw clockwise; ours: forward, left, yaw left-positive, up above the ground
        assert (c.width, c.height, c.fov_deg) == (s["width"], s["height"], s["fov"]), c.name
        assert (c.forward, c.left, c.up, c.yaw_deg, c.pitch_deg) == (s["x"], -s["y"], s["z"], -s["yaw"], s["pitch"]), c.name
        assert s["roll"] == 0.0
        cam = ms.rover_cams("tcp")[[x.name for x in registry.get("tcp").cams].index(c.name)]
        assert abs(cam.fx - 800.0 / math.tan(math.radians(35.0))) < 1e-9 and (cam.cx, cam.cy) == (800.0, 450.0)
    print("  rig == tcp_b2d_agent.sensors() (CAM_FRONT_LEFT/FRONT/RIGHT, 1600x900 fov 70)")


def official_tick_image(front_left, front, front_right) -> np.ndarray:
    """The agent's tick() lines from `encode_param = ...` to `rgb = rgb.squeeze(...)`, executed verbatim (the inputs
    stand for the RGB arrays after its cv2.cvtColor)."""
    import cv2

    src = agent_source().splitlines()
    a = next(i for i, l in enumerate(src) if "encode_param = " in l)
    b = next(i for i, l in enumerate(src) if "rgb = rgb.squeeze(0).permute(1, 2, 0).byte().numpy()" in l)
    code = textwrap.dedent("\n".join(src[a:b + 1]))
    ns = {"cv2": cv2, "np": np, "torch": torch, "front_img": front.copy(), "front_left_img": front_left.copy(),
          "front_right_img": front_right.copy()}
    exec(compile(code, "tcp_b2d_agent.tick", "exec"), ns)  # noqa: S102 - pinned official code
    return ns["rgb"]


def test_preprocess_equals_official():
    from torchvision import transforms

    T.ensure_deps(CACHE)
    g = np.random.default_rng(3)
    for trial in range(2):
        if trial == 0:
            imgs = {c.name: g.integers(0, 256, (900, 1600, 3), dtype=np.uint8) for c in ms.rover_cams("tcp")}
        else:  # smooth images (closer to renders): gradients + noise
            yy, xx = np.mgrid[0:900, 0:1600]
            imgs = {n: np.clip(np.stack([xx / 7 + k * 30, yy / 4, (xx + yy) / 10], -1) + g.normal(0, 4, (900, 1600, 3)),
                               0, 255).astype(np.uint8) for k, n in enumerate(T.CAMS)}
        ours = T.stitch(imgs)
        ref = official_tick_image(imgs["cam_l0"], imgs["cam_f0"], imgs["cam_r0"])
        assert ours.shape == (256, 900, 3) and np.array_equal(ours, ref), trial
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=list(T.MEAN), std=list(T.STD))])
        assert torch.equal(T.image_tensor(ours), tf(ref).unsqueeze(0)), trial
    print("  preprocess == the agent's tick() code + torchvision transform, bit for bit")


def test_inputs_and_plan():
    for c in (route.LEFT, route.RIGHT, route.STRAIGHT, route.UNKNOWN):
        assert T.carla_command(c) == 3
    assert T.carla_command(route.LEFT, "left") == 0 and T.carla_command(route.RIGHT, "right") == 1
    assert T.carla_command(route.STRAIGHT, "straight") == 2
    st = T.state_tensor(6.0, [20.0, -3.0], 1)
    assert st.tolist() == [[0.5, 20.0, -3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    a = make_adapter("tcp", CACHE)
    a.prepare_preprocess()
    frames = [{c.name: np.zeros((c.height, c.width, 3), np.uint8) for c in ms.rover_cams("tcp")}]
    ego = {"command": route.RIGHT, "velocity": [3.0, 0.2], "acceleration": [0.0, 0.0], "history": [],
           "target_point": [25.0, 4.0]}  # 4 m to the LEFT in our frame
    inp = a.preprocess(frames, ego)
    assert inp["state"].tolist() == [[0.25, 25.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    assert inp["target_point"].tolist() == [[25.0, -4.0]] and inp["carla_command"] == "LANEFOLLOW"
    junction = a.preprocess(frames, {**ego, "junction_command": "right"})
    assert junction["state"].tolist() == [[0.25, 25.0, -4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    assert junction["carla_command"] == "RIGHT"
    assert tuple(inp["image"].shape) == (1, 3, 256, 900)
    raw = torch.tensor([[[2.0, 0.5], [4.0, 1.5], [6.0, 3.0], [8.0, 5.0]]])  # CARLA: drifting right
    plan = a.to_plan(raw)
    assert plan.dt == 0.5 and plan.heading_source == "derived_tangent" and tuple(plan.trajectory.shape) == (1, 4, 3)
    tr = plan.trajectory[0].tolist()
    assert [p[:2] for p in tr] == [[2.0, -0.5], [4.0, -1.5], [6.0, -3.0], [8.0, -5.0]]
    assert abs(tr[0][2] - math.atan2(-0.5, 2.0)) < 1e-6 and abs(tr[3][2] - math.atan2(-2.0, 2.0)) < 1e-6
    # sanity mirror flips the target point's y and is an involution
    m = sanity.mirror_ego(ego)
    assert m["target_point"] == [25.0, -4.0] and sanity.mirror_ego(m) == ego
    print("  command map, state (speed/12, target y -> CARLA right), to_plan (y flip, tangent heading), mirror")


def test_carla_target_point():
    world = ms.World()
    pts = route.carla_route_points(world)
    assert pts[0] == ms.FINISH_S and all(abs((b - a) - 52.0) < 1e-9 for a, b in zip(pts[:-1], pts[1:]) if b > a)
    car = ms.Car.spawn(world, "tcp")
    # the target point exists only for route_target "carla" (tcp); every NAVSIM rover's ego status is the NAVSIM one
    import infer
    navsim_keys = ["acceleration", "command", "history", "velocity"]
    for name in registry.names():
        spec = registry.get(name)
        ego = infer.EgoTrack(car, spec.route, spec.route_target).status(world, car)
        assert sorted(ego) == (sorted(navsim_keys + ["target_point"]) if name == "tcp" else navsim_keys), (name, ego)
    assert "target_point" not in infer.EgoTrack(car).status(world, car)
    dists = []
    for i in range(0, world.n, 3):
        c = sanity.car_at(world, i, "tcp", 4.0)
        tp = route.carla_target_point(world, c)
        d = math.hypot(*tp)
        dists.append(d)
        assert 4.0 < d <= 52.0 + 1.4 + 2.5, (i, tp)
        assert tp[0] > 0.0, (i, tp)  # always ahead of the GNSS point on the centreline
        # route geometry only: the same for every ROUTE_CMD mode
        for mode in ("route", "straight", "turn"):
            with env(ROUTE_CMD=mode):
                assert route.carla_target_point(world, c) == tp
    assert min(dists) < 8.0 and max(dists) > 45.0
    # lateral offset moves the target with the ego (it is a route point in the ego frame, like CARLA's)
    q = world.project(car.x, car.z)
    shifted = ms.Car(id="tcp", x=car.x + 2.0 * q["lx"], z=car.z + 2.0 * q["lz"], yaw=car.yaw, v=0.0, h=car.h, prevH=car.h)
    a, b = route.carla_target_point(world, car), route.carla_target_point(world, shifted)
    assert abs((a[1] - b[1]) - 2.0) < 0.3, (a, b)
    print(f"  carla target point: 52 m cuts from the finish line, distance {min(dists):.1f}..{max(dists):.1f} m, "
          "independent of ROUTE_CMD")


def test_replan_interval():
    with env(PLAN_HOLD=None):
        assert infer.plan_hold_rows(0.5) == 8
        assert infer.plan_hold_rows(0.5, 40 * 0.1) == 8
        assert infer.plan_hold_rows(0.5, 4 * 0.5) == 4
    with env(PLAN_HOLD="2"):
        assert infer.plan_hold_rows(0.5, 2.0) == 2
    with env(PLAN_HOLD="8"):
        try:
            infer.plan_hold_rows(0.5, 2.0)
        except SystemExit:
            pass
        else:
            raise AssertionError("PLAN_HOLD=8 accepted for a 2 s plan")
    print("  replan interval: min(4 s, horizon) -> tcp every 2 s (4 rows); NAVSIM rovers 4 s")


def test_real_forward():
    if os.environ.get("TCP_CPU_FORWARD", "1") == "0":
        print("  SKIP real forward (TCP_CPU_FORWARD=0)")
        return
    ckpt = CACHE / "weights" / "tcp" / T.CKPT_FILE
    if not ckpt.is_file():
        print(f"  SKIP real forward ({ckpt} missing)")
        return
    a = make_adapter("tcp", CACHE)
    a.open()
    assert a.info["weights_matched"] == "288/288" and a.info["params"] == 26593444
    img = T.image_tensor(np.full((256, 900, 3), 110, np.uint8))
    ys = {}
    for side, y in (("right", 6.0), ("left", -6.0)):
        tgt = [20.0, y]
        wp, extra = T.forward(a.model, a.model_mod, img, T.state_tensor(4.0, tgt, T.CARLA_LANEFOLLOW),
                              torch.tensor([tgt]))
        assert torch.isfinite(wp).all() and "model_control_unused" in extra
        ys[side] = float(a.to_plan(wp).trajectory[0, -1, 1])
    # a CARLA-right target -> plan ends to the right (NAVSIM y < 0), and the other way round
    assert ys["right"] < -1.0 and ys["left"] > 1.0, ys
    print(f"  real checkpoint 288/288; target 6 m right -> plan y_end {ys['right']:.2f} m, left -> {ys['left']:.2f} m")


def main() -> None:
    tests = [test_rig_matches_agent, test_preprocess_equals_official, test_inputs_and_plan, test_carla_target_point,
             test_replan_interval, test_real_forward]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"OK {len(tests)} tests")


if __name__ == "__main__":
    main()
