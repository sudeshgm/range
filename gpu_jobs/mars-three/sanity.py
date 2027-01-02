#!/usr/bin/env python3
"""Step-2 GPU sanity job: does each rover's model react to its cameras and its route command the way a driving model
should, and is its camera rig what the renderer draws?  One rover per run, results in out/sanity/<rover>.json.

  MODE=sanity ROVER=djepa python3 gpu_jobs/mars-three/infer.py        # real model, real renderer (GPU box)
  SANITY_STANDIN=1 MODE=sanity ROVER=ipad python3 gpu_jobs/mars-three/infer.py   # CPU dry run, no weights

Inputs are rendered Hellas frames at four centreline states (spawn at rest; the straightest stretch; the strongest
right bend; a left bend only if the route has one, Hellas has none), with ego status from a kinematic stand (4 m/s along the centreline, 2 m between history frames;
at rest at the spawn). Nothing here produces a steer, throttle or brake: the model's plan is only compared with itself
under input changes. Every forward goes through the adapter (preprocess -> forward -> to_plan -> provenance).

Tests (per state unless noted). status is one of pass / warn / fail / info / error:
  determinism   two identical forwards; pass = bit-identical, warn = max diff < 1e-5 m, fail otherwise
  blank_camera  (straight state) black and mid-gray frames: output finite; warn if the plan equals the real-scene
                plan to < 1e-3 m (the model would be ignoring its cameras)
  lidar_zero    (straight state, rovers with a LiDAR) info only: the plan with an empty cloud vs the ray-cast one;
                blank_camera keeps the cloud, the mirror test mirrors it (y -> -y)
  mirror        horizontally flipped frames (l0/r0, l1/r1, l2/r2 swapped when present), mirrored ego (command, v_y,
                a_y, history, tcp's target point y, vad's CAN-bus frames),
                plan mirrored back (y -> -y, heading -> -heading) vs the original plan; warn if the end pose differs
                by more than 1.5 m, or if a strong bend (|y_end| > 3 m) is turned the same way
  command_flip  same frames, command left / straight / right; pass if y_end is ordered left > straight > right and
                left - right > 0.5 m
  straight_road (straight state) plan with the true command: pass if |y_end| <= 1.5 m, |heading_end| <= 0.2 rad and
                x_end >= 4 m
  markers       a small sphere put at known camera-frame points, rendered, found by differencing with the marker-free
                render; its pixel is compared with (a) the renderer's pinhole, (b) NAVSIM's nominal 1920x1080 camera
                (f = 1545, c = 960, 560) with the rover's crop and resize (tcp: CARLA's 1600x900 fov-70 K; vad: the
                nuScenes K x 0.8), and for
                ipad (c) the model's own lidar2img
                (the real NAVSIM rig, registry.NAVSIM_RIG, point in the NAVSIM ego frame) plus the pre-step-3 legacy
                rig for comparison. pass if (a), (b) and, for ipad, (c) agree with the render within 1.5 px
  rig_sensitivity (ipad) plan change vs the NAVSIM rig with the legacy rig (yaw only, translation 0), NAVSIM rotations
                with translation 0, or the ego origin put on the ground (info only)
Thresholds are heuristics written down here and in the output ("criteria"); warn means "look at it", not "broken".
fail is reserved for broken behaviour (non-finite plan, non-deterministic forward, marker test inconsistent).
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import lidar  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
from adapters.base import Adapter, make_adapter  # noqa: E402
from plan import basis  # noqa: E402

SPEED = 4.0          # m/s at the moving states; the frame spacing is SPEED x 0.5 s = 2 m = one centreline sample
SAMPLE_SPACING_M = 2.0
MIRROR_WARN_M = 1.5
STRONG_BEND_M = 3.0
FLIP_MARGIN_M = 0.5
STRAIGHT_Y_M, STRAIGHT_H_RAD, STRAIGHT_X_M = 1.5, 0.2, 4.0
PIXEL_TOL = 1.5
CRITERIA = {
    "determinism": "pass bit-identical; warn max diff < 1e-5; else fail",
    "blank_camera": "fail if non-finite; warn if plan == real-scene plan to < 1e-3 m",
    "mirror": f"warn if end-pose xy error > {MIRROR_WARN_M} m or a bend with |y_end| > {STRONG_BEND_M} m turns the same way",
    "command_flip": f"pass if y_end left > straight > right and left - right > {FLIP_MARGIN_M} m",
    "straight_road": f"pass if |y_end| <= {STRAIGHT_Y_M} m, |h_end| <= {STRAIGHT_H_RAD} rad, x_end >= {STRAIGHT_X_M} m",
    "lidar_zero": "info only (rovers with a LiDAR): plan with the ray-cast cloud vs an empty cloud",
    "markers": f"pass if renderer pinhole, NAVSIM nominal camera and (ipad) the model's NAVSIM rig all match the "
               f"rendered marker within {PIXEL_TOL} px",
}


# ---------------------------------------------------------------- states and inputs

def car_at(world, i: int, rover: str, v: float) -> "ms.Car":
    i %= world.n
    s = world.s
    x, z = float(s["x"][i]), float(s["z"][i])
    yaw = math.atan2(-float(s["tx"][i]), -float(s["tz"][i]))  # plant.ts spawnCars heading
    h = world.height(x, z)
    return ms.Car(id=rover, x=x, z=z, yaw=yaw, v=v, h=h, prevH=h)


def build_states(world, rover: str) -> list[dict]:
    """spawn_rest + the straightest and the strongest-right 20 m look-ahead on the centreline (and the strongest left
    one when the route has any; Hellas does not, so left turns are only reached through the mirror test)."""
    lat = [route.navsim_lateral(world, car_at(world, i, rover, SPEED)) for i in range(world.n)]
    picks = {"straight": min(range(world.n), key=lambda i: abs(lat[i])),
             "right_bend": min(range(world.n), key=lambda i: lat[i])}
    left_max = max(lat)
    if left_max > route.NAVSIM_COMMAND_LATERAL_M:  # Hellas turns right only (max look-ahead lateral < 0); skip if so
        picks["left_bend"] = max(range(world.n), key=lambda i: lat[i])
    states = []
    spawn = ms.Car.spawn(world, rover)
    states.append({"name": "spawn_rest", "cars": [spawn] * 4, "v": 0.0, "sample": world.project_index(spawn.x, spawn.z)})
    for name, i in picks.items():
        cars = [car_at(world, i - 3 + k, rover, SPEED) for k in range(4)]
        states.append({"name": name, "cars": cars, "v": SPEED, "sample": i})
    states[0]["max_left_lookahead_lateral_m"] = round(left_max, 3)
    for st in states:
        car = st["cars"][-1]
        st["route_command"] = route.navsim4(world, car)
        st["lookahead_lateral_m"] = round(route.navsim_lateral(world, car), 3)
        st["pose"] = [round(car.x, 3), round(car.z, 3), round(car.yaw, 4)]
    return states


def ego_for(infer_mod, world, st: dict, command: list[float] | None = None, route_target: str = "",
            can_bus: bool = False) -> dict:
    car = st["cars"][-1]
    track = infer_mod.EgoTrack(car, "navsim4", route_target, can_bus)
    track.poses = [(c.x, c.z, c.yaw) for c in st["cars"]]
    track.vel = (st["v"], 0.0)
    track.acc = (0.0, 0.0)
    # the run's resolved ROUTE_CMD rule (infer.run_mars does the same): unset = "route" (v1), "auto" (SETUP=v2/v3) ->
    # openscene | nusc3s per rover. Without it, SETUP=v3 stopped here with "ROUTE_CMD=auto must be resolved".
    track.rc_mode = route.resolve_mode(route.route_cmd_mode(), car.id)
    if can_bus:  # the kinematic states: constant speed along the centreline, no acceleration, no yaw rate
        track.can = [track.can_frame(c, (st["v"], 0.0), (0.0, 0.0), 0.0) for c in st["cars"]]
    ego = track.status(world, car)
    if command is not None:
        ego["command"] = list(command)
    return ego


def render_frames(renderer, cams, st: dict, need: int, lidar_kind: str = "") -> list[dict]:
    cache: dict[int, dict] = {}
    out = []
    for c in st["cars"][-need:]:
        key = id(c)
        if key not in cache:
            cache[key] = ms.render_frame(renderer, c, cams, lidar_kind)
        out.append(cache[key])
    return out


def mirror_frames(frames: list[dict]) -> list[dict]:
    out = []
    for fr in frames:
        m = {name: (lidar.mirror(img) if name == ms.LIDAR_KEY else np.ascontiguousarray(img[:, ::-1]))
             for name, img in fr.items()}
        for l_, r_ in (("cam_l0", "cam_r0"), ("cam_l1", "cam_r1"), ("cam_l2", "cam_r2")):
            if l_ in m and r_ in m:  # a mirrored left-looking camera is a right-looking one
                m[l_], m[r_] = m[r_], m[l_]
        out.append(m)
    return out


def mirror_ego(ego: dict) -> dict:
    return {"command": route.mirror_navsim4(ego["command"]),
            "velocity": [ego["velocity"][0], -ego["velocity"][1]],
            "acceleration": [ego["acceleration"][0], -ego["acceleration"][1]],
            "history": [[x, -y, -h] for x, y, h in ego["history"]],
            **({"target_point": [ego["target_point"][0], -ego["target_point"][1]]} if "target_point" in ego else {}),
            **({"junction_command": {"left": "right", "right": "left"}.get(
                str(ego["junction_command"]).lower(), ego["junction_command"])}
               if "junction_command" in ego else {}),
            **({"can_bus_frames": [mirror_can_frame(f) for f in ego["can_bus_frames"]], "gravity": ego["gravity"]}
               if "can_bus_frames" in ego else {})}


def mirror_can_frame(f: dict) -> dict:
    """vad's CAN-bus snapshot in the world mirrored about the global X axis: Y -> -Y, yaw -> -yaw, roll -> -roll,
    lateral velocity / acceleration and yaw rate negated."""
    return {"pos": [f["pos"][0], -f["pos"][1], f["pos"][2]], "yaw": -f["yaw"], "pitch": f["pitch"], "roll": -f["roll"],
            "vel": [f["vel"][0], -f["vel"][1]], "acc": [f["acc"][0], -f["acc"][1]], "yaw_rate": -f["yaw_rate"]}


def mirror_traj(traj: torch.Tensor) -> torch.Tensor:
    return traj * torch.tensor([1.0, -1.0, -1.0])


def solid_frames(frames: list[dict], value: int) -> list[dict]:
    """Blank cameras only; a LiDAR cloud is kept (t_lidar_zero tests the LiDAR separately)."""
    return [{name: (img if name == ms.LIDAR_KEY else np.full_like(img, value)) for name, img in fr.items()}
            for fr in frames]


def t_lidar_zero(run: "Runner", frames, ego, base: torch.Tensor) -> dict:
    """Info only (rovers with a LiDAR): the plan with the ray-cast cloud vs with an empty cloud (an all-zero BEV
    histogram, never used for a result). Shows how much the synthesized LiDAR moves the plan."""
    cloud = frames[-1][ms.LIDAR_KEY]
    empty = [{**fr, ms.LIDAR_KEY: np.zeros((0, 3), np.float32)} for fr in frames]
    plan, prov = run.plan(empty, ego)
    above = int((cloud[:, 2] > 0.2).sum()) if len(cloud) else 0
    near = int(((np.abs(cloud[:, 0]) < 32) & (np.abs(cloud[:, 1]) < 32) & (cloud[:, 2] > 0.2)).sum()) if len(cloud) else 0
    return {"status": "info", "points": int(len(cloud)), "points_above_0.2m": above, "points_above_0.2m_in_bev": near,
            "max_pose_diff_m": round(max_pose_diff(base, plan), 4), "end_xy_diff_m": round(end_xy_diff(base, plan), 4),
            "scene_end_pose": end_pose(base), "empty_lidar_end_pose": end_pose(plan), "plan_sha256": prov["plan_sha256"]}


# ---------------------------------------------------------------- helpers

def r5(values):
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return [r5(v) for v in values]
    return round(float(values), 5)


def end_pose(traj: torch.Tensor) -> list[float]:
    return [round(float(v), 4) for v in traj[0, -1].tolist()]


def max_pose_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def end_xy_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(math.hypot(*(a[0, -1, :2] - b[0, -1, :2]).tolist()))


class Runner:
    """Runs one forward through the adapter and keeps the plan and its provenance digest."""

    def __init__(self, adapter: Adapter) -> None:
        self.adapter = adapter
        self.forwards = 0
        self.forward_s = 0.0

    def plan(self, frames, ego) -> tuple[torch.Tensor, dict]:
        t0 = time.time()
        plan, extra, rec = self.adapter.step(frames, ego)
        self.forward_s += time.time() - t0
        self.forwards += 1
        return plan.trajectory.detach().float().cpu(), {"raw_sha256": rec["raw"]["sha256"], "plan_sha256": rec["plan_sha256"]}


def guarded(results: dict, name: str, fn) -> None:
    try:
        results[name] = fn()
    except Exception as exc:  # noqa: BLE001 - one broken test must not hide the others
        traceback.print_exc()
        results[name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- tests

def t_determinism(run: Runner, frames, ego, base: torch.Tensor, base_prov: dict) -> dict:
    again, prov = run.plan(frames, ego)
    diff = max_pose_diff(base, again)
    same = bool(torch.equal(base, again))
    status = "pass" if same else ("warn" if diff < 1e-5 else "fail")
    return {"status": status, "bit_identical": same, "max_diff": diff,
            "raw_sha256_equal": base_prov["raw_sha256"] == prov["raw_sha256"]}


def t_blank(run: Runner, frames, ego, base: torch.Tensor) -> dict:
    out = {}
    worst = "pass"
    for name, value in (("black", 0), ("gray", 127)):
        plan, prov = run.plan(solid_frames(frames, value), ego)
        finite = bool(torch.isfinite(plan).all())
        diff = max_pose_diff(base, plan) if finite else None
        status = "fail" if not finite else ("warn" if diff < 1e-3 else "pass")
        if status == "fail" or (status == "warn" and worst == "pass"):
            worst = status
        out[name] = {"status": status, "finite": finite, "end_pose": end_pose(plan) if finite else None,
                     "max_diff_vs_scene_m": diff, "plan_sha256": prov["plan_sha256"]}
    out["status"] = worst
    out["scene_end_pose"] = end_pose(base)
    return out


def t_mirror(run: Runner, frames, ego, base: torch.Tensor) -> dict:
    plan, prov = run.plan(mirror_frames(frames), mirror_ego(ego))
    back = mirror_traj(plan)
    err_end = end_xy_diff(base, back)
    err_max = max_pose_diff(base, back)
    y0, y1 = float(base[0, -1, 1]), float(plan[0, -1, 1])
    same_way = abs(y0) > STRONG_BEND_M and abs(y1) > STRONG_BEND_M and y0 * y1 > 0
    status = "warn" if (err_end > MIRROR_WARN_M or same_way) else "pass"
    return {"status": status, "end_xy_error_m": round(err_end, 4), "max_component_error": round(err_max, 4),
            "end_pose": end_pose(base), "mirrored_end_pose": end_pose(plan), "turns_same_way": same_way,
            "plan_sha256": prov["plan_sha256"]}


def t_command_flip(run: Runner, frames, infer_mod, world, st, ego, base: torch.Tensor) -> dict:
    plans = {}
    true_cmd = route.navsim4_name(st["route_command"])
    module = sys.modules.get(type(run.adapter).__module__)
    carla = getattr(module, "carla_command_index", None) is not None
    for name, cmd in (("left", [1.0, 0.0, 0.0, 0.0]), ("straight", [0.0, 1.0, 0.0, 0.0]), ("right", [0.0, 0.0, 1.0, 0.0])):
        if name == true_cmd and not carla:
            plans[name] = base
        elif carla:
            # Diagnostic only: ask the CARLA-trained model for each junction command, which the normal lap never does
            # on a road without junctions.
            e = ego_for(infer_mod, world, st, cmd, "carla" if "target_point" in ego else "",
                        "can_bus_frames" in ego)
            e["junction_command"] = name if name != "straight" else "lanefollow"
            plans[name], _ = run.plan(frames, e)
        else:
            plans[name], _ = run.plan(frames, ego_for(infer_mod, world, st, cmd,
                                                      "carla" if "target_point" in ego else "",
                                                      "can_bus_frames" in ego))
    y = {k: float(p[0, -1, 1]) for k, p in plans.items()}
    ordered = y["left"] > y["straight"] > y["right"]
    ok = ordered and (y["left"] - y["right"]) > FLIP_MARGIN_M
    return {"status": "pass" if ok else "warn", "true_command": true_cmd, "ordered_left_gt_straight_gt_right": ordered,
            "y_end_m": {k: round(v, 4) for k, v in y.items()}, "left_minus_right_m": round(y["left"] - y["right"], 4),
            "end_pose": {k: end_pose(p) for k, p in plans.items()}}


def t_straight(base: torch.Tensor, st) -> dict:
    x, y, h = (float(v) for v in base[0, -1].tolist())
    ok = abs(y) <= STRAIGHT_Y_M and abs(h) <= STRAIGHT_H_RAD and x >= STRAIGHT_X_M
    return {"status": "pass" if ok else "warn", "end_pose": [round(x, 4), round(y, 4), round(h, 4)],
            "route_command": route.navsim4_name(st["route_command"]), "lookahead_lateral_m": st["lookahead_lateral_m"]}


# ---------------------------------------------------------------- markers: camera + rig

RIG_VARIANTS = ("navsim_rig", "legacy_rig_origin_at_camera", "legacy_rig_origin_on_ground")
# navsim_rig: the adapter's rig (adapters/ipad.py ipad_rig, = registry.NAVSIM_RIG, the real NAVSIM extrinsics), with the
#   world point in the NAVSIM ego frame (rear-axle origin registry.NAVSIM_EGO_ORIGIN_HEIGHT above the ground). This one
#   is gated: it must match the rendered marker within PIXEL_TOL.
# legacy_*: the pre-step-3 rig (yaw only, translation 0), for comparison with the step-2 results (info only).
MARKER_POINTS = ((12.0, 0.0, 0.0), (12.0, 2.5, 0.8), (20.0, -3.0, 1.5))  # (along camera axis, camera-left, up) in metres


def navsim_pixel(cam, spec_cam, along: float, left: float, up: float) -> tuple[float, float]:
    """NAVSIM nominal cam_f0-style pinhole (f = 1545 px, c = (960, 560) on 1920x1080), cropped and resized. For a CARLA
    camera (registry fov_deg > 0, tcp) the model's own nominal camera instead: CARLA's K for width x height and the
    horizontal FOV, written out here independently of mars_scene.carla_cam."""
    if getattr(spec_cam, "intrinsics", ()):  # vad: the nuScenes camera's own K (registry.NUSCENES_RIG, scaled)
        fx, fy, cx, cy = spec_cam.intrinsics
        return cx + fx * (-left / along), cy + fy * (-up / along)
    if getattr(spec_cam, "fov_deg", 0.0) > 0:
        f = spec_cam.width / 2.0 / math.tan(spec_cam.fov_deg * math.pi / 360.0)
        return spec_cam.width / 2.0 + f * (-left / along), spec_cam.height / 2.0 + f * (-up / along)
    src_w = 1920.0 - spec_cam.crop_left - spec_cam.crop_right
    src_h = 1080.0 - spec_cam.crop_top - spec_cam.crop_bottom
    sx, sy = cam.width / src_w, cam.height / src_h
    u = (960.0 + 1545.0 * (-left / along) - spec_cam.crop_left) * sx
    v = (560.0 + 1545.0 * (-up / along) - spec_cam.crop_top) * sy
    return u, v


def renderer_pixel(cam, along: float, left: float, up: float) -> tuple[float, float]:
    return cam.cx + cam.fx * (-left / along), cam.cy + cam.fy * (-up / along)


def marker_world(car, cam, along: float, left: float, up: float) -> tuple[float, float, float]:
    """World point at (along the optical axis, camera-left, camera-up) metres from the camera (mars_scene.cam_frame:
    full camera yaw, pitch and forward/left/up offsets, as rendered)."""
    origin, cf, cl, cu = ms.cam_frame(car, cam)
    p = origin + cf * along + cl * left + cu * up
    return float(p[0]), float(p[1]), float(p[2])


def find_marker(renderer, car, cam, pos) -> tuple[float, float, int] | None:
    base = renderer.render(car, cam).astype(np.int16)
    marker = {"kind": "stone", "x": pos[0], "y": pos[1], "z": pos[2], "rx": 0.35, "ry": 0.35, "rz": 0.35,
              "color": [0.0, 1.0, 0.0]}
    saved = renderer.props
    renderer.props = list(saved) + [marker]
    try:
        with_marker = renderer.render(car, cam).astype(np.int16)
    finally:
        renderer.props = saved
    mask = np.abs(with_marker - base).max(axis=2) > 24
    if mask.sum() < 4:
        return None
    ys, xs = np.nonzero(mask)
    return float(xs.mean()) + 0.5, float(ys.mean()) + 0.5, int(mask.sum())  # pixel centres at +0.5, like rays()


def t_markers(rover: str, renderer, world, adapter: Adapter) -> dict:
    spec = registry.get(rover)
    car = ms.Car.spawn(world, rover)  # the lap start, pitch and roll 0 as baked
    rig = getattr(adapter, "rig", None)
    if rig is not None:
        import adapters.ipad as ip

        rig_legacy = ip.ipad_rig(768, 432, shape=(448, 768), rig="legacy")
    out, worst_err, seen = {}, 0.0, 0
    for cam, spec_cam in zip(ms.rover_cams(rover), spec.cams):
        rows = []
        for idx, (along, left, up) in enumerate(MARKER_POINTS):
            pos = marker_world(car, cam, along, left, up)
            found = find_marker(renderer, car, cam, pos)
            ra, na = renderer_pixel(cam, along, left, up), navsim_pixel(cam, spec_cam, along, left, up)
            row = {"point_cam_frame_m": [along, left, up], "renderer_pinhole_px": r5(ra), "navsim_nominal_px": r5(na)}
            if found is None or not (0 <= ra[0] < cam.width and 0 <= ra[1] < cam.height):
                row["rendered_px"] = None
                row["note"] = "marker not visible (outside the image or hidden by terrain)"
            else:
                row["rendered_px"] = r5(found[:2])
                row["marker_pixels"] = found[2]
                row["err_renderer_pinhole_px"] = round(math.hypot(found[0] - ra[0], found[1] - ra[1]), 3)
                row["err_navsim_nominal_px"] = round(math.hypot(found[0] - na[0], found[1] - na[1]), 3)
                worst_err = max(worst_err, row["err_renderer_pinhole_px"], row["err_navsim_nominal_px"])
                seen += 1
                if rig is not None:  # iPad: what the model's own lidar2img says about the same world point
                    ci = [c.name for c in spec.cams].index(cam.name)
                    fx, fz, lx, lz = basis(car.yaw)
                    dx, dz = pos[0] - car.x, pos[2] - car.z
                    ground_pt = (dx * fx + dz * fz, dx * lx + dz * lz, pos[1] - car.h)  # (fwd, left, up above ground)
                    h0 = registry.NAVSIM_EGO_ORIGIN_HEIGHT
                    variants = {"navsim_rig": (ground_pt[0], ground_pt[1], ground_pt[2] - h0),
                                "legacy_rig_origin_at_camera": (ground_pt[0] - cam.forward, ground_pt[1] - cam.left,
                                                                ground_pt[2] - cam.up),
                                "legacy_rig_origin_on_ground": ground_pt}
                    for vname, p in variants.items():
                        l2i = rig[0] if vname == "navsim_rig" else rig_legacy[0]
                        m = l2i[0, ci].double() @ torch.tensor([p[0], p[1], p[2], 1.0], dtype=torch.float64)
                        u, v = float(m[0] / m[2]), float(m[1] / m[2])
                        row[f"rig_{vname}_px"] = r5([u, v])
                        row[f"err_rig_{vname}_px"] = round(math.hypot(found[0] - u, found[1] - v), 3)
            rows.append(row)
        out[cam.name] = rows
    out["worst_err_px"] = round(worst_err, 3)
    out["visible_markers"] = seen
    rig_err = 0.0
    if rig is not None:
        errs = {k: [r[f"err_rig_{k}_px"] for rows in out.values() if isinstance(rows, list) for r in rows if f"err_rig_{k}_px" in r]
                for k in RIG_VARIANTS}
        out["ipad_rig_worst_err_px"] = {k: (round(max(v), 2) if v else None) for k, v in errs.items()}
        w = out["ipad_rig_worst_err_px"]
        rig_err = w["navsim_rig"] if w["navsim_rig"] is not None else float("inf")
        out["ipad_rig_reading"] = (
            "Worst pixel error between the rendered marker and where the iPad rig (lidar2img) puts the same world point: "
            f"navsim_rig (the adapter's rig, real NAVSIM extrinsics, ego origin {registry.NAVSIM_EGO_ORIGIN_HEIGHT} m above "
            f"the ground) {w['navsim_rig']} px (gated, <= {PIXEL_TOL} px); legacy rig (pre-step-3, translation 0, yaw "
            f"only) {w['legacy_rig_origin_at_camera']} px with the lidar origin at the camera and "
            f"{w['legacy_rig_origin_on_ground']} px with it on the ground (info).")
    out["status"] = "fail" if (seen == 0 or worst_err > PIXEL_TOL or rig_err > PIXEL_TOL) else "pass"
    return out


def t_rig_sensitivity(run: Runner, adapter: Adapter, frames, ego, base: torch.Tensor) -> dict:
    import adapters.ipad as ip

    inputs = adapter.preprocess(frames, ego)
    out = {"status": "info", "note": "plan change vs the adapter's rig (real NAVSIM rig); no rover default is changed"}
    for name, kw in (("legacy_rig_t0_yaw_only", {"rig": "legacy"}),
                     ("navsim_rotations_translation_0", {"translation": (0.0, 0.0, 0.0)}),
                     ("navsim_rig_ego_origin_on_ground", {"ego_origin_height": 0.0})):
        lidar2img, shape = ip.ipad_rig(768, 432, shape=(448, 768), **kw)
        raw, _ = adapter.forward({**inputs, "lidar2img": lidar2img, "img_shape": shape})
        plan = adapter.to_plan(raw).trajectory.detach().float().cpu()
        run.forwards += 1
        out[name] = {"max_pose_diff_m": round(max_pose_diff(base, plan), 4), "end_xy_diff_m": round(end_xy_diff(base, plan), 4),
                     "end_pose": end_pose(plan)}
    return out


# ---------------------------------------------------------------- stand-in (dry run only)

class StandInAdapter(Adapter):
    """CPU dry run: no model. The 'plan' is a made-up function of the pixels and ego (left-right brightness, command),
    exactly mirror-equivariant, so the plumbing and metrics can be checked. Its output is NOT a model result."""

    def __init__(self, rover: str, cache: Path) -> None:
        super().__init__(registry.get(rover), cache)
        self.info = {"plan_source": "standin", "note": "SANITY_STANDIN=1: not a model"}
        if rover == "ipad":
            real = make_adapter(rover, cache)
            real.prepare_preprocess()
            self.rig = real.rig

    def setup(self) -> None:
        pass

    def load(self) -> None:
        pass

    def preprocess(self, frames, ego):
        img = frames[-1]["cam_f0"].astype(np.float64)
        half = img.shape[1] // 2
        return {"lr": float(img[:, half:].mean() - img[:, :half].mean()) / 255.0, "ego": ego,
                "lidar2img": getattr(self, "rig", (None,))[0]}

    def forward(self, inputs):
        cmd = inputs["ego"]["command"]
        y_end = 2.0 * inputs["lr"] + 3.0 * (cmd[0] - cmd[2])
        v = inputs["ego"]["velocity"][0]
        t = torch.arange(1, 9, dtype=torch.float32) * 0.5
        traj = torch.stack([(v + 1.0) * t, y_end * (t / 4.0) ** 2, 0.1 * y_end * t / 4.0], dim=1)[None]
        return traj, {}


# ---------------------------------------------------------------- driver

def environment(rover: str) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=JOB, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", ".", ":(exclude)out", ":(exclude)cache")),
            "registry_repo_sha": registry.get(rover).repo_sha, "fp32": True,
            "TF32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "paid": 0}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return info


def run_sanity(rover: str, cache: Path, out: Path, *, adapter: Adapter | None = None, renderer=None) -> dict:
    import infer as infer_mod

    standin = os.environ.get("SANITY_STANDIN", "").strip() == "1"
    t_start = time.time()
    world = ms.World()
    spec = registry.get(rover)
    if renderer is None:
        renderer = ms.Renderer(world, cache / "mars")
    if adapter is None:
        adapter = StandInAdapter(rover, cache) if standin else make_adapter(rover, cache)
        t0 = time.time()
        adapter.open()
        load_s = time.time() - t0
    else:
        load_s = 0.0
    run = Runner(adapter)
    cams = ms.rover_cams(rover)
    states = build_states(world, rover)
    result = {"rover": rover, "mode": "sanity", "plan_source": "standin" if standin else "model", "env": environment(rover),
              "adapter": type(adapter).__name__, "adapter_info": adapter.info, "world_json": world.digest,
              "renderer": f"torch ray-march on {getattr(renderer, 'device', 'cpu')}", "criteria": CRITERIA,
              "inputs": "rendered Hellas frames, kinematic ego (4 m/s along the centreline, 2 m between frames; spawn at rest)",
              "states": {}, "tests": {}}
    result["max_left_lookahead_lateral_m"] = states[0]["max_left_lookahead_lateral_m"]
    by_name = {}
    for st in states:
        frames = render_frames(renderer, cams, st, spec.history_frames, spec.lidar)
        ego = ego_for(infer_mod, world, st, route_target=spec.route_target, can_bus=spec.ego_can_bus)
        base, prov = run.plan(frames, ego)
        if not bool(torch.isfinite(base).all()):
            result["states"][st["name"]] = {"status": "fail", "error": "non-finite plan"}
            continue
        by_name[st["name"]] = (st, frames, ego, base, prov)
        result["states"][st["name"]] = {"sample": st["sample"], "pose": st["pose"], "v": st["v"],
                                        "route_command": route.navsim4_name(st["route_command"]),
                                        "lookahead_lateral_m": st["lookahead_lateral_m"], "plan": r5(base[0]),
                                        "plan_sha256": prov["plan_sha256"], "raw_sha256": prov["raw_sha256"]}
    tests = result["tests"]
    for name in ("determinism", "mirror", "command_flip"):
        tests[name] = {}
    for sname, (st, frames, ego, base, prov) in by_name.items():
        if sname in ("spawn_rest", "straight"):
            guarded(tests["determinism"], sname, lambda: t_determinism(run, frames, ego, base, prov))
        guarded(tests["mirror"], sname, lambda: t_mirror(run, frames, ego, base))
        guarded(tests["command_flip"], sname, lambda: t_command_flip(run, frames, infer_mod, world, st, ego, base))
    if "straight" in by_name:
        st, frames, ego, base, prov = by_name["straight"]
        if spec.cams:
            guarded(tests, "blank_camera", lambda: t_blank(run, frames, ego, base))
        else:  # a blind model (ego_mlp): there is no image to blank; the plan depends on the ego status + command only
            tests["blank_camera"] = {"status": "info", "note": "no cameras (RoverSpec.cams is empty)"}
        guarded(tests, "straight_road", lambda: t_straight(base, st))
        if spec.lidar:
            guarded(tests, "lidar_zero", lambda: t_lidar_zero(run, frames, ego, base))
        if rover == "ipad" and not standin:
            guarded(tests, "rig_sensitivity", lambda: t_rig_sensitivity(run, adapter, frames, ego, base))
    if spec.cams:
        guarded(tests, "markers", lambda: t_markers(rover, renderer, world, adapter))
    else:
        tests["markers"] = {"status": "info", "note": "no cameras (RoverSpec.cams is empty)"}
    for name in ("determinism", "mirror", "command_flip"):
        sub = tests[name]
        sub["status"] = worst_status(v.get("status") for v in sub.values() if isinstance(v, dict))
    counts: dict[str, int] = {}
    for name, t in tests.items():
        counts[t.get("status", "error")] = counts.get(t.get("status", "error"), 0) + 1
    result["summary"] = {"tests": {k: v.get("status") for k, v in tests.items()}, "counts": counts,
                         "overall": worst_status(t.get("status") for t in tests.values()),
                         "forwards": run.forwards, "forward_s": round(run.forward_s, 1), "load_s": round(load_s, 1),
                         "total_s": round(time.time() - t_start, 1)}
    folder = out / "sanity"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{rover}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"SANITY {rover} source={result['plan_source']} overall={result['summary']['overall']} "
          f"{json.dumps(result['summary']['tests'])} torch={torch.__version__}", flush=True)
    return result


def worst_status(statuses) -> str:
    order = ["error", "fail", "warn", "pass", "info"]
    seen = [s for s in statuses if s]
    for s in order:
        if s in seen:
            return s
    return "info"
