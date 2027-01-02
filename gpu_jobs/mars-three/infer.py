#!/usr/bin/env python3
"""Real forwards for the three Mars rovers (ROVER=djepa, ipad or sgdrive). Does not invent commands.

MODE=single (default): one forward on a synthetic gradient image (the original load check).
MODE=sanity: step-2 sanity checks (sanity.py), results in out/sanity/<rover>.json.
MODE=mars STEPS=20: closed loop in the repo's Hellas scene, NAVSIM style (Option A), for a fixed number of 0.5 s rows.
MODE=mars STEPS=finish: the same loop, but it runs until the rover crosses the viewer's finish line (plant.ts
updateProgress: traveled >= need, the posts at s = 48 m), or until a safety cap (MAX_STEPS, default = 2x the route
length at 1.5 m/s) or a lap_policy.py stop (stalled, immobile, out_of_bounds). Being off-road is logged as an
event, never a stop.
The model is called every PLAN_HOLD rows (default 8 = its full 4 s plan) on frames rendered from the viewer's terrain
(mars_scene.py) with ego status from the simulated state. The plan is held, anchored in the world, and every 0.5 s
row drives the viewer's plant (inverted, re-anchored to the rover's actual pose) to the plan's pose for that row's
end time. Commands still come only from that inverted plan; nothing invents steer, throttle or brake. Rows go to
out/trace.json under cars.<rover> (other rovers' rows are kept); calls, raw plans and per-row details to
out/mars_<rover>.json. Frames are saved for the first model call, every FRAME_EVERY-th call (default 1 for a fixed
STEPS, 8 for STEPS=finish) and the last pose. SAME_START=1 starts every rover on the centreline 16 m before the
finish posts (SGDrive's slot), same heading and need; unset keeps today's per-rover slots. The manifest and
mars_<rover>.json record same_start, the spawn pose and s, and the call-0 route command. The manifest also
records matched weight tensors; under 100% the run fails.
SETUP=v2 (opt-in, setup_v2.py): OpenScene / nuScenes command rule per rover (ROUTE_CMD=auto), replanning every 0.5 s
with 10 Hz path tracking (tracking.py), the NAVSIM camera rig for djepa / sgdrive, and a warm start at START_V with an
unscored WARMUP_S warm-up. Outputs "<rover>_<rule>_v2" (mars_<tag>.json, frames, out/trace_v2.json); unset = all of
the above exactly as before.
SETUP=v3 (opt-in): v2 plus the v2-review fixes (interpolated road height, 2 s speed reference, straight-line look-ahead,
crawl stop, plan_follow metric, brake/steer coordination, START_V 0..8). Outputs "<rover>_<rule>_v3", out/trace_v3.json.
Round 1 (round1.py, SETUP=v3 only, opt-in): EGO_CF=pick|sweep (ego_cf.py), TOAD=1 (toad_refiner.py), ORACLE_EDGES=1
(oracle_edges.py, diagnostic); tags "_egocf", "_a8sweep_diag", "_toad", "_oracleedges_diag"; unset = no change.
Round 3 (opt-in, SETUP=v3, MODE=mars, hydra_mdp): MIRROR_AVG=1 (mirror_avg.py; stacks with GOV=1; tag "_mavg" before the
arm's, e.g. "_mavg_gov_ks15"); unset = no change.
Round 2 (opt-in, SETUP=v3, MODE=mars): GOV=1 (gov.py, hydra_mdp + clapad, tag "_gov"); STOP_AT_S=<m> / STOP_GATE=<s>:<lat> end a lap
early (lap_policy.py; tags "_s<m>", "_gate<s>x<lat>"); ROUTE_CMD=straight and FRAME_EVERY=<n> already existed.
"""

from __future__ import annotations

import json
import copy
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))
import navsim_path  # noqa: E402,F401  (kept importable from infer for older callers)
import lap_policy  # noqa: E402
import registry  # noqa: E402
import round1  # noqa: E402
import route  # noqa: E402
import setup_v2  # noqa: E402
import swap_hooks  # noqa: E402
import tracking  # noqa: E402
from adapters.base import Adapter, make_adapter  # noqa: E402
from plan import NAVSIM_DT, Plan, basis as _basis, ego_to_world, pose_at, world_to_ego  # noqa: E402,F401
from route import NAVSIM_COMMAND_AHEAD_SAMPLES, NAVSIM_COMMAND_LATERAL_M  # noqa: E402,F401


def gpu_text() -> str:
    try:
        return subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"


# Every rover comes from registry.py; this is the manifest's starting entry for each of them.
DEFAULT_ROVERS = {name: {"state": "blocked", "why": "not started"} for name in registry.names()}


def read_json(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------- MODE=mars: closed loop in the Hellas scene

MARS_STEPS_DEFAULT = 20  # 20 x dt 0.5 s = 10 s of driving per rover
# STEPS=finish cap: 2x the baked route length at 1.5 m/s, in 0.5 s rows (Hellas: 2481).
FINISH_CAP_SPEED = 1.5
FINISH_CAP_MARGIN = 2.0
# Lap stop rules (finished / stalled / immobile / out_of_bounds / max_steps) and every threshold: lap_policy.py.


def mars_route_command(world, car) -> list[float]:
    """NAVSIM driving_command one-hot (left, straight, right, unknown) from the course route (route.navsim4)."""
    return route.navsim4(world, car)


class EgoTrack:
    """Ego status from the simulated plant: body-frame velocity (last tick), acceleration over the last step, and
    poses at the previous NAVSIM frames (0.5 s apart) in the current ego frame (x forward, y left, heading left+)."""

    def __init__(self, car, route_kind: str = "navsim4", route_target: str = "", can_bus: bool = False) -> None:
        self.route_kind = route_kind  # registry RoverSpec.route: which command encoding status() reports
        # registry RoverSpec.route_target: "" (every NAVSIM rover) = no target point at all, the status dict is the
        # NAVSIM one (command, velocity, acceleration, history); "carla" (tcp only) adds ego["target_point"]
        self.route_target = route_target
        # registry RoverSpec.ego_can_bus (vad, uniad): also keep one CAN-bus snapshot per history frame (can_frame);
        # off for every other rover, whose status dict stays exactly the NAVSIM one
        self.can_bus = can_bus
        self.poses = [(car.x, car.z, car.yaw)] * 4  # parked at spawn before t=0
        self.vel = (0.0, 0.0)
        self.vel_prev_step = (0.0, 0.0)
        self.yaw_rate = 0.0
        if can_bus:
            self.can = [self.can_frame(car, (0.0, 0.0), (0.0, 0.0), 0.0)] * 4
        # the run's resolved ROUTE_CMD mode (run_mars sets it; None = route.command reads ROUTE_CMD itself)
        self.rc_mode: str | None = None
        # RoverSpec.sub_hz > 0 (openpilot): a copy of the car every sub_every plant ticks (= every 1/sub_hz s), cleared at
        # every model call; 0 = nothing is recorded (every other rover)
        self.sub_every = 0
        self.sub_cars: list = []
        self._sub_n = 0

    def enable_sub(self, every: int) -> None:
        self.sub_every = every


    def warm_start(self, past_cars: list, v0: float) -> None:
        """SETUP=v2: history before t = 0 is the initial state at constant velocity (oldest first, current last):
        those poses, body velocity (v0, 0), acceleration 0, yaw rate 0. Ego state only, no route information."""
        self.poses = [(c.x, c.z, c.yaw) for c in past_cars[-4:]]
        self.vel = self.vel_prev_step = (v0, 0.0)
        self.yaw_rate = 0.0
        self.acc = (0.0, 0.0)
        if self.can_bus:
            self.can = [self.can_frame(c, (v0, 0.0), (0.0, 0.0), 0.0) for c in past_cars[-4:]]

    @staticmethod
    def can_frame(car, vel, acc, yaw_rate: float) -> dict:
        """The rover's own pose and motion at one frame, what a nuScenes CAN-bus pose message + ego_pose carry (no
        route or road information): position in a fixed world frame (X = world x, Y = -world z, Z = height; right
        handed, Z up), yaw of the body x axis in that frame (left-positive, = car.yaw + pi/2), body pitch (nose up+)
        and roll (left side up+), body-frame velocity and acceleration (x forward, y left) and yaw rate (left+)."""
        return {"pos": [car.x, -car.z, car.h], "yaw": math.remainder(car.yaw + math.pi / 2, 2 * math.pi),
                "pitch": car.pitch, "roll": car.roll, "vel": [vel[0], vel[1]], "acc": [acc[0], acc[1]],
                "yaw_rate": yaw_rate}

    def tick(self, before: tuple[float, float, float], car, dt: float) -> None:
        if self.sub_every:
            self._sub_n += 1
            if self._sub_n % self.sub_every == 0:
                self.sub_cars.append(copy.copy(car))
        fx, fz, lx, lz = -math.sin(car.yaw), -math.cos(car.yaw), -math.cos(car.yaw), math.sin(car.yaw)
        vx, vz = (car.x - before[0]) / dt, (car.z - before[1]) / dt
        self.vel = (vx * fx + vz * fz, vx * lx + vz * lz)
        self.yaw_rate = (car.yaw - before[2]) / dt

    def end_step(self, car, step_dt: float) -> None:
        self.acc = ((self.vel[0] - self.vel_prev_step[0]) / step_dt, self.vel[0] * self.yaw_rate)
        self.vel_prev_step = self.vel
        self.poses = self.poses[1:] + [(car.x, car.z, car.yaw)]
        if self.can_bus:
            self.can = self.can[1:] + [self.can_frame(car, self.vel, self.acc, self.yaw_rate)]

    def status(self, world, car) -> dict:
        fx, fz, lx, lz = -math.sin(car.yaw), -math.cos(car.yaw), -math.cos(car.yaw), math.sin(car.yaw)
        hist = []
        for x, z, yaw in self.poses:
            dx, dz = x - car.x, z - car.z
            hist.append([dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(yaw - car.yaw, 2 * math.pi)])
        acc = getattr(self, "acc", (0.0, 0.0))
        cmd = (route.command(self.route_kind, world, car) if self.rc_mode is None
               else route.command_for_mode(self.rc_mode, self.route_kind, world, car))
        ego = {"command": cmd, "velocity": [self.vel[0], self.vel[1]],
               "acceleration": [acc[0], acc[1]], "history": hist}
        if self.route_target == "carla":
            # the CARLA route target (route.carla_target_point; ego frame, x forward, y left, origin at the CARLA GNSS
            # mount), tcp only. It is route geometry relative to the rover, so it is never computed for, or passed
            # to, a NAVSIM rover.
            ego["target_point"] = route.carla_target_point(world, car)
        elif self.route_target:
            raise SystemExit(f"route_target={self.route_target!r}: unknown")
        if self.can_bus:
            # vad, uniad: one snapshot per history frame (oldest first, current last) + the world's gravity (what an
            # accelerometer adds to the vertical axis). Ego pose and motion only, nothing about the road.
            ego["can_bus_frames"] = [dict(f) for f in self.can]
            ego["gravity"] = float(world.g)
        return ego



def plant_action(target: list[float], world, car, dt: float) -> dict:
    """Invert the viewer's plant (plant.ts stepCar, as replayed from trace.json) so that, from the rover's CURRENT
    state, it reaches `target` (ego-frame pose now, taken from the held model plan) after dt seconds.

    Longitudinal: the arc length to the target s (chord d, chord angle th -> s = d th / sin th) must equal
    v dt + a dt^2 / 2, so the mean acceleration is a = 2 (s - v dt) / dt^2. The plant's own terms (slope, drag,
    rolling 0.05, off-road drag from mars_scene.off_road_drag) are added back, and the result is divided by the
    plant's throttle / brake gains
    (0.45 a_max, 1.2 a_max). The plant's first-order lag (tau 0.14 s) is inverted too: over dt the lagged input
    averages u (1 - eta) + u_now eta with eta = tau / dt (1 - exp(-dt / tau)), where u_now is the plant's current
    throttle / brake / wheel state; so the command is (needed - u_now eta) / (1 - eta).
    Lateral: the arc tangent to the current heading through the target has curvature 2 y / (x^2 + y^2); the wheel
    is atan(kappa L) (lag-inverted the same way) and steer = wheel / maxWheel(v).
    There are no gains here: everything comes from the plant equations. Raw values are kept; trace.json gets them
    limited to the plant's own input range ([-1, 1], [0, 1]), which is exactly what stepCar applies."""
    import mars_scene as ms

    x, y, heading = target
    d = math.hypot(x, y)
    theta = math.atan2(y, x) if x >= 0 else 0.0
    arc = d * theta / math.sin(theta) if abs(theta) > 1e-6 else d
    q = world.project(car.x, car.z)
    h0 = world.height(car.x, car.z)
    mu, _on_road = ms.mu_here(world, q["dist"], h0, q["roadH"], q["ground"])
    # world.a_floor / air_drag / rolling / off_c0 / off_c1 / wheelbase are the plant.ts literals except on the airless
    # worlds (moon, europa: worlds.ts Vehicle), so Hellas and Underwood get the same numbers as before
    a_max = max(world.a_floor, mu * world.g)
    slope = ms.slope_along(world, car.x, car.z, car.yaw)
    signed = arc if x >= 0 else -d  # the plant cannot reverse; a target behind means stop
    a_need = 2.0 * (signed - car.v * dt) / (dt * dt)
    ax = a_need - slope + world.air_drag * car.v * abs(car.v) + world.rolling + ms.off_road_drag(
        car.v, q["dist"], world.half, world.shoulder, world.off_c0, world.off_c1)
    eta = (0.14 / dt) * (1 - math.exp(-dt / 0.14))
    if world.v_top is None:
        held = eta * (car.throttle * 0.45 * a_max - car.brake * 1.2 * a_max)  # what the lagging inputs still give
        cmd_ax = (ax - held) / (1 - eta)  # = 0.45 a_max u_throttle - 1.2 a_max u_brake
        throttle = cmd_ax / (0.45 * a_max) if cmd_ax > 0 else 0.0
    else:  # plant.ts motor(): throttle authority fades as (1 - v / vTop) on the airless worlds
        fade = max(1e-3, 1 - car.v / world.v_top)
        held = eta * (car.throttle * fade * 0.45 * a_max - car.brake * 1.2 * a_max)
        cmd_ax = (ax - held) / (1 - eta)
        throttle = cmd_ax / (0.45 * a_max * fade) if cmd_ax > 0 else 0.0
    brake = -cmd_ax / (1.2 * a_max) if cmd_ax < 0 else 0.0
    if d < 0.2 or x < 0:
        steer_from = "none"  # target closer than 0.2 m (or behind): curvature undefined; no effect at v = 0
        steer = 0.0
    else:
        steer_from = "target pose"
        kappa = 2.0 * y / (x * x + y * y)
        wheel_now = math.atan(kappa * world.wheelbase)
        wheel_cmd = (wheel_now - car.wheel * eta) / (1 - eta)
        steer = wheel_cmd / ms.max_wheel(car.v)
    raw = [steer, throttle, brake]
    applied = [min(1.0, max(-1.0, steer)), min(1.0, max(0.0, throttle)), min(1.0, max(0.0, brake))]
    return {"raw": [round(v, 4) for v in raw], "applied": [round(v, 4) for v in applied],
            "saturated": [abs(a - b) > 1e-9 for a, b in zip(raw, applied)],
            "target_now": [round(v, 4) for v in (x, y, heading)], "arc_m": round(signed, 4),
            "a_need": round(a_need, 4), "steer_from": steer_from}


class MarsRover:
    """The rover's adapter (registry.py -> adapters/<rover>.py), opened once: setup + load. forward() keeps the old
    (trajectory, extra) contract; step() also returns the Plan and the provenance record of the forward."""

    def __init__(self, rover: str, cache: Path) -> None:
        if rover not in registry.ROVERS:
            raise SystemExit(f"unknown ROVER={rover}")
        self.rover = rover
        self.cache = cache
        self.adapter: Adapter = make_adapter(rover, cache)
        self.adapter.open()
        self.info: dict = self.adapter.info

    def step(self, frames: list[dict], ego: dict) -> tuple[Plan, dict, dict]:
        return self.adapter.step(frames, ego)

    def forward(self, frames: list[dict], ego: dict) -> tuple[torch.Tensor, dict]:
        """frames: per NAVSIM frame (oldest first, current last) a dict camera name -> RGB uint8 array."""
        plan, extra, _ = self.adapter.step(frames, ego)
        return plan.trajectory, extra


# NAVSIM frames each model reads (0.5 s apart, current last): djepa 2, ipad 1, sgdrive 4, ltf 1, recogdrive 1,
# hydra_mdp 1, diffusiondrive 1 (cameras + LiDAR), tcp 1, vad 4 (queue_length)
HISTORY_FRAMES = {name: registry.get(name).history_frames for name in registry.names()}



def default_max_steps(route_length_m: float, dt: float) -> int:
    """Safety cap for STEPS=finish: 2x the route length at 1.5 m/s, in whole dt rows."""
    if dt <= 0:
        raise SystemExit(f"dt={dt}: must be positive")
    return math.ceil((route_length_m / FINISH_CAP_SPEED) * FINISH_CAP_MARGIN / dt)


def mars_step_limit(route_length_m: float, dt: float) -> tuple[int, bool]:
    """Parse STEPS: a positive integer keeps a fixed length; 'finish' runs until the line, capped by MAX_STEPS."""
    raw = os.environ.get("STEPS", str(MARS_STEPS_DEFAULT)).strip()
    if raw.lower() == "finish":
        cap_raw = os.environ.get("MAX_STEPS", "").strip()
        cap = int(cap_raw) if cap_raw else default_max_steps(route_length_m, dt)
        if cap < 1:
            raise SystemExit(f"MAX_STEPS={cap}: must be >= 1")
        return cap, True
    try:
        steps = int(raw)
    except ValueError as exc:
        raise SystemExit(f"STEPS={raw!r}: use a positive integer or 'finish'") from exc
    if steps < 1:
        raise SystemExit(f"STEPS={steps}: must be >= 1")
    return steps, False


def frame_every(until_finish: bool) -> int:
    raw = os.environ.get("FRAME_EVERY", "").strip()
    n = int(raw) if raw else (8 if until_finish else 1)
    if n < 1:
        raise SystemExit(f"FRAME_EVERY={n}: must be >= 1")
    return n


def should_save_call(call_index: int, every: int) -> bool:
    return call_index == 0 or call_index % every == 0


def plan_hold_rows(dt: float, horizon_s: float = 8 * NAVSIM_DT) -> int:
    """Rows executed from one model call: PLAN_HOLD plan poses of 0.5 s (default 8 = the full 4 s plan, NAVSIM style).
    The replan interval is min(4 s, the model's plan horizon) (generic-pipeline-plan.md 3.8): a model whose plan ends
    sooner (tcp: 4 waypoints at 0.5 s = 2 s) is called again when its plan runs out, instead of being held on its last
    pose. PLAN_HOLD past the model's horizon is refused (the plan would be clamped to its last pose)."""
    max_poses = min(8, int(math.floor(horizon_s / NAVSIM_DT + 1e-9)))
    poses = int(os.environ.get("PLAN_HOLD", str(max_poses)))
    if not 1 <= poses <= max_poses:
        raise SystemExit(f"PLAN_HOLD={poses}: must be 1..{max_poses} (0.5 s poses within min(4 s, the model's "
                         f"{horizon_s:g} s plan))")
    rows = int(round(poses * NAVSIM_DT / dt))
    if rows < 1 or abs(rows * dt - poses * NAVSIM_DT) > 1e-6:
        raise SystemExit(f"PLAN_HOLD={poses} poses ({poses * NAVSIM_DT} s) is not a whole number of dt={dt} rows")
    return rows


def _v2_row(k, dt, plan, car, world, ms, track, monitor, ctrl_ticks, rows, log, calls, errors, rover, limit,
            until_finish, sim_time, v3=False):
    """One 0.5 s row under SETUP=v2: the latest plan's path is followed, the control re-evaluated every ctrl_ticks
    plant ticks (10 Hz, tracking.path_action). The tick loop is v1's (simulate.ts tick on the accumulated 1/60 clock)."""
    start = (car.x, car.z, car.yaw, car.v)
    ticks, contact, controls = 0, False, []
    exec_m = 0.0  # v3: path length the rover covered in this row
    steer = throttle = brake = 0.0
    while math.floor(sim_time / dt) <= k:
        if ticks % ctrl_ticks == 0:
            act = tracking.path_action(plan["path"], world, car, v3=v3)
            steer, throttle, brake = act["applied"]
            controls.append({**act, "tick": ticks, "v": round(car.v, 3)})
        before = (car.x, car.z, car.yaw)
        ms.step_car(car, world, steer, throttle, brake, ms.TICK)
        at = (car.x, car.z)
        ms.resolve_solids(car, world)
        contact = contact or (car.x, car.z) != at
        ms.update_progress(car, world, sim_time)
        track.tick(before, car, ms.TICK)
        exec_m += math.hypot(car.x - before[0], car.z - before[1])
        sim_time += ms.TICK
        ticks += 1
    track.end_step(car, dt)
    for c_i, c in enumerate(controls):
        n = (controls[c_i + 1]["tick"] if c_i + 1 < len(controls) else ticks) - c["tick"]
        rows.append([round(v, 4) for v in c["applied"]] + [n])
    err = tracking.project(plan["path"], car.x, car.z)["dist"]  # cross-track distance to the plan path
    errors.append(err)
    a_need = max(c["a_need"] for c in controls)
    calls[plan["call"]]["rows"].append(k)
    log.append({
        "step": k, "t": round(k * dt, 3), "call": plan["call"], "plan_index": k - plan["step"],
        "pose": [round(v, 3) for v in start[:3]], "v": round(start[3], 3),
        "controls": [{"tick": c["tick"], "v": c["v"], "raw": [round(v, 4) for v in c["raw"]],
                      "applied": [round(v, 4) for v in c["applied"]], "saturated": c["saturated"],
                      "plan_t": c["plan_t"], "cross_track_m": c["cross_track_m"], "lookahead_m": c["lookahead_m"],
                      "lookahead_target": c["lookahead_target"], "speed_target": c["speed_target"],
                      "a_need": c["a_need"], "steer_from": c["steer_from"]} for c in controls],
        "a_need": a_need, "ticks": ticks,
        "after": {"x": round(car.x, 3), "z": round(car.z, 3), "yaw": round(car.yaw, 4), "v": round(car.v, 3),
                  "on_road": car.onRoad, "traveled": round(car.traveled, 3),
                  "finished": None if car.finished is None else round(car.finished, 3)},
        "tracking_error_m": round(err, 3),
    })
    if v3:
        log[-1]["plan_follow"] = _plan_follow(plan, car, k, dt, exec_m)
        for c_log, c in zip(log[-1]["controls"], controls):
            c_log.update({"lookahead_kind": c["lookahead_kind"], "lookahead_dist_m": c["lookahead_dist_m"],
                          "horizon_s": c["horizon_s"], "brake_cap": c["brake_cap"]})
    cap_note = f"finish cap {limit}" if until_finish else str(limit)
    print(f"[mars {'v3' if v3 else 'v2'}] {rover} step {k + 1}/{cap_note} call {plan['call']} pose ({car.x:.2f}, {car.z:.2f}) "
          f"v {car.v:.2f} m/s traveled {car.traveled:.2f}/{car.need:.1f} m cross-track {err:.2f} m "
          f"cmd {controls[0]['applied']}", flush=True)
    verdict = monitor.update(k, car, world.project(car.x, car.z), a_need, contact)
    return k, {"verdict": verdict, "sim_time": sim_time}


def _plan_follow(plan: dict, car, k: int, dt: float, exec_m: float) -> dict:
    """SETUP=v3 plan-following metric for one row: where the rover is at the end of the row against the plan's own pose
    for that time. err_m = distance; lon_m / lat_m = the error along / across the plan's direction of travel at that
    time (lon < 0: the rover is short of the plan, lat > 0: left of it); exec_m / plan_m = the path length the rover
    covered in the row against the plan's arc length for it. tracking_error_m (cross-track to the plan just made, ~0
    by construction since every plan is anchored at the rover) cannot show this."""
    t_plan = (k - plan["step"] + 1) * dt
    path = plan["path"]
    tx, tz = tracking.point_at_time(path, t_plan)
    ux, uz = tracking.tangent_at_time(path, t_plan, plan["anchor"][2])
    dx, dz = car.x - tx, car.z - tz
    lon, lat = dx * ux + dz * uz, dx * uz - dz * ux  # lat: along the left normal (uz, -ux) of the plant frame (left +)
    return {"err_m": round(math.hypot(dx, dz), 4), "lon_m": round(lon, 4), "lat_m": round(lat, 4),
            "exec_m": round(exec_m, 4), "plan_m": round(tracking.arc_at_time(path, t_plan), 4)}


def plan_follow_summary(log: list, from_row: int = 0) -> dict:
    """Summary of the per-row plan_follow records from row `from_row` on (the scored rows)."""
    pf = [r["plan_follow"] for r in log if r["step"] >= from_row and "plan_follow" in r]
    if not pf:
        return {"rows": 0}
    errs = sorted(r["err_m"] for r in pf)
    n = len(pf)
    plan_total = sum(r["plan_m"] for r in pf)
    return {"rows": n, "mean_err_m": round(sum(errs) / n, 4), "median_err_m": round(errs[n // 2], 4),
            "p90_err_m": round(errs[min(n - 1, int(0.9 * n))], 4), "max_err_m": round(errs[-1], 4),
            "mean_lon_m": round(sum(r["lon_m"] for r in pf) / n, 4),
            "mean_abs_lat_m": round(sum(abs(r["lat_m"]) for r in pf) / n, 4),
            "frac_short_gt_0p1m": round(sum(r["lon_m"] < -0.1 for r in pf) / n, 4),
            "exec_over_plan": round(sum(r["exec_m"] for r in pf) / plan_total, 4) if plan_total > 1e-9 else None}


def _v2_summary(scored: dict | None, car, world, warm_rows: int, log: list | None = None) -> dict:
    """SETUP=v2 result keys: setup parameters, the scored start and the progress made from it."""
    out = {**setup_v2.params(), "warmup_rows": warm_rows}
    if setup_v2.is_v3() and log is not None:
        out["plan_follow"] = plan_follow_summary(log, warm_rows)
    if scored is None:  # the lap stopped inside the unscored warm-up
        out.update({"scored_start": None, "stopped_in_warmup": True, "scored_progress_m": 0.0,
                    "scored_need_m": None})
        return out
    out.update({"scored_start": {k: v for k, v in scored.items() if k not in ("traveled", "need")},
                "stopped_in_warmup": False, "warmup_traveled_m": round(scored["traveled"], 3),
                "scored_progress_m": round(car.traveled - scored["traveled"], 3),
                "scored_need_m": round(scored["need"], 3)})
    return out


def sub_history(spec, track, car, world, ms, renderer, cams, k: int, dt: float, hold: int) -> list[dict]:
    """RoverSpec.sub_hz > 0: the frames the model sees between two calls, one per 1/sub_hz s, oldest first, the current
    one last. Rendered from the rover's own states recorded every plant tick multiple (EgoTrack.sub_cars); at the very
    first call (nothing driven yet) the rover's past is its constant-velocity pre-roll (parked at the spawn under v1,
    moving at the warm-start speed under v2: the same history assumption as the NAVSIM rovers' pre-roll)."""
    n = int(round(hold * dt * spec.sub_hz))
    cars = track.sub_cars
    track.sub_cars = []
    if not cars:
        fx, fz, _, _ = _basis(car.yaw)
        for j in range(n - 1, -1, -1):
            past = copy.copy(car)
            past.x, past.z = car.x - fx * car.v * j / spec.sub_hz, car.z - fz * car.v * j / spec.sub_hz
            past.h = past.prevH = world.height(past.x, past.z)
            cars.append(past)
    if abs(len(cars) - n) > 1:  # a row is 30 plant ticks (+-1 on the accumulated 1/60 clock): 10 +-1 frames at 20 Hz
        raise RuntimeError(f"{spec.name}: {len(cars)} sub-frame states since the last call, expected {n}")
    frames = []
    for i, c in enumerate(cars):
        if hasattr(renderer, "water_time"):
            renderer.water_time = k * dt - (n - 1 - i) / spec.sub_hz
        frames.append(ms.render_frame(renderer, c, cams, spec.lidar))
    return frames


def apply_start_offset(car, world, ms, tag: str) -> dict | None:
    """Evaluation only: perturb the initial pose once, in the road frame of the station where this setup starts.
    START_LAT_M > 0 moves along the left route normal; START_YAW_DEG > 0 turns counter-clockwise (left).
    SETUP=v2/v3 call this on their warm start, before the pre-roll history is built."""
    lat, yaw_deg = route.start_offsets()
    suffix = route.lap_tag_suffix()
    if not suffix:
        return None
    active = lat != 0.0 or yaw_deg != 0.0
    if active and not ms.same_start():
        raise SystemExit("START_LAT_M / START_YAW_DEG require SAME_START=1")
    i = ms._sample_closest_to_s(world, car.prevS)
    lx, lz = float(world.s["lx"][i]), float(world.s["lz"][i])
    tangent = math.atan2(-float(world.s["tx"][i]), -float(world.s["tz"][i]))
    base = {"x": car.x, "z": car.z, "yaw": car.yaw, "h": car.h, "s": car.prevS}
    if lat != 0.0:
        car.x = car.x + lx * lat
        car.z = car.z + lz * lat
        car.h = car.prevH = world.height(car.x, car.z)
    if yaw_deg != 0.0:
        car.yaw = math.remainder(tangent + math.radians(yaw_deg), 2.0 * math.pi)
    return {
        "evaluation_only": True,
        "start_lat_m": lat,
        "start_yaw_deg": yaw_deg,
        "frame": "road: lateral > 0 left along the route normal; yaw > 0 counter-clockwise/left from the route tangent",
        "station_s": float(world.s["s"][i]),
        "left_normal": [lx, lz],
        "route_tangent_yaw": tangent,
        "lap_tag": os.environ.get("LAP_TAG", "").strip() or None,
        "output_tag": tag,
        "base_spawn": base,
        "spawn": {"x": car.x, "z": car.z, "yaw": car.yaw, "h": car.h, "s": car.prevS},
    }


def run_mars(rover: str, cache: Path, out: Path, *, planner=None, renderer=None,
             route_cmd_mode: str | None = None, toad_scorer=None) -> dict:
    """Option A (NAVSIM style): the model is called at rows 0, H, 2H ... from the simulated state at that moment; its
    full 4 s plan is held (anchored in the world at that moment) and every row until the next call drives the plant
    to the held plan's pose for that row's end time, re-anchored to where the rover actually is.

    STEPS=N stops after N rows (or sooner if the rover finishes). STEPS=finish runs until traveled >= need, the same
    test as the Hellas viewer, with MAX_STEPS / stuck / off-road stops. `planner` and `renderer` are for local loop
    tests only; production leaves them unset so the official model and the torch ray-march renderer are used."""
    import copy

    sys.path.insert(0, str(JOB))
    import mars_scene as ms

    # ROUTE_CMD=straight|turn (fixed STRAIGHT, or turn-level command): outputs get a separate "_<mode>" tag so earlier
    # laps (mars_<rover>.json, cars.<rover>, frames/<rover>_step*.png) are never overwritten.
    rc_mode = route.route_cmd_mode() if route_cmd_mode is None else route_cmd_mode
    if rc_mode not in route.ROUTE_CMD_MODES:
        raise SystemExit(f"unknown route_cmd_mode={rc_mode!r}")
    rc_mode = route.resolve_mode(rc_mode, rover)  # "auto" (SETUP=v2 default) -> openscene | nusc3s
    # SETUP=v2 (setup_v2.py): command rule, 0.5 s replanning + 10 Hz path tracking, NAVSIM rig for djepa / sgdrive,
    # warm start + unscored warm-up. Off (v1) = every line below behaves exactly as before.
    v2 = setup_v2.is_v2()
    # TURN_LOOKAHEAD_M / TURN_THRESHOLD_DEG non-default (ROUTE_CMD=turn): "_la15" / "_th6" is appended to the tag.
    tag = route.output_tag(rover, rc_mode)
    if any(route.start_offsets()) and not ms.same_start():
        raise SystemExit("START_LAT_M / START_YAW_DEG require SAME_START=1")
    turn_params = ({"turn_lookahead_m": route.turn_lookahead_m(), "turn_threshold_deg": route.turn_threshold_deg()}
                   if rc_mode == "turn" else {})
    # Traces are per world: out/trace.json / trace_v2.json stay Hellas-only, a woods lap writes
    # out/trace_underwood.json / trace_v2_underwood.json (route.world_file), so worlds never merge.
    world_name = route.world_id()
    if ms.WORLD_ID != world_name:
        raise SystemExit(f"RANGE_WORLD={world_name!r} but mars_scene loaded {ms.WORLD_ID!r}")
    trace_name = route.world_file("trace.json")
    trace_v2_name = route.world_file("trace_v3.json" if setup_v2.is_v3() else "trace_v2.json")
    trace = read_json(out / trace_name, {"world": world_name, "dt": 0.5, "cars": {}})
    if trace.get("world") != world_name:
        raise SystemExit(f"out/{trace_name} is for world {trace.get('world')!r}, not {world_name}")
    dt = float(trace.get("dt", 0.5))
    spec = registry.get(rover)
    if v2:
        if os.environ.get("PLAN_HOLD", "").strip() not in ("", "1"):
            raise SystemExit("SETUP=v2 replans every 0.5 s: leave PLAN_HOLD unset (or 1)")
        hold = int(round(setup_v2.REPLAN_S / dt))
        if hold < 1 or abs(hold * dt - setup_v2.REPLAN_S) > 1e-6:
            raise SystemExit(f"SETUP=v2: dt={dt} does not divide the 0.5 s replan interval")
    else:
        hold = plan_hold_rows(dt, spec.plan.poses * spec.plan.dt)
    world = ms.World()
    limit, until_finish = mars_step_limit(world.length, dt)
    every = frame_every(until_finish)
    v3 = setup_v2.is_v3()
    # Round 1 (round1.py): EGO_CF / TOAD / ORACLE_EDGES, opt-in, SETUP=v3 only; NONE = this function exactly as before
    r1 = round1.check(rover)
    monitor = lap_policy.LapMonitor(lap_policy.LapPolicy.from_env(crawl=v3), dt)
    port = ms.check_port(world)
    if v3:
        world.road_h_interp = True  # after check_port (which compares the viewer's stepped roadH); see World.project
    if renderer is None:
        renderer = ms.Renderer(world, cache / "mars")
    if r1.name == "oracle_edges":  # R1.3 DIAGNOSTIC: the true edge lines drawn on every camera frame
        import oracle_edges

        renderer = oracle_edges.OracleEdgeRenderer(renderer, world, round1.oracle_edge_w())
    cams = ms.rover_cams(rover, v2)
    car = ms.Car.spawn(world, rover)
    same_start = ms.same_start()
    pre_roll: dict[int, object] = {}
    start_meta = None
    if v2:
        # warm start: on the centreline warmup_s x start_v before the usual start, moving at start_v; the model drives
        # from row 0 and rows < warm_rows are unscored. Wheel / throttle / brake stay 0 (nothing is invented).
        v0, warm_rows = setup_v2.start_v(), int(round(setup_v2.warmup_s() / dt))
        if warm_rows < spec.history_frames - 1:
            raise SystemExit(f"SETUP=v2: warm-up {warm_rows} rows < {spec.history_frames - 1} history frames")
        f = ms.centreline_spawn_fields(world, ms.spawn_back(rover) + v0 * setup_v2.warmup_s())
        car = ms.Car(id=rover, x=f["x"], z=f["z"], yaw=f["yaw"], v=v0, h=f["h"], prevH=f["h"], pitch=f["pitch"],
                     roll=f["roll"], prevS=f["s"], need=f["back"] + world.length)
        start_meta = apply_start_offset(car, world, ms, tag)
        fx0, fz0, _, _ = _basis(car.yaw)
        for back_k in range(1, max(4, spec.history_frames)):
            past = copy.copy(car)
            past.x, past.z = car.x - fx0 * v0 * NAVSIM_DT * back_k, car.z - fz0 * v0 * NAVSIM_DT * back_k
            past.h = past.prevH = world.height(past.x, past.z)
            pre_roll[-back_k] = past
    else:
        start_meta = apply_start_offset(car, world, ms, tag)
    spawn = {"x": car.x, "z": car.z, "yaw": car.yaw, "h": car.h, "s": car.prevS}
    call0_command = route.command_for_mode(rc_mode, spec.route, world, car)
    start_x, start_z = car.x, car.z
    track = EgoTrack(car, spec.route, spec.route_target, spec.ego_can_bus)
    track.rc_mode = rc_mode
    if spec.sub_hz:  # openpilot: the model runs at sub_hz, so the adapter is fed every sub_hz frame (sub_history above)
        sub_every = 1.0 / (spec.sub_hz * ms.TICK)
        if abs(sub_every - round(sub_every)) > 1e-6:
            raise SystemExit(f"{rover}: sub_hz={spec.sub_hz} is not a whole number of plant ticks ({ms.TICK:.6f} s)")
        track.enable_sub(int(round(sub_every)))
    if v2:
        track.warm_start([pre_roll[-3], pre_roll[-2], pre_roll[-1], car], v0)
    t0 = time.time()
    if planner is None:
        model = MarsRover(rover, cache)
        load_s = time.time() - t0
    else:
        # Local tests / CPU replay: an object with .step (adapter path: Plan, extra, provenance), an object with
        # .forward, or a callable (world, car, ego) -> (trajectory, extra).
        model = planner
        load_s = 0.0

    def call_planner(history, ego) -> tuple[torch.Tensor, float, dict, dict | None]:
        if hasattr(model, "step"):
            plan_obj, extra, prov = model.step(history, ego)
            return plan_obj.trajectory, plan_obj.dt, extra, prov
        if hasattr(model, "forward"):
            trajectory, extra = model.forward(history, ego)
        else:
            trajectory, extra = model(world, car, ego)
        return trajectory, NAVSIM_DT, extra, None

    model_info = getattr(model, "info", {"plan_source": "standin"})
    plan_shapes = {(spec.plan.poses, 3)}
    toad = None
    gov_stop = None  # R2.3: the Governor (its optional GOV_STOP_SHARE stop rule), else None
    mirror = None    # R3.1: the MirrorAvg wrapper (MIRROR_AVG=1; runs under the GOV cap), else None
    if round1.mirror_avg():
        import mirror_avg

        mirror = mirror_avg.MirrorAvg(call_planner)
        call_planner = mirror
    if r1.name in ("egocf", "a8sweep"):  # R1.1: the same frames + command, counterfactual ego speed / acceleration
        import ego_cf

        call_planner = ego_cf.EgoCF(call_planner, "pick" if r1.name == "egocf" else "sweep", round1.ego_cf_calls())
    elif r1.name == "gov":  # R2.3: clip the planner's own plan to a curvature cap (gov.py; plan only, no route info)
        import gov

        gov_share, gov_min_calls = round1.gov_stop()
        gov_stop = gov.Governor(call_planner, round1.gov_kmax(), gov_share, gov_min_calls,
                                derived=rover in round1.GOV_DERIVED_ROVERS)
        call_planner = gov_stop
    elif r1.name == "toad":  # R1.2: TOAD CEM refinement of the planner's own top-64 with the DrivoR scorer
        import toad_refiner

        target = getattr(model, "adapter", model)
        target.export_topk = toad_refiner.TOPK
        if toad_scorer is None:
            toad_deps = toad_refiner.ensure_deps(cache)
            toad_repo = toad_refiner.ensure_repo(cache / "TOAD")
            toad_ckpt = toad_refiner.ensure_weights(cache / "weights" / toad_refiner.WEIGHTS_SUBDIR)
            toad_dev = "cuda" if torch.cuda.is_available() else "cpu"
            t_load = time.time()
            toad_model, toad_dcs, toad_info = toad_refiner.load_scorer(toad_repo, toad_ckpt, toad_dev)
            toad_info = {**toad_info, **{f"toad_dep_{k}": v for k, v in toad_deps.items()},
                         "toad_load_s": round(time.time() - t_load, 1)}
        else:  # local tests: (scorer model, dcs module, info, device)
            toad_model, toad_dcs, toad_info, toad_dev = toad_scorer
        toad_cams = toad_refiner.scorer_cams(ms)
        toad = toad_refiner.Toad(call_planner, lambda: getattr(target, "topk_out", None),
                                 lambda: ms.render_frame(renderer, car, toad_cams), toad_model, toad_dcs, toad_dev)
        call_planner = toad
        plan_shapes.add((8, 3))  # a refined plan: DrivoR's 8 poses at 0.5 s
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob(f"{tag}_step*.png"):
        old.unlink()
    need = spec.history_frames
    poses = spec.plan.poses
    snaps: dict[int, object] = dict(pre_roll)  # car state at the start of each row = the NAVSIM frame of that row
    # (v2: rows -1, -2 .. are the constant-velocity pre-roll, read only by warm-up calls)
    scored: dict | None = None      # v2: state at the scored start (row warm_rows)
    ctrl_ticks = int(round(setup_v2.CONTROL_DT / ms.TICK))  # v2: 6 plant ticks per 10 Hz control update
    frame_cache: dict[int, dict] = {}
    rows, log, calls = [], [], []
    plan = None                     # the held plan of the latest call
    sim_time = 0.0
    render_s = forward_s = 0.0
    errors: list[float] = []
    stop_reason = "steps"
    saved_steps: set[int] = set()
    k = 0
    while k < limit:
        snaps[k] = copy.copy(car)
        if v2 and k == warm_rows:
            scored = {"step": k, "t": round(k * dt, 3), "pose": [round(v, 3) for v in (car.x, car.z, car.yaw)],
                      "s": round(float(world.project(car.x, car.z)["s"]), 3), "v": round(car.v, 3),
                      "traveled": car.traveled, "need": car.need - car.traveled}
        if k % hold == 0:           # model call from the simulated state now
            t1 = time.time()
            history = []
            if spec.sub_hz:
                history = sub_history(spec, track, car, world, ms, renderer, cams, k, dt, hold)
                frame_cache[k] = history[-1]
            for j in ([] if spec.sub_hz else range(k - need + 1, k + 1)):
                if not v2:
                    j = max(j, 0)   # before t = 0 the rover was parked at its spawn (v2: the pre-roll snaps)
                if j not in frame_cache:
                    if hasattr(renderer, "water_time"):  # woods river ripples on the race clock (view.sync time)
                        renderer.water_time = j * dt
                    frame_cache[j] = ms.render_frame(renderer, snaps[j], cams, spec.lidar)
                history.append(frame_cache[j])
            render_s += time.time() - t1
            saved = []
            if should_save_call(len(calls), every):
                saved = ms.save_frame_images(frame_cache[k], frames_dir, f"{tag}_step{k:02d}")
                saved_steps.add(k)
            ego = track.status(world, car)
            ego["command"] = route.command_for_mode(rc_mode, spec.route, world, car)
            t2 = time.time()
            trajectory, plan_dt, extra, prov = call_planner(history, ego)
            forward_s += time.time() - t2
            if tuple(trajectory.shape[-2:]) not in plan_shapes or not torch.isfinite(trajectory).all():
                raise RuntimeError(f"{rover} trajectory {tuple(trajectory.shape)} is not finite (B, {poses}, 3)")
            anchor = (car.x, car.z, car.yaw)
            plan = {"call": len(calls), "step": k, "trajectory": trajectory, "dt": plan_dt, "anchor": anchor}
            speed_cap_rec = None
            if v2:
                plan["path"] = tracking.plan_polyline(anchor, trajectory, plan_dt)
                speed_cap_rec = swap_hooks.apply_speed_cap(plan["path"], trajectory, plan_dt, v2)
            calls.append({
                "call": len(calls), "step": k, "t": round(k * dt, 3),
                **({"speed_cap": speed_cap_rec} if speed_cap_rec is not None else {}),
                "pose": [round(v, 3) for v in anchor], "v": round(car.v, 3),
                **({"command_fed": [float(v) for v in ego["command"]]} if rc_mode != "route" or v2 else {}),
                "ego": {"command": ego["command"], "velocity": [round(v, 3) for v in ego["velocity"]],
                            "acceleration": [round(v, 3) for v in ego["acceleration"]],
                            **({"target_point": [round(v, 3) for v in ego["target_point"]]}
                               if spec.route_target else {}),
                            **({"can_bus_frames": [{k_: (round(v_, 4) if isinstance(v_, float) else
                                                         [round(x_, 4) for x_ in v_]) for k_, v_ in f_.items()}
                                                   for f_ in ego["can_bus_frames"]], "gravity": ego["gravity"]}
                               if spec.ego_can_bus else {})},
                "raw_plan": [[round(v, 4) for v in pose] for pose in trajectory[0].tolist()],
                "world_plan": [[round(v, 3) for v in ego_to_world(anchor, pose)] for pose in trajectory[0].tolist()],
                "rows": [], "frames": saved, **extra,
                **({"provenance": prov} if prov is not None else {}),  # full-precision raw plan + input digests
            })
            if gov_stop is not None and gov_stop.stop_reason:  # R2.3 GOV_STOP_SHARE: the call is logged, no rows driven
                stop_reason = gov_stop.stop_reason
                break
        m = k - plan["step"]       # row inside the held plan
        t_plan = (m + 1) * dt      # the plan pose this row must reach by its end
        if v2:
            k, stop = _v2_row(k, dt, plan, car, world, ms, track, monitor, ctrl_ticks, rows, log, calls, errors,
                              rover, limit, until_finish, sim_time, v3)
            sim_time = stop["sim_time"]
            if stop["verdict"] is not None:
                stop_reason = stop["verdict"]
                break
            k += 1
            continue
        target_ego_call = pose_at(plan["trajectory"], t_plan, plan["dt"])
        target_world = ego_to_world(plan["anchor"], target_ego_call)
        target_now = world_to_ego(car, target_world)   # re-anchored to where the rover actually is
        act = plant_action(target_now, world, car, dt)
        steer, throttle, brake = act["applied"]
        start = (car.x, car.z, car.yaw, car.v)
        # Replay exactly like simulate.ts tick(): the row index is floor(time / dt) on the accumulated 1/60 clock.
        # updateProgress is called with the time at the start of each 1/60 tick, before time advances.
        ticks = 0
        contact = False
        while math.floor(sim_time / dt) <= k:
            before = (car.x, car.z, car.yaw)
            ms.step_car(car, world, steer, throttle, brake, ms.TICK)
            at = (car.x, car.z)
            ms.resolve_solids(car, world)
            contact = contact or (car.x, car.z) != at   # a stone pushed the rover this tick
            ms.update_progress(car, world, sim_time)
            track.tick(before, car, ms.TICK)
            sim_time += ms.TICK
            ticks += 1
        track.end_step(car, dt)
        err = math.hypot(car.x - target_world[0], car.z - target_world[1])
        errors.append(err)
        rows.append(act["applied"])
        calls[plan["call"]]["rows"].append(k)
        log.append({
            "step": k, "t": round(k * dt, 3), "call": plan["call"], "plan_index": m, "plan_time": round(t_plan, 3),
            "pose": [round(v, 3) for v in start[:3]], "v": round(start[3], 3),
            "target_at_call": [round(v, 4) for v in target_ego_call],
            "target_world": [round(v, 3) for v in target_world],
            **act, "ticks": ticks,
            "after": {"x": round(car.x, 3), "z": round(car.z, 3), "yaw": round(car.yaw, 4), "v": round(car.v, 3),
                      "on_road": car.onRoad, "traveled": round(car.traveled, 3),
                      "finished": None if car.finished is None else round(car.finished, 3)},
            "tracking_error_m": round(err, 3),
            "pose_in_plan_frame": [round(v, 3) for v in world_to_ego(
                type("A", (), {"x": plan["anchor"][0], "z": plan["anchor"][1], "yaw": plan["anchor"][2]})(),
                [car.x, car.z, car.yaw])],
        })
        cap_note = f"finish cap {limit}" if until_finish else str(limit)
        print(f"[mars] {rover} step {k + 1}/{cap_note} call {plan['call']} plan row {m} pose ({car.x:.2f}, {car.z:.2f}) "
              f"v {car.v:.2f} m/s traveled {car.traveled:.2f}/{car.need:.1f} m err {err:.2f} m "
              f"cmd {act['applied']} raw {act['raw']}", flush=True)

        verdict = monitor.update(k, car, world.project(car.x, car.z), act["a_need"], contact)
        if verdict is not None:
            stop_reason = verdict
            break
        k += 1
    else:
        stop_reason = "max_steps" if until_finish else "steps"

    last_k = (len(log) - 1) if v3 else (len(rows) - 1)  # v3: the row index (v2 counted 10 Hz controls here)
    if last_k >= 0 and last_k not in saved_steps:
        t1 = time.time()
        if hasattr(renderer, "water_time"):
            renderer.water_time = sim_time
        last_frames = ms.render_frame(renderer, car, cams, spec.lidar)
        render_s += time.time() - t1
        ms.save_frame_images(last_frames, frames_dir, f"{tag}_step{last_k:02d}")
        saved_steps.add(last_k)

    world_extra = {"world": world_name, "renderer_backend": getattr(renderer, "backend", "torch")} \
        if world_name != "hellas" else {}
    straight_extra = world_extra if rc_mode == "route" and not v2 else {**world_extra,
        "route_cmd_mode": rc_mode, "output_tag": tag,
        "commands_fed": [c.get("command_fed") for c in calls],  # ego command handed to the adapter at each call
        **turn_params}  # ROUTE_CMD=turn: look-ahead window (m) and threshold (deg) used
    if v2:
        straight_extra.update(_v2_summary(scored, car, world, warm_rows, log))
    if mirror is not None:
        straight_extra.update(mirror_avg.fields(calls, mirror))
    if r1.name:
        straight_extra.update(round1.result_fields(r1))
        straight_extra["round1_summary"] = round1.summary(r1, calls)
        if toad is not None:
            straight_extra["toad_info"] = {**toad_info, "render_s": round(toad.render_s, 1),
                                           "refine_s": round(toad.refine_s, 1)}
    if start_meta is not None:
        straight_extra["meta"] = {"start_offset": start_meta}
    (out / f"mars_{tag}.json").write_text(json.dumps({
        "rover": rover, **straight_extra, "same_start": same_start, "spawn": spawn, "call0_command": call0_command,
        "dt": dt, "plan_hold_rows": hold, "model_call_steps": [c["step"] for c in calls],
        "finished": car.finished is not None, "stop_reason": stop_reason, "lap_events": monitor.summary(),
        "route_length_m": world.length, "need_m": car.need, "progress_m": car.traveled,
        "lap_time_s": car.finished, "calls": calls, "steps": log}, indent=1) + "\n")
    if v2:
        # 10 Hz controls + the warm initial state: not replayable by the viewer's 0.5 s cold-start trace, so a
        # separate file; out/trace.json is never touched by a v2 lap
        trace_v2 = read_json(out / trace_v2_name, {"world": world_name, "setup": setup_v2.setup(), "cars": {}})
        if trace_v2.get("world") != world_name:
            raise SystemExit(f"out/{trace_v2_name} is for world {trace_v2.get('world')!r}, not {world_name}")
        trace_v2.setdefault("cars", {})[tag] = {
            "row_dt": dt, "control_dt": setup_v2.CONTROL_DT, "tick": ms.TICK,
            "start": {"x": spawn["x"], "z": spawn["z"], "yaw": spawn["yaw"], "h": spawn["h"], "s": spawn["s"],
                      "v": setup_v2.start_v()},
            "controls": rows}  # [steer, throttle, brake, ticks] per control update, in order
        (out / trace_v2_name).write_text(json.dumps(trace_v2, indent=1) + "\n")
    else:
        trace = read_json(out / trace_name, {"world": world_name, "dt": dt, "cars": {}})  # re-read: keep other rovers
        trace.setdefault("cars", {})[tag] = rows
        trace["world"], trace["dt"] = world_name, dt
        (out / trace_name).write_text(json.dumps(trace, indent=2) + "\n")
    cam_text = ", ".join(f"{c.name} {c.width}x{c.height}" for c in cams)
    moved = math.hypot(car.x - start_x, car.z - start_z)
    return {
        "state": "loaded", "mode": "mars", **model_info,
        "same_start": same_start, "spawn": spawn, "call0_command": call0_command,
        "input": f"rendered {world_name.capitalize()} frames ({cam_text}), ego status from the simulated plant, route command",
        "control": (f"replan every {hold * dt:g} s; follow the latest plan's path at "
                    f"{1 / setup_v2.CONTROL_DT:g} Hz (pure pursuit max({setup_v2.LOOKAHEAD_MIN_M:g} m, "
                    f"{setup_v2.LOOKAHEAD_S:g} s x v) for steer, plan time + {setup_v2.track_horizon_s():g} s for speed) "
                    f"through the inverted plant" + (", straight-line look-ahead, brake/steer friction-circle "
                                                     "coordination, interpolated road height" if v3 else "") if v2 else
                    f"hold the model's {hold * dt:g} s plan, track it per {dt} s row through the inverted plant, "
                    f"call again every {hold} rows"),
        "steps": len(rows), "dt": dt, "plan_hold_rows": hold, "model_calls": len(calls),
        "model_call_steps": [c["step"] for c in calls], "world_json": world.digest, "port_check": port,
        "renderer": (f"woods_three: {renderer.three.describe()}" if getattr(renderer, "three", None) is not None
                     else f"torch ray-march on {getattr(renderer, 'device', 'cpu')}"),
        "look": getattr(renderer, "look", ms.LOOK),  # MARS_LOOK: "nasa" (Navcam ground / sky) or "classic"
        "seconds": {"load": round(load_s, 1), "render": round(render_s, 1), "forward": round(forward_s, 1),
                    **({"forward_first_pass": round(mirror.forward_first_s, 1),
                        "forward_mirror_pass": round(mirror.forward_mirror_s, 1)} if mirror is not None else {})},
        "distance_m": round(moved, 2), "final_v": round(car.v, 3), "on_road": car.onRoad,
        "tracking_error_m": {"mean": round(sum(errors) / len(errors), 3) if errors else 0.0,
                             "max": round(max(errors), 3) if errors else 0.0},
        "plan_end_first_call": calls[0]["raw_plan"][-1] if calls else None, "command": rows[0] if rows else None,
        "commands": len(rows),
        "finished": car.finished is not None, "stop_reason": stop_reason,
        "off_road_s": monitor.summary()["off_road_s"], "max_dist_from_centreline_m": round(monitor.max_dist_m, 2),
        "solid_contact_rows": monitor.summary()["solid_contact_rows"],
        "route_length_m": round(world.length, 3), "need_m": round(car.need, 3),
        "progress_m": round(car.traveled, 3),
        "lap_time_s": None if car.finished is None else round(car.finished, 3),
        "frames": sorted(str(p.relative_to(out)) for p in frames_dir.glob(f"{tag}_step*.png")),
        **straight_extra,
    }


def main() -> None:
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    cache = JOB / "cache"
    rover = os.environ.get("ROVER", "djepa")
    mode = os.environ.get("MODE", "single")
    if rover not in DEFAULT_ROVERS:
        raise SystemExit(f"unknown ROVER={rover}; use {', '.join(DEFAULT_ROVERS)}")
    if mode not in {"single", "mars", "sanity"}:
        raise SystemExit(f"unknown MODE={mode}; use single, mars or sanity")
    if mode == "sanity":
        # Step-2 GPU sanity checks (sanity.py): writes out/sanity/<rover>.json, leaves manifest.json and trace.json alone.
        import sanity

        try:
            result = sanity.run_sanity(rover, cache, out)
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - leave a result file for the failed rover
            traceback.print_exc()
            (out / "sanity").mkdir(parents=True, exist_ok=True)
            (out / "sanity" / f"{rover}.json").write_text(json.dumps(
                {"rover": rover, "mode": "sanity", "state": "blocked", "why": f"{type(exc).__name__}: {exc}"}, indent=1) + "\n")
            raise SystemExit(1)
        (out / "sanity").mkdir(parents=True, exist_ok=True)
        (out / "sanity" / f"run_meta_{rover}.txt").write_text(
            f"paid=0\nrover={rover}\nmode=sanity\nsha={registry.get(rover).repo_sha}\ntorch={result['env']['torch']}\n\n{gpu_text()}\n")
        return
    # ROUTE_CMD=straight only applies to the MODE=mars lap; its results go under a separate "<rover>_straight" key and
    # run_meta_<rover>_straight.txt, so the earlier route-rule laps stay as they are.
    lap_suffix = route.lap_tag_suffix()
    if lap_suffix and mode != "mars":
        raise SystemExit(f"START_LAT_M / START_YAW_DEG / LAP_TAG are only for MODE=mars (got MODE={mode})")
    if any(route.start_offsets()) and os.environ.get("SAME_START", "").strip() != "1":
        raise SystemExit("START_LAT_M / START_YAW_DEG require SAME_START=1")
    v2 = setup_v2.is_v2()
    if v2 and mode != "mars":
        raise SystemExit(f"SETUP=v2 is only for MODE=mars (got MODE={mode})")
    rc_mode = route.route_cmd_mode()
    if rc_mode != "route" and mode != "mars":
        raise SystemExit(f"ROUTE_CMD={rc_mode} is only for MODE=mars (got MODE={mode})")
    rc_mode = route.resolve_mode(rc_mode, rover)  # "auto" -> openscene | nusc3s
    r1 = round1.check(rover, mode)
    tag = route.output_tag(rover, rc_mode)
    # the original (Hellas v1 route-rule) outputs: manifest rovers.<rover>, run_meta.txt; a woods lap never uses them
    legacy = rc_mode == "route" and not v2 and route.world_id() == "hellas" and not lap_suffix
    turn_params = ({"turn_lookahead_m": route.turn_lookahead_m(), "turn_threshold_deg": route.turn_threshold_deg()}
                   if rc_mode == "turn" else {})
    # Keep the other rovers' results; only this rover's entry is rewritten.
    manifest = read_json(out / "manifest.json", {})
    if legacy:
        manifest.setdefault("input", "gradient 512x256, two identical frames, straight command, zero speed")
        manifest.update({"paid": 0, "smoke": False, "rover": rover, "mode": mode})
    rovers = manifest.setdefault("rovers", {})
    if legacy:
        for name, entry in DEFAULT_ROVERS.items():
            rovers.setdefault(name, dict(entry))
    sha = registry.get(rover).repo_sha
    runner = lambda c: make_adapter(rover, c).single()  # noqa: E731  MODE=single: the original load check
    if mode == "mars":
        runner = lambda c: run_mars(rover, c, out)  # noqa: E731
    try:
        rovers[tag] = runner(cache)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - SystemExit from sha checks too
        traceback.print_exc()
        rovers[tag] = {"state": "blocked", "mode": mode, "why": f"{type(exc).__name__}: {exc}"}
    if mode == "single" and rovers[rover].get("state") == "loaded":
        trace = read_json(out / route.world_file("trace.json"), {"world": route.world_id(), "dt": 0.5, "cars": {}})
        trace.setdefault("cars", {})[rover] = [rovers[rover]["command"]]
        (out / route.world_file("trace.json")).write_text(json.dumps(trace, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    meta_path = out / "run_meta.txt" if legacy else out / f"run_meta_{tag}.txt"
    meta_extra = "" if legacy else (f"route_cmd_mode={rc_mode}\ncommands_fed="
                                                 + json.dumps(rovers[tag].get("commands_fed")) + "\n")
    if route.world_id() != "hellas":
        meta_extra += f"world={route.world_id()}\nrenderer_backend={os.environ.get('WOODS_RENDERER', 'three')}\n"
    meta_extra += "".join(f"{k}={v:g}\n" for k, v in turn_params.items())
    if lap_suffix:
        start_lat, start_yaw = route.start_offsets()
        meta_extra += f"start_lat_m={start_lat}\nstart_yaw_deg={start_yaw}\noutput_tag={tag}\n"
    if v2:
        meta_extra += "".join(f"{k}={v}\n" for k, v in setup_v2.params().items())
    if round1.mirror_avg():
        meta_extra += "mirror_avg=1\n"
    if r1.name:
        meta_extra += f"round1_arm={r1.name}\ndiagnostic={int(r1.diagnostic)}\n"
        meta_extra += "".join(f"{k}={v}\n" for k, v in r1.params.items())
    meta_path.write_text(f"paid=0\nrover={rover}\nmode={mode}\n{meta_extra}sha={sha}\n\n{gpu_text()}\n")
    print(json.dumps({tag: rovers[tag]}, indent=2))
    if rovers[tag].get("state") != "loaded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

