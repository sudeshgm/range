"""Route signals for the models, computed from the course (never from a model).

navsim4: NAVSIM driving_command one-hot (left, straight, right, unknown). NAVSIM's own definition (paper supplement,
"Navigation Goal"): interpolate the route centreline s = 20 m ahead of the ego, express that point in the ego frame,
and call it LEFT / RIGHT when its lateral offset exceeds +-2 m, otherwise STRAIGHT. (Until 2026-12-06 this used a
bearing > 0.35 rad, about 7 m of lateral offset at 20 m, which kept saying STRAIGHT long after the rover had left the
lane centre.)

ROUTE_CMD (env): "route" (default, unset) = the rule above, computed at each call. "straight" = the fixed STRAIGHT
one-hot [0, 1, 0, 0] at every call, so the model gets no turn guidance from the route (approved 2026-12-07: test whether a
model reaches the finish line on its own). command() is the only place the lap loop gets its command, and every adapter
(djepa, ipad, sgdrive, ltf) reads ego["command"], so the fixed value passes through each adapter's own command mapping.

nusc3: VAD / nuScenes ego_fut_cmd order (right, left, straight), from VAD's vad_nuscenes_converter.py (final future
offset >= 2 m right -> Turn Right, <= -2 m -> Turn Left, else Go Straight). Only the order mapping is used today.
"""

from __future__ import annotations

import math
import os

import numpy as np

NAVSIM_COMMAND_LATERAL_M = 2.0  # left / right when the centreline point 20 m ahead is more than 2 m to that side
NAVSIM_COMMAND_AHEAD_SAMPLES = 10  # samples are 2 m apart (worlds.ts resample step) -> 20 m along the centreline

LEFT, STRAIGHT, RIGHT, UNKNOWN = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]


def navsim_lateral(world, car) -> float:
    i = world.project_index(car.x, car.z)
    j = (i + NAVSIM_COMMAND_AHEAD_SAMPLES) % world.n
    lx, lz = -math.cos(car.yaw), math.sin(car.yaw)  # ego left (plant frame)
    return (world.sx[j] - car.x) * lx + (world.sz[j] - car.z) * lz  # + = point is to the ego's left


def navsim4(world, car) -> list[float]:
    lateral = navsim_lateral(world, car)
    if lateral > NAVSIM_COMMAND_LATERAL_M:
        return [1.0, 0.0, 0.0, 0.0]
    if lateral < -NAVSIM_COMMAND_LATERAL_M:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 1.0, 0.0, 0.0]


def navsim4_name(cmd: list[float]) -> str:
    return ("left", "straight", "right", "unknown")[max(range(4), key=lambda k: cmd[k])]


def mirror_navsim4(cmd: list[float]) -> list[float]:
    """Left <-> right (for the mirrored-scene and command-flip tests)."""
    return [cmd[2], cmd[1], cmd[0], cmd[3]]


def navsim4_to_nusc3(cmd: list[float]) -> list[float]:
    """NAVSIM (left, straight, right, unknown) -> VAD (right, left, straight). Unknown maps to straight."""
    name = navsim4_name(cmd)
    return {"right": [1.0, 0.0, 0.0], "left": [0.0, 1.0, 0.0]}.get(name, [0.0, 0.0, 1.0])


COMMANDS = {"navsim4": navsim4}


# ---------------------------------------------------------------- ROUTE_CMD=turn (turn-level, NAVSIM-style)
# The command describes the route ahead, like NAVSIM's navigation command at a junction, but computed from the
# centreline shape only. It never uses the ego's lateral offset or heading error, so it gives no lane-keeping coaching
# (Sudesh, 2026-12-08: see whether the models reach the finish line on their own).
#   1. Project the ego onto the route centreline (nearest centreline sample; index only, not the lateral value).
#   2. Centreline heading in the plant yaw convention (yaw = atan2(-fx, -fz), +yaw = left) on the segment starting at
#      each sample, in the direction of travel (increasing sample index on Hellas).
#   3. Heading change = centreline heading TURN_LOOKAHEAD_M ahead minus the heading at the projected sample, wrapped to
#      +-180 deg.
#   4. LEFT if change > +TURN_ANGLE_DEG, RIGHT if change < -TURN_ANGLE_DEG, else STRAIGHT.
# Parameters:
#   TURN_LOOKAHEAD_M = 30 m: the top of the suggested 20-30 m band, about the 4 s plan horizon at 7.5 m/s. A longer
#     window sees a bend earlier, as a turn-level command should.
#   TURN_ANGLE_DEG = 8 deg: over 30 m that is a centreline radius of 30 / radians(8) = 215 m. Tighter bends are turns,
#     gentler ones are straight. On Hellas the 30 m heading change runs from -2.8 deg (radius ~610 m) to -23.5 deg
#     (radius ~73 m), and the loop turns right everywhere (total -360 deg), so the profile is RIGHT / STRAIGHT only.
#   No hysteresis or minimum segment length: the raw profile on Hellas has 5 long segments (shortest 96 m) and never
#     flip-flops (test_route_cmd_turn_profile).
# Env overrides (2026-12-10, Sudesh: test whether a later RIGHT switch changes the laps):
#   TURN_LOOKAHEAD_M   window in metres (default 30). TURN_THRESHOLD_DEG   threshold in degrees (default 8).
#   Unset / "" = the defaults, and the command is then bit-identical to the constants above. Non-default values in
#   ROUTE_CMD=turn give the outputs a suffix ("_la15", "_th6") so the "<rover>_turn" laps are never overwritten.
TURN_LOOKAHEAD_M = 30.0
TURN_ANGLE_DEG = 8.0


def _turn_env(name: str, default: float, positive: bool) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{name}={raw!r}: must be a number") from None
    if not math.isfinite(value) or (value <= 0.0 if positive else value < 0.0):
        raise SystemExit(f"{name}={raw!r}: must be {'> 0' if positive else '>= 0'} and finite")
    return value


def turn_lookahead_m() -> float:
    """TURN_LOOKAHEAD_M env, default TURN_LOOKAHEAD_M = 30 m."""
    return _turn_env("TURN_LOOKAHEAD_M", TURN_LOOKAHEAD_M, positive=True)


def turn_threshold_deg() -> float:
    """TURN_THRESHOLD_DEG env, default TURN_ANGLE_DEG = 8 deg."""
    return _turn_env("TURN_THRESHOLD_DEG", TURN_ANGLE_DEG, positive=False)


def _num_tag(v: float) -> str:
    return f"{v:g}".replace(".", "p").replace("-", "m")


def turn_param_suffix() -> str:
    """"" at the defaults; "_la15" / "_th6" / "_la15_th6" when TURN_LOOKAHEAD_M / TURN_THRESHOLD_DEG are non-default."""
    suffix = ""
    if turn_lookahead_m() != TURN_LOOKAHEAD_M:
        suffix += f"_la{_num_tag(turn_lookahead_m())}"
    if turn_threshold_deg() != TURN_ANGLE_DEG:
        suffix += f"_th{_num_tag(turn_threshold_deg())}"
    return suffix


def output_tag(rover: str, mode: str) -> str:
    """Output key: <rover> (route), <rover>_straight, <rover>_turn, <rover>_turn_la15 (non-default turn window)."""
    tag = rover if mode == "route" else f"{rover}_{mode}"
    return tag + turn_param_suffix() if mode == "turn" else tag


def _centreline_headings(world):
    x = [float(v) for v in world.s["x"]]
    z = [float(v) for v in world.s["z"]]
    sv = [float(v) for v in world.s["s"]]
    n = len(x)
    h = [math.atan2(-(x[(i + 1) % n] - x[i]), -(z[(i + 1) % n] - z[i])) for i in range(n)]
    return sv, h


def turn_heading_change_deg(world, car) -> float:
    """Centreline heading change (deg, left +) from the ego's projected sample to turn_lookahead_m() further along."""
    sv, h = _centreline_headings(world)
    n = len(sv)
    i = world.project_index(car.x, car.z)
    target = (sv[i] + turn_lookahead_m()) % world.length
    j = min(range(n), key=lambda k: min(abs(sv[k] - target), world.length - abs(sv[k] - target)))
    return math.degrees(math.remainder(h[j] - h[i], 2 * math.pi))


def turn_command(world, car) -> list[float]:
    change = turn_heading_change_deg(world, car)
    threshold = turn_threshold_deg()
    if change > threshold:
        return list(LEFT)
    if change < -threshold:
        return list(RIGHT)
    return list(STRAIGHT)


ROUTE_CMD_MODES = ("route", "straight", "turn")


def route_cmd_mode() -> str:
    """ROUTE_CMD env: unset / "" / "route" -> "route"; "straight" -> "straight"; "turn" -> "turn"; else stop."""
    mode = os.environ.get("ROUTE_CMD", "").strip().lower() or "route"
    if mode not in ROUTE_CMD_MODES:
        raise SystemExit(f"unknown ROUTE_CMD={mode!r} ({'|'.join(ROUTE_CMD_MODES)})")
    return mode


def command_for_mode(mode: str, kind: str, world, car) -> list[float]:
    if kind not in COMMANDS:
        raise SystemExit(f"unknown route command kind {kind!r} ({'|'.join(COMMANDS)})")
    if mode == "straight":
        return list(STRAIGHT)
    if mode == "turn":
        return turn_command(world, car)
    return COMMANDS[kind](world, car)


def command(kind: str, world, car) -> list[float]:
    return command_for_mode(route_cmd_mode(), kind, world, car)


def turn_profile(world, start_index: int) -> list[dict]:
    """ROUTE_CMD=turn command along the centreline from start_index, in the direction of travel, using the current
    TURN_LOOKAHEAD_M / TURN_THRESHOLD_DEG. Distances are measured from start_index along the centreline (the lap's
    progress from the same-start spawn). Returns segments [{"command", "from_m", "to_m"}]; the last one wraps to the end
    of the loop. Segments are split where the command changes between consecutive samples (2 m apart on Hellas)."""
    import types

    sv, _ = _centreline_headings(world)
    n = len(sv)
    steps = [sv[k + 1] - sv[k] for k in range(n - 1)]  # the closing segment back to sample 0 may differ
    if abs(sv[0]) > 1e-9 or max(steps) - min(steps) > 1e-6:
        raise SystemExit("turn_profile expects centreline samples evenly spaced from s = 0")
    names = []
    for k in range(n):
        i = (start_index + k) % n
        car = types.SimpleNamespace(x=float(world.s["x"][i]), z=float(world.s["z"][i]), yaw=0.0)
        names.append(navsim4_name(turn_command(world, car)))
    segs = []
    for k, name in enumerate(names):
        if not segs or segs[-1]["command"] != name:
            if segs:
                segs[-1]["to_m"] = 2.0 * k
            segs.append({"command": name, "from_m": 2.0 * k, "to_m": None})
    segs[-1]["to_m"] = float(world.length)
    return segs


def format_turn_profile(world, start_index: int) -> str:
    segs = turn_profile(world, start_index)
    # end = last sample in the segment (2 m before the next segment starts), as in JOB.md ("RIGHT 0-96 m, STRAIGHT
    # 98-262 m"); the final segment runs to the end of the loop
    sv, _ = _centreline_headings(world)
    step = sv[1] - sv[0]
    body = ", ".join(f"{g['command'].upper()} {g['from_m']:.0f}-"
                     f"{(g['to_m'] if k == len(segs) - 1 else g['to_m'] - step):.0f}" for k, g in enumerate(segs))
    return (f"ROUTE_CMD=turn profile (look-ahead {turn_lookahead_m():g} m, threshold {turn_threshold_deg():g} deg, "
            f"centreline {world.length:.1f} m): {body}")


# ---------------------------------------------------------------- CARLA target point (TCP / Bench2Drive)
# CARLA agents get a sparse route and steer for the next route point ("target point"), besides the RoadOption command.
# What the Bench2Drive TCP agent does (Thinklab-SJTU/Bench2Drive leaderboard @55831bf, Bench2DriveZoo tcp/admlp
# team_code/tcp_b2d_agent.py and planner.py):
#   1. The dense route (GlobalRoutePlanner, hop_resolution 1 m) is cut by downsample_route(route, 50): the first point,
#      every point where the RoadOption changes, the point after more than 50 m (with 1 m hops: every 52nd point), and
#      the last point.
#   2. RoutePlanner(min_distance 4, max_distance 50).run_step(gps): pops every point that came within 4 m of the GPS
#      position (searching up to 50 m of route ahead) and returns route[1], the next point not yet reached.
#   3. target_point = R(compass) (route[1] - gps): the point in the vehicle frame, (forward, right) in CARLA's
#      left-handed axes, origin at the GNSS sensor, which the agent mounts at x = -1.4 m (behind the vehicle origin).
# Here, on Hellas (no junctions, so every dense point is LANEFOLLOW and step 1 only cuts by distance):
#   - the route is the closed centreline, anchored at the finish line (the lap's end, mars_scene.FINISH_S) and cut
#     every CARLA_TARGET_SPACING_M = 52 m around the loop (the last gap before the finish line is shorter);
#   - stateless instead of popping: the target is the first cut point ahead of the GNSS point's projection along the
#     centreline that is more than CARLA_TARGET_MIN_M = 4 m away (a point within 4 m would have been popped). CARLA's
#     planner would keep a point the car passed more than 4 m away from as the target; this one moves on (the only
#     difference, and only off the centreline);
#   - returned in the ego frame (x forward, y left, metres) at the GNSS point; adapters/tcp.py flips y to CARLA's right.
# Route geometry and the ego pose only; like the real agent's GPS target, its lateral value moves with the ego's offset
# from the centreline (that is what a CARLA target point is). It is computed for every rover but only TCP reads it.
CARLA_TARGET_SPACING_M = 52.0
CARLA_TARGET_MIN_M = 4.0
CARLA_GNSS_BACK_M = 1.4


def centreline_point(world, s: float) -> tuple[float, float]:
    """(x, z) on the centreline at arc length s (linear between the 2 m samples, wrapping around the loop)."""
    sv, xs, zs = world.s["s"], world.s["x"], world.s["z"]
    n = world.n
    s = s % world.length
    i = int(np.searchsorted(sv, s, side="right")) - 1
    i = max(0, min(i, n - 1))
    j = (i + 1) % n
    s0 = float(sv[i])
    s1 = float(sv[j]) if j > i else float(world.length)
    u = 0.0 if s1 <= s0 else (s - s0) / (s1 - s0)
    return float(xs[i] + (xs[j] - xs[i]) * u), float(zs[i] + (zs[j] - zs[i]) * u)


def carla_route_points(world, finish_s: float | None = None) -> list[float]:
    """Arc lengths of the downsampled route points: the finish line, then every 52 m around the loop."""
    if finish_s is None:
        import mars_scene as ms
        finish_s = ms.FINISH_S
    k, out = 0, []
    while k * CARLA_TARGET_SPACING_M < world.length - 1e-9:
        out.append((finish_s + k * CARLA_TARGET_SPACING_M) % world.length)
        k += 1
    return out


def carla_target_point(world, car, finish_s: float | None = None) -> list[float]:
    """The CARLA target point (see above) in the ego frame (x forward, y left), origin at the GNSS mount."""
    fx, fz = -math.sin(car.yaw), -math.cos(car.yaw)
    lx, lz = -math.cos(car.yaw), math.sin(car.yaw)
    gx, gz = car.x - CARLA_GNSS_BACK_M * fx, car.z - CARLA_GNSS_BACK_M * fz
    s_ego = float(world.project(gx, gz)["s"])
    best = None
    for s_k in carla_route_points(world, finish_s):
        ahead = (s_k - s_ego) % world.length
        if ahead <= 0.0:
            continue
        px, pz = centreline_point(world, s_k)
        if math.hypot(px - gx, pz - gz) <= CARLA_TARGET_MIN_M:
            continue
        if best is None or ahead < best[0]:
            best = (ahead, px, pz)
    _, px, pz = best
    dx, dz = px - gx, pz - gz
    return [dx * fx + dz * fz, dx * lx + dz * lz]


if __name__ == "__main__":
    # Print the turn profile from the same-start spawn, e.g.  TURN_LOOKAHEAD_M=15 python3 route.py
    import sys

    sys_path_dir = os.path.dirname(os.path.abspath(__file__))
    if sys_path_dir not in sys.path:
        sys.path.insert(0, sys_path_dir)
    import mars_scene as ms

    world = ms.World()
    start = ms.Car.spawn(world, "ltf")
    print(format_turn_profile(world, world.project_index(start.x, start.z)))
