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
import re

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


WORLDS = ("hellas", "underwood")


def world_id() -> str:
    """RANGE_WORLD (mars_scene.WORLD_ID), read from the environment so output names can be built without loading
    the scene: "hellas" (default) or "underwood"."""
    w = os.environ.get("RANGE_WORLD", "hellas").strip() or "hellas"
    if w not in WORLDS:
        raise SystemExit(f"RANGE_WORLD must be {' or '.join(WORLDS)}, not {w!r}")
    return w


def world_suffix() -> str:
    """"" on Hellas (every Hellas output name stays bit-identical), "_underwood" otherwise: appended to every output
    key, file and frame name so a woods lap never shares a name with a Hellas one."""
    w = world_id()
    return "" if w == "hellas" else f"_{w}"


def world_file(name: str) -> str:
    """out/ file name for the current world: "trace.json" -> "trace_underwood.json" (Hellas: unchanged)."""
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{world_suffix()}{dot}{ext}"


def start_offsets() -> tuple[float, float]:
    """Evaluation-only START_LAT_M, START_YAW_DEG: left and counter-clockwise positive; unset = (0, 0)."""
    vals = []
    for name in ("START_LAT_M", "START_YAW_DEG"):
        raw = os.environ.get(name, "").strip()
        try:
            v = float(raw) if raw else 0.0
        except ValueError:
            raise SystemExit(f"{name} must be a finite number, got {raw!r}") from None
        if not math.isfinite(v):
            raise SystemExit(f"{name} must be a finite number, got {raw!r}")
        vals.append(v if v != 0.0 else 0.0)
    return vals[0], vals[1]


def lap_tag_suffix() -> str:
    """LAP_TAG=<name> appends _<name>; nonzero start offsets without LAP_TAG get an automatic distinct suffix."""
    lat, yaw = start_offsets()
    custom = os.environ.get("LAP_TAG", "").strip()
    if custom:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", custom):
            raise SystemExit(f"LAP_TAG must be 1-64 letters, digits, '_' or '-' and start with a letter or digit, got {custom!r}")
        return "_" + custom

    def number(v: float) -> str:
        text = repr(float(abs(v)))
        if text.endswith(".0"):
            text = text[:-2]
        return ("m" if v < 0 else "p") + text.replace(".", "p").replace("+", "")

    suffix = ""
    if lat:
        suffix += "_startlat" + number(lat)
    if yaw:
        suffix += "_startyaw" + number(yaw)
    return suffix


def output_tag(rover: str, mode: str) -> str:
    """Output key: <rover> (route), <rover>_straight, <rover>_turn, <rover>_turn_la15 (non-default turn window),
    <rover>_openscene, <rover>_nusc3s; SETUP=v2 always names the rule and appends "_v2" (setup_v2.suffix):
    <rover>_openscene_v2, <rover>_nusc3s_v2, <rover>_turn_v2, <rover>_route_v2 ... ("auto" is resolved first).
    RANGE_WORLD=underwood appends "_underwood" last (<rover>_openscene_v2_underwood, <rover>_underwood); Hellas never."""
    import setup_v2

    import round1

    mode = resolve_mode(mode, rover)
    v2 = setup_v2.suffix()
    tag = rover if mode == "route" and not v2 else f"{rover}_{mode}"
    if mode == "turn":
        tag += turn_param_suffix()
    # Round-1 arms (round1.py, SETUP=v3 only): "_egocf", "_a8sweep_diag", "_toad", "_oracleedges_diag"; "" when unset
    return tag + v2 + round1.suffix() + world_suffix() + lap_tag_suffix()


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


# ---------------------------------------------------------------- ROUTE_CMD=openscene / nusc3s (SETUP=v2 "auto")
# openscene: a literal port of OpenScene DriveEngine/process_data/helpers/driving_command.py get_driving_command
# (OpenDriveLab/OpenScene @72860746, L40-L100; what NAVSIM's navtrain/navtest pickles store, default distance=20,
# lateral_offset=2):
#     current_progress = centerline.project(Point(ego))       # continuous projection onto the route centreline
#     target_progress = current_progress + distance           # 20 m of arc length further along
#     current_pose, target_pose = centerline.interpolate([current_progress, target_progress])
#     target = convert_absolute_to_relative_se2_array(current_pose, target_pose)   # CENTRELINE frame at the projection
#     LEFT if target.y >= 2; RIGHT if target.y <= -2; else STRAIGHT    (UNKNOWN only if the route map is broken)
# Here the centreline is the Hellas loop polyline (2 m samples); the projection is onto its segments, the pose at the
# projection interpolates the samples' tangent headings (PDMPath interpolates the discrete headings the same way).
# The ego position is used only for its progress along the route, so the command depends on the route's shape alone:
# no lateral offset, no heading error, no lane-keeping hint. UNKNOWN is never produced (recogdrive crashes on it).
# nusc3s: the nuScenes label rule of VAD (tools/data_converter/vad_nuscenes_converter.py @1688c4b1 L431-L457,
# fut_ts=6) and UniAD (trajectory_api.py @609ee083 L271-L279, planning_steps=6): the ego's own position 6 keyframes
# (3 s) later, in the current LiDAR frame, Right if x >= 2 m, Left if <= -2 m, else Straight. That future position is
# an oracle of where the human drove, so its fair, ego-offset-free equivalent here is the centreline point 3 s x the
# ego's current speed further along the route, in the same centreline frame as openscene, +-2 m.
OPENSCENE_DISTANCE_M = 20.0
OPENSCENE_LATERAL_M = 2.0
NUSC_HORIZON_S = 3.0
NUSC_LATERAL_M = 2.0


def _vertex_headings(world) -> list[float]:
    cached = getattr(world, "_route_vertex_headings", None)
    if cached is None:
        cached = [math.atan2(-float(tx), -float(tz)) for tx, tz in zip(world.s["tx"], world.s["tz"])]
        world._route_vertex_headings = cached
    return cached


def centreline_projection(world, x: float, z: float) -> tuple[float, float, float, float]:
    """(s, x, z, heading) of the continuous projection of (x, z) onto the closed centreline polyline."""
    n = world.n
    sv, xs, zs = world.s["s"], world.s["x"], world.s["z"]
    i = world.project_index(x, z)
    best = None
    for a in ((i - 1) % n, i):
        b = (a + 1) % n
        ax, az = float(xs[a]), float(zs[a])
        ex, ez = float(xs[b]) - ax, float(zs[b]) - az
        seg2 = ex * ex + ez * ez
        u = 0.0 if seg2 <= 0 else min(1.0, max(0.0, ((x - ax) * ex + (z - az) * ez) / seg2))
        px, pz = ax + ex * u, az + ez * u
        d2 = (x - px) ** 2 + (z - pz) ** 2
        if best is None or d2 < best[0]:
            best = (d2, a, b, u, px, pz)
    _, a, b, u, px, pz = best
    s0 = float(sv[a])
    s1 = float(sv[b]) if b > a else float(world.length)
    h = _vertex_headings(world)
    h0 = h[a]
    h1 = h0 + math.remainder(h[b] - h0, 2 * math.pi)
    return (s0 + (s1 - s0) * u) % world.length, px, pz, h0 + (h1 - h0) * u


def centreline_frame_lateral(world, x: float, z: float, ahead_m: float) -> float:
    """Lateral (left +) of the centreline point ahead_m further along the route, in the centreline frame at the
    projection of (x, z): OpenScene's target_pose_array[SE2Index.Y]."""
    s, px, pz, heading = centreline_projection(world, x, z)
    tx, tz = centreline_point(world, s + ahead_m)
    lx, lz = -math.cos(heading), math.sin(heading)  # left of the centreline heading (plant yaw convention)
    return (tx - px) * lx + (tz - pz) * lz


def _lateral_command(lateral: float, threshold: float) -> list[float]:
    if lateral >= threshold:
        return list(LEFT)
    if lateral <= -threshold:
        return list(RIGHT)
    return list(STRAIGHT)


def openscene_command(world, car) -> list[float]:
    return _lateral_command(centreline_frame_lateral(world, car.x, car.z, OPENSCENE_DISTANCE_M), OPENSCENE_LATERAL_M)


def nusc3s_command(world, car, speed: float | None = None) -> list[float]:
    """speed: the ego's forward speed (m/s); default car.v (the plant speed the ego status velocity is built from)."""
    v = car.v if speed is None else speed
    ahead = NUSC_HORIZON_S * max(0.0, float(v))
    if ahead <= 1e-6:
        return list(STRAIGHT)  # standing still: the 3 s future position is the current one
    return _lateral_command(centreline_frame_lateral(world, car.x, car.z, ahead), NUSC_LATERAL_M)


ROUTE_CMD_MODES = ("route", "straight", "turn", "openscene", "nusc3s", "auto")


def route_cmd_mode() -> str:
    """ROUTE_CMD env: unset / "" -> "route" ("auto" under SETUP=v2); "route" | "straight" | "turn" | "openscene" |
    "nusc3s" | "auto" (openscene for every rover not trained on nuScenes, nusc3s for nuScenes rovers); else stop."""
    import setup_v2

    mode = os.environ.get("ROUTE_CMD", "").strip().lower() or ("auto" if setup_v2.is_v2() else "route")
    if mode not in ROUTE_CMD_MODES:
        raise SystemExit(f"unknown ROUTE_CMD={mode!r} ({'|'.join(ROUTE_CMD_MODES)})")
    return mode


def resolve_mode(mode: str, rover: str) -> str:
    """"auto" -> "nusc3s" for rovers trained on nuScenes (architecture.py training_data), else "openscene"."""
    if mode != "auto":
        return mode
    import architecture

    arch = architecture.ARCH.get(rover)
    return "nusc3s" if arch is not None and arch.training_data == "nuscenes" else "openscene"


def command_for_mode(mode: str, kind: str, world, car) -> list[float]:
    if kind not in COMMANDS:
        raise SystemExit(f"unknown route command kind {kind!r} ({'|'.join(COMMANDS)})")
    if mode == "straight":
        return list(STRAIGHT)
    if mode == "turn":
        return turn_command(world, car)
    if mode == "openscene":
        return openscene_command(world, car)
    if mode == "nusc3s":
        return nusc3s_command(world, car)
    if mode == "auto":
        raise SystemExit("ROUTE_CMD=auto must be resolved per rover (route.resolve_mode) before use")
    return COMMANDS[kind](world, car)


def command(kind: str, world, car) -> list[float]:
    return command_for_mode(route_cmd_mode(), kind, world, car)


def turn_profile(world, start_index: int, command_fn=None) -> list[dict]:
    """ROUTE_CMD=turn command along the centreline from start_index, in the direction of travel, using the current
    TURN_LOOKAHEAD_M / TURN_THRESHOLD_DEG. Distances are measured from start_index along the centreline (the lap's
    progress from the same-start spawn). Returns segments [{"command", "from_m", "to_m"}]; the last one wraps to the end
    of the loop. Segments are split where the command changes between consecutive samples (2 m apart on Hellas).
    command_fn(world, car) replaces the turn rule (command_profile: openscene / nusc3s); car is on the centreline."""
    import types

    sv, _ = _centreline_headings(world)
    n = len(sv)
    steps = [sv[k + 1] - sv[k] for k in range(n - 1)]  # the closing segment back to sample 0 may differ
    if abs(sv[0]) > 1e-9 or max(steps) - min(steps) > 1e-6:
        raise SystemExit("turn_profile expects centreline samples evenly spaced from s = 0")
    names = []
    fn = turn_command if command_fn is None else command_fn
    for k in range(n):
        i = (start_index + k) % n
        car = types.SimpleNamespace(x=float(world.s["x"][i]), z=float(world.s["z"][i]), yaw=0.0, v=0.0)
        names.append(navsim4_name(fn(world, car)))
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


def command_profile(world, start_index: int, mode: str, speed: float | None = None) -> list[dict]:
    """Profile segments like turn_profile for mode "turn" | "openscene" | "nusc3s" (nusc3s at a fixed ego speed)."""
    if mode == "turn":
        return turn_profile(world, start_index)
    if mode == "openscene":
        return turn_profile(world, start_index, openscene_command)
    if mode == "nusc3s":
        if speed is None:
            raise SystemExit("command_profile nusc3s needs a speed")
        return turn_profile(world, start_index, lambda w, c: nusc3s_command(w, c, speed))
    raise SystemExit(f"command_profile: no profile for mode {mode!r}")


def format_command_profile(world, start_index: int, mode: str, speed: float | None = None) -> str:
    segs = command_profile(world, start_index, mode, speed)
    step = float(world.s["s"][1]) - float(world.s["s"][0])
    body = ", ".join(f"{g['command'].upper()} {g['from_m']:.0f}-"
                     f"{(g['to_m'] if k == len(segs) - 1 else g['to_m'] - step):.0f}" for k, g in enumerate(segs))
    right = sum(g["to_m"] - g["from_m"] for g in segs if g["command"] == "right") / world.length
    what = {"turn": f"look-ahead {turn_lookahead_m():g} m, threshold {turn_threshold_deg():g} deg",
            "openscene": f"{OPENSCENE_DISTANCE_M:g} m ahead, +-{OPENSCENE_LATERAL_M:g} m, centreline frame",
            "nusc3s": f"{NUSC_HORIZON_S:g} s x {speed:g} m/s ahead, +-{NUSC_LATERAL_M:g} m, centreline frame"
            if speed is not None else ""}[mode]
    return (f"ROUTE_CMD={mode} profile ({what}, centreline {world.length:.1f} m): {body}; RIGHT {100 * right:.1f}%")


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
    i0 = world.project_index(start.x, start.z)
    print(format_turn_profile(world, i0))
    # e.g.  ROUTE_CMD=openscene python3 route.py   /   ROUTE_CMD=nusc3s NUSC_SPEED=6 python3 route.py
    extra = os.environ.get("ROUTE_CMD", "").strip().lower()
    if extra in ("openscene", "nusc3s"):
        print(format_command_profile(world, i0, extra, float(os.environ.get("NUSC_SPEED", "6"))
                                     if extra == "nusc3s" else None))
