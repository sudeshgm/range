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
TURN_LOOKAHEAD_M = 30.0
TURN_ANGLE_DEG = 8.0
def _centreline_headings(world):
    x = [float(v) for v in world.s["x"]]
    z = [float(v) for v in world.s["z"]]
    sv = [float(v) for v in world.s["s"]]
    n = len(x)
    h = [math.atan2(-(x[(i + 1) % n] - x[i]), -(z[(i + 1) % n] - z[i])) for i in range(n)]
    return sv, h


def turn_heading_change_deg(world, car) -> float:
    """Centreline heading change (deg, left +) from the ego's projected sample to TURN_LOOKAHEAD_M further along."""
    sv, h = _centreline_headings(world)
    n = len(sv)
    i = world.project_index(car.x, car.z)
    target = (sv[i] + TURN_LOOKAHEAD_M) % world.length
    j = min(range(n), key=lambda k: min(abs(sv[k] - target), world.length - abs(sv[k] - target)))
    return math.degrees(math.remainder(h[j] - h[i], 2 * math.pi))


def turn_command(world, car) -> list[float]:
    change = turn_heading_change_deg(world, car)
    if change > TURN_ANGLE_DEG:
        return list(LEFT)
    if change < -TURN_ANGLE_DEG:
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
