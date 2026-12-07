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


ROUTE_CMD_MODES = ("route", "straight")


def route_cmd_mode() -> str:
    """ROUTE_CMD env: unset / "" / "route" -> "route"; "straight" -> "straight"; anything else stops the run."""
    mode = os.environ.get("ROUTE_CMD", "").strip().lower() or "route"
    if mode not in ROUTE_CMD_MODES:
        raise SystemExit(f"unknown ROUTE_CMD={mode!r} ({'|'.join(ROUTE_CMD_MODES)})")
    return mode


def command_for_mode(mode: str, kind: str, world, car) -> list[float]:
    if kind not in COMMANDS:
        raise SystemExit(f"unknown route command kind {kind!r} ({'|'.join(COMMANDS)})")
    if mode == "straight":
        return list(STRAIGHT)
    return COMMANDS[kind](world, car)


def command(kind: str, world, car) -> list[float]:
    return command_for_mode(route_cmd_mode(), kind, world, car)
