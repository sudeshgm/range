"""Shared navigation command for models trained in CARLA / Bench2Drive.

CARLA's GlobalRoutePlanner labels ordinary road segments LANEFOLLOW and chooses LEFT / RIGHT / STRAIGHT only when
entering an intersection (CARLA 0.9.15, PythonAPI/carla/agents/navigation/global_route_planner.py, _turn_decision).
Bench2Drive records those route commands (tools/data_collect.py) and its models learn RoadOption - 1.

NAVSIM driving commands are different: OpenScene marks LEFT / RIGHT whenever the route centreline 20 m ahead is at
least 2 m to that side, including on an ordinary curve. The harness command ego["command"] is such a NAVSIM command,
so it must not be translated into a CARLA intersection command. A CARLA-trained model therefore always gets
LANEFOLLOW, unless the harness explicitly signals a junction through ego["junction_command"]:

    "left" | "right" | "straight"   turn left, turn right, or go straight through the junction
    "lanefollow" | None / absent     no junction command -> LANEFOLLOW

The same mapping applies on every route; no scene or route geometry is used. NAVSIM and nuScenes adapters do not use
this helper.
"""

from __future__ import annotations

# Index = CARLA agents.navigation.local_planner.RoadOption value - 1.
CARLA_LEFT = 0
CARLA_RIGHT = 1
CARLA_STRAIGHT = 2
CARLA_LANEFOLLOW = 3

_JUNCTION_COMMANDS = {
    "left": CARLA_LEFT,
    "right": CARLA_RIGHT,
    "straight": CARLA_STRAIGHT,
    "lanefollow": CARLA_LANEFOLLOW,
}


def carla_command_index(junction_command: str | None = None) -> int:
    """CARLA one-hot index for an explicit junction command; LANEFOLLOW when there is none."""
    if junction_command is None:
        return CARLA_LANEFOLLOW
    if isinstance(junction_command, str):
        key = junction_command.lower()
        if key in _JUNCTION_COMMANDS:
            return _JUNCTION_COMMANDS[key]
    raise ValueError(f"unknown junction_command {junction_command!r}; expected left, right, straight, lanefollow or None")
