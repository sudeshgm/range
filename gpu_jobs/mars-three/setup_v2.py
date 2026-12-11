"""SETUP=v2: the opt-in "fairer closed loop" profile (Idea Creator's design report of 2026-12-10, sections 1, 2, 4, 5).

SETUP unset / "" / "v1" = today's loop, bit-identical (every output name, file and number as before).
SETUP=v2 (MODE=mars only) switches on four fixes together, for every rover:
  1. Command rule (route.py). ROUTE_CMD unset means "auto": the rule each rover's training data used,
       NAVSIM navtrain (and every non-nuScenes rover)  -> "openscene": OpenScene get_driving_command, the centreline
           point 20 m further along the route, expressed in the centreline's own frame at the ego's projection
           (not the ego frame), LEFT if lateral >= +2 m, RIGHT if <= -2 m, else STRAIGHT;
       nuScenes (vad, uniad, ssr, law, sparsedrive)     -> "nusc3s": VAD/UniAD label their command from the ego's
           position 3 s later (6 keyframes x 0.5 s), +-2 m lateral. Here: the centreline point 3 s x the ego speed
           further along the route, in the same centreline frame (no ego offset or heading error), +-2 m.
     Both emit LEFT / STRAIGHT / RIGHT only, never UNKNOWN; the nuScenes adapters map the NAVSIM one-hot as before.
     ROUTE_CMD=openscene|nusc3s|turn|straight|route still picks one rule for an ablation.
  2. Replanning (infer.py): the model is called every 0.5 s (one NAVSIM frame, = PLAN_HOLD=1) and the latest plan
     is tracked at 10 Hz (CONTROL_DT) by following its PATH: the rover is projected onto the plan polyline; steer
     aims at the plan point LOOKAHEAD = max(4 m, 1 s x v) further along the path (pure pursuit), throttle / brake
     aim at the plan point TRACK_HORIZON_S = 0.5 s past the projected plan time. Both go through the same plant
     inversion as v1 (infer.plant_action, no gains), over the 0.5 s horizon, re-evaluated every 0.1 s.
  3. Camera pose (registry.py RoverSpec.cams_v2): djepa and sgdrive render cam_f0 at the real NAVSIM rig pose that
     every other NAVSIM rover uses (navsim_rig_cam: forward 1.656, left -0.012, up 1.523 + 0.35, yaw -0.02,
     pitch 1.45 deg down) instead of the legacy forward 1.05 / up 1.45 / pitch 0.
  4. Warm start (infer.py): the rover is placed on the centreline WARMUP_S x START_V metres before the usual start
     (16 m before the finish posts), heading along the road, moving at START_V (default 6 m/s, 5..8 allowed) with
     wheel, throttle and brake all 0. History before t = 0 (needed by the first warm-up calls only) is that initial
     state at constant velocity: poses START_V x 0.5 s apart straight behind, velocity (START_V, 0), acceleration 0,
     frames rendered at those poses. The model drives from row 0 (nothing scripted, nothing invented); rows before
     WARMUP_S (default 2 s = 4 rows) are an unscored warm-up. From the scored start on, every history pose, velocity
     and frame comes from the rover's own simulated motion. Progress is reported from the scored start.
Physics (hellas.json, Mars g = 3.71, the gravity fed to the CAN-bus accelerometer) is untouched in v2.

Output names get "_v2" ("<rover>_openscene_v2", "<rover>_nusc3s_v2", ablations "<rover>_turn_v2" ...), plus
"_sv<START_V>" / "_wu<WARMUP_S>" when those are non-default. v2 laps write out/trace_v2.json (10 Hz controls and
the initial state; the viewer's 0.5 s cold-start replay cannot replay them), never out/trace.json.
"""

from __future__ import annotations

import math
import os

SETUPS = ("v1", "v2")
START_V_DEFAULT = 6.0       # m/s, inside the report's 5-8 m/s band
START_V_RANGE = (5.0, 8.0)
WARMUP_S_DEFAULT = 2.0      # 4 NAVSIM frames: the longest history any rover reads (sgdrive, vad, ...) is 4
CONTROL_DT = 0.1            # 10 Hz tracking (NAVSIM / nuPlan LQR discretization_time 0.1)
TRACK_HORIZON_S = 0.5       # throttle / brake: the plan point 0.5 s past the projected plan time
LOOKAHEAD_MIN_M = 4.0       # steer: pure pursuit, max(4 m, 1 s x v) (Bench2Drive aim_dist 4.0)
LOOKAHEAD_S = 1.0
REPLAN_S = 0.5              # one NAVSIM frame


def setup() -> str:
    raw = os.environ.get("SETUP", "").strip().lower() or "v1"
    if raw not in SETUPS:
        raise SystemExit(f"unknown SETUP={raw!r} ({'|'.join(SETUPS)})")
    return raw


def is_v2() -> bool:
    return setup() == "v2"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        raise SystemExit(f"{name}={raw!r}: must be a number") from None
    if not math.isfinite(v):
        raise SystemExit(f"{name}={raw!r}: must be finite")
    return v


def start_v() -> float:
    v = _env_float("START_V", START_V_DEFAULT)
    if not START_V_RANGE[0] <= v <= START_V_RANGE[1]:
        raise SystemExit(f"START_V={v:g}: must be within {START_V_RANGE[0]:g}..{START_V_RANGE[1]:g} m/s")
    return v


def warmup_s() -> float:
    v = _env_float("WARMUP_S", WARMUP_S_DEFAULT)
    if v < WARMUP_S_DEFAULT:
        raise SystemExit(f"WARMUP_S={v:g}: must be >= {WARMUP_S_DEFAULT:g} s (4 frames, so scored history is simulated)")
    return v


def _tag(v: float) -> str:
    return f"{v:g}".replace(".", "p")


def suffix() -> str:
    """"" for v1; "_v2" (+ "_sv8" / "_wu3" for non-default START_V / WARMUP_S) for v2."""
    if not is_v2():
        return ""
    s = "_v2"
    if start_v() != START_V_DEFAULT:
        s += f"_sv{_tag(start_v())}"
    if warmup_s() != WARMUP_S_DEFAULT:
        s += f"_wu{_tag(warmup_s())}"
    return s


def params() -> dict:
    return {"setup": "v2", "start_v": start_v(), "warmup_s": warmup_s(), "control_dt": CONTROL_DT,
            "track_horizon_s": TRACK_HORIZON_S, "lookahead_min_m": LOOKAHEAD_MIN_M, "lookahead_s": LOOKAHEAD_S,
            "replan_s": REPLAN_S}
