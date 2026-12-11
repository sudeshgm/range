"""SETUP=v2 plan tracking (setup_v2.py, fix 2): follow the latest plan's PATH at 10 Hz instead of a time-indexed pose.

v1 (infer.py) drives each 0.5 s row to the held plan's pose at the row's end time, anchored where the plan was made.
When the plant cannot keep up (Mars: <= ~1.2 m/s^2 of drive), that target runs away and the controller chases a point
placed for a faster vehicle. Here the rover is projected onto the plan polyline (the anchor = the ego at the call, then
the plan poses); the projection gives the plan time tau the rover has actually reached. Then
  steer           : pure pursuit, the plan point LOOKAHEAD = max(4 m, 1 s x v) of path further on;
  throttle/brake  : the plan point at time tau + 0.5 s (the speed the plan asks for from where the rover is);
both through infer.plant_action (the inverted viewer plant: no gains) over the 0.5 s horizon. infer.py re-evaluates
this every CONTROL_DT = 0.1 s. Only the plan and the rover's own state are used: no route, no centreline.
"""

from __future__ import annotations

import math

import setup_v2
from plan import ego_to_world, world_to_ego


def plan_polyline(anchor: tuple[float, float, float], trajectory, plan_dt: float) -> dict:
    """World-frame plan path: [anchor, pose_1 .. pose_N], times [0, dt .. N dt], cumulative arc length."""
    poses = trajectory[0].tolist() if hasattr(trajectory, "tolist") else list(trajectory)
    pts = [(anchor[0], anchor[1])] + [tuple(ego_to_world(anchor, p)[:2]) for p in poses]
    times = [k * plan_dt for k in range(len(pts))]
    arc = [0.0]
    for a, b in zip(pts, pts[1:]):
        arc.append(arc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return {"pts": pts, "t": times, "arc": arc}


def project(path: dict, x: float, z: float) -> dict:
    """Nearest point of the polyline to (x, z): segment, fraction, arc length, plan time and distance."""
    pts, arc, times = path["pts"], path["arc"], path["t"]
    best = None
    for i in range(len(pts) - 1):
        (ax, az), (bx, bz) = pts[i], pts[i + 1]
        ex, ez = bx - ax, bz - az
        seg2 = ex * ex + ez * ez
        u = 0.0 if seg2 <= 1e-12 else min(1.0, max(0.0, ((x - ax) * ex + (z - az) * ez) / seg2))
        px, pz = ax + ex * u, az + ez * u
        d = math.hypot(x - px, z - pz)
        if best is None or d < best["dist"] - 1e-12:
            best = {"seg": i, "u": u, "dist": d, "x": px, "z": pz,
                    "arc": arc[i] + (arc[i + 1] - arc[i]) * u, "t": times[i] + (times[i + 1] - times[i]) * u}
    return best


def point_at_arc(path: dict, s: float) -> tuple[float, float]:
    """Point at arc length s; past the end, extended straight along the last non-degenerate segment."""
    pts, arc = path["pts"], path["arc"]
    for i in range(len(pts) - 1):
        if s <= arc[i + 1] and arc[i + 1] - arc[i] > 1e-9:
            u = max(0.0, (s - arc[i]) / (arc[i + 1] - arc[i]))
            return (pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u)
    for i in range(len(pts) - 2, -1, -1):
        seg = arc[i + 1] - arc[i]
        if seg > 1e-9:
            over = s - arc[i + 1]
            ex, ez = (pts[i + 1][0] - pts[i][0]) / seg, (pts[i + 1][1] - pts[i][1]) / seg
            return (pts[i + 1][0] + ex * over, pts[i + 1][1] + ez * over)
    return pts[-1]


def point_at_time(path: dict, t: float) -> tuple[float, float]:
    """Plan position at plan time t (linear between poses); clamped to the last pose (the plan ends there)."""
    pts, times = path["pts"], path["t"]
    if t >= times[-1]:
        return pts[-1]
    for i in range(len(pts) - 1):
        if t <= times[i + 1]:
            u = max(0.0, (t - times[i]) / (times[i + 1] - times[i]))
            return (pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u)
    return pts[-1]


def path_action(path: dict, world, car) -> dict:
    """Steer / throttle / brake that follow `path` from the rover's current state (see the module docstring)."""
    import infer

    horizon = setup_v2.TRACK_HORIZON_S
    proj = project(path, car.x, car.z)
    lookahead = max(setup_v2.LOOKAHEAD_MIN_M, setup_v2.LOOKAHEAD_S * max(0.0, car.v))
    lx, lz = point_at_arc(path, proj["arc"] + lookahead)
    tx, tz = point_at_time(path, proj["t"] + horizon)
    lat_target = world_to_ego(car, [lx, lz, car.yaw])
    lon_target = world_to_ego(car, [tx, tz, car.yaw])
    lon = infer.plant_action(lon_target, world, car, horizon)
    degenerate = path["arc"][-1] < 0.2  # a parked plan: no direction to steer for
    if degenerate:
        steer, steer_raw, steer_from = 0.0, 0.0, "none"
    else:
        lat = infer.plant_action(lat_target, world, car, horizon)
        steer, steer_raw, steer_from = lat["applied"][0], lat["raw"][0], "path lookahead" if lat["steer_from"] != "none" else "none"
    raw = [steer_raw, lon["raw"][1], lon["raw"][2]]
    applied = [steer, lon["applied"][1], lon["applied"][2]]
    return {"raw": raw, "applied": applied,
            "saturated": [abs(a - b) > 1e-9 for a, b in zip(raw, applied)],
            "lookahead_m": round(lookahead, 3), "lookahead_target": [round(v, 4) for v in lat_target[:2]],
            "speed_target": [round(v, 4) for v in lon_target[:2]], "arc_m": lon["arc_m"], "a_need": lon["a_need"],
            "plan_t": round(proj["t"], 4), "cross_track_m": round(proj["dist"], 4), "steer_from": steer_from}
