"""SETUP=v2 plan tracking (setup_v2.py, fix 2): follow the latest plan's PATH at 10 Hz instead of a time-indexed pose.

v1 (infer.py) drives each 0.5 s row to the held plan's pose at the row's end time, anchored where the plan was made.
When the plant cannot keep up (Mars: <= ~1.2 m/s^2 of drive), that target runs away and the controller chases a point
placed for a faster vehicle. Here the rover is projected onto the plan polyline (the anchor = the ego at the call, then
the plan poses); the projection gives the plan time tau the rover has actually reached. Then
  steer           : pure pursuit, the plan point LOOKAHEAD = max(4 m, 1 s x v) of path further on;
  throttle/brake  : the plan point at time tau + 0.5 s (the speed the plan asks for from where the rover is);
both through infer.plant_action (the inverted viewer plant: no gains) over the 0.5 s horizon. infer.py re-evaluates
this every CONTROL_DT = 0.1 s. Only the plan and the rover's own state are used: no route, no centreline.

SETUP=v3 (path_action(v3=True), review fixes F2 / F3 / F6): the speed reference is the plan point 2.0 s past the
projected plan time (0.5 s asked the rover to follow the first, usually slower, half second of every plan and made it
brake); the steering target is the first plan point a STRAIGHT-LINE distance max(4 m, 1 s x v) from the rover
(point_at_distance), not an arc length along a polyline whose first poses can step backwards; and brake / throttle are
scaled so the lateral grip the steering needs is left (coordinate). Nothing is added: every value is the tracker's own.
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


def arc_at_time(path: dict, t: float) -> float:
    """Arc length of the plan path up to plan time t (clamped to the plan's end)."""
    times, arc = path["t"], path["arc"]
    if t >= times[-1]:
        return arc[-1]
    for i in range(len(times) - 1):
        if t <= times[i + 1]:
            u = max(0.0, (t - times[i]) / (times[i + 1] - times[i]))
            return arc[i] + (arc[i + 1] - arc[i]) * u
    return arc[-1]


def tangent_at_time(path: dict, t: float, fallback_yaw: float) -> tuple[float, float]:
    """Unit direction (world x, z) of the plan path at plan time t; the heading `fallback_yaw` (plant yaw
    convention: forward = (-sin, -cos)) when the plan is parked there."""
    pts, times = path["pts"], path["t"]
    for i in range(len(pts) - 1):
        if t <= times[i + 1] or i == len(pts) - 2:
            ex, ez = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            n = math.hypot(ex, ez)
            if n > 1e-9:
                return ex / n, ez / n
    return -math.sin(fallback_yaw), -math.cos(fallback_yaw)


def point_at_distance(path: dict, proj: dict, x: float, z: float, dist: float) -> tuple[float, float, str] | None:
    """SETUP=v3 look-ahead: the first point of the plan polyline, walking forward from the projection of the rover
    (x, z), that is `dist` metres from the rover in a STRAIGHT line (not along the path). A plan whose first poses step
    backwards, like SGDrive's at rest, has arc length that is not distance ahead; the straight-line distance is.
    Returns (px, pz, kind): kind "euclid" when the circle of radius `dist` is reached; "short" when the plan never gets
    that far, then its farthest forward point (must be >= setup_v2.V3_MIN_LOOKAHEAD_TARGET_M from the rover); None
    when there is no usable target (the plan stays within that distance of the rover): no steer."""
    pts = path["pts"]
    seg = proj["seg"]
    a = (proj["x"], proj["z"])
    far, far_d = None, 0.0
    if math.hypot(a[0] - x, a[1] - z) >= dist:
        return a[0], a[1], "euclid"  # the rover is already further than `dist` from the plan: aim at its projection
    for i in range(seg, len(pts) - 1):
        b = pts[i + 1]
        ex, ez = b[0] - a[0], b[1] - a[1]
        seg2 = ex * ex + ez * ez
        if seg2 > 1e-12:
            fx, fz = a[0] - x, a[1] - z
            qa, qb, qc = seg2, 2.0 * (fx * ex + fz * ez), fx * fx + fz * fz - dist * dist
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                root = (-qb + math.sqrt(disc)) / (2.0 * qa)  # qc < 0 at a, so the later root is the exit
                if 0.0 <= root <= 1.0:
                    return a[0] + ex * root, a[1] + ez * root, "euclid"
        d = math.hypot(b[0] - x, b[1] - z)
        if d > far_d:
            far, far_d = b, d
        a = b
    if far is not None and far_d >= setup_v2.V3_MIN_LOOKAHEAD_TARGET_M:
        return far[0], far[1], "short"
    return None


def coordinate(world, car, steer: float, throttle: float, brake: float) -> tuple[float, float, dict]:
    """SETUP=v3 brake / steer coordination (friction circle). The plant gives lateral grip
    lat_max = sqrt(a_max^2 - ax^2) (mars_scene.step_car), so a hard brake (ax -> -a_max) removes all of it and the yaw
    rate freezes. With the lateral acceleration a_lat the steering asks for (v^2 tan(wheel) / L, wheel = steer x
    max_wheel(v)), the longitudinal command is scaled down so that |ax| <= sqrt(a_max^2 - a_lat^2): steering keeps its
    grip, the rover brakes as hard as it still can. Only ever reduces the tracker's own throttle / brake (never adds,
    never changes steer). Active above 0.4 m/s, where the plant's slip rule is."""
    import mars_scene as ms

    info = {"cap": None}
    if car.v <= 0.4 or (throttle <= 0.0 and brake <= 0.0):
        return throttle, brake, info
    q = world.project(car.x, car.z)
    mu, _ = ms.mu_here(world, q["dist"], world.height(car.x, car.z), q["roadH"], q["ground"])
    a_max = max(0.45, mu * world.g)
    wheel = steer * ms.max_wheel(car.v)
    a_lat = abs(car.v * car.v * math.tan(wheel) / ms.WHEELBASE)
    ax_allowed = math.sqrt(max(0.0, a_max * a_max - a_lat * a_lat))
    brake_cap = ax_allowed / (1.2 * a_max)
    throttle_cap = ax_allowed / (0.45 * a_max)
    if brake > brake_cap:
        info["cap"] = round(brake_cap, 4)
        brake = brake_cap
    throttle = min(throttle, throttle_cap)
    return throttle, brake, info


def _runner_module():
    """This folder's infer.py (holds plant_action). A plain `import infer` can pick up another infer.py when an
    adapter puts an upstream repository at the front of sys.path (WAM-Flow ships one), so resolve it explicitly."""
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().with_name("infer.py")
    for name in ("infer", "_mars_three_infer"):
        mod = sys.modules.get(name)
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve() == here:
            return mod
    import importlib.util

    # Same as the old `import infer` (a module named infer loaded from this folder) unless another infer is loaded.
    name = "infer" if "infer" not in sys.modules else "_mars_three_infer"
    spec = importlib.util.spec_from_file_location(name, here)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def path_action(path: dict, world, car, v3: bool | None = None) -> dict:
    """Steer / throttle / brake that follow `path` from the rover's current state (see the module docstring).
    v3 (default: SETUP=v3): speed reference 2.0 s ahead of the projected plan time (clamped to the plan's end),
    straight-line look-ahead, friction-circle coordination of brake and steer; otherwise the v2 tracker, unchanged."""
    infer = _runner_module()

    if v3 is None:
        v3 = setup_v2.is_v3()
    proj = project(path, car.x, car.z)
    lookahead = max(setup_v2.LOOKAHEAD_MIN_M, setup_v2.LOOKAHEAD_S * max(0.0, car.v))
    if not v3:
        horizon = setup_v2.TRACK_HORIZON_S
        lx, lz = point_at_arc(path, proj["arc"] + lookahead)
        look_kind = None
    else:
        # speed horizon: 2.0 s, but not past the plan's end (a 3 s plan late in its life): at least 0.5 s
        horizon = max(setup_v2.LAT_DT_S, min(setup_v2.V3_TRACK_HORIZON_S, path["t"][-1] - proj["t"]))
        hit = point_at_distance(path, proj, car.x, car.z, lookahead)
        lx, lz, look_kind = hit if hit is not None else (car.x, car.z, "none")
    tx, tz = point_at_time(path, proj["t"] + horizon)
    lat_target = world_to_ego(car, [lx, lz, car.yaw])
    lon_target = world_to_ego(car, [tx, tz, car.yaw])
    lon = infer.plant_action(lon_target, world, car, horizon)
    degenerate = path["arc"][-1] < 0.2 or look_kind == "none"  # a parked plan / no target: no direction to steer for
    if degenerate:
        steer, steer_raw, steer_from = 0.0, 0.0, "none"
    else:
        lat = infer.plant_action(lat_target, world, car, setup_v2.LAT_DT_S if v3 else horizon)
        steer, steer_raw, steer_from = lat["applied"][0], lat["raw"][0], "path lookahead" if lat["steer_from"] != "none" else "none"
    raw = [steer_raw, lon["raw"][1], lon["raw"][2]]
    applied = [steer, lon["applied"][1], lon["applied"][2]]
    extra = {}
    if v3:
        applied[1], applied[2], co = coordinate(world, car, steer, applied[1], applied[2])
        extra = {"lookahead_kind": look_kind, "brake_cap": co["cap"], "horizon_s": round(horizon, 3),
                 "lookahead_dist_m": round(math.hypot(lat_target[0], lat_target[1]), 3)}
    return {"raw": raw, "applied": applied,
            "saturated": [abs(a - b) > 1e-9 for a, b in zip(raw, applied)],
            "lookahead_m": round(lookahead, 3), "lookahead_target": [round(v, 4) for v in lat_target[:2]],
            "speed_target": [round(v, 4) for v in lon_target[:2]], "arc_m": lon["arc_m"], "a_need": lon["a_need"],
            "plan_t": round(proj["t"], 4), "cross_track_m": round(proj["dist"], 4), "steer_from": steer_from,
            **extra}
