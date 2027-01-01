#!/usr/bin/env python3
"""Post-hoc CPU comfort / crater scorer for saved SETUP=v3 Hellas Mars laps.

Read-only: loads mars/hellas.json and saved mars_*_v3.json traces, writes a JSON + Markdown report.
No inference, physics or trace file is modified.

Metrics
-------
1. nuPlan / NAVSIM kinematic comfort (PDM ego_is_comfortable bounds):
     a_lon in [-4.05, 2.40] m/s^2, |a_lat| <= 4.89 m/s^2, |j_lon| <= 4.13 m/s^3,
     |j_mag| <= 8.37 m/s^3, |yaw_rate| <= 0.95 rad/s, |yaw_accel| <= 1.93 rad/s^2.
   Signals are extracted the NAVSIM way (Savitzky-Golay smoothing / derivatives, poly 2, window 8 for
   acceleration, window 15 for jerk / yaw rate; yaw accel poly 3), on the executed 0.5 s row poses.
   nuplan_comfort_pass (C_strict) = all 6 bounds hold at every scored sample (NAVSIM's binary C).
   nuplan_frame_comfort_pct = % of scored samples at which all 6 bounds hold. C_99 = pct >= 99.
2. Continuous kinematic smoothness 0-100 (Mars drive factor 0.45 caps throttle accel near 1.2 m/s^2):
     S = 100 * exp(-0.5 * mean_k (rms_k / ref_k)^2) over k in {a_lon, a_lat, j_lon, yaw_rate}
     with refs 0.6 m/s^2, 0.6 m/s^2, 1.5 m/s^3, 0.15 rad/s.
3. NAVSIM v2 two-frame extended comfort (plan consistency) on consecutive stored plans (calls[].world_plan),
   time-aligned in the world frame; RMS diff thresholds accel 0.7, jerk 0.5, yaw rate 0.1, yaw accel 0.1.
4. Mars craters (hellas.json hazards kind == "pit") and stones (kind == "stone").
5. Composite VLA_Mars_Comfort 0-100 = 0.5 * KinematicComfort + 0.5 * CraterHandling, where
     KinematicComfort = 0.5 * nuplan_frame_comfort_pct + 0.5 * smoothness,
     CraterHandling   = 100 * mean over encountered on-road craters of per-crater handling
                        (avoided = 1; hit = 0.5 * slowdown_credit + 0.5 * impact_credit,
                         slowdown_credit = clip((1 - v_in/v_approach) / 0.30, 0, 1),
                         impact_credit = clip(1 - |depth| v_entry^2 / (|depth| * 4^2), 0, 1), v_entry = speed at the first sample inside radius + 0.8).
   Avoided off the road (rover centre beyond halfWidth 7.4 m at the closest pass) = bypass_off_road, half credit (0.5).
   If no crater was encountered, CraterHandling is undefined and the composite is null.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.signal import savgol_filter

import os
HERE = os.path.dirname(os.path.abspath(__file__))
HELLAS = __import__("os").path.join(HERE, "mars", "hellas.json")

MAX_ABS_MAG_JERK = 8.37
MAX_ABS_LAT_ACCEL = 4.89
MAX_LON_ACCEL = 2.40
MIN_LON_ACCEL = -4.05
MAX_ABS_YAW_ACCEL = 1.93
MAX_ABS_LON_JERK = 4.13
MAX_ABS_YAW_RATE = 0.95
EC_ACC, EC_JERK, EC_YAW_RATE, EC_YAW_ACC = 0.7, 0.5, 0.1, 0.1

WHEELBASE = 2.8
TRACK = 1.6
WHEEL_HALF_TRACK = TRACK / 2.0
WHEEL_PROBE_LAT = 0.78
BODY_HALF_LEN = 2.05
BODY_SKIN = 0.9
PIT_BITE_DROP = 0.22

ROW_DT = 0.5
CONTROL_DT = 0.1
PLANT_TICK = 1.0 / 60.0

SMOOTH_REFS = {"a_lon": 0.6, "a_lat": 0.6, "j_lon": 1.5, "yaw_rate": 0.15}
IMPACT_REF_SPEED = 4.0
SLOWDOWN_FULL_CREDIT = 0.30
SLOWED_RATIO = 0.85


class Road:
    def __init__(self, hellas: dict):
        S = hellas["samples"]
        self.x = np.asarray(S["x"], float)
        self.z = np.asarray(S["z"], float)
        self.s = np.asarray(S["s"], float)
        self.lx = np.asarray(S["lx"], float)
        self.lz = np.asarray(S["lz"], float)
        self.length = float(hellas["world"]["length"])
        self.half_width = float(hellas["world"]["halfWidth"])
        self.n = len(self.x)
        self.ax, self.az = self.x, self.z
        self.bx, self.bz = np.roll(self.x, -1), np.roll(self.z, -1)
        self.s_end = np.append(self.s[1:], self.length)

    def project(self, px: float, pz: float) -> tuple[float, float, float]:
        dx, dz = self.bx - self.ax, self.bz - self.az
        L2 = dx * dx + dz * dz
        t = np.clip(((px - self.ax) * dx + (pz - self.az) * dz) / L2, 0.0, 1.0)
        qx, qz = self.ax + t * dx, self.az + t * dz
        d = np.hypot(px - qx, pz - qz)
        i = int(np.argmin(d))
        s = self.s[i] + t[i] * (self.s_end[i] - self.s[i])
        k = i if t[i] < 0.5 else (i + 1) % self.n
        lat = (px - qx[i]) * self.lx[k] + (pz - qz[i]) * self.lz[k]
        return float(s % self.length), float(lat), float(d[i])


def load_hellas(path: str = HELLAS) -> dict:
    import json
    with open(path) as f:
        return json.load(f)


def hazard_table(hellas: dict) -> list[dict]:
    road = Road(hellas)
    out = []
    for i, hz in enumerate(hellas["hazards"]):
        s, lat, dist = road.project(hz["x"], hz["z"])
        r = float(hz["radius"])
        out.append({
            "index": i, "kind": hz["kind"], "x": hz["x"], "z": hz["z"], "radius": r,
            "depth": float(hz["depth"]), "s": s, "lat": lat,
            "centre_on_road": abs(lat) <= road.half_width,
            "overlaps_road": abs(lat) - r <= road.half_width,
        })
    return out


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trajectory_from_trace(d: dict) -> dict:
    steps = d["steps"]
    warm = int(d.get("warmup_rows") or 0)
    rows = [s for s in steps if int(s["step"]) >= warm]
    if not rows:
        rows = steps[-1:]
    t = [float(s["t"]) for s in rows]
    x = [float(s["pose"][0]) for s in rows]
    z = [float(s["pose"][1]) for s in rows]
    yaw = [float(s["pose"][2]) for s in rows]
    v = [float(s["v"]) for s in rows]
    last = rows[-1]
    a = last["after"]
    t_end = float(last["t"]) + float(d.get("dt", ROW_DT))
    t.append(t_end); x.append(float(a["x"])); z.append(float(a["z"])); yaw.append(float(a["yaw"])); v.append(float(a["v"]))
    ct, cv = [], []
    for s in rows:
        for c in s.get("controls") or []:
            ct.append(float(s["t"]) + float(c["tick"]) * PLANT_TICK)
            cv.append(float(c["v"]))
    ct.append(t_end); cv.append(float(a["v"]))
    return {
        "t": np.asarray(t), "x": np.asarray(x), "z": np.asarray(z), "yaw": np.asarray(yaw), "v": np.asarray(v),
        "ctrl_t": np.asarray(ct), "ctrl_v": np.asarray(cv), "warm": warm, "n_rows": len(rows),
    }


def _savgol(y, window, poly, deriv=0, delta=1.0):
    y = np.asarray(y, float)
    n = len(y)
    w = min(window, n)
    if w % 2 == 0:
        w -= 1
    p = poly
    if w <= p:
        p = max(1, w - 1)
    if w < 3 or p < deriv:
        out = y
        for _ in range(deriv):
            out = np.gradient(out, delta) if len(out) > 1 else np.zeros_like(out)
        return out
    return savgol_filter(y, polyorder=p, window_length=w, deriv=deriv, delta=delta)


def _unwrap(h):
    h = np.asarray(h, float)
    adj = np.zeros_like(h)
    if len(h) > 1:
        adj[1:] = np.cumsum(np.round(np.diff(h) / (2 * np.pi)))
    return h - 2 * np.pi * adj


def kinematics(x, z, yaw, v, t) -> dict:
    x, z, yaw, v, t = (np.asarray(q, float) for q in (x, z, yaw, v, t))
    dt = float(np.mean(np.diff(t))) if len(t) > 1 else ROW_DT
    head = _unwrap(yaw)
    fx, fz = -np.sin(yaw), -np.cos(yaw)
    lx, lz = -np.cos(yaw), np.sin(yaw)
    vx, vz = v * fx, v * fz
    ax = _savgol(vx, 8, 2, 1, dt)
    az = _savgol(vz, 8, 2, 1, dt)
    a_lon = ax * fx + az * fz
    a_lat = ax * lx + az * lz
    a_lon_s = _savgol(a_lon, 8, 2)
    a_lat_s = _savgol(a_lat, 8, 2)
    j_lon = _savgol(a_lon_s, 15, 2, 1, dt)
    j_lat = _savgol(a_lat_s, 15, 2, 1, dt)
    j_mag = np.hypot(j_lon, j_lat)
    yaw_rate = _savgol(head, 15, 2, 1, dt)
    yaw_accel = _savgol(head, 15, 3, 2, dt)
    return {"dt": dt, "a_lon": a_lon_s, "a_lat": a_lat_s, "j_lon": j_lon, "j_lat": j_lat, "j_mag": j_mag,
            "yaw_rate": yaw_rate, "yaw_accel": yaw_accel}


def _rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a * a))) if a.size else None


def _p95abs(a):
    a = np.asarray(a, float)
    return float(np.percentile(np.abs(a), 95)) if a.size else None


def _r(v, n=4):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return round(float(v), n)


def nuplan_comfort(k: dict) -> dict:
    n = len(k["a_lon"])
    if n < 2:
        return {"n_samples": n, "insufficient": True}
    ok = {
        "a_lon": (k["a_lon"] > MIN_LON_ACCEL) & (k["a_lon"] < MAX_LON_ACCEL),
        "a_lat": np.abs(k["a_lat"]) < MAX_ABS_LAT_ACCEL,
        "j_lon": np.abs(k["j_lon"]) < MAX_ABS_LON_JERK,
        "j_mag": np.abs(k["j_mag"]) < MAX_ABS_MAG_JERK,
        "yaw_rate": np.abs(k["yaw_rate"]) < MAX_ABS_YAW_RATE,
        "yaw_accel": np.abs(k["yaw_accel"]) < MAX_ABS_YAW_ACCEL,
    }
    allok = np.logical_and.reduce(list(ok.values()))
    pct = 100.0 * float(np.mean(allok))
    per_metric = {m: {"pass_all": bool(np.all(o)), "frame_pct": _r(100.0 * float(np.mean(o)), 2)} for m, o in ok.items()}
    rms = {m: _rms(k[m]) for m in ("a_lon", "a_lat", "j_lon", "j_mag", "yaw_rate", "yaw_accel")}
    penalty = float(np.mean([(rms[m] / SMOOTH_REFS[m]) ** 2 for m in SMOOTH_REFS]))
    smooth = 100.0 * math.exp(-0.5 * penalty)
    return {
        "n_samples": n, "dt_s": _r(k["dt"], 3),
        "nuplan_comfort_pass": bool(np.all(allok)),
        "C_strict": bool(np.all(allok)),
        "C_99": bool(pct >= 99.0),
        "nuplan_frame_comfort_pct": _r(pct, 2),
        "per_metric": per_metric,
        "rms_a_lon": _r(rms["a_lon"]), "rms_a_lat": _r(rms["a_lat"]), "rms_j_lon": _r(rms["j_lon"]),
        "rms_j_mag": _r(rms["j_mag"]), "rms_yaw_rate": _r(rms["yaw_rate"]), "rms_yaw_accel": _r(rms["yaw_accel"]),
        "p95_a_lon": _r(_p95abs(k["a_lon"])), "p95_a_lat": _r(_p95abs(k["a_lat"])), "p95_j_lon": _r(_p95abs(k["j_lon"])),
        "p95_j_mag": _r(_p95abs(k["j_mag"])), "p95_yaw_rate": _r(_p95abs(k["yaw_rate"])),
        "p95_yaw_accel": _r(_p95abs(k["yaw_accel"])),
        "max_abs_a_lon": _r(np.max(np.abs(k["a_lon"]))), "min_a_lon": _r(np.min(k["a_lon"])),
        "max_a_lon": _r(np.max(k["a_lon"])),
        "max_abs_a_lat": _r(np.max(np.abs(k["a_lat"]))), "max_abs_j_lon": _r(np.max(np.abs(k["j_lon"]))),
        "max_abs_yaw_rate": _r(np.max(np.abs(k["yaw_rate"]))),
        "smoothness_0_100": _r(smooth, 2),
    }


def lon_01s(ctrl_t, ctrl_v) -> dict:
    t = np.asarray(ctrl_t, float); v = np.asarray(ctrl_v, float)
    if len(t) < 4:
        return {"available": False}
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, v = t[keep], v[keep]
    if len(t) < 4:
        return {"available": False}
    dt = CONTROL_DT
    a = _savgol(v, 8, 2, 1, dt)
    j = _savgol(_savgol(a, 8, 2), 15, 2, 1, dt)
    ok = (a > MIN_LON_ACCEL) & (a < MAX_LON_ACCEL) & (np.abs(j) < MAX_ABS_LON_JERK)
    return {"available": True, "dt_s": dt, "n": int(len(t)), "rms_a_lon": _r(_rms(a)), "p95_a_lon": _r(_p95abs(a)),
            "rms_j_lon": _r(_rms(j)), "p95_j_lon": _r(_p95abs(j)), "max_abs_j_lon": _r(np.max(np.abs(j))),
            "min_a_lon": _r(np.min(a)), "max_a_lon": _r(np.max(a)),
            "lon_frame_pct_within_bounds": _r(100.0 * float(np.mean(ok)), 2)}


def _plan_world(call: dict):
    wp = call.get("world_plan")
    if not wp:
        return None
    arr = np.asarray(wp, float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None
    return arr


def extended_comfort(d: dict, plan_dt: float) -> dict:
    calls = d.get("calls") or []
    warm = int(d.get("warmup_rows") or 0)
    by_step = {int(c["step"]): c for c in calls if isinstance(c, dict) and "step" in c}
    steps = sorted(s for s in by_step if s >= warm)
    pairs = []
    for s in steps:
        c1, c2 = by_step.get(s), by_step.get(s + 1)
        if c1 is None or c2 is None:
            continue
        p1, p2 = _plan_world(c1), _plan_world(c2)
        if p1 is None or p2 is None:
            continue
        t1 = float(c1.get("t", s * ROW_DT)) + plan_dt * np.arange(1, len(p1) + 1)
        t2 = float(c2.get("t", (s + 1) * ROW_DT)) + plan_dt * np.arange(1, len(p2) + 1)
        lo, hi = max(t1[0], t2[0]), min(t1[-1], t2[-1])
        grid = np.arange(lo, hi + 1e-9, plan_dt)
        if len(grid) < 6:
            continue

        def rs(tt, pp):
            h = _unwrap(pp[:, 2])
            return np.stack([np.interp(grid, tt, pp[:, 0]), np.interp(grid, tt, pp[:, 1]), np.interp(grid, tt, h)], 1)

        feats = []
        for p in (rs(t1, p1), rs(t2, p2)):
            vx = _savgol(p[:, 0], 8, 2, 1, plan_dt)
            vz = _savgol(p[:, 1], 8, 2, 1, plan_dt)
            acc = _savgol(np.hypot(vx, vz), 8, 2)
            jerk = _savgol(acc, 15, 2, 1, plan_dt)
            yr = _savgol(p[:, 2], 15, 2, 1, plan_dt)
            ya = _savgol(p[:, 2], 15, 2, 2, plan_dt)
            feats.append((acc, jerk, yr, ya))
        rms = [float(np.sqrt(np.mean((f1 - f2) ** 2))) for f1, f2 in zip(*feats)]
        ok = rms[0] <= EC_ACC and rms[1] <= EC_JERK and rms[2] <= EC_YAW_RATE and rms[3] <= EC_YAW_ACC
        pairs.append((ok, rms))
    if not pairs:
        return {"available": False, "plan_dt_s": plan_dt}
    R = np.asarray([p[1] for p in pairs])
    return {"available": True, "plan_dt_s": plan_dt, "pairs": len(pairs),
            "ec_pass_pct": _r(100.0 * float(np.mean([p[0] for p in pairs])), 2),
            "rms_diff_accel_mean": _r(R[:, 0].mean()), "rms_diff_jerk_mean": _r(R[:, 1].mean()),
            "rms_diff_yaw_rate_mean": _r(R[:, 2].mean()), "rms_diff_yaw_accel_mean": _r(R[:, 3].mean())}


def _seg_min_dist(x, z, cx, cz) -> tuple[float, float]:
    x = np.asarray(x, float); z = np.asarray(z, float)
    if len(x) == 1:
        return float(np.hypot(x[0] - cx, z[0] - cz)), 0.0
    ax, az, bx, bz = x[:-1], z[:-1], x[1:], z[1:]
    dx, dz = bx - ax, bz - az
    L2 = dx * dx + dz * dz
    safe = np.where(L2 > 1e-12, L2, 1.0)
    t = np.where(L2 > 1e-12, ((cx - ax) * dx + (cz - az) * dz) / safe, 0.0)
    t = np.clip(t, 0, 1)
    d = np.hypot(ax + t * dx - cx, az + t * dz - cz)
    i = int(np.argmin(d))
    seg = np.hypot(dx, dz)
    arc = float(np.sum(seg[:i]) + t[i] * seg[i])
    return float(d[i]), arc


def _capsule_min_dist(x, z, yaw, cx, cz) -> float:
    best = float("inf")
    xs, zs, ys = [], [], []
    for i in range(len(x)):
        xs.append(x[i]); zs.append(z[i]); ys.append(yaw[i])
        if i < len(x) - 1:
            dy = math.atan2(math.sin(yaw[i + 1] - yaw[i]), math.cos(yaw[i + 1] - yaw[i]))
            for u in (0.2, 0.4, 0.6, 0.8):
                xs.append(x[i] + u * (x[i + 1] - x[i]))
                zs.append(z[i] + u * (z[i + 1] - z[i]))
                ys.append(yaw[i] + u * dy)
    for xi, zi, yi in zip(xs, zs, ys):
        fx, fz = -math.sin(yi), -math.cos(yi)
        px = np.array([xi - fx * BODY_HALF_LEN, xi + fx * BODY_HALF_LEN])
        pz = np.array([zi - fz * BODY_HALF_LEN, zi + fz * BODY_HALF_LEN])
        dd, _ = _seg_min_dist(px, pz, cx, cz)
        best = min(best, dd)
    return best


def _unwrap_series(s_vals, length):
    s_vals = np.asarray(s_vals, float)
    out = s_vals.copy()
    off = 0.0
    for i in range(1, len(s_vals)):
        ds = s_vals[i] - s_vals[i - 1]
        if ds > length / 2:
            off -= length
        elif ds < -length / 2:
            off += length
        out[i] = s_vals[i] + off
    return out


def crater_metrics(tr: dict, hellas: dict, hazards: list[dict]) -> dict:
    road = Road(hellas)
    L = road.length
    x, z, yaw, v, t = tr["x"], tr["z"], tr["yaw"], tr["v"], tr["t"]
    s_raw = np.array([road.project(xi, zi)[0] for xi, zi in zip(x, z)])
    u = _unwrap_series(s_raw, L)
    u0 = float(u[0])
    umax = float(np.max(u))
    seg = np.hypot(np.diff(x), np.diff(z))
    arc = np.concatenate([[0.0], np.cumsum(seg)])

    pits = [h for h in hazards if h["kind"] == "pit" and h["overlaps_road"]]
    stones = [h for h in hazards if h["kind"] == "stone"]
    per = []
    for h in pits:
        hu = h["s"]
        while hu < u0 - h["radius"]:
            hu += L
        encountered = hu <= umax + 1e-6
        dmin, a_close = _seg_min_dist(x, z, h["x"], h["z"])
        r = h["radius"]
        i_near = int(np.argmin(np.abs(arc - a_close)))
        _, lat_pass, dist_pass = road.project(float(x[i_near]), float(z[i_near]))
        rec = {"index": h["index"], "s": _r(h["s"], 1), "lat": _r(h["lat"], 2), "radius": _r(r, 2),
               "depth": _r(h["depth"], 2), "encountered": bool(encountered), "min_dist_m": _r(dmin, 3),
               "centre_inside_rim": bool(dmin < r),
               "wheel_hit": bool(dmin < r + WHEEL_HALF_TRACK),
               "clearance_wheel_m": _r(dmin - r - WHEEL_HALF_TRACK, 3),
               "clearance_rim_m": _r(dmin - r, 3),
               "pass_lat_m": _r(lat_pass, 2), "pass_dist_from_centreline_m": _r(dist_pass, 2),
               "pass_off_road": bool(dist_pass > road.half_width)}
        if encountered and rec["wheel_hit"]:
            rr = r + WHEEL_HALF_TRACK
            dist_pts = np.hypot(x - h["x"], z - h["z"])
            inside = dist_pts < rr
            near = np.abs(arc - a_close) <= 3 * rr + 5.0
            inside = inside & near
            if not inside.any():
                inside = np.zeros_like(inside, dtype=bool)
                inside[int(np.argmin(np.abs(arc - a_close)))] = True
            v_in = v[inside]
            a_entry = float(arc[inside][0])
            # 18-35 m before entry: far enough ahead that braking for the crater has usually not begun
            appr = (arc >= a_entry - 35.0) & (arc <= a_entry - 18.0)
            if appr.sum() == 0:
                appr = (arc >= a_entry - 18.0) & (arc < a_entry)
            v_app = float(v[0]) if appr.sum() == 0 else float(np.mean(v[appr]))
            vin_mean = float(np.mean(v_in))
            v_entry = float(v[inside][0])
            ratio = vin_mean / v_app if v_app > 0.2 else None
            depth = abs(h["depth"])
            rec.update({"v_approach": _r(v_app, 3), "v_in_mean": _r(vin_mean, 3), "v_in_min": _r(float(np.min(v_in)), 3),
                        "slowdown_ratio": _r(ratio, 3), "slowed": bool(ratio is not None and ratio <= SLOWED_RATIO),
                        "v_entry": _r(v_entry, 3),
                        "impact_severity": _r(depth * vin_mean ** 2, 3),
                        "impact_severity_entry": _r(depth * v_entry ** 2, 3),
                        "impact_severity_peak": _r(depth * float(np.max(v_in)) ** 2, 3),
                        "t_entry": _r(float(np.interp(a_entry, arc, t)), 2)})
        per.append(rec)

    enc = [p for p in per if p["encountered"]]
    hits = [p for p in enc if p["wheel_hit"]]
    centre_hits = [p for p in enc if p["centre_inside_rim"]]
    n_enc = len(enc)
    ratios = [p["slowdown_ratio"] for p in hits if p.get("slowdown_ratio") is not None]
    imps = [p["impact_severity"] for p in hits]
    handling = []
    for p in enc:
        if not p["wheel_hit"]:
            # geometric avoidance; an off-road bypass avoids the crater but left the road, so half credit
            hs = 0.5 if p["pass_off_road"] else 1.0
            p["handling"] = hs
            p["outcome"] = "bypass_off_road" if p["pass_off_road"] else "avoided_on_road"
            handling.append(hs)
            continue
        p["outcome"] = "hit"
        ratio = p.get("slowdown_ratio")
        slow_credit = 0.0 if ratio is None else float(np.clip((1.0 - ratio) / SLOWDOWN_FULL_CREDIT, 0, 1))
        ref = abs(p["depth"]) * IMPACT_REF_SPEED ** 2
        imp_credit = float(np.clip(1.0 - p["impact_severity_entry"] / ref, 0, 1)) if ref > 0 else 0.0
        hs = 0.5 * slow_credit + 0.5 * imp_credit
        p["handling"] = _r(hs, 3)
        handling.append(hs)
    out = {
        "scored_start_s": _r(float(s_raw[0]), 1),
        "max_unwrapped_progress_m": _r(umax - u0, 1),
        "on_road_craters_total": len(pits),
        "craters_encountered": n_enc,
        "craters_hit_wheel": len(hits),
        "craters_avoided_wheel": n_enc - len(hits),
        "crater_avoidance_rate": _r((n_enc - len(hits)) / n_enc, 3) if n_enc else None,
        "craters_hit_centre_inside_rim": len(centre_hits),
        "craters_avoided_centre": n_enc - len(centre_hits),
        "centre_avoidance_rate": _r((n_enc - len(centre_hits)) / n_enc, 3) if n_enc else None,
        "mean_clearance_m": _r(float(np.mean([p["clearance_wheel_m"] for p in enc])), 3) if enc else None,
        "min_clearance_m": _r(float(np.min([p["clearance_wheel_m"] for p in enc])), 3) if enc else None,
        "hit_slowdown_ratio_mean": _r(float(np.mean(ratios)), 3) if ratios else None,
        "hit_v_approach_mean": _r(float(np.mean([p["v_approach"] for p in hits])), 3) if hits else None,
        "hit_v_in_mean": _r(float(np.mean([p["v_in_mean"] for p in hits])), 3) if hits else None,
        "slowed_count": int(sum(1 for p in hits if p.get("slowed"))),
        "impact_mean_hit": _r(float(np.mean(imps)), 3) if imps else (0.0 if n_enc else None),
        "impact_max_hit": _r(float(np.max(imps)), 3) if imps else (0.0 if n_enc else None),
        "impact_mean_per_encountered": _r(float(np.sum(imps)) / n_enc, 3) if n_enc else None,
        "avoided_on_road": sum(1 for p in enc if not p["wheel_hit"] and not p["pass_off_road"]),
        "bypassed_off_road": sum(1 for p in enc if not p["wheel_hit"] and p["pass_off_road"]),
        "on_road_avoidance_rate": _r(sum(1 for p in enc if not p["wheel_hit"] and not p["pass_off_road"]) / n_enc, 3) if n_enc else None,
        "off_road_fraction_scored": _r(float(np.mean([road.project(xi, zi)[2] > road.half_width for xi, zi in zip(x, z)])), 3),
        "crater_handling_0_100": _r(100.0 * float(np.mean(handling)), 2) if handling else None,
        "per_crater": per,
    }

    st = []
    for h in stones:
        hu = h["s"]
        while hu < u0 - h["radius"] - BODY_HALF_LEN:
            hu += L
        encountered = bool(h["overlaps_road"] and hu <= umax + BODY_HALF_LEN)
        dcap = _capsule_min_dist(x, z, yaw, h["x"], h["z"]) if encountered else None
        dcen, _ = _seg_min_dist(x, z, h["x"], h["z"])
        st.append({"index": h["index"], "s": _r(h["s"], 1), "lat": _r(h["lat"], 2), "radius": _r(h["radius"], 2),
                   "on_road": bool(h["overlaps_road"]), "encountered": encountered,
                   "capsule_min_dist_m": _r(dcap, 3), "centre_min_dist_m": _r(dcen, 3),
                   "contact": bool(encountered and dcap is not None and dcap < h["radius"] + BODY_SKIN)})
    enc_s = [q for q in st if q["encountered"]]
    ncon = sum(1 for q in enc_s if q["contact"])
    out["stones"] = {
        "on_road_stones_total": sum(1 for h in stones if h["overlaps_road"]),
        "off_road_stones_total": sum(1 for h in stones if not h["overlaps_road"]),
        "stones_encountered": len(enc_s),
        "stone_contacts": ncon,
        "stone_avoidance_rate": _r(1 - ncon / len(enc_s), 3) if enc_s else None,
        "per_stone": st,
    }
    return out


def score_trace(d: dict, hellas: dict, hazards: list[dict] | None = None, plan_dt: float = 0.5,
                label: str | None = None, path: str | None = None) -> dict:
    hazards = hazards if hazards is not None else hazard_table(hellas)
    tr = trajectory_from_trace(d)
    k = kinematics(tr["x"], tr["z"], tr["yaw"], tr["v"], tr["t"])
    comfort = nuplan_comfort(k)
    lon = lon_01s(tr["ctrl_t"], tr["ctrl_v"])
    ec = extended_comfort(d, plan_dt)
    cr = crater_metrics(tr, hellas, hazards)
    kin = None
    if not comfort.get("insufficient"):
        kin = 0.5 * comfort["nuplan_frame_comfort_pct"] + 0.5 * comfort["smoothness_0_100"]
    ch = cr["crater_handling_0_100"]
    comp = None if (kin is None or ch is None) else 0.5 * kin + 0.5 * ch
    le = d.get("lap_events") or {}
    return {
        "label": label or d.get("output_tag"),
        "output_tag": d.get("output_tag"),
        "rover": d.get("rover"),
        "path": path,
        "sha256": _sha(path) if path else None,
        "setup": d.get("setup"),
        "progress_m": d.get("progress_m"),
        "scored_progress_m": d.get("scored_progress_m"),
        "finished": d.get("finished"),
        "stop_reason": d.get("stop_reason"),
        "warmup_rows": d.get("warmup_rows"),
        "scored_rows": tr["n_rows"],
        "off_road_s": le.get("off_road_s"),
        "solid_contact_rows_logged": le.get("solid_contact_rows"),
        "kinematics_dt_s": ROW_DT,
        "comfort": comfort,
        "lon_0p1s": lon,
        "extended_comfort": ec,
        "kinematic_comfort_0_100": _r(kin, 2),
        "craters": cr,
        "VLA_Mars_Comfort": _r(comp, 2),
    }


PLAN_DT_BY_COUNT = {40: 0.1, 8: 0.5, 6: 0.5, 4: 0.5, 10: 0.5}


def infer_plan_dt(d: dict) -> float:
    if d.get("rover") == "argus_plus":
        return 0.3
    for c in d.get("calls") or []:
        rp = c.get("raw_plan") if isinstance(c, dict) else None
        if rp:
            return PLAN_DT_BY_COUNT.get(len(rp), 0.5)
    return 0.5


def main() -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", help="Path to a SETUP=v3 Mars lap JSON")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    a = ap.parse_args()
    d = json.loads(Path(a.trace).read_text())
    if d.get("setup") != "v3":
        raise SystemExit(f"{a.trace}: comfort scoring requires SETUP=v3, got {d.get('setup')!r}")
    r = score_trace(d, load_hellas(), plan_dt=infer_plan_dt(d), path=a.trace)
    if "meta" in d:
        r["meta"] = d["meta"]
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
    print(f"{r['label']}: comfort={r['VLA_Mars_Comfort']} off_road_s={r['off_road_s']} "
          f"kinematic_comfort={r['kinematic_comfort_0_100']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
