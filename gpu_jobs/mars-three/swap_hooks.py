"""Rung-1 eval-only swaps (component-swap ladder). Default off.

SPEED_CAP=pub_alat retimes the model's planned path so that no plan segment implies a lateral
acceleration above A_PUB = 1.61 m/s^2 (public OpenScene train p99; see rung1/PREREG_rung1.md).
The path points are never changed; only the plan time stamps path["t"] change, and only to later times.
Unset or empty SPEED_CAP leaves every output unchanged.
"""
from __future__ import annotations

import math
import os

A_PUB = 1.61          # m/s^2, public OpenScene train p99 lateral acceleration (1.613 rounded)
KAPPA_FLOOR = 1e-4    # rad/m, numerical only: sqrt(A_PUB / KAPPA_FLOOR) is about 127 m/s
MIN_SEG_M = 1e-6      # segments shorter than this have no direction of travel
MODE_PUB_ALAT = "pub_alat"


def speed_cap_mode() -> str | None:
    """None when SPEED_CAP is unset or empty; 'pub_alat' when set to that; otherwise refuse."""
    raw = os.environ.get("SPEED_CAP", "").strip()
    if not raw:
        return None
    if raw != MODE_PUB_ALAT:
        raise SystemExit(f"SPEED_CAP={raw!r}: only {MODE_PUB_ALAT!r} is supported (unset = off)")
    return raw


def _wrap(a: float) -> float:
    return math.remainder(a, 2.0 * math.pi)


def segment_curvatures(trajectory, anchor_yaw_unused: float = 0.0) -> tuple[list[float], list[float]]:
    """Per-segment arc and signed curvature of the ego-frame plan [anchor, pose_1..pose_N].

    Ego frame at the call: the anchor is (0, 0) with heading 0, forward = +x, left = +y.
    kappa_i = wrap(heading_i - heading_{i-1}) / ((arc_i + arc_{i-1}) / 2); heading_-1 = 0, arc_-1 = 0.
    """
    poses = trajectory[0].tolist() if hasattr(trajectory, "tolist") else list(trajectory)
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in poses]
    arcs, headings = [], []
    prev_heading = 0.0
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        arcs.append(d)
        if d < MIN_SEG_M:
            headings.append(prev_heading)
        else:
            prev_heading = math.atan2(b[1] - a[1], b[0] - a[0])
            headings.append(prev_heading)
    kappas = []
    h_prev, arc_prev = 0.0, 0.0
    for d, h in zip(arcs, headings):
        denom = (d + arc_prev) / 2.0
        kappas.append(_wrap(h - h_prev) / denom if denom >= MIN_SEG_M else 0.0)
        if d >= MIN_SEG_M:
            h_prev, arc_prev = h, d
    return arcs, kappas


def retime(path: dict, trajectory, plan_dt: float) -> dict:
    """Return the speed_cap record and replace path["t"] with the retimed stamps (points untouched)."""
    arcs, kappas = segment_curvatures(trajectory)
    raw_t = list(path["t"])
    if len(raw_t) != len(arcs) + 1:
        raise SystemExit(f"SPEED_CAP: plan path has {len(raw_t)} times for {len(arcs)} segments")
    new_t = [0.0]
    raw_v, cap_v, slowed = [], [], 0
    for i, (d, kap) in enumerate(zip(arcs, kappas)):
        dt_raw = raw_t[i + 1] - raw_t[i]
        v_lim = math.sqrt(A_PUB / max(abs(kap), KAPPA_FLOOR))
        dt_new = dt_raw
        if d >= MIN_SEG_M and dt_raw > 0.0 and d / dt_raw > v_lim:
            dt_new = d / v_lim
            slowed += 1
        elif d >= MIN_SEG_M and dt_raw <= 0.0:
            dt_new = max(dt_raw, d / v_lim)
        new_t.append(new_t[-1] + dt_new)
        raw_v.append(d / dt_raw if dt_raw > 0.0 else None)
        cap_v.append(d / dt_new if dt_new > 0.0 else None)
    pts_before = [tuple(p) for p in path["pts"]]
    path["t"] = new_t
    assert [tuple(p) for p in path["pts"]] == pts_before

    def mean(vs):
        vals = [v for v in vs if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    total = sum(arcs)
    return {
        "mode": MODE_PUB_ALAT,
        "a_pub_mps2": A_PUB,
        "kappa_floor_rad_per_m": KAPPA_FLOOR,
        "segments": len(arcs),
        "segments_slowed": slowed,
        "kappa_rad_per_m": [round(k, 6) for k in kappas],
        "raw_segment_speed_mps": [None if v is None else round(v, 4) for v in raw_v],
        "capped_segment_speed_mps": [None if v is None else round(v, 4) for v in cap_v],
        "raw_t_s": [round(t, 4) for t in raw_t],
        "capped_t_s": [round(t, 4) for t in new_t],
        "raw_mean_plan_speed_mps": mean(raw_v),
        "capped_mean_plan_speed_mps": mean(cap_v),
        "raw_plan_speed_overall_mps": round(total / raw_t[-1], 4) if raw_t[-1] > 0 else None,
        "capped_plan_speed_overall_mps": round(total / new_t[-1], 4) if new_t[-1] > 0 else None,
        "plan_dt_s": plan_dt,
    }


def apply_speed_cap(path: dict | None, trajectory, plan_dt: float, v2: bool) -> dict | None:
    """Hook for infer.py. Returns None when SPEED_CAP is off (path untouched)."""
    mode = speed_cap_mode()
    if mode is None:
        return None
    if not v2 or path is None:
        raise SystemExit("SPEED_CAP is eval-only for SETUP=v2/v3 plan-path tracking; this setup has no plan path")
    return retime(path, trajectory, plan_dt)
