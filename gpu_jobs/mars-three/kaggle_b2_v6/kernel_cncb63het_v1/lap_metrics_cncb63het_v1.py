#!/usr/bin/env python3
"""Gate 3 plain Mars lap metrics for CNCB63-HET v1 (r22_scr_command_neutral_bias_20261230.md).

Reports finish, progress_m, off_road_s, first off-road s and lat on Lap 1 & Lap 2,
lat and herr at Lap 1 s 60, s 100, s 370, s 410 (and Lap 2 s 60, s 100),
max |lat|, solid_contact_rows, mean speed s 0..126, plan_follow, and the Pathfinder
transfer rule: transfers from B2 v6.7 to CNCB63-HET v1 iff finished == True AND off_road_s < 114.5.

Usage:
  python3 lap_metrics_cncb63het_v1.py <mars_visual_cncb63het_openscene_v3.json> [--out lap_metrics_cncb63het_v1.json]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB = HERE.parent.parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402

PATHFINDER_OFF_ROAD_MAX_S = 114.5
CMD_MAP = {(1, 0, 0, 0): "LEFT", (0, 1, 0, 0): "STRAIGHT", (0, 0, 1, 0): "RIGHT"}


def _interp_at(rows: list[dict], unw: list[float], target_s: float) -> dict | None:
    i = next((idx for idx, u in enumerate(unw) if u >= target_s), None)
    if i is None:
        return None
    if i == 0:
        return {"lat_m": round(rows[0]["lat"], 4), "herr_deg": round(rows[0]["herr"], 3),
                "t_s": round(rows[0]["t"], 2), "on_road": bool(rows[0]["on"])}
    a, b = rows[i - 1], rows[i]
    f = (target_s - unw[i - 1]) / max(unw[i] - unw[i - 1], 1e-9)
    return {
        "lat_m": round(a["lat"] + f * (b["lat"] - a["lat"]), 4),
        "herr_deg": round(a["herr"] + f * (b["herr"] - a["herr"]), 3),
        "t_s": round(b["t"], 2),
        "on_road": bool(b["on"]),
    }


def evaluate_lap(path: Path) -> dict:
    world = ms.World()
    lap_len = world.length
    d = json.loads(Path(path).read_text())
    calls = {c["step"]: c for c in d.get("calls", [])}
    rows = []
    for s in d["steps"]:
        a = s["after"]
        q = world.project(a["x"], a["z"])
        fx, fz, _lx, _lz = ms.basis(a["yaw"])
        herr = math.degrees(math.atan2(fx * q["tz"] - fz * q["tx"], fx * q["tx"] + fz * q["tz"]))
        c = calls.get(s.get("call"))
        rows.append({
            "step": s["step"], "t": float(s["t"]), "s": float(q["s"]), "lat": float(q["lateral"]),
            "v": float(a["v"]), "herr": herr, "on": bool(a["on_road"]),
            "cmd": CMD_MAP.get(tuple(int(x) for x in c["command_fed"]), "?") if c else "?",
        })
    unw = []
    prev = float(d["spawn"]["s"])
    off = 0.0
    for r in rows:
        if r["s"] < prev - lap_len / 2.0:
            off += lap_len
        unw.append(r["s"] + off)
        prev = r["s"]

    le = d["lap_events"]
    finished = bool(d["finished"])
    off_road_s = float(le["off_road_s"])
    laps = {}
    for lap_name, base_s, stations in (("lap1", 0.0, (60, 100, 370, 410)), ("lap2", lap_len, (60, 100))):
        fo = next(((r, u) for r, u in zip(rows, unw) if base_s <= u < base_s + lap_len and not r["on"]), None)
        sel_v = [r["v"] for r, u in zip(rows, unw) if base_s <= u <= base_s + 126.0]
        laps[lap_name] = {
            "first_off_road": None if fo is None else {
                "t_s": round(fo[0]["t"], 2), "s_m": round(fo[1] - base_s, 2),
                "lat_m": round(fo[0]["lat"], 4), "herr_deg": round(fo[0]["herr"], 3),
            },
            "stations": {f"s{tg}": _interp_at(rows, unw, base_s + tg) for tg in stations},
            "mean_speed_s0_126_mps": round(statistics.mean(sel_v), 4) if sel_v else None,
            "mean_speed_s0_126_rows": len(sel_v),
        }

    return {
        "trace": str(path),
        "finished": finished,
        "stop_reason": d.get("stop_reason"),
        "progress_m": float(d["progress_m"]),
        "scored_progress_m": float(d.get("scored_progress_m", 0.0)),
        "lap_time_s": d.get("lap_time_s"),
        "sim_time_s": rows[-1]["t"] if rows else 0.0,
        "rows": len(rows),
        "off_road_s": off_road_s,
        "off_road_rows": int(le["off_road_rows"]),
        "solid_contact_rows": int(le["solid_contact_rows"]),
        "max_abs_lat_m": round(max((abs(r["lat"]) for r in rows), default=0.0), 4),
        "max_dist_from_centreline_m": float(le["max_dist_from_centreline_m"]),
        "laps": laps,
        "plan_follow": d.get("plan_follow"),
        "pathfinder_transfer_rule": "finished == True AND off_road_s < 114.5",
        "pathfinder_transfer": bool(finished and off_road_s < PATHFINDER_OFF_ROAD_MAX_S),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", help="Path to mars_visual_cncb63het_openscene_v3.json")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    a = ap.parse_args()
    rep = evaluate_lap(Path(a.trace))
    txt = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
