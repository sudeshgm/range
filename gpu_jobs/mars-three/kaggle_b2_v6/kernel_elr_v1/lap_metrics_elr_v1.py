#!/usr/bin/env python3
"""ELR v1 Gate 3 lap metrics and Pathfinder transfer check (r23_ego_lifted_resnet_planner_v1_20261230.md).

Reads a Mars Hellas v3 lap trace (mars_visual_elr_openscene_v3.json) and reports:
  - finished, stop_reason, progress_m, scored_progress_m, lap_time_s, off_road_s, solid_contact_rows,
    max_abs_lat_m, max_dist_from_centreline_m, plan_follow
  - first off-road station (t, s, lat, herr_deg) on lap 1 (and lap 2 if reached)
  - s40/s100/s200/s350/s450/s540 lat and herr_deg on lap 1 (and lap 2 if reached)
  - mean speed s0..126 m
  - Pathfinder transfer check: finished == True AND off_road_s < 114.5 (beats B2 v6.7's 114.5 s).

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_elr_v1/lap_metrics_elr_v1.py \
      <mars_visual_elr_openscene_v3.json> [--out lap_metrics_elr_v1.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LAP_LEN_M = 602.41
PATHFINDER_OFF_ROAD_MAX_S = 114.5
STATIONS = (40, 100, 200, 350, 450, 540)


def _unwrap_s(rows: list[dict], lap_len: float) -> list[float]:
    if not rows:
        return []
    out = [float(rows[0]["s"])]
    wraps = 0
    prev = float(rows[0]["s"])
    for r in rows[1:]:
        s = float(r["s"])
        if prev - s > lap_len * 0.5:
            wraps += 1
        elif s - prev > lap_len * 0.5:
            wraps -= 1
        out.append(s + wraps * lap_len)
        prev = s
    return out


def _interp_at(rows: list[dict], unw: list[float], target: float) -> dict | None:
    for i in range(len(rows) - 1):
        s0, s1 = unw[i], unw[i + 1]
        if s0 <= target <= s1 and s1 > s0:
            a = (target - s0) / (s1 - s0)
            r0, r1 = rows[i], rows[i + 1]
            return {
                "t_s": round(r0["t"] + a * (r1["t"] - r0["t"]), 2),
                "lat_m": round(r0["lat"] + a * (r1["lat"] - r0["lat"]), 4),
                "herr_deg": round(r0["herr"] + a * (r1["herr"] - r0["herr"]), 3),
                "v_mps": round(r0["v"] + a * (r1["v"] - r0["v"]), 3),
                "on_road": bool(r0["on_road"] and r1["on_road"]),
            }
    return None


def evaluate_lap(path: Path) -> dict:
    d = json.loads(path.read_text())
    rows = d["rows"]
    lap_len = float(d.get("lap_length_m", LAP_LEN_M))
    unw = _unwrap_s(rows, lap_len)
    le = d["lap_eval"]
    finished = bool(d["finished"])
    off_road_s = float(le["off_road_s"])

    laps = {}
    for lap_idx, base_s in ((1, 0.0), (2, lap_len)):
        lap_name = f"lap{lap_idx}"
        if not unw or unw[-1] < base_s + 1.0:
            continue
        fo = next(((r, u) for r, u in zip(rows, unw) if base_s <= u < base_s + lap_len and not r["on_road"]), None)
        sel_v = [r["v"] for r, u in zip(rows, unw) if base_s <= u <= base_s + 126.0]
        laps[lap_name] = {
            "first_off_road": None if fo is None else {
                "t_s": round(fo[0]["t"], 2), "s_m": round(fo[1] - base_s, 2),
                "lat_m": round(fo[0]["lat"], 4), "herr_deg": round(fo[0]["herr"], 3),
            },
            "stations": {f"s{tg}": _interp_at(rows, unw, base_s + tg) for tg in STATIONS},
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
    ap.add_argument("trace", help="Path to mars_visual_elr_openscene_v3.json")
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
