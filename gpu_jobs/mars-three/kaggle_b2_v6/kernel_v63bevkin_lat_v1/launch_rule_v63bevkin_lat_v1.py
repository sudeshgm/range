#!/usr/bin/env python3
"""V63-BEV-KIN-DEC v1 Stage 2 launch rule (Idea Creator r38_decoupled_off_v1_20270101.md).

Same as launch_rule_cncb63_v1.py except g4_straight is replaced by g4_net_restore.
g4_net_restore uses the existing 324-row probe, STRAIGHT, head 0, v 4, lat +/-4 m,
at stations 40, 100, 200, 350, 450, 540:
  right offset lat=-4: net-restoring iff kappa_mean > road_kappa
  left offset  lat=+4: net-restoring iff kappa_mean < road_kappa
Pass iff at least 3 of 6 stations are net-restoring on BOTH sides.
n_pass is recounted with g4_net_restore in place of g4_straight.
The old g4_straight result is reported as a diagnostic only.
g5_right stays required. Older launch-rule files are not modified.

Usage:
  python3 launch_rule_v63bevkin_lat_v1.py <gates_b2v611_stage2.json> <precheck.json> <probe_full.json> [--out ...]
Exit 0 = LAUNCH OK, 2 = DO NOT LAUNCH.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MIN_GATES_PASS = 5
STATIONS = (40.0, 100.0, 200.0, 350.0, 450.0, 540.0)


def g4_net_restore(probe_path: Path) -> dict:
    rows = json.loads(probe_path.read_text())["rows"]
    idx = {
        (float(r["s_req"]), float(r["lat_req"]), float(r["head_deg"]), r["cmd"], float(r["v"])): r
        for r in rows
    }
    right = []
    left = []
    for s in STATIONS:
        rm = idx[(s, -4.0, 0.0, "STRAIGHT", 4.0)]
        rp = idx[(s, +4.0, 0.0, "STRAIGHT", 4.0)]
        dkm = float(rm["kappa_mean_deg_per_m"]) - float(rm["road_kappa_deg_per_m"])
        dkp = float(rp["kappa_mean_deg_per_m"]) - float(rp["road_kappa_deg_per_m"])
        right.append(dkm > 0)
        left.append(dkp < 0)
    n_right = int(sum(right))
    n_left = int(sum(left))
    frac_right = n_right / len(STATIONS)
    frac_left = n_left / len(STATIONS)
    min_net = min(frac_right, frac_left)
    return {
        "stations": list(STATIONS),
        "net_restoring_right_lat_m4": n_right,
        "net_restoring_left_lat_p4": n_left,
        "frac_net_rest_m4": frac_right,
        "frac_net_rest_p4": frac_left,
        "min_net": min_net,
        "pass": bool(n_right >= 3 and n_left >= 3),
        "rule": "at least 3 of 6 stations net-restoring on both lat=-4 and lat=+4 (STRAIGHT, head 0, v 4)",
    }


def evaluate_launch(gates_path: Path, precheck_path: Path, probe_path: Path) -> dict:
    gates_doc = json.loads(gates_path.read_text())
    precheck = json.loads(precheck_path.read_text())
    precheck_pass = precheck.get("verdict") == "PASS"
    any_kill = bool(gates_doc.get("any_kill", True))
    n_pass = int(gates_doc.get("n_pass", 0))
    gates_map = gates_doc.get("gates") or {}
    g4_old = bool((gates_map.get("g4_straight") or {}).get("pass", False))
    g5_pass = bool((gates_map.get("g5_right") or {}).get("pass", False))
    g7_pass = bool((gates_map.get("g7_kink") or {}).get("pass", False))
    net = g4_net_restore(probe_path)
    n_pass_dec = n_pass - int(g4_old) + int(net["pass"])
    launch_ok = bool(
        precheck_pass
        and (not any_kill)
        and (n_pass_dec >= MIN_GATES_PASS)
        and net["pass"]
        and g5_pass
        and g7_pass
    )
    return {
        "rule": (
            "precheck_verdict == 'PASS' AND any_kill == False AND n_pass_with_g4_net_restore >= 5 (of 7) "
            "AND g4_net_restore pass AND g5_right pass AND g7_kink pass"
        ),
        "gates_json": str(gates_path),
        "precheck_json": str(precheck_path),
        "probe_json": str(probe_path),
        "precheck_verdict": precheck.get("verdict"),
        "precheck_failed_checks": precheck.get("failed_checks", []),
        "n_rows": gates_doc.get("n_rows"),
        "n_pass_old": n_pass,
        "n_pass": n_pass_dec,
        "any_kill": any_kill,
        "g4_net_restore": net,
        "g4_net_restore_pass": bool(net["pass"]),
        "g4_straight_pass_diagnostic": g4_old,
        "g5_right_pass": g5_pass,
        "g7_kink_pass": g7_pass,
        "failed_gates_old": gates_doc.get("failed_gates", []),
        "launch_ok": launch_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gates_json")
    ap.add_argument("precheck_json")
    ap.add_argument("probe_json", help="Probe rows JSON, e.g. full_memzero.json or full.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = evaluate_launch(Path(a.gates_json), Path(a.precheck_json), Path(a.probe_json))
    txt = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0 if rep["launch_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
