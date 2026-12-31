#!/usr/bin/env python3
"""CNCB63 v1 Stage 2 launch rule (Idea Creator r22_scr_command_neutral_bias_20261230.md).

Reads the unchanged gates_v611.py output (gates_b2v611_stage2.json) and cpu_precheck_cncb63_v1.py output
(precheck_cncb63_v1.json).

Rule: launch_ok iff precheck verdict == "PASS" AND any_kill == False AND n_pass >= 5 (of 7)
AND g4_straight, g5_right and g7_kink all pass.

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63_v1/launch_rule_cncb63_v1.py \
      <gates_b2v611_stage2.json> <precheck_cncb63_v1.json> [--out launch_cncb63_v1_stage2.json]
Exit code 0 = LAUNCH OK, 2 = DO NOT LAUNCH.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MIN_GATES_PASS = 5
REQUIRED_GATES = ("g4_straight", "g5_right", "g7_kink")


def evaluate_launch(gates_path: Path, precheck_path: Path) -> dict:
    gates_doc = json.loads(gates_path.read_text())
    precheck = json.loads(precheck_path.read_text())
    precheck_pass = precheck.get("verdict") == "PASS"
    any_kill = bool(gates_doc.get("any_kill", True))
    n_pass = int(gates_doc.get("n_pass", 0))
    gates_map = gates_doc.get("gates") or {}
    g4_pass = bool((gates_map.get("g4_straight") or {}).get("pass", False))
    g5_pass = bool((gates_map.get("g5_right") or {}).get("pass", False))
    g7_pass = bool((gates_map.get("g7_kink") or {}).get("pass", False))
    launch_ok = bool(precheck_pass and (not any_kill) and (n_pass >= MIN_GATES_PASS) and g4_pass and g5_pass and g7_pass)
    return {
        "rule": "precheck_verdict == 'PASS' AND any_kill == False AND n_pass >= 5 (of 7) AND g4_straight pass AND g5_right pass AND g7_kink pass",
        "gates_json": str(gates_path),
        "precheck_json": str(precheck_path),
        "precheck_verdict": precheck.get("verdict"),
        "precheck_failed_checks": precheck.get("failed_checks", []),
        "n_rows": gates_doc.get("n_rows"),
        "n_pass": n_pass,
        "any_kill": any_kill,
        "g4_straight_pass": g4_pass,
        "g5_right_pass": g5_pass,
        "g7_kink_pass": g7_pass,
        "failed_gates": gates_doc.get("failed_gates", []),
        "launch_ok": launch_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gates_json", help="Path to gates_b2v611_stage2.json from unchanged gates_v611.py")
    ap.add_argument("precheck_json", help="Path to precheck_cncb63_v1.json from cpu_precheck_cncb63_v1.py")
    ap.add_argument("--out", default=None, help="Optional output JSON path")
    a = ap.parse_args()
    rep = evaluate_launch(Path(a.gates_json), Path(a.precheck_json))
    txt = json.dumps(rep, indent=2)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0 if rep["launch_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
