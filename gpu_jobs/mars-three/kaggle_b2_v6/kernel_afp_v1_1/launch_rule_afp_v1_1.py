#!/usr/bin/env python3
"""AFP v1.1 Stage 2 launch rule (Idea Creator r19b_azimuth_field_planner_v1_1_20261229.md).

Reads the unchanged gates_v611.py output (gates_b2v611_stage2.json) and cpu_precheck_afp_v1_1.py output
(precheck_afp_v1_1.json).

Rule: launch_ok iff precheck verdict == "PASS" AND any_kill == False AND n_pass >= 5 (of 7).

Usage:
  python3 gpu_jobs/mars-three/kaggle_b2_v6/kernel_afp_v1_1/launch_rule_afp_v1_1.py \
      <gates_b2v611_stage2.json> <precheck_afp_v1_1.json> [--out launch_afp_v1_1_stage2.json]
Exit code 0 = LAUNCH OK, 2 = DO NOT LAUNCH.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MIN_GATES_PASS = 5


def evaluate_launch(gates_path: Path, precheck_path: Path) -> dict:
    gates = json.loads(gates_path.read_text())
    precheck = json.loads(precheck_path.read_text())
    precheck_pass = precheck.get("verdict") == "PASS"
    any_kill = bool(gates.get("any_kill", True))
    n_pass = int(gates.get("n_pass", 0))
    launch_ok = bool(precheck_pass and (not any_kill) and (n_pass >= MIN_GATES_PASS))
    return {
        "rule": "precheck_verdict == 'PASS' AND any_kill == False AND n_pass >= 5 (of 7)",
        "gates_json": str(gates_path),
        "precheck_json": str(precheck_path),
        "precheck_verdict": precheck.get("verdict"),
        "precheck_failed_checks": precheck.get("failed_checks", []),
        "n_rows": gates.get("n_rows"),
        "n_pass": n_pass,
        "any_kill": any_kill,
        "failed_gates": gates.get("failed_gates", []),
        "launch_ok": launch_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gates_json", help="Path to gates_b2v611_stage2.json from unchanged gates_v611.py")
    ap.add_argument("precheck_json", help="Path to precheck_afp_v1_1.json from cpu_precheck_afp_v1_1.py")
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
