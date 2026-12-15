#!/usr/bin/env python3
"""Cap activity of a GOV=1 lap split by the turn command fed at each call (RIGHT / STRAIGHT / LEFT / UNKNOWN).

The lap log (out/mars_<tag>.json) already holds both halves per model call: calls[i]["ego"]["command"] (the one-hot
[LEFT, STRAIGHT, RIGHT, UNKNOWN] the model was fed) and calls[i]["gov"] (the per-call governor record: active, material,
max_shift_m). This only counts; it reads nothing else and changes nothing. A call that stopped the lap (GOV_STOP_SHARE) is
counted like any other.

  python3 gpu_jobs/mars-three/gov_split.py gpu_jobs/mars-three/out/mars_hydra_mdp_openscene_v3_gov_ks15.json [more.json]
  (prints one line per command and a JSON block; --json prints the JSON only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NAMES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")  # route.LEFT, STRAIGHT, RIGHT, UNKNOWN one-hot order


def command_name(vec) -> str:
    v = [float(x) for x in vec]
    return NAMES[v.index(1.0)] if len(v) == 4 and sorted(v) == [0.0, 0.0, 0.0, 1.0] else "OTHER"


def split_by_command(calls: list[dict]) -> dict:
    """{command: {calls, cap_active_calls, cap_material_calls, cap_active_share, cap_material_share, max_shift_m}, ...,
    "ALL": same over every call}. Only calls that carry a "gov" record count (no GOV: an empty dict)."""
    buckets: dict[str, list[dict]] = {}
    for c in calls:
        g = c.get("gov")
        if not g:
            continue
        vec = (c.get("ego") or {}).get("command", c.get("command_fed"))
        buckets.setdefault(command_name(vec) if vec is not None else "UNKNOWN", []).append(g)
    if not buckets:
        return {}
    buckets["ALL"] = [g for k, v in list(buckets.items()) for g in v]
    out = {}
    for name in [n for n in NAMES if n in buckets] + [n for n in buckets if n not in NAMES and n != "ALL"] + ["ALL"]:
        recs = buckets[name]
        act = sum(bool(r["active"]) for r in recs)
        mat = sum(bool(r["material"]) for r in recs)
        out[name] = {"calls": len(recs), "cap_active_calls": act, "cap_material_calls": mat,
                     "cap_active_share": round(act / len(recs), 4), "cap_material_share": round(mat / len(recs), 4),
                     "max_shift_m": max(r["max_shift_m"] for r in recs)}
    return out


def split_file(path: str | Path) -> dict:
    return split_by_command(json.loads(Path(path).read_text())["calls"])


def main(argv: list[str]) -> int:
    only_json = "--json" in argv
    paths = [a for a in argv if a != "--json"]
    if not paths:
        print(__doc__)
        return 2
    res = {}
    for p in paths:
        res[p] = split_file(p)
        if not only_json:
            print(p)
            for name, r in res[p].items():
                print(f"  {name:8s} calls {r['calls']:4d}  active {r['cap_active_calls']:4d} ({r['cap_active_share']:.3f})  "
                      f"material {r['cap_material_calls']:4d} ({r['cap_material_share']:.3f})  max shift {r['max_shift_m']} m")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
