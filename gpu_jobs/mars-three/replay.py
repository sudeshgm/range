#!/usr/bin/env python3
"""CPU replay of a logged Mars lap (no model forward, no GPU).

Feeds the raw plans that a real lap logged in out/mars_<rover>.json back through the closed loop, and compares the
result with that lap's logged commands (out/trace.json rows) and per-row poses.

Two checks:
  closed  - the loop runs on its own: each model call returns the logged raw_plan of that call. The logged plans are
            rounded to 4 decimals, so tiny differences against the GPU run are expected and are reported, not hidden.
  forced  - the rover is driven with the LOGGED commands (so its state follows the GPU run), and at every row the
            command the loop would compute from the logged plan is compared with the logged command.

  python3 gpu_jobs/mars-three/replay.py --rover djepa --log out/mars_djepa.json --trace out/trace.json [--json]

The replay planner and dummy renderer are test stand-ins: they never produce a command themselves.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))


class DummyRenderer:
    """Blank frames; the replay planner never looks at them."""
    device = "cpu"
    look = "replay"

    def render(self, car, cam):  # noqa: ARG002
        return np.zeros((cam.height, cam.width, 3), np.uint8)

    def scan_lidar(self, car):  # noqa: ARG002
        return np.zeros((0, 3), np.float32)


class ReplayExhausted(RuntimeError):
    pass


class ReplayPlanner:
    """Returns the logged raw plan of call i on the i-th call (and the logged per-call extras)."""
    info = {"plan_source": "replay of logged raw_plan"}
    _STANDARD = {"call", "step", "t", "pose", "v", "ego", "raw_plan", "world_plan", "rows", "frames", "provenance"}

    def __init__(self, calls: list[dict]) -> None:
        self.calls = calls
        self.i = 0

    def forward(self, frames, ego):  # noqa: ARG002
        if self.i >= len(self.calls):
            raise ReplayExhausted(f"loop asked for call {self.i}, the log has {len(self.calls)}")
        call = self.calls[self.i]
        self.i += 1
        extra = {k: v for k, v in call.items() if k not in self._STANDARD}
        return torch.tensor([call["raw_plan"]], dtype=torch.float32), extra


class AdapterReplayPlanner:
    """The new adapter path with the model forward replaced by the log: the rover's real adapter class from
    registry.py runs prepare_preprocess() and preprocess() on the replay frames, forward() returns the logged raw plan
    (provenance.raw.values when the log has them, else the 4-decimal raw_plan) and the logged extras, and step() applies
    to_plan() and writes a provenance record, exactly as in a GPU lap. No weights are loaded."""

    def __init__(self, rover: str, calls: list[dict], cache: Path) -> None:
        from adapters.base import make_adapter

        self.calls = calls
        self.i = 0
        self.adapter = make_adapter(rover, cache)
        self.adapter.prepare_preprocess()
        self.adapter.forward = self._logged_forward
        self.info = {"plan_source": f"replay of logged plans through {type(self.adapter).__name__}"}

    def _logged_forward(self, inputs):  # noqa: ARG002
        if self.i >= len(self.calls):
            raise ReplayExhausted(f"loop asked for call {self.i}, the log has {len(self.calls)}")
        call = self.calls[self.i]
        self.i += 1
        extra = {k: v for k, v in call.items() if k not in ReplayPlanner._STANDARD}
        prov = call.get("provenance")
        values = prov["raw"]["values"] if prov else [call["raw_plan"]]
        return torch.tensor(values, dtype=torch.float32), extra

    def step(self, frames, ego):
        return self.adapter.step(frames, ego)


def _diff(a, b) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def closed_replay(infer_mod, rover: str, log: dict, rows_logged: list, via: str = "adapter") -> dict:
    """via="adapter": AdapterReplayPlanner (registry -> adapter preprocess / to_plan / provenance, then the loop);
    via="planner": the plain ReplayPlanner stand-in (loop only)."""
    env_old = {k: os.environ.get(k) for k in ("SAME_START", "STEPS", "PLAN_HOLD")}
    os.environ["SAME_START"] = "1" if log.get("same_start") else ""
    # A finish lap (stop_reason other than "steps") is replayed with STEPS=finish; a fixed lap with its row count.
    os.environ["STEPS"] = str(len(log["steps"])) if log["stop_reason"] == "steps" else "finish"
    os.environ["PLAN_HOLD"] = str(int(round(log["plan_hold_rows"] * log["dt"] / 0.5)))
    exhausted = None
    with tempfile.TemporaryDirectory(prefix="mars-replay-") as tmp:
        out = Path(tmp)
        if via == "adapter":
            planner = AdapterReplayPlanner(rover, log["calls"], out / "cache")
        else:
            planner = ReplayPlanner(log["calls"])
        (out / "trace.json").write_text(json.dumps({"world": "hellas", "dt": log["dt"], "cars": {}}))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                infer_mod.run_mars(rover, cache=JOB / "cache", out=out, planner=planner, renderer=DummyRenderer())
        except ReplayExhausted as exc:
            exhausted = str(exc)
        for key, value in env_old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if exhausted:
            return {"exhausted": exhausted}
        trace = json.loads((out / "trace.json").read_text())
        mine = json.loads((out / f"mars_{rover}.json").read_text())
    rows = trace["cars"][rover]
    n = min(len(rows), len(rows_logged))
    exact = sum(1 for a, b in zip(rows, rows_logged) if a == b)
    first = next((k for k in range(n) if rows[k] != rows_logged[k]), None)
    pose_err = [math.hypot(a["after"]["x"] - b["after"]["x"], a["after"]["z"] - b["after"]["z"])
                for a, b in zip(mine["steps"], log["steps"])]
    return {
        "rows": len(rows), "rows_logged": len(rows_logged), "rows_exact": exact, "first_diff_row": first,
        "max_cmd_diff": round(max((_diff(a, b) for a, b in zip(rows, rows_logged)), default=0.0), 6),
        "max_pose_diff_m": round(max(pose_err, default=0.0), 6),
        "final_pose_diff_m": round(pose_err[-1], 6) if pose_err else None,
        "stop_reason": mine["stop_reason"], "stop_reason_logged": log["stop_reason"],
        "progress_m": mine["progress_m"], "progress_m_logged": log["progress_m"],
        "calls": len(mine["calls"]), "calls_logged": len(log["calls"]),
        "world_plan_exact": sum(1 for a, b in zip(mine["calls"], log["calls"]) if a["world_plan"] == b["world_plan"]),
        "ego_exact": sum(1 for a, b in zip(mine["calls"], log["calls"]) if a["ego"] == b["ego"]),
        "_rows": rows, "_steps": mine["steps"], "_calls": mine["calls"],
    }


def forced_replay(infer_mod, rover: str, log: dict, rows_logged: list) -> dict:
    """Drive with the logged commands; at each row recompute the command from the logged plan and compare."""
    import mars_scene as ms

    os.environ["SAME_START"] = "1" if log.get("same_start") else ""
    world = ms.World()
    car = ms.Car.spawn(world, rover)
    track = infer_mod.EgoTrack(car)
    dt = log["dt"]
    hold = log["plan_hold_rows"]
    calls = {c["step"]: c for c in log["calls"]}
    plan = None
    sim_time = 0.0
    cmd_exact = after_exact = anchor_exact = ego_exact = 0
    cmd_diffs, after_diffs, first_cmd, first_after = [], [], None, None
    for k, (step, applied) in enumerate(zip(log["steps"], rows_logged)):
        if k % hold == 0:
            call = calls[k]
            ego = track.status(world, car)
            ego_r = {"command": ego["command"], "velocity": [round(v, 3) for v in ego["velocity"]],
                     "acceleration": [round(v, 3) for v in ego["acceleration"]]}
            ego_exact += ego_r == call["ego"]
            anchor = (car.x, car.z, car.yaw)
            anchor_exact += [round(v, 3) for v in anchor] == call["pose"]
            plan = {"step": k, "trajectory": torch.tensor([call["raw_plan"]], dtype=torch.float32), "anchor": anchor}
        m = k - plan["step"]
        target_world = infer_mod.ego_to_world(plan["anchor"], infer_mod.pose_at(plan["trajectory"], (m + 1) * dt))
        act = infer_mod.plant_action(infer_mod.world_to_ego(car, target_world), world, car, dt)
        same = act["applied"] == applied
        cmd_exact += same
        cmd_diffs.append(_diff(act["applied"], applied))
        if not same and first_cmd is None:
            first_cmd = k
        steer, throttle, brake = applied  # follow the GPU run
        while math.floor(sim_time / dt) <= k:
            before = (car.x, car.z, car.yaw)
            ms.step_car(car, world, steer, throttle, brake, ms.TICK)
            ms.resolve_solids(car, world)
            ms.update_progress(car, world, sim_time)
            track.tick(before, car, ms.TICK)
            sim_time += ms.TICK
        track.end_step(car, dt)
        a = step["after"]
        mine = {"x": round(car.x, 3), "z": round(car.z, 3), "yaw": round(car.yaw, 4), "v": round(car.v, 3),
                "on_road": car.onRoad, "traveled": round(car.traveled, 3),
                "finished": None if car.finished is None else round(car.finished, 3)}
        ok = mine == a
        after_exact += ok
        after_diffs.append(math.hypot(car.x - a["x"], car.z - a["z"]))
        if not ok and first_after is None:
            first_after = k
    n = len(rows_logged)
    return {"rows": n, "cmd_exact": cmd_exact, "first_cmd_diff_row": first_cmd,
            "max_cmd_diff": round(max(cmd_diffs, default=0.0), 6),
            "after_exact": after_exact, "first_after_diff_row": first_after,
            "max_after_diff_m": round(max(after_diffs, default=0.0), 6),
            "call_anchor_exact": anchor_exact, "call_ego_exact": ego_exact, "calls": len(calls)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rover", required=True)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--via", choices=("adapter", "planner"), default="adapter")
    ap.add_argument("--dump", type=Path, help="write the replayed rows / steps / calls here (for old-vs-new diffs)")
    args = ap.parse_args()
    import infer as infer_mod

    log = json.loads(args.log.read_text())
    rows_logged = json.loads(args.trace.read_text())["cars"][args.rover]
    closed = closed_replay(infer_mod, args.rover, log, rows_logged, via=args.via)
    forced = forced_replay(infer_mod, args.rover, log, rows_logged)
    result = {"rover": args.rover, "via": args.via, "closed": {k: v for k, v in closed.items() if not k.startswith("_")},
              "forced": forced}
    if args.dump:
        args.dump.write_text(json.dumps({k[1:]: v for k, v in closed.items() if k.startswith("_")}, sort_keys=True))
    print(json.dumps(result, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
