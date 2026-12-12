"""R1.1 ego-status counterfactual wrapper (EGO_CF=pick, a method) and the A8 speed x acceleration sweep (EGO_CF=sweep,
a diagnostic). round1.py has the switches; infer.run_mars wraps its planner call with EgoCF when one is set.

At a replan the wrapped planner is called on the SAME history frames and the SAME turn command, with only the ego
status changed:
  pick   velocity {actual, (2, 0), (4, 0), (6, 0)} m/s, acceleration (0, 0) for all four. For each plan the first 2 s
         are read at 0.5, 1.0, 1.5, 2.0 s (plan.pose_at, linear between the model's own poses). A plan is "forward"
         when x never drops by more than FWD_STEP_TOL_M between those times (from x = 0 at t = 0) and x(2 s) >=
         FWD_MIN_M. Stability = the mean distance of a plan's 2 s prefix to the other three prefixes. The forward plan
         with the lowest stability value drives (ties: the earlier one in the order above); with no forward plan the
         actual-speed plan drives (flag no_forward_candidate). The chosen plan is one of the model's own outputs,
         unmodified.
  sweep  velocity {actual, 2, 4, 6} x acceleration {measured, 0}: 8 calls, all logged; the rover always drives the
         (actual, measured) plan, which is the unmodified call, so the lap is the SETUP=v3 baseline lap.
         EGO_CF_CALLS=N sweeps only the first N model calls (later calls are single, unmodified calls).
The counterfactual speeds are the rover's own ego-status channel at other values: no route, target, goal or road
information is used. The history poses (sgdrive reads them) stay the real ones. Every candidate is logged in the
call's "ego_cf" record: inputs fed, its 8 poses at 0.5 s, the 2 s prefix, forward flag, stability, the adapter extras.
"""

from __future__ import annotations

import copy
import math

from plan import pose_at

CF_SPEEDS = (None, 2.0, 4.0, 6.0)   # None = the actual ego velocity
PREFIX_T = (0.5, 1.0, 1.5, 2.0)     # s: the "first 2 s" of a plan
PLAN_T = tuple(0.5 * k for k in range(1, 9))  # logged poses (0.5 .. 4 s)
FWD_STEP_TOL_M = 0.05
FWD_MIN_M = 0.5


def cf_ego(ego: dict, speed: float | None, acc_zero: bool) -> dict:
    """A copy of the ego status with velocity (speed, 0) (None = unchanged) and acceleration (0, 0) when acc_zero."""
    e = copy.deepcopy(ego)
    if speed is not None:
        e["velocity"] = [float(speed), 0.0]
    if acc_zero:
        e["acceleration"] = [0.0, 0.0]
    return e


def prefix(trajectory, dt: float) -> list[list[float]]:
    return [pose_at(trajectory, t, dt)[:2] for t in PREFIX_T]


def is_forward(pre: list[list[float]]) -> bool:
    xs = [0.0] + [p[0] for p in pre]
    return all(b - a >= -FWD_STEP_TOL_M for a, b in zip(xs, xs[1:])) and xs[-1] >= FWD_MIN_M


def stability(prefixes: list[list[list[float]]]) -> list[float | None]:
    """Mean over the other candidates of the mean pointwise distance between 2 s prefixes (lower = more stable)."""
    out: list[float | None] = []
    n = len(prefixes)
    for i in range(n):
        if n < 2:
            out.append(None)
            continue
        d = [sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(prefixes[i], prefixes[j])) / len(PREFIX_T)
             for j in range(n) if j != i]
        out.append(sum(d) / len(d))
    return out


def choose(forward: list[bool], stab: list[float | None]) -> tuple[int, str]:
    idx = [i for i, f in enumerate(forward) if f]
    if not idx:
        return 0, "no_forward_candidate"
    best = min(idx, key=lambda i: (stab[i] if stab[i] is not None else 0.0, i))
    return best, "most_stable_forward"


def _plain(extra: dict) -> dict:
    return {k: v for k, v in extra.items() if isinstance(v, (int, float, str, bool)) or v is None}


class EgoCF:
    """Wraps infer.run_mars's call_planner(history, ego) -> (trajectory, plan_dt, extra, provenance)."""

    def __init__(self, call, mode: str, max_calls: int = 0) -> None:
        if mode not in ("pick", "sweep"):
            raise ValueError(mode)
        self.call, self.mode, self.max_calls = call, mode, max_calls
        self.calls = 0
        self.forwards = 0

    def __call__(self, history, ego: dict):
        index = self.calls
        self.calls += 1
        if self.mode == "sweep" and self.max_calls and index >= self.max_calls:
            self.forwards += 1
            trajectory, dt, extra, prov = self.call(history, ego)
            return trajectory, dt, {**extra, "ego_cf": {"mode": "sweep", "swept": False}}, prov
        if self.mode == "pick":
            grid = [(s, True) for s in CF_SPEEDS]
        else:
            grid = [(s, a) for a in (False, True) for s in CF_SPEEDS]  # (actual, measured) first = the unmodified call
        results, cands = [], []
        for speed, acc_zero in grid:
            fed = cf_ego(ego, speed, acc_zero)
            res = self.call(history, fed)
            self.forwards += 1
            results.append(res)
            trajectory, dt = res[0], res[1]
            pre = prefix(trajectory, dt)
            cands.append({"speed_fed": "actual" if speed is None else speed,
                          "acc_fed": 0.0 if acc_zero else "measured",
                          "velocity": [round(v, 4) for v in fed["velocity"]],
                          "acceleration": [round(v, 4) for v in fed["acceleration"]],
                          "plan_0p5s": [[round(v, 4) for v in pose_at(trajectory, t, dt)] for t in PLAN_T],
                          "prefix_x": [round(p[0], 4) for p in pre], "prefix_y": [round(p[1], 4) for p in pre],
                          "forward": is_forward(pre), "extra": _plain(res[2]), "_pre": pre})
        stab = stability([c.pop("_pre") for c in cands])
        for c, s in zip(cands, stab):
            c["stability_m"] = None if s is None else round(s, 4)
        if self.mode == "pick":
            chosen, reason = choose([c["forward"] for c in cands], stab)
        else:
            chosen, reason = 0, "sweep: the unmodified (actual speed, measured acceleration) plan drives"
        trajectory, dt, extra, prov = results[chosen]
        rec = {"mode": self.mode, "swept": True, "chosen": chosen, "reason": reason, "candidates": cands,
               "n_forward": sum(c["forward"] for c in cands)}
        return trajectory, dt, {**extra, "ego_cf": rec}, prov
