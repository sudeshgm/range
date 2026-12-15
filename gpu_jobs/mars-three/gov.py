"""R2.3 curvature governor (GOV=1, round1.py): clips a planner's own plan, using nothing but the plan itself.

For a plan of N poses (x forward, y left, heading left+, in the call's ego frame; the ego is pose 0 = (0, 0, 0), at
heading 0) let S_k be the cumulative arc length of the plan's own segments up to pose k (S_k = sum of |pose_j - pose_j-1|,
j <= k). Each pose's heading change is clipped so that

    |heading_k - heading_0| <= KMAX x S_k          (KMAX deg per metre, default 1.5, GOV_KMAX_DEG_PER_M)

Then x and y are re-integrated from the plan's OWN segment lengths l_k: segment k keeps its original chord direction
turned by the change the clip made to its mean heading,

    theta'_k = chord_k + ((h'_k-1 + h'_k) / 2 - (h_k-1 + h_k) / 2),      x'_k = x'_k-1 + l_k cos theta'_k, y' likewise,

so a plan that nothing clips is returned unchanged (the same tensor object, bit for bit), poses before the first clipped
pose are unchanged, and path length is preserved. (A plain "mean heading" integration would also move unclipped poses:
hydra's own chords differ from its mean headings by up to about 0.5 deg per segment.)

No route, goal, centreline, map or camera information enters here: it is a function of the model's plan alone. It does
not invent steer, throttle or brake; infer.py / tracking.py still turn the (governed) plan into controls as before.
Derived-tangent plans (clapad, derived=True): a planner that outputs only x, y gets its heading from plan.derive_heading,
i.e. heading_k IS the direction of segment k (the chord). The mean-heading correction above would then move a clipped
segment by only half of the clip and leave the plan's own headings out of step with its path. For those plans the cap is
applied to the chord directly: a clipped segment takes the clipped heading as its direction, an unclipped one keeps its own
chord, lengths are kept, and the output heading of each pose is again the direction of its segment. Same cap, same record,
same "unclipped -> the same tensor" rule. hydra_mdp (a model heading) never takes this path.
Caveat: KMAX = 1.5 deg/m is 1.9x the largest Hellas road curvature (0.81 deg/m); how it generalises to a tighter road
is unknown.
"""

from __future__ import annotations

import math

import torch

KMAX_DEFAULT_DEG_PER_M = 1.5
MIN_ARC_M = 0.5          # curvature statistics only use poses at least this far along the plan (S_k)
WINDOW_S = 0.5           # peak curvature is also reported over windows of this length of plan time
MATERIAL_SHIFT_M = 0.05  # "material": the governed plan moved some pose by at least this much


def segments(poses: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    """(segment lengths l_k, chord directions, cumulative arc S_k) of the plan's own path from the ego at (0, 0).
    A zero-length segment keeps the previous chord direction."""
    lens, chords, cum = [], [], []
    px = py = 0.0
    prev = 0.0
    total = 0.0
    for x, y, _h in poses:
        dx, dy = x - px, y - py
        n = math.hypot(dx, dy)
        chord = math.atan2(dy, dx) if n > 1e-9 else prev
        lens.append(n)
        chords.append(chord)
        total += n
        cum.append(total)
        px, py, prev = x, y, chord
    return lens, chords, cum


def raw_stats(poses: list[list[float]], dt: float) -> dict:
    """Plan curvature in deg/m before any clip: max_k |h_k| / S_k over poses with S_k >= MIN_ARC_M ("cum", the quantity
    the cap limits), and the largest |heading change| / arc length over WINDOW_S windows of plan time ("window")."""
    _lens, _chords, cum = segments(poses)
    heads = [0.0] + [p[2] for p in poses]
    arcs = [0.0] + cum
    cum_k = [abs(heads[k + 1]) / arcs[k + 1] for k in range(len(poses)) if arcs[k + 1] >= MIN_ARC_M]
    w = max(1, int(round(WINDOW_S / dt)))
    win_k = [abs(heads[k + w] - heads[k]) / (arcs[k + w] - arcs[k]) for k in range(len(heads) - w)
             if arcs[k + w] - arcs[k] >= MIN_ARC_M / 2]
    return {"max_raw_kappa_cum_deg_per_m": round(math.degrees(max(cum_k)), 4) if cum_k else None,
            "max_raw_kappa_window_deg_per_m": round(math.degrees(max(win_k)), 4) if win_k else None}


def govern_poses(poses: list[list[float]], kmax_deg_per_m: float,
                 derived: bool = False) -> tuple[list[list[float]], dict]:
    """Clip one plan (list of [x, y, heading]); returns (new poses, record). Unclipped plan -> the input poses back.
    derived=True: the headings are the plan's own segment directions (derived tangent); see the module docstring."""
    kmax = math.radians(kmax_deg_per_m)
    lens, chords, cum = segments(poses)
    heads = [0.0] + [p[2] for p in poses]
    new_heads = [0.0] + [max(-kmax * cum[k], min(kmax * cum[k], poses[k][2])) for k in range(len(poses))]
    clipped = [k for k in range(len(poses)) if new_heads[k + 1] != heads[k + 1]]
    rec = {"active": bool(clipped), "n_clipped": len(clipped), "n_poses": len(poses),
           "max_clip_deg": round(math.degrees(max((abs(new_heads[k + 1] - heads[k + 1]) for k in clipped),
                                                  default=0.0)), 4)}
    if not clipped:
        return poses, {**rec, "max_shift_m": 0.0, "material": False}
    # poses before the first clipped one are the input, bit for bit; re-integrate from the last of them
    first = clipped[0]
    out = [list(p) for p in poses[:first]]
    x, y = (poses[first - 1][0], poses[first - 1][1]) if first else (0.0, 0.0)
    for k in range(first, len(poses)):
        if derived:  # heading = segment direction: a clipped pose takes the clipped heading, the others keep their chord
            th = new_heads[k + 1] if new_heads[k + 1] != heads[k + 1] else chords[k]
        else:
            mid_old = 0.5 * (heads[k] + heads[k + 1])
            mid_new = 0.5 * (new_heads[k] + new_heads[k + 1])
            th = chords[k] + (mid_new - mid_old)
        x, y = x + lens[k] * math.cos(th), y + lens[k] * math.sin(th)
        out.append([x, y, new_heads[k + 1]])
    shift = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(out, poses))
    return out, {**rec, "max_shift_m": round(shift, 4), "material": shift >= MATERIAL_SHIFT_M}


def govern(trajectory: torch.Tensor, dt: float, kmax_deg_per_m: float = KMAX_DEFAULT_DEG_PER_M,
           derived: bool = False) -> tuple[torch.Tensor, dict]:
    """trajectory (1, N, 3) -> (governed trajectory, per-call record). Same tensor object when nothing is clipped.
    derived=True (clapad): the headings are derived tangents; the record then carries heading_mode "derived_tangent"."""
    poses = trajectory[0].double().tolist()
    new, rec = govern_poses(poses, kmax_deg_per_m, derived)
    rec = {"kmax_deg_per_m": kmax_deg_per_m, **raw_stats(poses, dt), **rec,
           **({"heading_mode": "derived_tangent"} if derived else {})}
    if not rec["active"]:
        return trajectory, rec
    rec["raw_plan"] = [[round(v, 4) for v in p] for p in poses]
    return torch.tensor([new], dtype=trajectory.dtype, device=trajectory.device), rec


class Governor:
    """Wraps infer.run_mars's call_planner(history, ego) -> (trajectory, plan_dt, extra, provenance).

    Optional stop rule (GOV_STOP_SHARE, round1.py): once at least min_calls calls have been made, stop_reason becomes
    "gov_cap_share" when more than stop_share of the calls so far had a MATERIAL cap (the governed plan moved a pose by
    >= MATERIAL_SHIFT_M; a sub-5 cm trim of heading noise is not "the cap fighting the model"). infer.run_mars ends the
    lap there. Counting only: the plan is never touched by it.
    """

    def __init__(self, call, kmax_deg_per_m: float = KMAX_DEFAULT_DEG_PER_M, stop_share: float = 0.0,
                 min_calls: int = 100, derived: bool = False) -> None:
        self.call, self.kmax, self.derived = call, kmax_deg_per_m, derived
        self.stop_share, self.min_calls = stop_share, min_calls
        self.n = self.n_active = self.n_material = 0
        self.stop_reason: str | None = None

    def __call__(self, history, ego: dict):
        trajectory, dt, extra, prov = self.call(history, ego)
        governed, rec = govern(trajectory, dt, self.kmax, self.derived)
        self.n += 1
        self.n_active += rec["active"]
        self.n_material += rec["material"]
        if self.stop_share > 0 and self.n >= self.min_calls and self.n_material > self.stop_share * self.n:
            self.stop_reason = "gov_cap_share"
            rec = {**rec, "stop": f"material cap on {self.n_material}/{self.n} calls > {self.stop_share:g}"}
        return governed, dt, {**extra, "gov": rec}, prov
