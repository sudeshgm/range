"""Round 1 test-time arms (Idea Creator's range_iter/ROUNDS.md, approved by Sudesh 2026-12-12): opt-in switches only.

Nothing here runs unless its switch is set; with every switch unset, output names, files and numbers are exactly those
of SETUP=v1 / v2 / v3 (checked bit for bit). Each arm needs SETUP=v3 and MODE=mars, and only one arm runs per lap.

  EGO_CF=pick   R1.1 METHOD. Ego-status counterfactual wrapper (ego_cf.py): at every replan the planner is called 4
                times on the same cameras and command, with ego speed {actual, 2, 4, 6} m/s and acceleration 0; the
                plan whose first 2 s go forward and that is the most stable across the 4 inputs drives. sgdrive, ltf,
                hydra_mdp. Output tag "_egocf". (EGO_CF=1 is the same as pick.)
  EGO_CF=sweep  R1.1 / A8 DIAGNOSTIC. At every replan (or the first EGO_CF_CALLS) the planner is called for speed
                {actual, 2, 4, 6} x acceleration {measured, 0} (8 calls); every plan is logged, none is chosen: the
                rover drives the unmodified (actual, measured) plan, so the lap itself is the v3 baseline lap.
                Output tag "_a8sweep_diag" (+ "_n<N>" for EGO_CF_CALLS=N).
  TOAD=1        R1.2 METHOD. TOAD (valeoai/TOAD, Apache-2.0) test-time CEM refinement of the planner's own top-64
                candidates with the DrivoR scorer (toad_refiner.py). hydra_mdp, gtrs_dense. Output tag "_toad".
  ORACLE_EDGES=1  R1.3 DIAGNOSTIC ONLY (privileged): the sim's true road edge lines are drawn onto every rendered
                camera frame (oracle_edges.py). hydra_mdp, Hellas. Output tag "_oracleedges_diag"; the result JSON
                says diagnostic: true and privileged_input. Never a deployable result.

  GOV=1         R2.3 METHOD (Idea Creator's Round 2). Plan curvature governor (gov.py): every plan's heading change is
                clipped to GOV_KMAX_DEG_PER_M (default 1.5) deg per metre of the plan's own arc length and x, y are
                re-integrated from the plan's own segment lengths; the cap activity is logged per call. It uses the
                plan alone (no route, goal or centreline). hydra_mdp, clapad. Output tag "_gov" ("_gov_k<K>" for another cap).

  GOV_STOP_SHARE=0.15  (with GOV=1) end the lap ("gov_cap_share") once at least GOV_STOP_MIN_CALLS (default 100) calls are in
                and the cap was MATERIAL (moved a plan pose >= 5 cm) on more than that share of them. Tag adds "_ks15".

  MIRROR_AVG=1  R3.1 METHOD (not an arm: it stacks with GOV=1, or runs alone). Mirror-average test-time augmentation
                (mirror_avg.py): every model call is run twice, on the scene and on its left-right mirror image (cameras
                flipped, cam_l0 / cam_r0 swapped, LEFT / RIGHT command swapped, lateral ego components negated), and
                the two plans (the second mirrored back) are averaged; GOV=1 then caps the average. Cameras + ego status
                + turn command only. hydra_mdp. Output tag "_mavg" before the arm's ("_mavg_gov_ks15").

Lap stop switches (any arm or none, MODE=mars; they only end a lap earlier and add an output suffix, see lap_policy.py):
  STOP_AT_S=400      end the lap ("stop_at_s") at the first row whose route arc length s is >= 400 m. Tag "_s400".
  STOP_GATE=100:3    at the first row with s >= 100 m end the lap ("gate_lat") if |lateral offset| > 3 m. Tag "_gate100x3".

Model inputs stay cameras + ego status + the turn command (R1.3 adds drawn road geometry to the cameras, which is why
it is labelled a diagnostic). Nothing here computes steer, throttle or brake: every arm only changes which model plan
is tracked (R1.1, R1.2) or what the cameras show (R1.3); infer.py / tracking.py turn the plan into controls as before.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

EGO_CF_ROVERS = ("sgdrive", "ltf", "hydra_mdp")
TOAD_ROVERS = ("hydra_mdp", "gtrs_dense")
ORACLE_ROVERS = ("hydra_mdp",)
GOV_ROVERS = ("hydra_mdp", "clapad")
GOV_DERIVED_ROVERS = ("clapad",)  # plan heading = derived tangent (plan.derive_heading): gov.py clips the chords directly
MIRROR_ROVERS = ("hydra_mdp",)
GOV_KMAX_DEFAULT = 1.5  # deg per metre of plan arc length (gov.KMAX_DEFAULT_DEG_PER_M)
ORACLE_EDGE_W_DEFAULT = 0.25  # m, drawn line width (the painted line is 0.16 m, colour #e6e0d6)


@dataclass(frozen=True)
class Arm:
    name: str            # "", "egocf", "a8sweep", "toad", "oracle_edges", "gov"
    suffix: str          # appended to the output tag ("" = no arm)
    diagnostic: bool
    label: str
    params: dict


NONE = Arm("", "", False, "", {})


def _raw(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def _tag(v: float) -> str:
    return f"{v:g}".replace(".", "p")


def ego_cf_calls() -> int:
    raw = os.environ.get("EGO_CF_CALLS", "").strip()
    if not raw:
        return 0
    try:
        n = int(raw)
    except ValueError:
        raise SystemExit(f"EGO_CF_CALLS={raw!r}: a whole number of model calls (0 or unset = every call)") from None
    if n < 0:
        raise SystemExit(f"EGO_CF_CALLS={n}: must be >= 0")
    return n


def oracle_edge_w() -> float:
    raw = os.environ.get("ORACLE_EDGE_W", "").strip()
    if not raw:
        return ORACLE_EDGE_W_DEFAULT
    try:
        w = float(raw)
    except ValueError:
        raise SystemExit(f"ORACLE_EDGE_W={raw!r}: metres") from None
    if not 0.05 <= w <= 1.0:
        raise SystemExit(f"ORACLE_EDGE_W={w:g}: must be 0.05..1.0 m")
    return w


def gov_kmax() -> float:
    raw = os.environ.get("GOV_KMAX_DEG_PER_M", "").strip()
    if not raw:
        return GOV_KMAX_DEFAULT
    try:
        k = float(raw)
    except ValueError:
        raise SystemExit(f"GOV_KMAX_DEG_PER_M={raw!r}: degrees per metre") from None
    if not 0.1 <= k <= 10.0:
        raise SystemExit(f"GOV_KMAX_DEG_PER_M={k:g}: must be 0.1..10")
    return k


def gov_stop() -> tuple[float, int]:
    """(share, min calls) of the optional GOV_STOP_SHARE stop rule; (0, 100) = off."""
    raw, raw_n = os.environ.get("GOV_STOP_SHARE", "").strip(), os.environ.get("GOV_STOP_MIN_CALLS", "").strip()
    try:
        share = float(raw) if raw else 0.0
        n = int(raw_n) if raw_n else 100
    except ValueError:
        raise SystemExit(f"GOV_STOP_SHARE={raw!r} / GOV_STOP_MIN_CALLS={raw_n!r}: a fraction and a whole number") from None
    if not 0.0 <= share < 1.0 or n < 1:
        raise SystemExit(f"GOV_STOP_SHARE={share:g} must be in [0, 1) (0 = off); GOV_STOP_MIN_CALLS={n} must be >= 1")
    return share, n


def mirror_avg() -> bool:
    """R3.1 MIRROR_AVG=1 (unset / 0 = off). Stacks with GOV=1; refused with any other arm (see check)."""
    raw = _raw("MIRROR_AVG")
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise SystemExit(f"MIRROR_AVG={raw!r}: use 1")
    return True


def arm() -> Arm:
    """The Round-1 arm the environment asks for (NONE when every switch is unset / "0")."""
    picked = []
    ego = _raw("EGO_CF")
    if ego not in ("", "0"):
        if ego in ("1", "pick"):
            picked.append(Arm("egocf", "_egocf", False, "R1.1 ego-status counterfactual wrapper (method)",
                              {"ego_cf": "pick"}))
        elif ego == "sweep":
            n = ego_cf_calls()
            picked.append(Arm("a8sweep", "_a8sweep_diag" + (f"_n{n}" if n else ""), True,
                              "R1.1 / A8 ego speed x acceleration sweep (diagnostic; the lap drives the unmodified plan)",
                              {"ego_cf": "sweep", "ego_cf_calls": n or "all"}))
        else:
            raise SystemExit(f"EGO_CF={ego!r}: use pick (or 1) or sweep")
    elif os.environ.get("EGO_CF_CALLS", "").strip():
        raise SystemExit("EGO_CF_CALLS is only for EGO_CF=sweep")
    toad = _raw("TOAD")
    if toad not in ("", "0"):
        if toad != "1":
            raise SystemExit(f"TOAD={toad!r}: use 1")
        picked.append(Arm("toad", "_toad", False, "R1.2 TOAD CEM refinement with the DrivoR scorer (method)",
                          {"toad": 1}))
    oracle = _raw("ORACLE_EDGES")
    if oracle not in ("", "0"):
        if oracle != "1":
            raise SystemExit(f"ORACLE_EDGES={oracle!r}: use 1")
        w = oracle_edge_w()
        sfx = "_oracleedges_diag" + ("" if w == ORACLE_EDGE_W_DEFAULT else f"_w{_tag(w)}")
        picked.append(Arm("oracle_edges", sfx, True,
                          "R1.3 oracle edge-line overlay (DIAGNOSTIC ONLY: privileged road geometry drawn on the cameras)",
                          {"oracle_edges": 1, "oracle_edge_w_m": w}))
    elif os.environ.get("ORACLE_EDGE_W", "").strip():
        raise SystemExit("ORACLE_EDGE_W is only for ORACLE_EDGES=1")
    gov = _raw("GOV")
    if gov not in ("", "0"):
        if gov != "1":
            raise SystemExit(f"GOV={gov!r}: use 1")
        k = gov_kmax()
        share, min_calls = gov_stop()
        params = {"gov": 1, "gov_kmax_deg_per_m": k}
        if share > 0:
            params.update({"gov_stop_share": share, "gov_stop_min_calls": min_calls})
        picked.append(Arm("gov", "_gov" + ("" if k == GOV_KMAX_DEFAULT else f"_k{_tag(k)}") +
                          (f"_ks{_tag(share * 100)}" if share > 0 else ""), False,
                          "R2.3 plan curvature governor (method; clips the model's own plan, no route information)",
                          params))
    elif any(os.environ.get(n, "").strip() for n in ("GOV_KMAX_DEG_PER_M", "GOV_STOP_SHARE", "GOV_STOP_MIN_CALLS")):
        raise SystemExit("GOV_KMAX_DEG_PER_M / GOV_STOP_SHARE / GOV_STOP_MIN_CALLS are only for GOV=1")
    if len(picked) > 1:
        raise SystemExit("EGO_CF, TOAD, ORACLE_EDGES and GOV are separate arms: set one per lap")
    return picked[0] if picked else NONE


def suffix() -> str:
    """Output-tag suffix: the arm's, then the lap-stop switches' (lap_policy.stop_suffix: "_s400", "_gate100x3")."""
    import lap_policy

    return ("_mavg" if mirror_avg() else "") + arm().suffix + lap_policy.stop_suffix()


def check(rover: str, mode: str = "mars") -> Arm:
    """Refuse an arm outside its scope (SETUP=v3, MODE=mars, its rovers, R1.3 Hellas only). Returns the arm."""
    a = arm()
    import lap_policy

    if lap_policy.stop_suffix() and mode != "mars":
        raise SystemExit(f"STOP_AT_S / STOP_GATE end a MODE=mars lap early (got MODE={mode})")
    if mirror_avg():
        import setup_v2 as _setup_v2

        if mode != "mars":
            raise SystemExit(f"MIRROR_AVG=1 is for MODE=mars only (got MODE={mode})")
        if not _setup_v2.is_v3():
            raise SystemExit("MIRROR_AVG=1 runs on SETUP=v3 only")
        if rover not in MIRROR_ROVERS:
            raise SystemExit(f"MIRROR_AVG=1: ROVER={rover} is not one of {', '.join(MIRROR_ROVERS)}")
        if a.name not in ("", "gov"):
            raise SystemExit(f"MIRROR_AVG=1 stacks with GOV=1 only (got the {a.name} arm)")
    if not a.name:
        return a
    import route
    import setup_v2

    if mode != "mars":
        raise SystemExit(f"{a.name}: Round-1 arms are for MODE=mars only (got MODE={mode})")
    if not setup_v2.is_v3():
        raise SystemExit(f"{a.name}: Round-1 arms run on SETUP=v3 only")
    allowed = {"egocf": EGO_CF_ROVERS, "a8sweep": EGO_CF_ROVERS, "toad": TOAD_ROVERS,
               "oracle_edges": ORACLE_ROVERS, "gov": GOV_ROVERS}[a.name]
    if rover not in allowed:
        raise SystemExit(f"{a.name}: ROVER={rover} is not one of {', '.join(allowed)}")
    if a.name == "oracle_edges" and route.world_id() != "hellas":
        raise SystemExit("ORACLE_EDGES=1 draws the Hellas edge lines only (RANGE_WORLD must be hellas)")
    return a


def result_fields(a: Arm) -> dict:
    """Keys added to mars_<tag>.json and the manifest entry when an arm is on (none otherwise)."""
    if not a.name:
        return {}
    out = {"round1_arm": a.name, "round1_label": a.label, "diagnostic": a.diagnostic, "round1_params": dict(a.params)}
    if a.name == "oracle_edges":
        out["privileged_input"] = ("oracle road edge lines from the sim's centreline geometry drawn on every camera "
                                   "frame; diagnostic only, not comparable with fair runs")
    if a.name == "a8sweep":
        out["privileged_input"] = None
        out["diagnostic_note"] = ("the counterfactual plans are logged only; the rover drives the unmodified plan, so "
                                  "progress equals the SETUP=v3 baseline lap")
    return out


def summary(a: Arm, calls: list) -> dict:
    """Per-lap summary of the arm's per-call records (calls[i]["ego_cf"] / ["toad"])."""
    if a.name in ("egocf", "a8sweep"):
        recs = [c["ego_cf"] for c in calls if c.get("ego_cf")]
        swept = [r for r in recs if r.get("swept")]
        out = {"calls": len(calls), "swept_calls": len(swept),
               "planner_forwards": sum(len(r["candidates"]) for r in swept) + len(recs) - len(swept)}
        if not swept:
            return out
        keys = [f"v={c['speed_fed']},a={c['acc_fed']}" for c in swept[0]["candidates"]]
        out["forward_share"] = {k: round(sum(r["candidates"][i]["forward"] for r in swept) / len(swept), 4)
                                for i, k in enumerate(keys)}
        if a.name == "egocf":
            chosen: dict = {}
            for r in swept:
                k = keys[r["chosen"]]
                chosen[k] = chosen.get(k, 0) + 1
            out["chosen_counts"] = chosen
            out["no_forward_calls"] = sum(r["reason"] == "no_forward_candidate" for r in swept)
        return out
    if a.name == "toad":
        recs = [c["toad"] for c in calls if c.get("toad")]
        used = [r for r in recs if r["use_cem"]]
        return {"calls": len(calls), "toad_used": len(used),
                "toad_used_share": round(len(used) / len(recs), 4) if recs else None,
                "mean_cem_shift_m_when_used": round(sum(r["cem_shift_m"]["mean"] for r in used) / len(used), 4)
                if used else None}
    if a.name == "oracle_edges":
        return {"calls": len(calls)}
    if a.name == "gov":
        recs = [c["gov"] for c in calls if c.get("gov")]
        act = [r for r in recs if r["active"]]
        mat = [r for r in recs if r["material"]]
        peaks = sorted(r["max_raw_kappa_cum_deg_per_m"] for r in recs if r["max_raw_kappa_cum_deg_per_m"] is not None)
        return {"calls": len(calls), "kmax_deg_per_m": a.params["gov_kmax_deg_per_m"],
                "cap_active_calls": len(act), "cap_active_share": round(len(act) / len(recs), 4) if recs else None,
                "cap_material_calls": len(mat),
                "cap_material_share": round(len(mat) / len(recs), 4) if recs else None,
                "mean_poses_clipped_when_active": round(sum(r["n_clipped"] for r in act) / len(act), 2) if act else None,
                "max_shift_m": max((r["max_shift_m"] for r in recs), default=0.0),
                "raw_kappa_cum_deg_per_m_p50_p95_max": [peaks[len(peaks) // 2], peaks[min(len(peaks) - 1, int(0.95 * len(peaks)))],
                                                        peaks[-1]] if peaks else None}
    return {}
