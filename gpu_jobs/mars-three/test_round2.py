#!/usr/bin/env python3
"""Local CPU tests for the Round-2 opt-in switches: GOV=1 (gov.py + round1.py + infer.py), STOP_AT_S / STOP_GATE
(lap_policy.py), ROUTE_CMD=straight under SETUP=v3, FRAME_EVERY, and the sanity.py ROUTE_CMD fix. Stand-in planners and
blank renders (helpers from test_round1.py); no weights, no GPU.

  PYTHONPATH=/workspace/range-plans/setup-v2/overlay:/workspace/range-plans/r1/pydeps:/workspace/range-adapters-src/pydeps2 \
      /workspace/range-venv/bin/python gpu_jobs/mars-three/test_round2.py [name ...]
Bit-identity of the default outputs against the parent commit is checked with the run_mars harness in JOB.md (Round 2)."""
from __future__ import annotations

import inspect
import json
import math
import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import gov  # noqa: E402
import lap_policy  # noqa: E402
import plan as plan_mod  # noqa: E402
import registry  # noqa: E402
import round1  # noqa: E402
import route  # noqa: E402
from test_mars_finish import env  # noqa: E402
from test_round1 import ARMS_OFF, V3, BlankRenderer, StandIn, lap, refuses  # noqa: E402

OFF2 = dict(GOV=None, GOV_KMAX_DEG_PER_M=None, GOV_STOP_SHARE=None, GOV_STOP_MIN_CALLS=None, STOP_AT_S=None,
            STOP_GATE=None)
HYDRA = registry.get("hydra_mdp").plan  # 40 poses at 0.1 s


def arc_plan(kappa_deg_per_m: float, poses: int = 40, dt: float = 0.1, speed: float = 5.0) -> torch.Tensor:
    """Constant-curvature plan (left+ for kappa > 0): exact arc, headings consistent with the path."""
    k = math.radians(kappa_deg_per_m)
    out = []
    for i in range(1, poses + 1):
        s = speed * dt * i
        if abs(k) < 1e-12:
            out.append([s, 0.0, 0.0])
        else:
            out.append([math.sin(k * s) / k, (1 - math.cos(k * s)) / k, k * s])
    return torch.tensor([out], dtype=torch.float32)


class Curvy(StandIn):
    """hydra_mdp stand-in whose plan curves right at kappa deg/m (constant), at 4 m/s."""

    def __init__(self, kappa: float):
        super().__init__("hydra_mdp")
        self.kappa = kappa

    def step(self, history, ego):
        self.egos.append(json.loads(json.dumps(ego)))
        self.histories.append(history)
        p = self.spec.plan
        return plan_mod.Plan(trajectory=arc_plan(-self.kappa, p.poses, p.dt, 4.0), dt=p.dt), {}, None


def arcs(poses):
    return gov.segments(poses)[2]


# ---------------------------------------------------------------- gov.py

def test_gov_unit():
    # 1) a plan under the cap comes back as the SAME tensor object (bit-identical), the record says inactive
    mild = arc_plan(-1.0)
    out, rec = gov.govern(mild, 0.1, 1.5)
    assert out is mild and rec["active"] is False and rec["n_clipped"] == 0 and rec["max_shift_m"] == 0.0, rec
    assert "raw_plan" not in rec and rec["max_raw_kappa_cum_deg_per_m"] is not None
    # 2) a plan over the cap: every heading respects |h| <= kmax x S_k, path length is kept, poses before the first clip
    #    are untouched, and the record counts what was clipped
    wild = arc_plan(-4.0)
    out, rec = gov.govern(wild, 0.1, 1.5)
    new, old = out[0].double().tolist(), wild[0].double().tolist()
    cum = arcs(new)
    assert rec["active"] and rec["n_clipped"] > 0 and rec["material"], rec
    for k, p in enumerate(new):
        assert abs(p[2]) <= math.radians(1.5) * cum[k] + 1e-6, (k, p, cum[k])
    for a, b in zip(arcs(old), cum):
        assert abs(a - b) < 1e-4, (a, b)  # the plan's own segment lengths are kept (float32 round trip)
    first = next(k for k, (a, b) in enumerate(zip(old, new)) if abs(a[2] - b[2]) > 1e-6)
    assert all(old[k] == new[k] for k in range(first)), "poses before the first clipped pose must be unchanged"
    assert abs(rec["max_raw_kappa_cum_deg_per_m"] - 4.0) < 0.05, rec  # the raw plan IS a 4 deg/m arc
    assert rec["raw_plan"] and len(rec["raw_plan"]) == 40
    # the governed plan turns less to the right than the raw one (y is less negative at the end)
    assert new[-1][1] > old[-1][1] and new[-1][2] > old[-1][2]
    # 3) mirror symmetry: governing the mirrored plan = mirroring the governed plan
    mirror = wild.clone()
    mirror[..., 1] *= -1
    mirror[..., 2] *= -1
    m_out, m_rec = gov.govern(mirror, 0.1, 1.5)
    exp = out.clone()
    exp[..., 1] *= -1
    exp[..., 2] *= -1
    assert torch.allclose(m_out, exp, atol=1e-5) and m_rec["n_clipped"] == rec["n_clipped"]
    # 4) idempotent up to round-off: a governed plan is (practically) not moved again
    again, rec2 = gov.govern(out, 0.1, 1.5)
    assert float((again - out).abs().max()) < 1e-4 and rec2["max_shift_m"] < 1e-3, rec2
    # 5) a plan at rest (all poses ~ the ego) does not blow up, and a larger cap clips less
    rest = torch.zeros(1, 40, 3)
    rest[0, :, 2] = 0.3
    r_out, r_rec = gov.govern(rest, 0.1, 1.5)
    assert torch.isfinite(r_out).all() and r_rec["max_shift_m"] == 0.0 and r_rec["max_raw_kappa_cum_deg_per_m"] is None
    assert gov.govern(wild, 0.1, 3.0)[1]["max_clip_deg"] < rec["max_clip_deg"]
    print("ok gov unit: untouched plan returned as the same tensor; cap respected; lengths kept; mirror-symmetric")


def test_gov_uses_the_plan_only():
    params = list(inspect.signature(gov.govern).parameters)
    assert params == ["trajectory", "dt", "kmax_deg_per_m"], params
    seen = []

    def inner(history, ego):
        seen.append((history, ego))
        return arc_plan(-4.0), 0.1, {"x": 1}, {"p": 1}

    history, ego = ["frames"], {"command": [0, 1, 0, 0]}
    g = gov.Governor(inner, 1.5)
    traj, dt, extra, prov = g(history, ego)
    assert seen[0][0] is history and seen[0][1] is ego and prov == {"p": 1} and extra["x"] == 1 and dt == 0.1
    assert extra["gov"]["active"] and traj.shape == (1, 40, 3)
    src = Path(gov.__file__).read_text()
    for banned in ("route", "world", "centreline", "lateral", "ego[", "hellas"):
        assert banned not in src.replace("Caveat", "").split('"""')[2], banned
    print("ok gov: signature is (trajectory, dt, kmax); the wrapper passes history and ego through untouched")


# ---------------------------------------------------------------- switches, tags, laps

def test_switches_and_tags():
    with env(**V3, **OFF2):
        assert round1.suffix() == "" and round1.arm() is round1.NONE
        assert route.output_tag("hydra_mdp", "auto") == "hydra_mdp_openscene_v3"
    cases = [({"GOV": "1"}, "hydra_mdp_openscene_v3_gov"),
             ({"GOV": "1", "GOV_KMAX_DEG_PER_M": "2.5"}, "hydra_mdp_openscene_v3_gov_k2p5"),
             ({"GOV": "1", "GOV_KMAX_DEG_PER_M": "1.5"}, "hydra_mdp_openscene_v3_gov"),
             ({"STOP_AT_S": "400"}, "hydra_mdp_openscene_v3_s400"),
             ({"STOP_GATE": "100:3"}, "hydra_mdp_openscene_v3_gate100x3"),
             ({"GOV": "1", "STOP_AT_S": "400", "STOP_GATE": "100:3"}, "hydra_mdp_openscene_v3_gov_s400_gate100x3"),
             ({"GOV": "1", "GOV_STOP_SHARE": "0.15"}, "hydra_mdp_openscene_v3_gov_ks15"),
             ({"ROUTE_CMD": "straight", "STOP_AT_S": "400"}, "hydra_mdp_straight_v3_s400"),
             ({"ROUTE_CMD": "straight"}, "hydra_mdp_straight_v3")]
    for extra, want in cases:
        with env(**{**V3, **OFF2, **extra}):
            tag = route.output_tag("hydra_mdp", route.resolve_mode(route.route_cmd_mode(), "hydra_mdp"))
            assert tag == want, (extra, tag)
            round1.check("hydra_mdp")
    with env(**{**V3, **OFF2, "GOV": "1"}):
        a = round1.check("hydra_mdp")
        assert a.name == "gov" and not a.diagnostic and a.params == {"gov": 1, "gov_kmax_deg_per_m": 1.5}
        assert round1.result_fields(a)["round1_arm"] == "gov"
    bad = [({"GOV": "1"}, "ltf"), ({"GOV": "1"}, "sgdrive"), ({"GOV": "2"}, "hydra_mdp"),
           ({"GOV": "1", "SETUP": None}, "hydra_mdp"), ({"GOV": "1", "SETUP": "v2"}, "hydra_mdp"),
           ({"GOV_KMAX_DEG_PER_M": "1.5"}, "hydra_mdp"), ({"GOV_STOP_SHARE": "0.15"}, "hydra_mdp"),
           ({"GOV": "1", "GOV_STOP_SHARE": "1.5"}, "hydra_mdp"), ({"GOV": "1", "GOV_STOP_MIN_CALLS": "0"}, "hydra_mdp"), ({"GOV": "1", "GOV_KMAX_DEG_PER_M": "0"}, "hydra_mdp"),
           ({"GOV": "1", "GOV_KMAX_DEG_PER_M": "x"}, "hydra_mdp"), ({"GOV": "1", "TOAD": "1"}, "hydra_mdp"),
           ({"GOV": "1", "EGO_CF": "pick"}, "hydra_mdp"), ({"GOV": "1", "ORACLE_EDGES": "1"}, "hydra_mdp"),
           ({"STOP_AT_S": "-5"}, "hydra_mdp"), ({"STOP_AT_S": "abc"}, "hydra_mdp"), ({"STOP_GATE": "100"}, "hydra_mdp"),
           ({"STOP_GATE": "100:0"}, "hydra_mdp"), ({"STOP_GATE": "a:b"}, "hydra_mdp")]
    for extra, rover in bad:
        with env(**{**V3, **OFF2, **extra}):
            assert refuses(lambda: (round1.arm(), round1.check(rover), lap_policy.LapPolicy.from_env())), (extra, rover)
    with env(**{**V3, **OFF2, "STOP_AT_S": "400"}):
        assert refuses(lambda: round1.check("hydra_mdp", "single"))
    print("ok switches: tags _gov, _gov_k2p5, _s400, _gate100x3, straight_v3_s400; bad combinations refused")


def test_default_policy_dict_unchanged():
    with env(**{**V3, **OFF2}):
        d = lap_policy.LapPolicy.from_env(crawl=True).as_dict()
        assert set(d) == {"stall_s", "stall_speed_mps", "stall_accel_mps2", "immobile_s", "immobile_m", "boundary_m",
                          "crawl_m", "crawl_s"}, d
    with env(**{**V3, **OFF2, "STOP_AT_S": "400", "STOP_GATE": "100:3"}):
        d = lap_policy.LapPolicy.from_env(crawl=True).as_dict()
        assert d["stop_at_s"] == 400 and d["gate_s"] == 100 and d["gate_lat_m"] == 3
    print("ok lap_policy: default policy dict has no new keys")


def test_stop_switches_monitor():
    class C:
        onRoad, finished, v, traveled, x, z = True, None, 3.0, 0.0, 0.0, 0.0

    def run(policy, rows):
        mon = lap_policy.LapMonitor(policy, 0.5)
        for i, (s, lat) in enumerate(rows):
            c = C()
            c.x = float(i) * 3
            r = mon.update(i, c, {"dist": abs(lat), "lateral": lat, "s": s}, 1.0, False)
            if r:
                return r, i, mon
        return None, len(rows), mon

    base = lap_policy.LapPolicy()
    rows = [(20 + 3 * i, -1.0) for i in range(200)]
    assert run(base, rows)[0] is None
    r, i, _ = run(lap_policy.LapPolicy(stop_at_s=100.0), rows)
    assert r == "stop_at_s" and rows[i][0] >= 100 and rows[i - 1][0] < 100, (r, i)
    # out_of_bounds wins on the same row
    r, i, _ = run(lap_policy.LapPolicy(stop_at_s=100.0), [(20, 0), (101, 30.0)])
    assert r == "out_of_bounds"
    g = lap_policy.LapPolicy(gate_s=100.0, gate_lat_m=3.0)
    assert run(g, [(s, -2.5) for s in range(20, 400, 3)])[0] is None            # inside the gate
    r, i, mon = run(g, [(s, -3.5 if s >= 100 else -1.0) for s in range(20, 400, 3)])
    assert r == "gate_lat" and any(e["kind"] == "gate" for e in mon.events)
    # the gate is checked once, at the first row with s >= 100: a later excursion is not a gate failure
    r, i, _ = run(g, [(s, -2.0 if s < 200 else -6.0) for s in range(20, 400, 3)])
    assert r is None
    print("ok monitor: stop_at_s, gate_lat; out_of_bounds first; unset = no stop")


def pull(log):
    return {"stop": log["stop_reason"], "progress": log["progress_m"], "steps": len(log["steps"]),
            "rows": [s["after"] for s in log["steps"]]}


def test_stop_switch_laps():
    base_log = lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="finish", MAX_STEPS="80", **OFF2)[1]
    res, log, _tr, _fr = lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="finish", MAX_STEPS="80", **{**OFF2, "STOP_AT_S": "50"})
    assert res["output_tag"] == "hydra_mdp_openscene_v3_s50" and log["stop_reason"] == "stop_at_s", (res["output_tag"], log["stop_reason"])
    assert log["lap_events"]["policy"]["stop_at_s"] == 50
    n = len(log["steps"])
    assert n < len(base_log["steps"]) and log["steps"] == base_log["steps"][:n], "a stopped lap is a prefix of the full lap"
    res, log, *_ = lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="finish", MAX_STEPS="80", **{**OFF2, "STOP_GATE": "30:0.001"})
    assert res["output_tag"] == "hydra_mdp_openscene_v3_gate30x0p001" and log["stop_reason"] == "gate_lat"
    res, log, *_ = lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="finish", MAX_STEPS="80", **{**OFF2, "STOP_GATE": "30:30"})
    assert log["stop_reason"] == base_log["stop_reason"] and len(log["steps"]) == len(base_log["steps"])
    print("ok stop laps: a stopped lap is an exact prefix of the full lap; tags carry the switch")


def test_gov_laps():
    # a plan far over the cap: the governed lap differs, logs the cap per call, and tags _gov
    curvy = Curvy(4.0)
    res, log, _tr, _fr = lap("hydra_mdp", curvy, STEPS="12", **{**OFF2, "GOV": "1"})
    assert res["output_tag"] == "hydra_mdp_openscene_v3_gov" and res["round1_arm"] == "gov"
    assert res["round1_label"].startswith("R2.3") and res["diagnostic"] is False
    assert log["round1_params"] == {"gov": 1, "gov_kmax_deg_per_m": 1.5}
    recs = [c["gov"] for c in log["calls"]]
    assert len(recs) == len(log["calls"]) and all(r["active"] and r["kmax_deg_per_m"] == 1.5 for r in recs)
    summ = res["round1_summary"]
    assert summ["cap_active_calls"] == len(recs) and summ["cap_active_share"] == 1.0 and summ["kmax_deg_per_m"] == 1.5
    for c in log["calls"]:  # the plan driven (raw_plan in the log) obeys the cap, the model's own is in gov.raw_plan
        cum = arcs(c["raw_plan"])
        assert all(abs(p[2]) <= math.radians(1.5) * cum[k] + 1e-3 for k, p in enumerate(c["raw_plan"]))
        assert c["gov"]["raw_plan"][-1][2] < c["raw_plan"][-1][2] < 0
    # the model is fed exactly what it is without GOV (same ego, command, history count)
    plain = Curvy(4.0)
    lap("hydra_mdp", plain, STEPS="12", **OFF2)
    assert [e["command"] for e in curvy.egos] == [e["command"] for e in plain.egos][:len(curvy.egos)]
    assert len(curvy.egos) == len(log["calls"])
    # a plan under the cap: the lap is identical to the baseline lap, except the extra per-call record
    mild = Curvy(0.5)
    res_g, log_g, tr_g, _ = lap("hydra_mdp", mild, STEPS="12", **{**OFF2, "GOV": "1"})
    res_p, log_p, tr_p, _ = lap("hydra_mdp", Curvy(0.5), STEPS="12", **OFF2)
    assert log_g["steps"] == log_p["steps"] and all(not c["gov"]["active"] for c in log_g["calls"])
    assert [c["raw_plan"] for c in log_g["calls"]] == [c["raw_plan"] for c in log_p["calls"]]
    assert list(tr_g["cars"].values()) == list(tr_p["cars"].values())
    assert res_g["progress_m"] == res_p["progress_m"] and res_g["round1_summary"]["cap_active_calls"] == 0
    # GOV_STOP_SHARE: the lap ends once >= GOV_STOP_MIN_CALLS calls are in and the material cap share is over the limit
    res, log, *_ = lap("hydra_mdp", Curvy(4.0), STEPS="finish", MAX_STEPS="80",
                       **{**OFF2, "GOV": "1", "GOV_STOP_SHARE": "0.5", "GOV_STOP_MIN_CALLS": "3"})
    assert res["output_tag"] == "hydra_mdp_openscene_v3_gov_ks50" and log["stop_reason"] == "gov_cap_share", log["stop_reason"]
    assert len(log["calls"]) == 3 and log["calls"][-1]["rows"] == [] and "stop" in log["calls"][-1]["gov"]
    assert log["round1_params"]["gov_stop_share"] == 0.5
    res, log, *_ = lap("hydra_mdp", Curvy(0.5), STEPS="12", **{**OFF2, "GOV": "1", "GOV_STOP_SHARE": "0.15",
                                                              "GOV_STOP_MIN_CALLS": "3"})
    assert log["stop_reason"] == "steps" and len(log["calls"]) == 12
    # sgdrive / ltf are refused
    with env(**{**V3, **OFF2, "GOV": "1"}):
        assert refuses(lambda: round1.check("ltf"))
    print("ok gov laps: _gov tag, per-call record, plan driven obeys the cap, inputs to the model unchanged, no-op below cap")


def test_route_cmd_straight_v3():
    # SETUP=v3 ROUTE_CMD=straight: accepted, tagged _straight_v3, STRAIGHT fed at every call; the default feeds RIGHT
    # somewhere in the opening (the route rule), so this does change the input.
    st = StandIn("hydra_mdp")
    res, log, *_ = lap("hydra_mdp", st, STEPS="60", **{**OFF2, "ROUTE_CMD": "straight"})
    assert res["output_tag"] == "hydra_mdp_straight_v3" and res["route_cmd_mode"] == "straight"
    assert res["commands_fed"] and all(c == [0.0, 1.0, 0.0, 0.0] for c in res["commands_fed"]), res["commands_fed"]
    assert all(e["command"] == [0.0, 1.0, 0.0, 0.0] for e in st.egos) and len(st.egos) == len(log["calls"])
    assert [c["command_fed"] for c in log["calls"]] == res["commands_fed"] and log["call0_command"] == [0.0, 1.0, 0.0, 0.0]
    st2 = StandIn("hydra_mdp")
    res2, *_ = lap("hydra_mdp", st2, STEPS="60", **OFF2)
    assert res2["output_tag"] == "hydra_mdp_openscene_v3"
    assert [0.0, 0.0, 1.0, 0.0] in res2["commands_fed"], "the opening RIGHT must show up in the default lap"
    print("ok ROUTE_CMD=straight SETUP=v3: tag hydra_mdp_straight_v3; STRAIGHT fed on all", len(st.egos), "calls "
          "(default lap feeds RIGHT on", sum(c == [0.0, 0.0, 1.0, 0.0] for c in res2["commands_fed"]), "of", len(st2.egos), ")")


def test_frame_every():
    for every, expect in (("4", 4), ("8", 8)):
        res, log, _tr, frames = lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="finish", MAX_STEPS="64",
                                    **{**OFF2, "FRAME_EVERY": every})
        calls = [c for c in log["calls"] if c["frames"]]
        assert [c["call"] for c in calls][:3] == [0, expect, 2 * expect], [c["call"] for c in calls][:4]
    import infer

    with env(**{**V3, "FRAME_EVERY": "0"}):
        assert refuses(lambda: infer.frame_every(True))
    print("ok FRAME_EVERY=4 saves frames on calls 0, 4, 8 ...")


def test_sanity_resolves_route_cmd():
    import sanity

    class Car:
        id = "hydra_mdp"
        x = z = yaw = 0.0
        h = 0.0

    import mars_scene as ms
    import infer

    car = ms.Car(id="hydra_mdp", x=0.0, z=0.0, yaw=0.0, v=4.0, h=0.0, prevH=0.0)
    st = {"cars": [car] * 4, "v": 4.0}
    world = type("W", (), {"g": 3.71})()
    for setup in ("v3", None):
        with env(SETUP=setup, ROUTE_CMD=None, **ARMS_OFF, **OFF2):
            real = route.command_for_mode
            route.command_for_mode = lambda mode, kind, w, c: {"openscene": [0.0, 0.0, 1.0, 0.0], "route": [0.0, 1.0, 0.0, 0.0]}[mode]
            try:
                ego = sanity.ego_for(infer, world, st, route_target="")
            finally:
                route.command_for_mode = real
            assert ego["command"] == ([0.0, 0.0, 1.0, 0.0] if setup else [0.0, 1.0, 0.0, 0.0]), (setup, ego["command"])
    print("ok sanity.ego_for: ROUTE_CMD resolved (SETUP=v3 -> openscene rule, v1 -> route rule)")


TESTS = [test_gov_unit, test_gov_uses_the_plan_only, test_switches_and_tags, test_default_policy_dict_unchanged,
         test_stop_switches_monitor, test_stop_switch_laps, test_gov_laps, test_route_cmd_straight_v3, test_frame_every,
         test_sanity_resolves_route_cmd]

if __name__ == "__main__":
    pick = set(sys.argv[1:])
    for t in TESTS:
        if not pick or t.__name__ in pick:
            t()
    print("all round-2 tests passed" if not pick else "selected round-2 tests passed")
