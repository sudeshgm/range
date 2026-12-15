#!/usr/bin/env python3
"""Local CPU tests for R3.1 MIRROR_AVG=1 (mirror_avg.py + round1.py + infer.py). Stand-in planners, blank renders
(helpers from test_round1.py / test_round2.py); no weights, no GPU.

  PYTHONPATH=/workspace/range-plans/setup-v2/overlay:/workspace/range-plans/r1/pydeps:/workspace/range-adapters-src/pydeps2 \
      /workspace/range-venv/bin/python gpu_jobs/mars-three/test_round3.py [name ...]
test_default_laps_unchanged pins sha256 prefixes of every output of 7 default-path stand-in laps, taken on c81d58a (the
parent of the MIRROR_AVG commit): the switch being unset changes nothing, bit for bit."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mirror_avg  # noqa: E402
import plan as plan_mod  # noqa: E402
import registry  # noqa: E402
import round1  # noqa: E402
import route  # noqa: E402
from test_mars_finish import env  # noqa: E402
from test_round1 import V3, StandIn, lap, refuses  # noqa: E402
from test_round2 import OFF2, Curvy  # noqa: E402

OFF3 = {**OFF2, "MIRROR_AVG": None}

# sha256[:16] of json(sort_keys) of each default-path lap output (timing keys dropped), taken on c81d58a
BASELINE = {"hydra_default":{"res":"d0753c619aee285e","log":"ebe714bdf2078c7e","trace":"a705bf7e205c488a","frames":"14ac85044e0d1c46"},"hydra_curvy_default":{"res":"f49791c6cf496a19","log":"3812df552308d61f","trace":"dcd2cdab3505de7d","frames":"14ac85044e0d1c46"},"hydra_gov":{"res":"f4903324ecc6c207","log":"645583347112cb91","trace":"0d044bbb3b85735e","frames":"baffb6b0e810c662"},"hydra_straight":{"res":"bd80bfde0c03c4b0","log":"ebc5933f48b9e3dc","trace":"4faa83d3aadb681a","frames":"b9c64e05cb419265"},"hydra_stop":{"res":"d766d7a572132633","log":"03408e3b49e1a45e","trace":"765fefa9c6b0c90d","frames":"3efec80366d9c451"},"ltf_default":{"res":"48b08c35889ac557","log":"fb5aec110c79f2f4","trace":"546c62934fc8f0fe","frames":"43a88ec58c95347d"},"sgdrive_default":{"res":"ef848dc371f6b40a","log":"f95c070da364db3c","trace":"11230141e7447a88","frames":"0ff144152f48cd45"}}


def _norm(o):
    if isinstance(o, dict):
        return {k: _norm(v) for k, v in o.items() if k not in ("seconds", "load_s", "render_s", "forward_s", "refine_s")}
    if isinstance(o, list):
        return [_norm(v) for v in o]
    return o


def _hh(o) -> str:
    return hashlib.sha256(json.dumps(_norm(o), sort_keys=True).encode()).hexdigest()[:16]


def test_default_laps_unchanged():
    cases = {
        "hydra_default": lambda: lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="12", **OFF3),
        "hydra_curvy_default": lambda: lap("hydra_mdp", Curvy(4.0), STEPS="12", **OFF3),
        "hydra_gov": lambda: lap("hydra_mdp", Curvy(4.0), STEPS="12", **{**OFF3, "GOV": "1"}),
        "hydra_straight": lambda: lap("hydra_mdp", StandIn("hydra_mdp"), STEPS="12", **{**OFF3, "ROUTE_CMD": "straight"}),
        "hydra_stop": lambda: lap("hydra_mdp", Curvy(0.5), STEPS="finish", MAX_STEPS="40", **{**OFF3, "STOP_AT_S": "60"}),
        "ltf_default": lambda: lap("ltf", StandIn("ltf"), STEPS="12", **OFF3),
        "sgdrive_default": lambda: lap("sgdrive", StandIn("sgdrive"), STEPS="12", **OFF3),
    }
    for name, run in cases.items():
        res, log, trace, frames = run()
        got = {"res": _hh(res), "log": _hh(log), "trace": _hh(trace), "frames": _hh(frames)}
        assert got == BASELINE[name], (name, got, BASELINE[name])
        assert "mirror_avg" not in res and "mirror_avg" not in log and all("mavg" not in c for c in log["calls"])
        assert set(res["seconds"]) == {"load", "render", "forward"}
    print("ok default laps: 7 stand-in laps hash identically to c81d58a (no mirror keys, seconds keys unchanged)")


# ---------------------------------------------------------------- the pieces

def frame(seed: int = 0, symmetric: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    l0 = rng.integers(0, 255, (512, 544, 3), dtype=np.uint8)
    f0 = rng.integers(0, 255, (512, 960, 3), dtype=np.uint8)
    r0 = rng.integers(0, 255, (512, 544, 3), dtype=np.uint8)
    if symmetric:
        r0 = np.ascontiguousarray(l0[:, ::-1])
        f0 = np.ascontiguousarray(np.concatenate([f0[:, :480], f0[:, :480][:, ::-1]], axis=1))
    return {"cam_l0": l0, "cam_f0": f0, "cam_r0": r0}


def ego(cmd=(0.0, 1.0, 0.0, 0.0), v=(4.0, 0.0), a=(0.0, 0.0)) -> dict:
    return {"command": list(cmd), "velocity": list(v), "acceleration": list(a)}


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def test_mirror_pieces():
    fr = frame(1)
    m = mirror_avg.mirror_frame(fr)
    assert set(m) == set(fr)
    assert np.array_equal(m["cam_l0"], fr["cam_r0"][:, ::-1]) and np.array_equal(m["cam_r0"], fr["cam_l0"][:, ::-1])
    assert np.array_equal(m["cam_f0"], fr["cam_f0"][:, ::-1]) and m["cam_l0"].shape == fr["cam_l0"].shape
    assert all(a.flags["C_CONTIGUOUS"] for a in m.values())
    mm = mirror_avg.mirror_frame(m)  # an involution
    assert all(np.array_equal(mm[k], fr[k]) for k in fr)
    assert mirror_avg.mirror_ego(ego((1, 0, 0, 0), (3.0, 0.4), (0.1, -0.2))) == \
        ego((0, 0, 1, 0), (3.0, -0.4), (0.1, 0.2))
    assert mirror_avg.mirror_ego(ego((0, 1, 0, 0)))["command"] == [0.0, 1.0, 0.0, 0.0]  # STRAIGHT stays
    assert mirror_avg.mirror_ego(ego((0, 0, 0, 1)))["command"] == [0.0, 0.0, 0.0, 1.0]
    h = {**ego(), "history": [[-2.0, 0.1, 0.05], [-1.0, 0.0, -0.02]]}
    assert mirror_avg.mirror_ego(h)["history"] == [[-2.0, -0.1, -0.05], [-1.0, -0.0, 0.02]]
    src = ego((0, 0, 1, 0), (3.0, 0.4))
    mirror_avg.mirror_ego(src)
    assert src == ego((0, 0, 1, 0), (3.0, 0.4)), "the caller's ego must not be modified"
    assert raises(lambda: mirror_avg.mirror_ego({**ego(), "target_point": [1.0, 2.0]}))
    assert raises(lambda: mirror_avg.mirror_frame({**fr, "lidar_pc": np.zeros((3, 3))}))
    assert raises(lambda: mirror_avg.mirror_frame({"cam_l0": fr["cam_l0"], "cam_f0": fr["cam_f0"]}))
    t = torch.tensor([[[1.0, 0.5, 0.1], [2.0, -0.25, -0.2]]])
    assert torch.equal(mirror_avg.mirror_plan(mirror_avg.mirror_plan(t)), t) and mirror_avg.mirror_plan(t)[0, 0, 1] == -0.5
    # averaging: a plan with its own mirror image averages to a straight line; identical plans give the same tensor
    a = torch.tensor([[[1.0, 0.5, 0.2], [2.0, 0.9, 0.3]]])
    assert torch.equal(mirror_avg.average_plans(a, a.clone()), a)
    avg = mirror_avg.average_plans(a, mirror_avg.mirror_plan(a))
    assert torch.allclose(avg[..., 1:], torch.zeros(1, 2, 2)) and torch.equal(avg[..., 0], a[..., 0])
    near_pi = torch.tensor([[[1.0, 0.0, math.pi - 0.1]]])
    other = torch.tensor([[[1.0, 0.0, -math.pi + 0.1]]])  # 0.2 rad apart across the wrap
    h = float(mirror_avg.average_plans(near_pi, other)[0, 0, 2])
    assert abs(abs(h) - math.pi) < 1e-5, h
    print("ok mirror pieces: flip + l0/r0 swap, command swap, lateral ego sign, plan mirror and average (heading wrap safe)")


class Equivariant:
    """Adapter-shaped dummy whose plan obeys the mirror symmetry: lateral and heading are odd under (flip + l0/r0 swap +
    LEFT/RIGHT swap + vy, ay sign), x is even. bias adds a constant lateral / heading push (a planner with a built-in lean)."""

    def __init__(self, bias_y: float = 0.0, bias_h: float = 0.0, n: int = 40):
        self.spec = registry.get("hydra_mdp")
        self.info = {"plan_source": "standin-r3"}
        self.bias_y, self.bias_h, self.n = bias_y, bias_h, n
        self.egos, self.histories = [], []

    def step(self, history, ego):
        self.egos.append(json.loads(json.dumps(ego)))
        self.histories.append(history)
        f = history[-1]
        lr = (float(f["cam_l0"].mean()) - float(f["cam_r0"].mean())) / 255.0
        turn = (ego["command"][0] - ego["command"][2]) * 0.5 + 0.2 * lr + 0.05 * ego["velocity"][1] - 0.03 * ego["acceleration"][1]
        pts = []
        for k in range(1, self.n + 1):
            t = k / self.n
            pts.append([0.4 * k * (1 + 0.1 * abs(turn)), 3.0 * turn * t * t + self.bias_y * t, 0.4 * turn * t + self.bias_h * t])
        p = self.spec.plan
        return plan_mod.Plan(trajectory=torch.tensor([pts], dtype=torch.float32), dt=p.dt), {"selected_index": 7}, None


def call_of(model):
    def call(history, e):
        p, extra, prov = model.step(history, e)
        return p.trajectory, p.dt, extra, prov
    return call


def test_mirror_avg_wrapper():
    # symmetric input (image == its mirror, l0 == flipped r0, STRAIGHT, vy = ay = 0): same plan as raw, bit for bit
    if True:
        m = Equivariant()
        w = mirror_avg.MirrorAvg(call_of(m))
        sym = [frame(3, symmetric=True)]
        traj, dt, extra, _ = w(sym, ego())
        raw, *_ = call_of(Equivariant())(sym, ego())
        assert torch.equal(traj, raw), (traj - raw).abs().max()
        assert extra["mavg"]["max_abs_dlat_raw_vs_avg_m"] == 0.0 and extra["mavg"]["lat_end_avg_m"] == extra["mavg"]["lat_end_raw_m"]
        assert len(m.egos) == 2 and m.egos[0]["command"] == m.egos[1]["command"] == [0.0, 1.0, 0.0, 0.0]
        assert extra["selected_index"] == 7 and extra["mavg"]["selected_index_mirror"] == 7
    # an equivariant planner on an asymmetric input with a RIGHT command and lateral motion: still its own plan
    asym, e = [frame(5)], ego((0, 0, 1, 0), (4.0, 0.3), (0.2, -0.1))
    m = Equivariant()
    traj, _dt, extra, _ = mirror_avg.MirrorAvg(call_of(m))(asym, e)
    raw, *_ = call_of(Equivariant())(asym, e)
    assert torch.allclose(traj, raw, atol=1e-6), (traj - raw).abs().max()
    # the second call really saw the mirror image: swapped command, negated lateral velocity / acceleration, swapped cameras
    assert m.egos[1]["command"] == [1.0, 0.0, 0.0, 0.0] and m.egos[1]["velocity"] == [4.0, -0.3] and m.egos[1]["acceleration"] == [0.2, 0.1]
    assert np.array_equal(m.histories[1][-1]["cam_l0"], asym[0]["cam_r0"][:, ::-1])
    assert m.egos[0] == json.loads(json.dumps(e)) and np.array_equal(m.histories[0][-1]["cam_l0"], asym[0]["cam_l0"])
    # a planner with a built-in lean: the lean cancels, the averaged plan is the unbiased one
    leaning = Equivariant(bias_y=0.8, bias_h=0.1)
    traj, _dt, extra, _ = mirror_avg.MirrorAvg(call_of(leaning))(sym, ego())
    plain = Equivariant()
    clean, *_ = call_of(plain)(sym, ego())
    assert torch.allclose(traj, clean, atol=1e-6)
    rec = extra["mavg"]
    assert abs(rec["lat_end_raw_m"] - 0.8) < 1e-6 and abs(rec["lat_end_mirror_back_m"] + 0.8) < 1e-6 and abs(rec["lat_end_avg_m"]) < 1e-6
    assert abs(rec["max_abs_dlat_raw_vs_avg_m"] - 0.8) < 1e-4 and abs(rec["max_abs_dheading_raw_vs_avg_deg"] - math.degrees(0.1)) < 1e-3
    assert len(rec["plan_raw"]) == 40 and rec["forward_first_s"] >= 0 and rec["forward_mirror_s"] >= 0
    print("ok mirror wrapper: symmetric input = raw plan (bit-identical); equivariant planner unchanged; a built-in lean cancels; logs filled")


def test_switch_and_tags():
    with env(**{**V3, **OFF3}):
        assert round1.mirror_avg() is False and round1.suffix() == ""
    cases = [({"MIRROR_AVG": "1"}, "hydra_mdp_openscene_v3_mavg"),
             ({"MIRROR_AVG": "1", "GOV": "1"}, "hydra_mdp_openscene_v3_mavg_gov"),
             ({"MIRROR_AVG": "1", "GOV": "1", "GOV_STOP_SHARE": "0.15"}, "hydra_mdp_openscene_v3_mavg_gov_ks15"),
             ({"MIRROR_AVG": "1", "GOV": "1", "STOP_AT_S": "400"}, "hydra_mdp_openscene_v3_mavg_gov_s400"),
             ({"MIRROR_AVG": "1", "ROUTE_CMD": "straight"}, "hydra_mdp_straight_v3_mavg"),
             ({"MIRROR_AVG": "0"}, "hydra_mdp_openscene_v3")]
    for extra, want in cases:
        with env(**{**V3, **OFF3, **extra}):
            assert route.output_tag("hydra_mdp", route.resolve_mode(route.route_cmd_mode(), "hydra_mdp")) == want, extra
            round1.check("hydra_mdp")
    bad = [({"MIRROR_AVG": "1"}, "ltf"), ({"MIRROR_AVG": "1"}, "sgdrive"), ({"MIRROR_AVG": "2"}, "hydra_mdp"),
           ({"MIRROR_AVG": "1", "SETUP": None}, "hydra_mdp"), ({"MIRROR_AVG": "1", "SETUP": "v2"}, "hydra_mdp"),
           ({"MIRROR_AVG": "1", "TOAD": "1"}, "hydra_mdp"), ({"MIRROR_AVG": "1", "EGO_CF": "pick"}, "hydra_mdp"),
           ({"MIRROR_AVG": "1", "ORACLE_EDGES": "1"}, "hydra_mdp")]
    for extra, rover in bad:
        with env(**{**V3, **OFF3, **extra}):
            assert refuses(lambda: (round1.arm(), round1.check(rover), round1.suffix())), (extra, rover)
    with env(**{**V3, **OFF3, "MIRROR_AVG": "1"}):
        assert refuses(lambda: round1.check("hydra_mdp", "single"))
    print("ok switches: tags _mavg, _mavg_gov, _mavg_gov_ks15; other arms / rovers / SETUP / MODE refused")


def test_mavg_laps():
    # equivariant planner: the MIRROR_AVG lap equals the plain lap (same rows, same plans), plus the per-call record
    res_p, log_p, tr_p, _ = lap("hydra_mdp", Equivariant(), STEPS="12", **OFF3)
    eq = Equivariant()
    res, log, tr, _ = lap("hydra_mdp", eq, STEPS="12", **{**OFF3, "MIRROR_AVG": "1"})
    assert res["output_tag"] == "hydra_mdp_openscene_v3_mavg" and res["mirror_avg"] == 1 and "round1_arm" not in res
    assert len(eq.egos) == 2 * len(log["calls"])
    assert [c["raw_plan"] for c in log["calls"]] == [c["raw_plan"] for c in log_p["calls"]]
    assert log["steps"] == log_p["steps"] and list(tr["cars"].values()) == list(tr_p["cars"].values())
    assert res["progress_m"] == res_p["progress_m"]
    for c in log["calls"]:
        m = c["mavg"]
        assert m["max_abs_dlat_raw_vs_avg_m"] == 0.0 and m["lat_end_raw_m"] == m["lat_end_avg_m"]
    for i in range(len(log["calls"])):  # call i: 2i = plain, 2i+1 = mirrored (LEFT <-> RIGHT)
        a, b = eq.egos[2 * i]["command"], eq.egos[2 * i + 1]["command"]
        assert b == [a[2], a[1], a[0], a[3]], (a, b)
    s = res["mirror_avg_summary"]
    assert s["calls"] == len(log["calls"]) and s["forward_mirror_pass_s"] >= 0 and "forward_first_pass_s" in s
    assert set(res["seconds"]) == {"load", "render", "forward", "forward_first_pass", "forward_mirror_pass"}
    # a leaning planner: the lap drives the averaged plan, the lean is in plan_raw, the average is bias free
    lean = Equivariant(bias_y=-1.2)
    res_l, log_l, *_ = lap("hydra_mdp", lean, STEPS="12", **{**OFF3, "MIRROR_AVG": "1"})
    for c in log_l["calls"]:
        m = c["mavg"]
        assert abs(m["lat_end_avg_m"] - c["raw_plan"][-1][1]) < 1e-3 and m["max_abs_dlat_raw_vs_avg_m"] > 1.1
    # stacked with GOV=1: the cap sees the AVERAGE (gov.raw_plan == mean of the two passes), and its output is what is driven
    steep = Equivariant(bias_y=2.0, bias_h=-0.6)
    res_g, log_g, *_ = lap("hydra_mdp", steep, STEPS="12", **{**OFF3, "MIRROR_AVG": "1", "GOV": "1"})
    assert res_g["output_tag"] == "hydra_mdp_openscene_v3_mavg_gov" and res_g["round1_arm"] == "gov" and res_g["mirror_avg"] == 1
    for c in log_g["calls"]:
        m, g = c["mavg"], c["gov"]
        back = m["plan_mirror_back"]
        avg = [[0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), a[2] + 0.5 * (b[2] - a[2])] for a, b in zip(m["plan_raw"], back)]
        if g["active"]:
            assert all(abs(x - y) < 2e-4 for p, q in zip(g["raw_plan"], avg) for x, y in zip(p, q)), "cap input != average"
    # the lap-level stop rule and frames still work with the wrapper
    res_s, log_s, *_ = lap("hydra_mdp", Equivariant(), STEPS="finish", MAX_STEPS="30", **{**OFF3, "MIRROR_AVG": "1", "STOP_AT_S": "60"})
    assert res_s["output_tag"] == "hydra_mdp_openscene_v3_mavg_s60"
    print("ok mavg laps: tag, 2 forwards per call, equivariant planner = plain lap, lean cancelled, cap acts on the average, summary + seconds")


TESTS = [test_default_laps_unchanged, test_mirror_pieces, test_mirror_avg_wrapper, test_switch_and_tags, test_mavg_laps]

if __name__ == "__main__":
    pick = set(sys.argv[1:])
    for t in TESTS:
        if not pick or t.__name__ in pick:
            t()
    print("all round-3 tests passed" if not pick else "selected round-3 tests passed")
