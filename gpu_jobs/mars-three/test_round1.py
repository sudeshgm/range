#!/usr/bin/env python3
"""Local CPU tests for the Round-1 arms (round1.py, ego_cf.py, toad_refiner.py, oracle_edges.py, their hooks in
infer.py / route.py / adapters/hydra_mdp.py / registry.py). Stand-in planners and blank renders, except
test_toad_real_scorer (the real TOAD DrivoR scorer on CPU, skipped when cache/TOAD or the checkpoint is missing) and
test_oracle_real_render (one real Hellas frame, saved for a visual check).

  PYTHONPATH=/workspace/range-plans/setup-v2/overlay:<timm/omegaconf overlay> /workspace/range-video/venv/bin/python \
      gpu_jobs/mars-three/test_round1.py [name ...]
Bit-identity of the default / v1 / v2 / v3 outputs is checked separately against the parent commit (see JOB.md)."""
from __future__ import annotations

import dataclasses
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

import ego_cf  # noqa: E402
import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import oracle_edges  # noqa: E402
import plan as plan_mod  # noqa: E402
import registry  # noqa: E402
import round1  # noqa: E402
import route  # noqa: E402
import toad_refiner  # noqa: E402
from test_mars_finish import env  # noqa: E402

ARMS_OFF = dict(EGO_CF=None, EGO_CF_CALLS=None, TOAD=None, ORACLE_EDGES=None, ORACLE_EDGE_W=None,
                TOAD_RENDER_SCALE=None)
V3 = dict(SETUP="v3", ROUTE_CMD=None, PLAN_HOLD=None, SAME_START="1", START_V=None, WARMUP_S=None, STEPS="12",
          FRAME_EVERY="4", **ARMS_OFF)


def refuses(fn) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


class BlankRenderer:
    """Blank frames; records (cam name, width, height) of every render."""
    device = "cpu"

    def __init__(self):
        self.calls = []

    def render(self, car, cam):  # noqa: ARG002
        self.calls.append((cam.name, cam.width, cam.height))
        return np.full((cam.height, cam.width, 3), 40, np.uint8)


def straight(speed: float, poses: int, dt: float, lat_per_s: float = 0.0) -> torch.Tensor:
    return torch.tensor([[[speed * dt * k, lat_per_s * dt * k, 0.0] for k in range(1, poses + 1)]],
                        dtype=torch.float32)


class StandIn:
    """Adapter-shaped stand-in (.step -> Plan, extra, provenance): a straight plan whose speed is a function of the ego
    status it is given, at the rover's own plan layout. Records every ego and history it receives."""

    def __init__(self, rover: str, speed_of=None, topk: bool = False):
        self.spec = registry.get(rover)
        self.speed_of = speed_of or (lambda ego: 3.0)
        self.egos, self.histories = [], []
        self.topk = topk
        self.info = {"plan_source": "standin-r1"}

    def step(self, history, ego):
        self.egos.append(json.loads(json.dumps(ego)))
        self.histories.append(history)
        p = self.spec.plan
        traj = straight(self.speed_of(ego), p.poses, p.dt)
        if self.topk or getattr(self, "export_topk", 0):
            k = getattr(self, "export_topk", 64)
            fan = torch.stack([straight(3.0, p.poses, p.dt, lat_per_s=0.05 * (i - k // 2))[0] for i in range(k)])
            fan[0] = traj[0]
            self.topk_out = {"indices": torch.arange(k), "scores": torch.linspace(0, -1, k), "trajectories": fan[None]}
        return plan_mod.Plan(trajectory=traj, dt=p.dt), {"standin_speed": float(self.speed_of(ego))}, None


def lap(rover, planner, renderer=None, toad_scorer=None, **envv):
    with env(**{**V3, **envv}), tempfile.TemporaryDirectory(prefix="mars-r1-") as tmp, \
            contextlib.redirect_stdout(io.StringIO()):
        out = Path(tmp)
        (out / "frames").mkdir()
        res = infer.run_mars(rover, cache=JOB / "cache", out=out, planner=planner,
                             renderer=renderer or BlankRenderer(), toad_scorer=toad_scorer)
        tag = res.get("output_tag", rover)
        log = json.loads((out / f"mars_{tag}.json").read_text())
        trace = json.loads((out / "trace_v3.json").read_text())
        frames = sorted(p.name for p in (out / "frames").iterdir())
    return res, log, trace, frames


# ---------------------------------------------------------------- switches and names

def test_switches_and_names():
    with env(**V3):
        assert round1.arm() is round1.NONE and round1.suffix() == ""
        assert route.output_tag("hydra_mdp", "auto") == "hydra_mdp_openscene_v3"
    with env(SETUP=None, ROUTE_CMD=None, **ARMS_OFF):
        assert route.output_tag("hydra_mdp", "route") == "hydra_mdp"
    with env(SETUP="v2", **ARMS_OFF):
        assert route.output_tag("sgdrive", "auto") == "sgdrive_openscene_v2"
    cases = [({"EGO_CF": "pick"}, "hydra_mdp", "hydra_mdp_openscene_v3_egocf"),
             ({"EGO_CF": "1"}, "ltf", "ltf_openscene_v3_egocf"),
             ({"EGO_CF": "sweep"}, "sgdrive", "sgdrive_openscene_v3_a8sweep_diag"),
             ({"EGO_CF": "sweep", "EGO_CF_CALLS": "20"}, "sgdrive", "sgdrive_openscene_v3_a8sweep_diag_n20"),
             ({"TOAD": "1"}, "gtrs_dense", "gtrs_dense_openscene_v3_toad"),
             ({"ORACLE_EDGES": "1"}, "hydra_mdp", "hydra_mdp_openscene_v3_oracleedges_diag"),
             ({"ORACLE_EDGES": "1", "ORACLE_EDGE_W": "0.4"}, "hydra_mdp", "hydra_mdp_openscene_v3_oracleedges_diag_w0p4"),
             ({"EGO_CF": "pick", "START_V": "0"}, "hydra_mdp", "hydra_mdp_openscene_v3_sv0_egocf")]
    for extra, rover, want in cases:
        with env(**{**V3, **extra}):
            assert route.output_tag(rover, "auto") == want, (extra, route.output_tag(rover, "auto"))
            a = round1.check(rover)
            assert a.suffix and a.diagnostic == ("diag" in want)
    with env(**{**V3, "EGO_CF": "pick", "RANGE_WORLD": "underwood"}):
        assert route.output_tag("hydra_mdp", "auto") == "hydra_mdp_openscene_v3_egocf_underwood"
    bad = [({"EGO_CF": "pick", "SETUP": "v2"}, "hydra_mdp"), ({"EGO_CF": "pick", "SETUP": None}, "hydra_mdp"),
           ({"EGO_CF": "pick"}, "vad"), ({"TOAD": "1"}, "ltf"), ({"ORACLE_EDGES": "1"}, "sgdrive"),
           ({"EGO_CF": "pick", "TOAD": "1"}, "hydra_mdp"), ({"EGO_CF": "maybe"}, "hydra_mdp"),
           ({"EGO_CF_CALLS": "3"}, "hydra_mdp"), ({"EGO_CF": "sweep", "EGO_CF_CALLS": "-1"}, "sgdrive"),
           ({"ORACLE_EDGE_W": "0.3"}, "hydra_mdp"), ({"ORACLE_EDGES": "1", "ORACLE_EDGE_W": "3"}, "hydra_mdp"),
           ({"ORACLE_EDGES": "1", "RANGE_WORLD": "underwood"}, "hydra_mdp"), ({"TOAD": "2"}, "hydra_mdp")]
    for extra, rover in bad:
        with env(**{**V3, **extra}):
            assert refuses(lambda: round1.check(rover)), extra
    with env(**{**V3, "EGO_CF": "pick"}):
        assert refuses(lambda: round1.check("hydra_mdp", "single"))
    print("ok switches: tags _egocf / _a8sweep_diag[_nN] / _toad / _oracleedges_diag[_wX]; unset = old names; "
          "v3 / rover / world / one-arm checks")


# ---------------------------------------------------------------- R1.1 unit

def fake_call(speed_to_plan, dt=0.5):
    seen = []

    def call(history, ego):
        seen.append(json.loads(json.dumps(ego)))
        traj = speed_to_plan(ego["velocity"][0], ego["acceleration"][0])
        return traj, dt, {"note": "x", "tensor": torch.zeros(1)}, {"prov": len(seen)}
    return call, seen


def test_ego_cf_unit():
    ego = {"command": [0, 1, 0, 0], "velocity": [0.3, 0.01], "acceleration": [-2.5, 0.1],
           "history": [[-1, 0, 0], [-0.5, 0, 0], [-0.2, 0, 0], [0, 0, 0]]}
    keep = json.loads(json.dumps(ego))

    def plans(v, a):  # backward at the actual 0.3 m/s; 3 m/s plans at 2 and 4 m/s fed, 5 m/s at 6
        return straight(-0.4, 8, 0.5) if v < 1 else straight(3.0 if v < 5 else 5.0, 8, 0.5)
    call, seen = fake_call(plans)
    w = ego_cf.EgoCF(call, "pick")
    traj, dt, extra, prov = w(["frames"], ego)
    assert ego == keep, "the real ego status must not be modified"
    assert [e["velocity"] for e in seen] == [[0.3, 0.01], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]
    assert all(e["acceleration"] == [0.0, 0.0] for e in seen)
    assert all(e["command"] == ego["command"] and e["history"] == ego["history"] for e in seen)
    rec = extra["ego_cf"]
    assert [c["forward"] for c in rec["candidates"]] == [False, True, True, True]
    # stability (mean prefix distance to the other 3): 2.25, 2.25, 3.92 for the forward ones -> the first 3 m/s plan
    assert [c["stability_m"] for c in rec["candidates"]][1:] == [2.25, 2.25, 3.9167], rec["candidates"]
    assert rec["chosen"] == 1 and rec["reason"] == "most_stable_forward"
    assert torch.equal(traj, straight(3.0, 8, 0.5)) and prov == {"prov": 2}
    assert "tensor" not in rec["candidates"][0]["extra"] and rec["candidates"][0]["extra"]["note"] == "x"
    assert len(rec["candidates"][0]["plan_0p5s"]) == 8 and rec["n_forward"] == 3
    json.dumps(rec)
    # no forward plan at all: the actual-speed plan drives
    call, seen = fake_call(lambda v, a: straight(-0.1, 8, 0.5))
    traj, _, extra, _ = ego_cf.EgoCF(call, "pick")(["f"], ego)
    assert extra["ego_cf"]["chosen"] == 0 and extra["ego_cf"]["reason"] == "no_forward_candidate"
    # a 40-pose 0.1 s plan (hydra layout) is read at 0.5 .. 2 s
    call, seen = fake_call(lambda v, a: straight(max(v, 0.1), 40, 0.1), dt=0.1)
    _, _, extra, _ = ego_cf.EgoCF(call, "pick")(["f"], ego)
    assert extra["ego_cf"]["candidates"][0]["prefix_x"] == [0.15, 0.3, 0.45, 0.6]  # 0.3 m/s: forward, 0.6 m by 2 s
    assert extra["ego_cf"]["candidates"][0]["forward"] is True
    # sweep: 8 calls, (actual, measured) first and it drives, unmodified
    call, seen = fake_call(lambda v, a: straight(v + 0.1 * a, 8, 0.5))
    w = ego_cf.EgoCF(call, "sweep", max_calls=2)
    traj, _, extra, prov = w(["f"], ego)
    assert len(seen) == 8 and seen[0] == keep and prov == {"prov": 1}
    assert [(e["velocity"][0], e["acceleration"][0]) for e in seen] == [
        (0.3, -2.5), (2.0, -2.5), (4.0, -2.5), (6.0, -2.5), (0.3, 0.0), (2.0, 0.0), (4.0, 0.0), (6.0, 0.0)]
    assert torch.allclose(traj, straight(0.3 - 0.25, 8, 0.5)) and extra["ego_cf"]["chosen"] == 0
    w(["f"], ego)
    _, _, extra, _ = w(["f"], ego)  # third call: past EGO_CF_CALLS=2, a single unmodified call
    assert len(seen) == 17 and extra["ego_cf"] == {"mode": "sweep", "swept": False} and w.forwards == 17
    print("ok R1.1 unit: 4 counterfactual calls (acc 0), medoid forward pick, fallback, sweep 8 calls / unmodified "
          "plan drives / EGO_CF_CALLS limit; real ego untouched, command + history unchanged")


def test_forward_rule_edges():
    assert ego_cf.is_forward([[0.1, 0], [0.2, 0], [0.3, 0], [0.5, 0]])
    assert not ego_cf.is_forward([[0.1, 0], [0.2, 0], [0.3, 0], [0.49, 0]])
    assert not ego_cf.is_forward([[0.5, 0], [0.3, 0], [0.8, 0], [1.0, 0]])  # drops 0.2 m
    assert ego_cf.is_forward([[0.5, 0], [0.46, 0], [0.8, 0], [1.0, 0]])     # 4 cm dip is tolerated
    assert not ego_cf.is_forward([[-0.1, 0], [0.4, 0], [0.8, 0], [1.0, 0]])
    print("ok R1.1 forward rule: monotone (5 cm tolerance) and >= 0.5 m by 2 s")


# ---------------------------------------------------------------- R1.1 laps

def test_ego_cf_laps():
    for rover in round1.EGO_CF_ROVERS:
        p = StandIn(rover, speed_of=lambda ego: 1.0 + ego["velocity"][0] * 0.5)
        res, log, trace, frames = lap(rover, p, EGO_CF="pick")
        tag = f"{rover}_openscene_v3_egocf"
        assert res["output_tag"] == tag and list(trace["cars"]) == [tag], (res["output_tag"], list(trace["cars"]))
        assert res["round1_arm"] == "egocf" and res["diagnostic"] is False and log["diagnostic"] is False
        n = len(log["calls"])
        assert len(p.egos) == 4 * n and res["round1_summary"]["planner_forwards"] == 4 * n
        for i in range(n):
            group = p.egos[4 * i: 4 * i + 4]
            assert len({json.dumps(e["command"]) for e in group}) == 1
            assert [e["velocity"] for e in group[1:]] == [[2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]
            assert all(e["acceleration"] == [0.0, 0.0] for e in group)
            assert all(h is p.histories[4 * i] for h in p.histories[4 * i: 4 * i + 4])  # the same frames
            rec = log["calls"][i]["ego_cf"]
            assert len(rec["candidates"]) == 4 and log["calls"][i]["ego"]["velocity"] == [
                round(v, 3) for v in group[0]["velocity"]]
            chosen_speed = 1.0 + group[rec["chosen"]]["velocity"][0] * 0.5
            assert abs(log["calls"][i]["raw_plan"][-1][0] - chosen_speed * 4.0) < 1e-3
        assert log["round1_summary"]["chosen_counts"]
        assert all("ego_cf" in c for c in log["calls"]) and "plan_follow" in log
    print("ok R1.1 laps (sgdrive, ltf, hydra_mdp stand-ins): 4 forwards per replan on the same frames + command, the "
          "chosen candidate's own plan is tracked, every candidate logged, _egocf tag / trace key")


def test_a8_sweep_lap_is_baseline():
    sp = lambda ego: 1.5 + 0.3 * ego["velocity"][0] + 0.05 * ego["acceleration"][0]  # noqa: E731
    base_res, base_log, base_trace, _ = lap("sgdrive", StandIn("sgdrive", sp))
    p = StandIn("sgdrive", sp)
    res, log, trace, _ = lap("sgdrive", p, EGO_CF="sweep", EGO_CF_CALLS="5")
    assert res["output_tag"] == "sgdrive_openscene_v3_a8sweep_diag_n5" and res["diagnostic"] is True
    assert trace["cars"]["sgdrive_openscene_v3_a8sweep_diag_n5"]["controls"] == \
        base_trace["cars"]["sgdrive_openscene_v3"]["controls"], "the sweep lap must drive exactly the baseline lap"
    assert [s["after"] for s in log["steps"]] == [s["after"] for s in base_log["steps"]]
    n = len(log["calls"])
    assert len(p.egos) == 8 * 5 + (n - 5)
    assert [c["ego_cf"]["swept"] for c in log["calls"]] == [True] * 5 + [False] * (n - 5)
    s = log["round1_summary"]
    assert s["swept_calls"] == 5 and len(s["forward_share"]) == 8 and "chosen_counts" not in s
    assert log["privileged_input"] is None and "baseline" in log["diagnostic_note"]
    print(f"ok A8 sweep lap: {n} calls, first 5 swept x 8 settings, controls identical to the plain v3 lap, "
          "diagnostic: true")


# ---------------------------------------------------------------- R1.2 TOAD

class FakeDcs:
    """Stand-in for drivor_cem_standalone.cem_refine_with_drivor: shifts the anchor 0.3 m left; 'wins' on odd calls."""

    def __init__(self):
        self.calls = []

    def cem_refine_with_drivor(self, model, feats, proposals, best_traj):
        self.calls.append({"image": tuple(feats["drivor_image"].shape), "ego": feats["drivor_ego_status"].clone(),
                           "proposals": tuple(proposals.shape), "anchor": best_traj.clone(),
                           "rand": float(torch.rand(1))})
        cem = best_traj.clone()
        cem[..., 1] += 0.3
        use = len(self.calls) % 2 == 0
        return {"trajectory": cem if use else best_traj, "cem_trajectory": cem,
                "cem_score": torch.tensor([1.0]), "anchor_score": torch.tensor([0.5]),
                "use_cem": torch.tensor([use])}


def test_toad_lap_with_fake_scorer():
    for rover in round1.TOAD_ROVERS:
        p = StandIn(rover, speed_of=lambda ego: 3.0)
        dcs = FakeDcs()
        rend = BlankRenderer()
        res, log, trace, _ = lap(rover, p, renderer=rend, toad_scorer=(None, dcs, {"toad_fake": True}, "cpu"),
                                 TOAD="1")
        assert res["output_tag"] == f"{rover}_openscene_v3_toad" and res["diagnostic"] is False
        n = len(log["calls"])
        assert len(dcs.calls) == n and p.export_topk == toad_refiner.TOPK
        assert all(c["image"] == (1, 4, 3, 672, 1148) and c["proposals"] == (1, 64, 8, 3) for c in dcs.calls)
        # DrivoR rig rendered at half size once per call, in the scorer's camera order
        scorer = [c for c in rend.calls if c[1:] == (574, 336)]
        assert [c[0] for c in scorer] == ["cam_f0", "cam_b0", "cam_l0", "cam_r0"] * n
        assert all(r["rand"] == dcs.calls[0]["rand"] for r in dcs.calls), "CEM RNG re-seeded every call"
        for i, c in enumerate(log["calls"]):
            used = c["toad"]["use_cem"]
            assert used == (i % 2 == 1)
            assert len(c["raw_plan"]) == (8 if used else 40)
            if used:
                assert abs(c["raw_plan"][-1][1] - 0.3) < 1e-4  # the refined plan is what was tracked
            assert c["toad"]["cem_shift_m"]["lat_at_4s"] == 0.3
            ego = dcs.calls[i]["ego"][0]
            assert ego.shape == (2, 11) and torch.all(ego[1, :3] == 0)
            assert torch.allclose(ego[1, 3:5], torch.tensor(log["calls"][i]["ego"]["velocity"]), atol=1e-3)
        assert res["round1_summary"]["toad_used"] == n // 2 and res["toad_info"]["toad_fake"] is True
    print("ok R1.2 TOAD lap (hydra_mdp, gtrs_dense stand-ins, fake CEM): top-64 at 8 x 0.5 s, DrivoR rig "
          "f0/b0/l0/r0 rendered per call, refined 8-pose plan tracked when chosen, else the planner's own 40-pose plan")


def test_hydra_topk_export():
    from adapters import hydra_mdp as H

    g = torch.Generator().manual_seed(0)
    out = {k: torch.randn(1, 16384, generator=g) for k in ("imi", *H.HEADS)}
    scores = H.combined_scores(out)
    out["selected_indices"] = scores.argmax(1)
    out["trajectory_vocab"] = torch.randn(16384, 40, 3, generator=g)
    sink = {}
    H.export_topk(out, 64, sink)
    assert sink["trajectories"].shape == (1, 64, 40, 3) and int(sink["indices"][0]) == int(out["selected_indices"][0])
    assert torch.all(sink["scores"][:-1] >= sink["scores"][1:])
    out["selected_indices"] = torch.tensor([int(sink["indices"][1])])
    assert refuses_rt(lambda: H.export_topk(out, 64, {}))
    # the coefficients are the official ones (GTRS hydra_model.py, when the pinned checkout is in the cache)
    src = JOB / "cache" / "gtrs-hydra" / "navsim" / "agents" / "gtrs_dense" / "hydra_model.py"
    if src.exists():
        text = src.read_text()
        for frag in ("0.03 * result['imi'].softmax(-1).log()", "0.9 * result['drivable_area_compliance']",
                     "6.0 * (7.0 * result['time_to_collision_within_bound'].sigmoid()",
                     "3.0 * result['lane_keeping'].sigmoid()"):
            assert frag in text, frag
    assert H.HydraMdpAdapter.export_topk == 0
    print("ok hydra top-k export: official combined score, argmax == selected_indices (else refused), sorted; "
          f"off by default{' (coefficients checked against the GTRS source)' if src.exists() else ''}")


def refuses_rt(fn) -> bool:
    try:
        fn()
    except RuntimeError:
        return True
    return False


def test_toad_real_scorer():
    repo, ck = JOB / "cache" / "TOAD", JOB / "cache" / "weights" / "toad"
    if not (repo / toad_refiner.STANDALONE).exists() or not (ck / toad_refiner.CKPT_FILE).exists():
        print("skip TOAD real scorer: cache/TOAD or the checkpoint is missing")
        return
    import time

    toad_refiner.ensure_deps(JOB / "cache")
    t0 = time.time()
    model, dcs, info = toad_refiner.load_scorer(toad_refiner.ensure_repo(repo), toad_refiner.ensure_weights(ck), "cpu")
    load_s = time.time() - t0
    assert info["toad_weights_matched"] == "467/467" and info["toad_num_lidar"] == 0 and info["toad_num_cams"] == 4
    world = ms.World()
    car = ms.Car.spawn(world, "hydra_mdp")
    frame = {c.name: np.full((c.height, c.width, 3), 90, np.uint8) for c in toad_refiner.scorer_cams(ms)}
    frame["cam_f0"][200:, :] = 140
    ego = {"command": [0, 1, 0, 0], "velocity": [3.0, 0.0], "acceleration": [0.0, 0.0],
           "history": [[-4.5, 0, 0], [-3.0, 0, 0], [-1.5, 0.02, 0.01], [0, 0, 0]]}
    fan = torch.stack([straight(3.0, 40, 0.1, lat_per_s=0.1 * (i - 32))[0] for i in range(64)])[None]
    anchor = fan[:, 32]

    def call(history, e):
        return anchor.clone(), 0.1, {}, None
    w = toad_refiner.Toad(call, lambda: {"indices": torch.arange(64), "trajectories": fan}, lambda: frame,
                          model, dcs, "cpu")
    t1 = time.time()
    a = w(["f"], ego)
    step_s = time.time() - t1
    b = w(["f"], ego)
    for x, y in zip(a[:2], b[:2]):
        assert (torch.equal(x, y) if torch.is_tensor(x) else x == y), "TOAD must be deterministic"
    rec = a[2]["toad"]
    assert a[0].shape in ((1, 8, 3), (1, 40, 3)) and torch.isfinite(a[0]).all()
    assert math.isfinite(rec["cem_score"]) and math.isfinite(rec["anchor_score"])
    print(f"ok TOAD real scorer on CPU: 467/467 strict, LiDAR-free, load {load_s:.0f} s, one refine {step_s:.0f} s, "
          f"use_cem={rec['use_cem']} cem {rec['cem_score']} anchor {rec['anchor_score']} "
          f"shift {rec['cem_shift_m']}, deterministic")


# ---------------------------------------------------------------- R1.3 oracle edges

def test_oracle_projection_roundtrip():
    world = ms.World()
    car = ms.Car.spawn(world, "hydra_mdp")
    for cam in ms.rover_cams("hydra_mdp", True):
        origin, cf, cl, up3 = ms.cam_frame(car, cam)
        for (i, j) in ((10, cam.height - 5), (cam.width // 2, cam.height // 2 + 40), (cam.width - 7, cam.height - 60)):
            U, V = (i + 0.5 - cam.cx) / cam.fx, (j + 0.5 - cam.cy) / cam.fy
            d = cf + U * (-cl) - V * up3  # Renderer.rays
            pt = origin + 7.3 * d / np.linalg.norm(d)
            uv, depth = oracle_edges.project(pt[None], car, cam)
            assert abs(uv[0, 0] - i) < 1e-6 and abs(uv[0, 1] - j) < 1e-6 and depth[0] > 0, (cam.name, uv, i, j)
    print("ok R1.3 projection: inverse of Renderer.rays to 1e-6 px on l0 / f0 / r0")


def test_oracle_overlay_geometry():
    world = ms.World()
    car = ms.Car.spawn(world, "hydra_mdp")
    geom = oracle_edges.EdgeGeometry(world, 0.25)
    # the strips sit at |lat| = half - 0.55 +- 0.125 from the centreline
    q = world.project(float(geom.sides[0][0][100, 0]), float(geom.sides[0][0][100, 2]))
    assert abs(q["dist"] - (world.half - 0.55 - 0.125)) < 0.05, q["dist"]
    cams = {c.name: c for c in ms.rover_cams("hydra_mdp", True)}
    f0 = cams["cam_f0"]
    img = oracle_edges.overlay(np.zeros((f0.height, f0.width, 3), np.uint8), geom, car, f0)
    white = img[..., 0] > 128
    assert white.sum() > 200, white.sum()
    rows = np.nonzero(white.any(1))[0]
    horizon = f0.cy - f0.fy * math.tan(math.radians(f0.pitch_deg))  # the camera looks 1.45 deg down
    assert rows.min() > horizon - f0.fy * math.tan(math.radians(3.0)), (rows.min(), horizon)  # ground, not sky
    both = [r for r in rows if white[r, :int(f0.cx)].any() and white[r, int(f0.cx):].any()]
    assert both, "one line left and one right of the image centre"
    for name in ("cam_l0", "cam_r0"):
        side = oracle_edges.overlay(np.zeros((cams[name].height, cams[name].width, 3), np.uint8), geom, car, cams[name])
        assert (side[..., 0] > 128).sum() > 50, name
    print(f"ok R1.3 overlay: lines at |lat| = half - 0.55 m, on the ground, either side of f0 ({int(white.sum())} px), "
          "visible in l0 / r0")


def test_oracle_lap():
    seen = []

    class P(StandIn):
        def step(self, history, ego):
            f = history[-1]
            seen.append({k: int((v[..., 0] > 200).sum()) for k, v in f.items()})
            return super().step(history, ego)
    res, log, trace, frames = lap("hydra_mdp", P("hydra_mdp"), ORACLE_EDGES="1")
    tag = "hydra_mdp_openscene_v3_oracleedges_diag"
    assert res["output_tag"] == tag and list(trace["cars"]) == [tag] and all(f.startswith(tag) for f in frames)
    assert res["diagnostic"] is True and log["diagnostic"] is True and "oracle" in log["privileged_input"]
    assert "DIAGNOSTIC" in log["round1_label"] and log["round1_params"]["oracle_edge_w_m"] == 0.25
    assert all(s["cam_f0"] > 100 for s in seen), seen[:3]
    # the same lap without the overlay: the planner's frames have no white pixels; ego / command identical
    seen_off = []

    class Q(StandIn):
        def step(self, history, ego):
            seen_off.append({k: int((v[..., 0] > 200).sum()) for k, v in history[-1].items()})
            return super().step(history, ego)
    q = Q("hydra_mdp")
    p2 = StandIn("hydra_mdp")
    lap("hydra_mdp", q)
    lap("hydra_mdp", p2, ORACLE_EDGES="1")
    assert all(s["cam_f0"] == 0 for s in seen_off)
    assert q.egos == p2.egos, "the overlay changes the images only"
    print(f"ok R1.3 lap: _oracleedges_diag tag on trace / frames, diagnostic: true + privileged_input, white edge "
          f"pixels in every planner frame (f0 min {min(s['cam_f0'] for s in seen)}), ego status unchanged")


def test_oracle_real_render():
    if os.environ.get("R1_REAL_RENDER", "1") == "0":
        print("skip real render")
        return
    world = ms.World()
    car = ms.Car.spawn(world, "hydra_mdp")
    rend = ms.Renderer(world, JOB / "cache" / "mars")
    cam = [c for c in ms.rover_cams("hydra_mdp", True) if c.name == "cam_f0"][0]
    # tiny copy of f0 (1/8 size, same field of view): the Python ray-march renderer is too slow at 960x512 on a loaded box
    s = 8
    cam = dataclasses.replace(cam, width=cam.width // s, height=cam.height // s, fx=cam.fx / s, fy=cam.fy / s,
                              cx=cam.cx / s, cy=cam.cy / s)
    raw = rend.render(car, cam)
    over = oracle_edges.OracleEdgeRenderer(rend, world, 0.25).render(car, cam)
    diff = np.abs(over.astype(int) - raw.astype(int)).sum(-1) > 30
    outp = Path(os.environ.get("R1_PNG_DIR", tempfile.gettempdir())) / "r1_oracle_f0.png"
    ms.save_png(np.concatenate([raw, over], axis=0), outp)
    assert diff.sum() > 100, int(diff.sum())  # 187 px at 120x64
    print(f"ok R1.3 real Hellas f0 render (120x64): {int(diff.sum())} px changed; raw over overlay saved to {outp}")


# ---------------------------------------------------------------- fairness / physics

def test_physics_and_inputs_unchanged():
    world = ms.World()
    assert world.g == 3.71 and abs(world.mu_road - 0.72) < 1e-12
    a, a_max = ms.grip_accel(1.0, 0.0, world.mu_road, world.g)
    assert abs(a - 0.45 * 0.72 * 3.71) < 1e-12 and abs(a_max - 0.72 * 3.71) < 1e-12  # 0.45 drive factor, ~1.2 m/s^2
    for mod in ("round1.py", "ego_cf.py", "toad_refiner.py"):
        text = (JOB / mod).read_text()
        for forbidden in ("centreline_projection", "target_point", "carla_target_point", "lidar_pc=", "world.project("):
            assert forbidden not in text, (mod, forbidden)
    text = (JOB / "oracle_edges.py").read_text()
    assert "DIAGNOSTIC" in text and "steer" not in text.split('"""')[-1]
    print("ok fairness: g 3.71, grip 0.72, 0.45 drive factor; R1.1 / R1.2 read no route / target / centreline / LiDAR; "
          "no arm computes steer / throttle / brake")


def test_registry_addon():
    assert "toad" not in registry.names() and "toad" in registry.ADDONS
    assert registry.expected_files("toad") == [f"toad/{toad_refiner.CKPT_FILE}"]
    assert registry.known_digests()[f"toad/{toad_refiner.CKPT_FILE}"] == toad_refiner.CKPT_SHA256
    assert registry.ADDONS["toad"][0].url == toad_refiner.CKPT_URL
    assert not any(p.startswith("toad/") for p in registry.expected_files("all"))
    print("ok registry: ROVER=toad add-on (url + sha256), not part of names() or all")


def test_main_meta():
    rover = "hydra_mdp"
    real_run_mars, real_job = infer.run_mars, infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "out").mkdir()
            infer.JOB = job
            (job / "out" / "manifest.json").write_text(json.dumps({"rovers": {f"{rover}_openscene_v3": {"old": True}}}))
            infer.run_mars = lambda r, cache, out: {"state": "loaded", "mode": "mars", "commands_fed": []}
            with env(MODE="mars", ROVER=rover, **{**V3, "ORACLE_EDGES": "1"}), contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            manifest = json.loads((job / "out" / "manifest.json").read_text())["rovers"]
            meta = (job / "out" / f"run_meta_{rover}_openscene_v3_oracleedges_diag.txt").read_text()
    finally:
        infer.run_mars, infer.JOB = real_run_mars, real_job
    assert sorted(manifest) == [f"{rover}_openscene_v3", f"{rover}_openscene_v3_oracleedges_diag"]
    assert manifest[f"{rover}_openscene_v3"] == {"old": True}
    assert "round1_arm=oracle_edges\n" in meta and "diagnostic=1\n" in meta and "setup=v3\n" in meta, meta
    print("ok main(): an arm writes rovers.<tag>_oracleedges_diag + run_meta with round1_arm / diagnostic; v3 kept")


TESTS = [test_switches_and_names, test_main_meta, test_ego_cf_unit, test_forward_rule_edges, test_ego_cf_laps,
         test_a8_sweep_lap_is_baseline, test_toad_lap_with_fake_scorer, test_hydra_topk_export,
         test_oracle_projection_roundtrip, test_oracle_overlay_geometry, test_oracle_lap,
         test_physics_and_inputs_unchanged, test_registry_addon, test_oracle_real_render, test_toad_real_scorer]

if __name__ == "__main__":
    pick = set(sys.argv[1:])
    for t in TESTS:
        if not pick or t.__name__ in pick:
            t()
    print("all round-1 tests passed" if not pick else "selected round-1 tests passed")
