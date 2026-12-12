#!/usr/bin/env python3
"""Local CPU tests for SETUP=v3 (setup_v2.py, tracking.py, lap_policy.py, infer.py): the seven review fixes, that Mars
physics / gravity / the 0.45 drive factor are unchanged, and that v1 / v2 are unchanged by it. Stand-in planners only.

  PYTHONPATH=/workspace/range-plans/setup-v2/overlay /workspace/range-video/venv/bin/python gpu_jobs/mars-three/test_setup_v3.py
(the underwood world is tested by test_setup_v3_underwood.py, its own process)"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import types
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import lap_policy  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
import setup_v2  # noqa: E402
import tracking  # noqa: E402
from test_mars_finish import env  # noqa: E402
from test_setup_v2 import RecordingRenderer, centreline_plan  # noqa: E402

def run(rover, planner, renderer=None, **envv):
    """test_setup_v2.run, but reads whichever trace file the setup writes (trace_v3.json under SETUP=v3)."""
    with env(**envv), tempfile.TemporaryDirectory(prefix="mars-v3-") as tmp, contextlib.redirect_stdout(io.StringIO()):
        out = Path(tmp)
        (out / "frames").mkdir()
        res = infer.run_mars(rover, cache=JOB / "cache", out=out, planner=planner, renderer=renderer or RecordingRenderer())
        files = sorted(p.name for p in out.iterdir())
        log = json.loads((out / f"mars_{res.get('output_tag', rover)}.json").read_text())
        name = "trace_v3.json" if (out / "trace_v3.json").exists() else "trace_v2.json"
        trace = json.loads((out / name).read_text()) if (out / name).exists() else None
    return res, log, files, trace


V3 = dict(SETUP="v3", ROUTE_CMD=None, PLAN_HOLD=None, SAME_START="1")


def straight_path(speed: float, n: int = 8, dt: float = 0.5, yaw: float = 0.0):
    """Plan polyline of a rover at the origin heading `yaw`, going straight at `speed` (plant: forward = -sin, -cos)."""
    fx, fz = -math.sin(yaw), -math.cos(yaw)
    traj = torch.tensor([[[speed * dt * k, 0.0, 0.0] for k in range(1, n + 1)]])
    return tracking.plan_polyline((0.0, 0.0, yaw), traj, dt)


# ---------------------------------------------------------------- setup plumbing

def test_setup_names_and_start_v():
    with env(SETUP=None):
        assert setup_v2.setup() == "v1" and not setup_v2.is_v2() and not setup_v2.is_v3()
    with env(SETUP="v2", START_V=None, WARMUP_S=None):
        assert setup_v2.is_v2() and not setup_v2.is_v3() and setup_v2.suffix() == "_v2"
        assert setup_v2.track_horizon_s() == 0.5 and setup_v2.params()["setup"] == "v2"
        assert "crawl_m" not in setup_v2.params()
        for bad in ("4.9", "0", "8.1"):
            with env(START_V=bad):
                try:
                    setup_v2.start_v()
                except SystemExit:
                    pass
                else:
                    raise AssertionError(f"v2 must refuse START_V={bad}")
    with env(SETUP="v3", START_V=None, WARMUP_S=None):
        assert setup_v2.is_v2() and setup_v2.is_v3() and setup_v2.suffix() == "_v3"
        assert setup_v2.track_horizon_s() == 2.0 and setup_v2.start_v() == 6.0
        assert setup_v2.params()["setup"] == "v3" and setup_v2.params()["crawl_s"] == 120.0
        for ok in ("0", "2.5", "4.9", "5", "8"):
            with env(START_V=ok):
                assert setup_v2.start_v() == float(ok)
        for bad in ("-0.1", "8.1", "x"):
            with env(START_V=bad):
                try:
                    setup_v2.start_v()
                except SystemExit:
                    pass
                else:
                    raise AssertionError(f"v3 must refuse START_V={bad}")
        with env(START_V="0"):
            assert setup_v2.suffix() == "_v3_sv0"
            assert route.output_tag("hydra_mdp", "auto") == "hydra_mdp_openscene_v3_sv0"
        with env(START_V="3.5", WARMUP_S="3"):
            assert route.output_tag("vad", "auto") == "vad_nusc3s_v3_sv3p5_wu3"
        assert route.output_tag("ltf", "turn") == "ltf_turn_v3"
        assert route.world_file("trace_v3.json") == "trace_v3.json"
    with env(SETUP="v4"):
        try:
            setup_v2.setup()
        except SystemExit:
            pass
        else:
            raise AssertionError("SETUP=v4 must be refused")
    print("ok setup: v1 / v2 / v3; v3 names <rover>_<rule>_v3 (+_sv0 _wu3); START_V 0..8 only under v3 (F7)")


# ---------------------------------------------------------------- F1 road height

def test_f1_road_height_interpolation():
    w = ms.World()
    assert w.road_h_interp is False
    samples = w.s["roadH"]
    # default: the viewer's staircase, bit for bit (nearest 2 m sample)
    q = w.project(float(w.s["x"][10]) + 0.3 * float(w.s["tx"][10]), float(w.s["z"][10]) + 0.3 * float(w.s["tz"][10]))
    assert q["roadH"] == float(samples[10])

    def road_h_profile(interp):
        w.road_h_interp = interp
        out, s = [], 0.0
        while s < 70.0:
            x, z = route.centreline_point(w, s)
            out.append((s, w.project(x, z)["roadH"]))
            s += 0.05
        w.road_h_interp = False
        return out

    stair, smooth = road_h_profile(False), road_h_profile(True)
    jump_stair = max(abs(b[1] - a[1]) for a, b in zip(stair, stair[1:]))
    jump_smooth = max(abs(b[1] - a[1]) for a, b in zip(smooth, smooth[1:]))
    assert jump_stair > 0.04, jump_stair   # the 0.04-0.09 m steps the plant penalises (rise > 0.04 in one tick)
    assert jump_smooth < 0.005, jump_smooth  # 0.05 m of travel: grade <= ~0.05 -> <= 0.0025
    # exact at the sample points, linear between, and the same total rise over the staircase zone
    w.road_h_interp = True
    for i in (0, 5, 17, 28, 100, w.n - 1):
        assert abs(w.project(float(w.s["x"][i]), float(w.s["z"][i]))["roadH"] - float(samples[i])) < 1e-9, i
    i = 12
    mx = 0.5 * (float(w.s["x"][i]) + float(w.s["x"][i + 1])) ; mz = 0.5 * (float(w.s["z"][i]) + float(w.s["z"][i + 1]))
    assert abs(w.project(mx, mz)["roadH"] - 0.5 * (float(samples[i]) + float(samples[i + 1]))) < 1e-3  # chord midpoint, tangent projection
    # the loop wraps: continuous across the closing segment
    last = w.n - 1
    xa, za = float(w.s["x"][last]), float(w.s["z"][last])
    xb, zb = float(w.s["x"][0]), float(w.s["z"][0])
    ha = w.project(xa + 0.9 * (xb - xa), za + 0.9 * (zb - za))["roadH"]
    hb = w.project(xa + 0.1 * (xb - xa), za + 0.1 * (zb - za))["roadH"]
    assert abs(ha - hb) < abs(float(samples[last]) - float(samples[0])) + 1e-9 and abs(ha - float(samples[0])) < 0.1
    w.road_h_interp = False

    # the effect: full throttle from 6 m/s at s = 20 over the start hill. The staircase eats the speed
    # (report: 3.9 m/s at s = 56), the interpolated height keeps it (report: 7.9 m/s by s = 52).
    def speed_at(interp, s_end=52.0):
        w.road_h_interp = interp
        f = ms.centreline_spawn_fields(w, 28.0)  # s = 20
        car = ms.Car(id="ltf", x=f["x"], z=f["z"], yaw=f["yaw"], v=6.0, h=f["h"], prevH=f["h"], prevS=f["s"])
        for _ in range(60 * 30):
            ms.step_car(car, w, 0.0, 1.0, 0.0, ms.TICK)
            if w.project(car.x, car.z)["s"] >= s_end:
                break
        w.road_h_interp = False
        return car.v

    v_stair, v_smooth = speed_at(False), speed_at(True)
    assert v_stair < 5.0 and v_smooth > 6.5, (v_stair, v_smooth)
    print(f"ok F1: max roadH jump per 0.05 m: staircase {jump_stair:.3f} m -> interpolated {jump_smooth:.4f} m; "
          f"full throttle from 6 m/s at s=20 reaches s=52 at {v_stair:.1f} m/s (stairs) vs {v_smooth:.1f} m/s (interpolated)")


def test_physics_constants_unchanged():
    w = ms.World()
    assert w.g == 3.71 and w.mu_road == 0.72
    a, a_max = ms.grip_accel(1.0, 0.0, w.mu_road, w.g)
    assert abs(a - 0.45 * 0.72 * 3.71) < 1e-12 and abs(a - 1.2020) < 1e-3, a  # the 0.45 drive factor: ~1.2 m/s^2
    assert abs(a_max - 0.72 * 3.71) < 1e-12
    seen = []

    def planner(wd, car, ego):
        seen.append(ego)
        tr, e = centreline_plan(6.0)(wd, car, ego)
        return tr[:, :6], e

    run("vad", planner, SETUP="v3", STEPS="2", SAME_START="1", ROUTE_CMD=None)
    assert seen[0]["gravity"] == 3.71  # Mars gravity still reaches the VAD / UniAD / SSR CAN-bus input
    print("ok physics: g 3.71, mu 0.72, drive factor 0.45 (1.202 m/s^2), CAN-bus gravity 3.71 under v3")


# ---------------------------------------------------------------- F2 speed horizon

def flat_car(w, v: float, s0: float | None = None):
    """A rover on the centreline where the road is level (slope term ~0), so the speed test sees only the plan."""
    best = None
    for s in ([s0] if s0 is not None else [100.0 + 5.0 * k for k in range(60)]):
        f = ms.centreline_spawn_fields(w, (ms.FINISH_S - s) % w.length)
        c = ms.Car(id="ltf", x=f["x"], z=f["z"], yaw=f["yaw"], v=v, h=f["h"], prevH=f["h"], prevS=f["s"])
        sl = abs(ms.slope_along(w, c.x, c.z, c.yaw))
        if best is None or sl < best[0]:
            best = (sl, c)
    return best[1]


def test_f2_speed_horizon():
    w = ms.World()
    w.road_h_interp = True
    car = flat_car(w, 1.0)
    # the plan hydra gave at low speed in the review: 0.7 m/s over the first 0.5 s, then it speeds up
    xs = [0.35, 0.90, 1.60, 2.40, 3.30, 4.30, 5.40, 6.60]
    traj = torch.tensor([[[x, 0.0, 0.0] for x in xs]])
    path = tracking.plan_polyline((car.x, car.z, car.yaw), traj, 0.5)
    a2 = tracking.path_action(path, w, car, v3=False)
    a3 = tracking.path_action(path, w, car, v3=True)
    assert a2["a_need"] < -0.5 and a2["applied"][2] > 0.1, a2  # v2: asks the rover to slow down
    assert a3["a_need"] > 0.0 and a3["applied"][2] == 0.0 and a3["applied"][1] > 0.0, a3  # v3: speeds up with the plan
    assert a3["horizon_s"] == 2.0
    # near the end of a plan the horizon shrinks to the plan's end but never below 0.5 s
    assert a3["horizon_s"] == 2.0
    end_x, end_z = path["pts"][-2]  # 0.5 s before the plan ends
    car_end = ms.Car(id="ltf", x=end_x, z=end_z, yaw=car.yaw, v=1.0)
    late = tracking.path_action(path, w, car_end, v3=True)
    assert 0.4 <= late["horizon_s"] <= 0.6, late["horizon_s"]
    w.road_h_interp = False
    print(f"ok F2: slow-prefix plan a_need {a2['a_need']:.2f} (v2, brake {a2['applied'][2]:.2f}) -> "
          f"{a3['a_need']:.2f} (v3, throttle {a3['applied'][1]:.2f}); horizon {late['horizon_s']} s at the plan's end")


# ---------------------------------------------------------------- F3 look-ahead

def test_f3_euclid_lookahead():
    w = ms.World()
    # SGDrive at rest: x(1.0 s) < x(0.5 s), the plan's first poses step backwards, then it accelerates
    xs = [0.41, -1.34, -0.33, 0.96, 2.13, 3.5, 5.6, 7.86]
    traj = torch.tensor([[[x, 0.0, 0.0] for x in xs]])
    path = tracking.plan_polyline((0.0, 0.0, 0.0), traj, 0.5)
    car = ms.Car(id="sgdrive", x=0.0, z=0.0, yaw=0.0, v=0.0)
    v2 = tracking.path_action(path, w, car, v3=False)
    v3 = tracking.path_action(path, w, car, v3=True)
    d2 = math.hypot(*v2["lookahead_target"])
    d3 = math.hypot(*v3["lookahead_target"])
    assert d2 < 2.0, d2        # arc length 4 m runs out inside the back-and-forth: target close to the rover
    assert abs(d3 - 4.0) < 1e-6 and v3["lookahead_kind"] == "euclid", (d3, v3)
    assert v3["lookahead_target"][0] > 3.9  # 4 m ahead, forward of the rover
    # geometry of point_at_distance
    p = straight_path(2.0)  # 8 poses over 8 m
    proj = tracking.project(p, 0.0, -1.0)
    x, z, kind = tracking.point_at_distance(p, proj, 0.0, -1.0, 4.0)
    assert kind == "euclid" and abs(x) < 1e-9 and abs(z - (-5.0)) < 1e-9, (x, z, kind)
    # a lateral offset: the circle crossing, not the arc, sets the point
    proj = tracking.project(p, 1.0, -1.0)
    x, z, kind = tracking.point_at_distance(p, proj, 1.0, -1.0, 4.0)
    assert abs(math.hypot(x - 1.0, z + 1.0) - 4.0) < 1e-9 and z < -1.0
    # plan shorter than the look-ahead: its farthest point ("short"); a plan that stays at the rover: no target
    short = straight_path(0.5)  # 2 m long
    proj = tracking.project(short, 0.0, 0.0)
    x, z, kind = tracking.point_at_distance(short, proj, 0.0, 0.0, 4.0)
    assert kind == "short" and abs(z - (-2.0)) < 1e-9
    parked = tracking.plan_polyline((0.0, 0.0, 0.0), torch.zeros((1, 8, 3)), 0.5)
    assert tracking.point_at_distance(parked, tracking.project(parked, 0.0, 0.0), 0.0, 0.0, 4.0) is None
    stop = tracking.path_action(parked, w, ms.Car(id="x", x=0.0, z=0.0, yaw=0.0, v=2.0), v3=True)
    assert stop["applied"][0] == 0.0 and stop["steer_from"] == "none"
    print(f"ok F3: SGDrive-style plan: look-ahead target {d2:.2f} m (arc) -> {d3:.2f} m (straight line); "
          "circle crossing, short plan and parked plan handled")


# ---------------------------------------------------------------- F4 crawl stop

def test_f4_crawl_rule():
    def drive(policy, v, rows=400, dt=0.5):
        car = types.SimpleNamespace(x=0.0, z=0.0, v=v, finished=None, onRoad=True, traveled=0.0)
        mon = lap_policy.LapMonitor(policy, dt)
        q = {"dist": 0.0, "lateral": 0.0, "s": 0.0}
        for k in range(rows):
            car.z -= v * dt
            r = mon.update(k, car, q, 1.0, False)  # the plan asks to accelerate: neither stalled nor out of bounds
            if r:
                return r, k
        return None, rows

    with env(CRAWL_M=None, CRAWL_S=None):
        p2, p3 = lap_policy.LapPolicy.from_env(), lap_policy.LapPolicy.from_env(crawl=True)
    assert p2.crawl_m == 0 and "crawl_m" not in p2.as_dict()  # v1 / v2: no crawl rule, policy dict unchanged
    assert p3.crawl_m == 30.0 and p3.crawl_s == 120.0 and p3.as_dict()["crawl_s"] == 120.0
    r, k = drive(p3, 0.2)        # 24 m in 120 s
    assert r == "crawl" and k == 240, (r, k)  # the first row with a full 120 s window behind it
    assert drive(p3, 0.3)[0] is None          # 36 m in 120 s: slow but moving
    assert drive(p2, 0.2)[0] == "immobile" or drive(p2, 0.2)[0] is None
    assert drive(p2, 0.2, rows=300)[0] is None  # v2 policy never says crawl
    # 30 m is the line: 0.25 m/s = 30 m in 120 s is not under it
    assert drive(p3, 0.2501)[0] is None
    # integrated: a stand-in plan at 0.15 m/s from a warm start: v3 ends the lap with "crawl", v2 runs on
    slow = centreline_plan(0.15)
    r3, log3, _, _ = run("ltf", slow, SETUP="v3", STEPS="finish", MAX_STEPS="1800", SAME_START="1", ROUTE_CMD=None)
    r2, log2, _, _ = run("ltf", slow, SETUP="v2", STEPS="finish", SAME_START="1", ROUTE_CMD=None)
    assert r3["stop_reason"] == "crawl" and 1200 <= r3["steps"] < 1300, (r3["stop_reason"], r3["steps"])
    assert r2["stop_reason"] != "crawl" and r2["steps"] > 3 * r3["steps"], (r2["stop_reason"], r2["steps"])  # v2 crawls on (here until "immobile")
    assert log3["lap_events"]["policy"]["crawl_m"] == 30.0 and "crawl_m" not in log2["lap_events"]["policy"]
    print(f"ok F4: crawl at 0.2 m/s stops at row {k} (120 s), 0.3 m/s runs on; slow stand-in lap: v3 stop_reason "
          f"{r3['stop_reason']} after {r3["steps"]} plant steps, v2 crawls on {r2['steps']} steps ({r2['stop_reason']})")


# ---------------------------------------------------------------- F5 plan-following metric

def test_f5_plan_follow_metric():
    # unit: plan straight ahead at 4 m/s; the rover (yaw 0 -> forward is -z, left is -x) is 0.8 m short and 0.3 left
    path = straight_path(4.0)
    plan = {"step": 0, "path": path, "anchor": (0.0, 0.0, 0.0)}
    car = types.SimpleNamespace(x=-0.3, z=-(2.0 - 0.8), yaw=0.0)
    r = infer._plan_follow(plan, car, 0, 0.5, exec_m=1.1)
    assert abs(r["lon_m"] + 0.8) < 1e-9 and abs(r["lat_m"] - 0.3) < 1e-9, r
    assert abs(r["err_m"] - math.hypot(0.8, 0.3)) < 1e-4 and r["plan_m"] == 2.0 and r["exec_m"] == 1.1
    car_r = types.SimpleNamespace(x=0.3, z=-2.0, yaw=0.0)
    assert infer._plan_follow(plan, car_r, 0, 0.5, 2.0)["lat_m"] < 0  # right of the plan
    # a plan the plant can follow vs one it cannot (6 m/s plan from rest: 1.2 m/s^2 drive)
    ok, log_ok, _, _ = run("ltf", centreline_plan(3.0), SETUP="v3", STEPS="30", SAME_START="1", START_V="3", ROUTE_CMD=None)
    bad, log_bad, _, _ = run("ltf", centreline_plan(9.0), SETUP="v3", STEPS="30", SAME_START="1", START_V="0", ROUTE_CMD=None)
    pf_ok, pf_bad = ok["plan_follow"], bad["plan_follow"]
    assert pf_ok["rows"] == 30 - 4 and pf_bad["rows"] == 30 - 4, (pf_ok, pf_bad)
    assert pf_ok["median_err_m"] < 0.15, pf_ok
    assert pf_bad["mean_err_m"] > 5 * pf_ok["mean_err_m"] and pf_bad["mean_lon_m"] < -1.0, (pf_ok, pf_bad)
    assert pf_bad["frac_short_gt_0p1m"] > 0.9 and pf_bad["exec_over_plan"] < 0.8, pf_bad
    assert all("plan_follow" in r for r in log_ok["steps"]) and log_ok["plan_follow"] == pf_ok
    assert "plan_follow" not in run("ltf", centreline_plan(3.0), SETUP="v2", STEPS="3", SAME_START="1", ROUTE_CMD=None)[0]
    print(f"ok F5: plan_follow reachable plan median {pf_ok['median_err_m']} m (exec/plan {pf_ok['exec_over_plan']}); "
          f"unreachable plan mean {pf_bad['mean_err_m']} m, mean lon {pf_bad['mean_lon_m']} m, "
          f"exec/plan {pf_bad['exec_over_plan']}")


# ---------------------------------------------------------------- F6 brake / steer coordination

def test_f6_brake_steer_coordination():
    w = ms.World()
    f = ms.centreline_spawn_fields(w, 20.0)
    car = ms.Car(id="ltf", x=f["x"], z=f["z"], yaw=f["yaw"], v=6.0, h=f["h"])
    q = w.project(car.x, car.z)
    mu, _ = ms.mu_here(w, q["dist"], w.height(car.x, car.z), q["roadH"], q["ground"])
    a_max = max(0.45, mu * w.g)

    def lat_after(steer, throttle, brake):
        """The plant's lateral grip left with these inputs (step_car's lat_max) and what the steering asks for."""
        ax, _ = ms.grip_accel(throttle, brake, mu, w.g)
        lat_max = math.sqrt(max(0.0, a_max * a_max - min(a_max, abs(ax)) ** 2))
        a_lat = abs(car.v * car.v * math.tan(steer * ms.max_wheel(car.v)) / ms.WHEELBASE)
        return lat_max, a_lat

    # straight steering: braking is exactly as hard as before (the plant clamps brake >= 0.833 at -a_max anyway)
    thr, brk, info = tracking.coordinate(w, car, 0.0, 0.0, 1.0)
    assert brk == 1.0 / 1.2 or abs(brk - 1.0 / 1.2) < 1e-12
    assert abs(ms.grip_accel(thr, brk, mu, w.g)[0] - ms.grip_accel(0.0, 1.0, mu, w.g)[0]) < 1e-9
    # hard steering + full brake: v2 leaves no lateral grip (the yaw rate freezes), v3 leaves what the steering needs
    lm0, al0 = lat_after(0.4, 0.0, 1.0)
    thr, brk, info = tracking.coordinate(w, car, 0.4, 0.0, 1.0)
    lm1, al1 = lat_after(0.4, thr, brk)
    assert lm0 < 1e-9 < al0, (lm0, al0)               # v2: no lateral grip while braking flat out
    assert lm1 >= al1 - 1e-9 and brk < 1.0 / 1.2 and info["cap"] == round(brk, 4), (lm1, al1, brk)
    assert brk > 0.2  # still braking, just not at the friction limit
    brk_cap = brk
    # saturated steer at speed: asks for more than the grip -> coast (never accelerate or add anything)
    thr, brk, info = tracking.coordinate(w, car, 1.0, 1.0, 0.0)
    assert brk == 0.0 and thr <= 1.0
    thr2, brk2, _ = tracking.coordinate(w, car, 1.0, 0.0, 1.0)
    assert thr2 == 0.0 and brk2 <= 1.0 / 1.2 and brk2 < 0.5
    # nothing below 0.4 m/s, no command -> nothing changes; it only ever reduces
    slow = ms.Car(id="ltf", x=f["x"], z=f["z"], yaw=f["yaw"], v=0.3, h=f["h"])
    assert tracking.coordinate(w, slow, 1.0, 0.2, 0.9)[:2] == (0.2, 0.9)
    for steer in (-1, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0):
        for t_, b_ in ((0.0, 1.0), (0.5, 0.0), (0.3, 0.6)):
            t2, b2, _ = tracking.coordinate(w, car, steer, t_, b_)
            assert 0.0 <= t2 <= t_ and 0.0 <= b2 <= b_, (steer, t_, b_, t2, b2)
    # through path_action: steer is the tracker's own, unchanged by the coordination
    path = straight_path(0.0)  # parked plan far from the rover's heading: brakes
    act = tracking.path_action(tracking.plan_polyline((car.x, car.z, car.yaw), torch.zeros((1, 8, 3)), 0.5), w, car, v3=True)
    assert act["applied"][0] == 0.0
    print(f"ok F6: flat-out brake with steer 0.4: lateral grip {lm0:.2f} -> {lm1:.2f} m/s^2 (needs {al1:.2f}); "
          f"brake {1/1.2:.2f} -> {brk_cap:.2f}; straight braking and steer values unchanged; only ever reduces")


# ---------------------------------------------------------------- F7 cold start

def test_f7_cold_start_arm():
    seen = []

    def planner(wd, car, ego):
        seen.append({"v": car.v, "ego": json.loads(json.dumps(ego)), "pose": (car.x, car.z)})
        return centreline_plan(3.0)(wd, car, ego)

    res, log, files, trace = run("sgdrive", planner, SETUP="v3", STEPS="6", SAME_START="1", START_V="0", ROUTE_CMD=None)
    assert res["output_tag"] == "sgdrive_openscene_v3_sv0" and res["start_v"] == 0.0 and res["setup"] == "v3"
    assert res["spawn"]["s"] == 32.0 and log["need_m"] == 16.0 + ms.World().length  # no extra warm-up distance at 0 m/s
    first = seen[0]
    assert first["v"] == 0.0 and first["ego"]["velocity"] == [0.0, 0.0] and first["ego"]["acceleration"] == [0.0, 0.0]
    assert first["ego"]["history"] == [[0.0, 0.0, 0.0]] * 4  # parked: four identical poses, like v1's cold start
    assert files == ["frames", f"mars_{res['output_tag']}.json", "trace_v3.json"], files
    assert trace["cars"][res["output_tag"]]["start"]["v"] == 0.0 and trace["setup"] == "v3"
    assert res["scored_start"]["step"] == 4 and res["warmup_rows"] == 4
    # START_V=3: partial speed, pre-roll 1.5 m apart, spawn 6 m earlier than the cold start
    seen.clear()
    res3, _, _, _ = run("sgdrive", planner, SETUP="v3", STEPS="3", SAME_START="1", START_V="3", ROUTE_CMD=None)
    assert res3["output_tag"].endswith("_v3_sv3") and abs(res3["spawn"]["s"] - 26.0) < 1.5
    assert [round(h[0], 6) for h in seen[0]["ego"]["history"]] == [-4.5, -3.0, -1.5, 0.0]
    print("ok F7: START_V=0 cold start under v3 (stationary history, s=32, <rover>_openscene_v3_sv0), START_V=3 pre-roll "
          "1.5 m apart; v2 still refuses < 5")


# ---------------------------------------------------------------- v3 laps, outputs, v2 unchanged

def test_v3_lap_outputs_and_fairness():
    seen = []

    def planner(wd, car, ego):
        seen.append(ego)
        return centreline_plan(5.0)(wd, car, ego)

    res, log, files, trace = run("ltf", planner, SETUP="v3", STEPS="40", SAME_START="1", ROUTE_CMD=None)
    tag = "ltf_openscene_v3"
    assert res["output_tag"] == tag and files == ["frames", f"mars_{tag}.json", "trace_v3.json"], files
    assert all(set(e) == {"command", "velocity", "acceleration", "history"} for e in seen)  # cameras + ego + command
    assert all(e["command"] in (route.LEFT, route.STRAIGHT, route.RIGHT) for e in seen)
    assert res["plan_hold_rows"] == 1 and res["model_call_steps"] == list(range(40))
    # F1 at work: the warm start survives the start hill (v2 loses ~0.9 m/s per step crossing)
    assert res["scored_start"]["v"] > 4.0, res["scored_start"]
    c0 = log["steps"][0]["controls"][0]
    assert c0["lookahead_kind"] == "euclid" and c0["horizon_s"] == 2.0 and "brake_cap" in c0
    assert abs(log["steps"][0]["plan_follow"]["err_m"]) < 0.5
    frames = sorted(p for p in res["frames"])
    assert any(f.endswith(f"{tag}_step39_cam_f0.png") for f in frames), frames  # last frame named by the row index
    # v2 on the same stand-in: no v3 keys, v2 policy, the staircase's warm-start loss
    r2, l2, f2, _ = run("ltf", centreline_plan(5.0), SETUP="v2", STEPS="40", SAME_START="1", ROUTE_CMD=None)
    assert f2 == ["frames", "mars_ltf_openscene_v2.json", "trace_v2.json"], f2
    assert "plan_follow" not in l2 and "plan_follow" not in l2["steps"][0] and "crawl_m" not in l2["lap_events"]["policy"]
    assert "lookahead_kind" not in l2["steps"][0]["controls"][0] and l2["setup"] == "v2"
    assert r2["scored_start"]["v"] < res["scored_start"]["v"], (r2["scored_start"], res["scored_start"])
    # SETUP=v3 sets the road-height flag only inside the lap; a fresh World is the viewer port again
    assert ms.World().road_h_interp is False
    print(f"ok v3 lap: outputs {tag}, trace_v3.json, fairness keys only; scored-start speed v3 "
          f"{res['scored_start']['v']} vs v2 {r2['scored_start']['v']} m/s on the same plan")


def test_main_v3_manifest_and_meta():
    rover = "ltf"
    real_run_mars, real_job = infer.run_mars, infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "out").mkdir()
            infer.JOB = job
            (job / "out" / "manifest.json").write_text(json.dumps({"rovers": {f"{rover}_openscene_v2": {"old": True}}}))
            infer.run_mars = lambda r, cache, out: {"state": "loaded", "mode": "mars", "commands_fed": [route.RIGHT]}
            with env(MODE="mars", ROVER=rover, SETUP="v3", ROUTE_CMD=None, START_V="0"), contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            manifest = json.loads((job / "out" / "manifest.json").read_text())["rovers"]
            meta = (job / "out" / f"run_meta_{rover}_openscene_v3_sv0.txt").read_text()
    finally:
        infer.run_mars, infer.JOB = real_run_mars, real_job
    assert sorted(manifest) == [f"{rover}_openscene_v2", f"{rover}_openscene_v3_sv0"] and manifest[f"{rover}_openscene_v2"] == {"old": True}
    assert "setup=v3\n" in meta and "start_v=0.0\n" in meta and "crawl_s=120.0\n" in meta, meta
    print("ok main(): SETUP=v3 writes rovers.<rover>_openscene_v3_sv0 + run_meta with the v3 parameters; v2 entries kept")


def main() -> None:
    test_setup_names_and_start_v()
    test_f1_road_height_interpolation()
    test_physics_constants_unchanged()
    test_f2_speed_horizon()
    test_f3_euclid_lookahead()
    test_f4_crawl_rule()
    test_f5_plan_follow_metric()
    test_f6_brake_steer_coordination()
    test_f7_cold_start_arm()
    test_v3_lap_outputs_and_fairness()
    test_main_v3_manifest_and_meta()
    print("test_setup_v3 OK")


if __name__ == "__main__":
    main()
