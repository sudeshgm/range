#!/usr/bin/env python3
"""Local CPU tests for SETUP=v2 (setup_v2.py): command rule, replanning cadence + path tracking, warm-start history,
camera pose, output names, and that v1 (SETUP unset) is unchanged. Stand-in planners only; nothing in out/ is touched.

  /workspace/range-video/venv/bin/python gpu_jobs/mars-three/test_setup_v2.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import architecture  # noqa: E402
import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
import setup_v2  # noqa: E402
import tracking  # noqa: E402
from test_mars_finish import env  # noqa: E402

LEFT, STRAIGHT, RIGHT, UNKNOWN = route.LEFT, route.STRAIGHT, route.RIGHT, route.UNKNOWN
NUSC_ROVERS = ("vad", "uniad", "ssr", "law", "sparsedrive", "diffusiondrive_nusc")


def centreline_plan(speed: float):
    """Stand-in planner (test only): 8 poses along the continuous centreline at `speed`, from the ego's projection."""
    def plan(world, car, ego):  # noqa: ARG001
        s0 = route.centreline_projection(world, car.x, car.z)[0]
        fx, fz, lx, lz = infer._basis(car.yaw)
        poses = []
        for k in range(1, 9):
            x, z = route.centreline_point(world, s0 + speed * 0.5 * k)
            dx, dz = x - car.x, z - car.z
            poses.append([dx * fx + dz * fz, dx * lx + dz * lz, 0.0])
        return torch.tensor([poses], dtype=torch.float32), {}
    return plan


class RecordingRenderer:
    """Blank frames; remembers the car pose of every render (to check which poses history frames come from)."""
    device = "cpu"

    def __init__(self):
        self.poses = []

    def render(self, car, cam):
        self.poses.append((round(car.x, 6), round(car.z, 6), round(car.yaw, 6)))
        return np.zeros((cam.height, cam.width, 3), np.uint8)


def run(rover, planner, renderer=None, **envv):
    with env(**envv), tempfile.TemporaryDirectory(prefix="mars-v2-") as tmp, \
            contextlib.redirect_stdout(io.StringIO()):
        out = Path(tmp)
        (out / "frames").mkdir()
        res = infer.run_mars(rover, cache=JOB / "cache", out=out, planner=planner,
                             renderer=renderer or RecordingRenderer())
        files = sorted(p.name for p in out.iterdir())
        log = json.loads((out / f"mars_{res.get('output_tag', rover)}.json").read_text())
        trace_v2 = json.loads((out / "trace_v2.json").read_text()) if (out / "trace_v2.json").exists() else None
    return res, log, files, trace_v2


# ---------------------------------------------------------------- 1. command rule

def start_index(world):
    car = ms.Car.spawn(world, "ltf")
    return world.project_index(car.x, car.z)


def test_openscene_profile():
    """The 946 m loop from the same start (s = 32): OpenScene's 20 m / +-2 m rule in the centreline frame."""
    w = ms.World()
    with env(SAME_START="1"):
        i0 = start_index(w)
    segs = route.command_profile(w, i0, "openscene")
    got = [(g["command"], g["from_m"], g["to_m"]) for g in segs]
    assert got == [("right", 0.0, 28.0), ("straight", 28.0, 306.0), ("right", 306.0, 368.0),
                   ("straight", 368.0, 488.0), ("right", 488.0, 550.0), ("straight", 550.0, 826.0),
                   ("right", 826.0, w.length)], got
    right = sum(b - a for c, a, b in got if c == "right") / w.length
    assert abs(right - 0.2756) < 5e-4, right  # report: 27.5 %; the default turn rule (30 m / 8 deg) gives 64.5 %
    turn = route.command_profile(w, i0, "turn")
    turn_right = sum(g["to_m"] - g["from_m"] for g in turn if g["command"] == "right") / w.length
    assert abs(turn_right - 0.6458) < 1e-3, turn_right
    print(f"ok openscene profile: {route.format_command_profile(w, i0, 'openscene')} (turn 30 m: RIGHT "
          f"{100 * turn_right:.1f}%)")


def test_openscene_ignores_ego_offset_and_heading():
    """The command depends on the route only: the same projected point gives the same command for any lateral offset
    (within the lane) and heading error. The v1 ego-frame rule (navsim4) does not, which is what leaked lane-keeping."""
    w = ms.World()
    s = w.s
    leaks = 0
    for i in range(0, w.n, 3):
        yaw = math.atan2(-s["tx"][i], -s["tz"][i])
        base = route.openscene_command(w, types.SimpleNamespace(x=float(s["x"][i]), z=float(s["z"][i]), yaw=yaw))
        ref_lat = route.centreline_frame_lateral(w, float(s["x"][i]), float(s["z"][i]), 20.0)
        for lat in (-3.0, -1.0, 1.0, 3.0):
            for dyaw in (-0.3, 0.0, 0.3):
                x, z = float(s["x"][i] + s["lx"][i] * lat), float(s["z"][i] + s["lz"][i] * lat)
                car = types.SimpleNamespace(x=x, z=z, yaw=yaw + dyaw)
                lat_here = route.centreline_frame_lateral(w, x, z, 20.0)
                # the offset moves the projection by < 1 cm of arc (vertex normal vs segment normal), never more
                assert abs(lat_here - ref_lat) < 0.01, (i, lat, lat_here, ref_lat)
                if abs(abs(ref_lat) - 2.0) > 0.01:
                    assert route.openscene_command(w, car) == base, (i, lat, dyaw)
                leaks += route.navsim4(w, car) != base
    assert leaks > 0  # the old ego-frame rule does change with offset / heading
    print(f"ok openscene: ego offset +-3 m and heading +-0.3 rad never change the command "
          f"(the v1 ego-frame rule changed on {leaks} of those cases)")


def test_never_unknown_and_inclusive_threshold():
    w = ms.World()
    for i in range(w.n):
        car = types.SimpleNamespace(x=float(w.s["x"][i]), z=float(w.s["z"][i]), yaw=0.0, v=0.0)
        assert route.openscene_command(w, car) != UNKNOWN
        for v in (0.0, 3.0, 6.0, 8.0, 15.0):
            assert route.nusc3s_command(w, car, v) != UNKNOWN
    assert route._lateral_command(2.0, 2.0) == LEFT and route._lateral_command(-2.0, 2.0) == RIGHT  # >= / <=
    assert route._lateral_command(1.999, 2.0) == STRAIGHT
    print("ok openscene / nusc3s never emit UNKNOWN; +-2 m thresholds are inclusive like OpenScene / VAD")


def test_nusc3s_profile():
    w = ms.World()
    with env(SAME_START="1"):
        i0 = start_index(w)
    for v in (0.0, 3.0, 5.0):
        segs = route.command_profile(w, i0, "nusc3s", v)
        assert [g["command"] for g in segs] == ["straight"], (v, segs)
    segs8 = route.command_profile(w, i0, "nusc3s", 8.0)
    got = [(g["command"], g["from_m"]) for g in segs8]
    assert got == [("right", 0.0), ("straight", 72.0), ("right", 288.0), ("straight", 390.0), ("right", 462.0),
                   ("straight", 564.0), ("right", 780.0)], got
    car = types.SimpleNamespace(x=float(w.s["x"][i0]), z=float(w.s["z"][i0]), yaw=0.0, v=8.0)
    assert route.nusc3s_command(w, car) == route.nusc3s_command(w, car, 8.0) == RIGHT  # default speed = car.v
    print("ok nusc3s: STRAIGHT everywhere at <= 5 m/s, " + route.format_command_profile(w, i0, "nusc3s", 8.0))


def test_auto_resolution_and_mapping():
    for r in registry.names():
        want = "nusc3s" if architecture.ARCH[r].training_data == "nuscenes" else "openscene"
        assert route.resolve_mode("auto", r) == want, r
    assert {r for r in registry.names() if route.resolve_mode("auto", r) == "nusc3s"} == set(NUSC_ROVERS)
    assert route.resolve_mode("turn", "vad") == "turn"
    # the nuScenes adapters keep using the existing NAVSIM -> VAD/UniAD mapping
    assert route.navsim4_to_nusc3(RIGHT) == [1.0, 0.0, 0.0] and route.navsim4_to_nusc3(STRAIGHT) == [0.0, 0.0, 1.0]
    print(f"ok ROUTE_CMD=auto: nusc3s for {', '.join(NUSC_ROVERS)}; openscene for the other rovers")


def test_output_names():
    with env(SETUP=None, ROUTE_CMD=None, TURN_LOOKAHEAD_M=None, START_V=None, WARMUP_S=None):
        assert route.route_cmd_mode() == "route"
        assert [route.output_tag("ltf", m) for m in ("route", "straight", "turn")] == ["ltf", "ltf_straight", "ltf_turn"]
        assert route.output_tag("ltf", "openscene") == "ltf_openscene"
    with env(SETUP=None, TURN_LOOKAHEAD_M="15"):
        assert route.output_tag("ltf", "turn") == "ltf_turn_la15"
    with env(SETUP="v2", ROUTE_CMD=None, TURN_LOOKAHEAD_M=None, START_V=None, WARMUP_S=None):
        assert route.route_cmd_mode() == "auto"
        assert route.output_tag("hydra_mdp", "auto") == "hydra_mdp_openscene_v2"
        assert route.output_tag("vad", "auto") == "vad_nusc3s_v2"
        assert route.output_tag("ltf", "turn") == "ltf_turn_v2"
        assert route.output_tag("ltf", "route") == "ltf_route_v2"
    with env(SETUP="v2", START_V="8", WARMUP_S="3"):
        assert route.output_tag("ltf", "auto") == "ltf_openscene_v2_sv8_wu3"
    for bad in ({"SETUP": "v4"}, {"SETUP": "v2", "START_V": "9"}, {"SETUP": "v2", "WARMUP_S": "1"}):
        with env(**bad):
            try:
                route.output_tag("ltf", "auto")
            except SystemExit:
                pass
            else:
                raise AssertionError(bad)
    print("ok output names: v1 unchanged; v2 <rover>_openscene_v2 / <rover>_nusc3s_v2 / <rover>_turn_v2 (+_sv8 _wu3)")


# ---------------------------------------------------------------- 3. camera pose

def test_camera_pose():
    f0 = registry.NAVSIM_RIG["cam_f0"]
    for rover, size, crops in (("djepa", (512, 256), (28, 28)), ("sgdrive", (960, 540), (0, 0))):
        spec = registry.get(rover)
        (v1,), (v2,) = spec.cams, spec.cams_v2
        assert (v1.forward, v1.up, v1.pitch_deg, v1.left, v1.yaw_deg) == (1.05, 1.45, 0.0, 0.0, 0.0)  # legacy, v1
        assert (v2.name, v2.width, v2.height, v2.crop_top, v2.crop_bottom) == ("cam_f0", *size, *crops)
        assert (v2.forward, v2.left, v2.yaw_deg, v2.pitch_deg) == (f0[0], f0[1], f0[3], f0[4])
        assert abs(v2.up - (f0[2] + registry.NAVSIM_EGO_ORIGIN_HEIGHT)) < 1e-12 and abs(v2.up - 1.873) < 1e-9
        # = the f0 pose every other NAVSIM rover renders with (recogdrive, ltf, hydra_mdp ...)
        for other in ("recogdrive", "ltf", "hydra_mdp", "ipad"):
            o = next(c for c in registry.get(other).cams if c.name == "cam_f0")
            assert (o.forward, o.left, o.up, o.yaw_deg, o.pitch_deg) == (v2.forward, v2.left, v2.up, v2.yaw_deg,
                                                                         v2.pitch_deg), other
        cams1, cams2 = ms.rover_cams(rover, v2=False), ms.rover_cams(rover, v2=True)
        assert [(c.width, c.height, c.fx, c.cy) for c in cams1] == [(c.width, c.height, c.fx, c.cy) for c in cams2]
        with env(SETUP=None):
            assert ms.rover_cams(rover) == cams1
        with env(SETUP="v2"):
            assert ms.rover_cams(rover) == cams2 != cams1
    for r in registry.names():  # every other rover: v2 renders exactly the v1 cameras
        if r not in ("djepa", "sgdrive"):
            assert registry.get(r).cams_v2 == () and ms.rover_cams(r, v2=True) == ms.rover_cams(r, v2=False), r
    print("ok camera pose: v2 djepa / sgdrive cam_f0 at the NAVSIM rig (forward 1.656, up 1.873, pitch 1.45 deg, "
          "left -0.012, yaw -0.02) = the other NAVSIM rovers' f0; same size, crops, K; v1 unchanged")


# ---------------------------------------------------------------- 2. replanning + tracking, 4. warm start

def test_replanning_cadence_and_tracking():
    res, log, files, trace_v2 = run("ltf", centreline_plan(4.0), SETUP="v2", STEPS="20", SAME_START="1",
                                    ROUTE_CMD=None, PLAN_HOLD=None)
    assert res["output_tag"] == "ltf_openscene_v2" and res["route_cmd_mode"] == "openscene"
    assert res["plan_hold_rows"] == 1 and res["model_call_steps"] == list(range(20)), res["model_call_steps"]
    assert [c["rows"] for c in log["calls"]] == [[k] for k in range(20)]
    for row in log["steps"]:
        ticks = [c["tick"] for c in row["controls"]]
        assert ticks == list(range(0, row["ticks"], 6)), ticks  # 10 Hz: a new control every 6 ticks of 1/60 s
        assert 29 <= row["ticks"] <= 31
    assert files == ["frames", "mars_ltf_openscene_v2.json", "trace_v2.json"], files  # trace.json untouched
    ctl = trace_v2["cars"]["ltf_openscene_v2"]
    assert sum(c[3] for c in ctl["controls"]) == sum(r["ticks"] for r in log["steps"])
    assert ctl["start"]["v"] == 6.0 and ctl["control_dt"] == 0.1
    assert res["tracking_error_m"]["max"] < 0.1, res["tracking_error_m"]  # path tracking keeps the rover on the plan
    with env(SETUP="v2", PLAN_HOLD="8"):
        try:
            run("ltf", centreline_plan(4.0), STEPS="2", SAME_START="1")
        except SystemExit:
            pass
        else:
            raise AssertionError("PLAN_HOLD=8 must be refused under SETUP=v2")
    print(f"ok replanning: one model call per 0.5 s row, 5 path-tracking updates per row (10 Hz), cross-track max "
          f"{res['tracking_error_m']['max']} m; controls in trace_v2.json, out/trace.json untouched")


def test_path_tracking_does_not_chase_time():
    """A plan the plant cannot keep up with: v1 chases the time-indexed pose (target runs away), v2 follows the path
    from where the rover is (target = plan time at the projection + 0.5 s)."""
    w = ms.World()
    car = ms.Car(id="ltf", x=0.0, z=0.0, yaw=0.0, v=2.0)
    fx, fz, _, _ = infer._basis(0.0)
    traj = torch.tensor([[[10.0 * k * 0.5, 0.0, 0.0] for k in range(1, 9)]])  # 10 m/s straight ahead
    path = tracking.plan_polyline((0.0, 0.0, 0.0), traj, 0.5)
    car.x, car.z = fx * 3.0, fz * 3.0  # the rover is 3 m along after 1 s (the plan expected 10 m)
    proj = tracking.project(path, car.x, car.z)
    assert abs(proj["arc"] - 3.0) < 1e-9 and abs(proj["t"] - 0.3) < 1e-9 and proj["dist"] < 1e-9
    tx, tz = tracking.point_at_time(path, proj["t"] + 0.5)
    ahead = (tx - car.x) * fx + (tz - car.z) * fz
    assert abs(ahead - 5.0) < 1e-9  # 0.5 s of the plan's own speed from where the rover is, not 7 m behind the plan
    act = tracking.path_action(path, w, car)
    assert act["lookahead_m"] == 4.0 and abs(act["lookahead_target"][0] - 4.0) < 1e-6
    assert abs(act["lookahead_target"][1]) < 1e-6 and act["applied"][0] == 0.0
    parked = tracking.plan_polyline((0.0, 0.0, 0.0), torch.zeros((1, 8, 3)), 0.5)
    stop = tracking.path_action(parked, w, ms.Car(id="ltf", x=0.0, z=0.0, yaw=0.0, v=3.0))
    assert stop["applied"][0] == 0.0 and stop["applied"][1] == 0.0 and stop["applied"][2] > 0  # parked plan: brake
    print("ok path tracking: target from the projected plan time, pure-pursuit 4 m lookahead, parked plan brakes")


def test_warm_start_history():
    world = ms.World()
    rec = RecordingRenderer()
    seen = []

    def planner(w, car, ego):
        seen.append({"pose": (car.x, car.z, car.yaw), "v": car.v, "ego": json.loads(json.dumps(ego))})
        return centreline_plan(6.0)(w, car, ego)

    res, log, _, _ = run("sgdrive", planner, rec, SETUP="v2", STEPS="8", SAME_START="1", ROUTE_CMD=None,
                         FRAME_EVERY="100")
    # spawn: centreline, 16 m + 2 s x 6 m/s = 28 m before the finish posts (s = 48 - 28 = 20), moving at 6 m/s
    assert res["spawn"]["s"] == 20.0 and log["need_m"] == 28.0 + world.length, (res["spawn"], log["need_m"])
    f = ms.centreline_spawn_fields(world, 28.0)
    assert (res["spawn"]["x"], res["spawn"]["z"], res["spawn"]["yaw"]) == (f["x"], f["z"], f["yaw"])
    assert seen[0]["v"] == 6.0
    first = seen[0]["ego"]
    assert first["velocity"] == [6.0, 0.0] and first["acceleration"] == [0.0, 0.0]
    hist = first["history"]  # constant-velocity pre-roll: 3 m apart straight behind, heading unchanged
    for (x, y, h), back in zip(hist, (9.0, 6.0, 3.0, 0.0)):
        assert abs(x + back) < 1e-9 and abs(y) < 1e-9 and abs(h) < 1e-12, hist
    # first call (4 history frames) rendered at the 3 pre-roll poses + the spawn, oldest first
    x0, z0, yaw0 = res["spawn"]["x"], res["spawn"]["z"], res["spawn"]["yaw"]
    fx, fz, _, _ = infer._basis(yaw0)
    want = [(round(x0 - fx * b, 6), round(z0 - fz * b, 6), round(yaw0, 6)) for b in (9.0, 6.0, 3.0, 0.0)]
    assert rec.poses[:4] == want, (rec.poses[:4], want)
    # scored start = row 4 (2 s): the history there is the rover's own simulated motion only
    assert log["warmup_rows"] == 4 and log["scored_start"]["step"] == 4
    sim_poses = [tuple(r["pose"]) for r in log["steps"]]
    scored_ego = seen[4]["ego"]
    car4 = seen[4]["pose"]
    fx4, fz4, lx4, lz4 = infer._basis(car4[2])
    for (hx, hy, _), k in zip(scored_ego["history"], (1, 2, 3, 4)):
        px, pz = car4[0] + fx4 * hx + lx4 * hy, car4[1] + fz4 * hx + lz4 * hy
        assert math.hypot(px - sim_poses[k][0], pz - sim_poses[k][1]) < 2e-3, (k, px, pz, sim_poses[k])
    assert not set(want[:3]) & set(rec.poses[4:])  # later calls reuse cached frames, never a new pre-roll render
    assert len(rec.poses) == 4 + 7 + 1  # rows 1..7 rendered once each (frame cache) + the last-pose frame
    assert abs(scored_ego["velocity"][0] - seen[4]["v"]) < 0.2  # ego status velocity is the simulated one
    assert log["scored_progress_m"] == round(log["progress_m"] - log["warmup_traveled_m"], 3)
    assert log["setup"] == "v2" and log["start_v"] == 6.0 and log["warmup_s"] == 2.0
    # nothing invented: actuators start at 0 and every applied control comes from path_action on the model plan
    assert all(c["steer_from"] in ("path lookahead", "none") for r in log["steps"] for c in r["controls"])
    print(f"ok warm start: spawn s = 20 at 6 m/s, pre-roll history 3 m apart (v = (6, 0), a = 0) for the warm-up "
          f"calls only; scored start row 4 with simulated history; scored progress {log['scored_progress_m']} m")


def test_warm_start_can_bus_gravity_unchanged():
    seen = []

    def planner(w, car, ego):
        seen.append(ego)
        tr, e = centreline_plan(6.0)(w, car, ego)
        return tr[:, :6], e

    run("vad", planner, SETUP="v2", STEPS="2", SAME_START="1", ROUTE_CMD=None)
    ego = seen[0]
    assert ego["gravity"] == ms.World().g == 3.71  # Mars gravity is still what the CAN-bus accelerometer gets
    frames = ego["can_bus_frames"]
    assert len(frames) == 4 and all(f["vel"] == [6.0, 0.0] and f["acc"] == [0.0, 0.0] for f in frames)
    assert set(ego) == {"command", "velocity", "acceleration", "history", "can_bus_frames", "gravity"}
    print("ok vad v2: can-bus pre-roll frames at 6 m/s, gravity still 3.71 (Mars), no route fields in the ego dict")


def test_fair_inputs_under_v2():
    """NAVSIM rovers get exactly the v1 ego keys (command, velocity, acceleration, history): no target / route. Also
    runs a 40 x 0.1 s plan (hydra_mdp's layout) through the v2 path tracker."""
    from plan import Plan

    seen = []

    class StepPlanner:  # adapter-style stand-in (test only): .step -> (Plan, extra, provenance)
        def step(self, frames, ego):  # noqa: ARG002
            seen.append(ego)
            w, car = self.world, self.car
            s0 = route.centreline_projection(w, car.x, car.z)[0]
            fx, fz, lx, lz = infer._basis(car.yaw)
            poses = []
            for k in range(1, 41):
                x, z = route.centreline_point(w, s0 + 5.0 * 0.1 * k)
                poses.append([(x - car.x) * fx + (z - car.z) * fz, (x - car.x) * lx + (z - car.z) * lz, 0.0])
            return Plan(torch.tensor([poses]), dt=0.1), {}, None

    sp = StepPlanner()
    sp.world = ms.World()
    real_status = infer.EgoTrack.status

    def status(self, world, car):
        sp.car = car
        return real_status(self, world, car)

    infer.EgoTrack.status = status
    try:
        res, _, _, _ = run("hydra_mdp", sp, SETUP="v2", STEPS="6", SAME_START="1", ROUTE_CMD=None)
    finally:
        infer.EgoTrack.status = real_status
    assert len(seen) == 6 and all(set(e) == {"command", "velocity", "acceleration", "history"} for e in seen)
    assert all(e["command"] in (LEFT, STRAIGHT, RIGHT) for e in seen)
    assert res["tracking_error_m"]["max"] < 0.1, res["tracking_error_m"]
    print("ok fairness: v2 ego dict = command, velocity, acceleration, history only; 40 x 0.1 s plans tracked")


def test_main_v2_manifest_and_meta():
    rover = "ltf"
    real_run_mars, real_job = infer.run_mars, infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "out").mkdir()
            infer.JOB = job
            (job / "out" / "manifest.json").write_text(json.dumps({"rovers": {rover: {"old": True}}}))
            infer.run_mars = lambda r, cache, out: {"state": "loaded", "mode": "mars", "commands_fed": [RIGHT]}
            with env(MODE="mars", ROVER=rover, SETUP="v2", ROUTE_CMD=None), contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            manifest = json.loads((job / "out" / "manifest.json").read_text())
            meta = (job / "out" / f"run_meta_{rover}_openscene_v2.txt").read_text()
            names = sorted(p.name for p in (job / "out").glob("run_meta*"))
            with env(MODE="single", ROVER=rover, SETUP="v2"):
                try:
                    infer.main()
                except SystemExit:
                    pass
                else:
                    raise AssertionError("SETUP=v2 must be MODE=mars only")
    finally:
        infer.run_mars, infer.JOB = real_run_mars, real_job
    assert manifest == {"rovers": {rover: {"old": True}, f"{rover}_openscene_v2": {
        "state": "loaded", "mode": "mars", "commands_fed": [RIGHT]}}}, manifest
    assert names == [f"run_meta_{rover}_openscene_v2.txt"], names
    assert "route_cmd_mode=openscene\n" in meta and "setup=v2\n" in meta and "start_v=6.0\n" in meta, meta
    print("ok main(): SETUP=v2 writes rovers.<rover>_openscene_v2 + run_meta_<rover>_openscene_v2.txt, keeps v1 entries")


def main() -> None:
    test_openscene_profile()
    test_openscene_ignores_ego_offset_and_heading()
    test_never_unknown_and_inclusive_threshold()
    test_nusc3s_profile()
    test_auto_resolution_and_mapping()
    test_output_names()
    test_camera_pose()
    test_replanning_cadence_and_tracking()
    test_path_tracking_does_not_chase_time()
    test_warm_start_history()
    test_warm_start_can_bus_gravity_unchanged()
    test_fair_inputs_under_v2()
    test_main_v2_manifest_and_meta()
    print("test_setup_v2 OK")


if __name__ == "__main__":
    main()
