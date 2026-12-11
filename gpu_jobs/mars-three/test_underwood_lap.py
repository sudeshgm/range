#!/usr/bin/env python3
"""Local CPU test: a SETUP=v2 closed-loop lap in the woods world (RANGE_WORLD=underwood), stub model, blank frames.

  /workspace/range-video/venv/bin/python gpu_jobs/mars-three/test_underwood_lap.py

Checks that the woods lap uses the underwood centreline / start / finish everywhere (route commands, warm start, progress,
finish, lap policy), that every output name carries "_underwood" (Hellas names stay as they are, Hellas traces are never
read or merged), and that the model's inputs stay camera + ego status + turn command (no route point).
RANGE_WORLD is read when mars_scene is imported, so this file sets it first and must run as its own process."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ["RANGE_WORLD"] = "underwood"
for _k in ("SETUP", "ROUTE_CMD", "STEPS", "MAX_STEPS", "SAME_START", "WOODS_RENDERER"):
    os.environ.pop(_k, None)

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import lap_policy  # noqa: E402
import mars_scene as ms  # noqa: E402
import route  # noqa: E402
from test_mars_finish import env  # noqa: E402
from plan import Plan  # noqa: E402
from test_setup_v2 import RecordingRenderer  # noqa: E402
import registry  # noqa: E402
import torch  # noqa: E402

ROVER = "hydra_mdp"
TAG = "hydra_mdp_openscene_v2_underwood"


class HydraStandIn:
    """Stub with hydra_mdp's output shape (40 poses 0.1 s apart): follows the centreline at `speed` from the ego's
    projection. It reads only what the model reads (frames, ego status); calls are recorded."""
    info = {"plan_source": "standin"}

    def __init__(self, speed: float, renderer: RecordingRenderer):
        # the current pose is the last one the renderer was asked for (the current frame is rendered last)
        self.speed, self.calls, self.renderer, self.world = speed, [], renderer, ms.World()
        self.spec = registry.get(ROVER).plan

    def step(self, frames, ego):
        import infer as _i
        world = self.world
        x0, z0, yaw0 = self.renderer.poses[-1]
        car = types.SimpleNamespace(x=x0, z=z0, yaw=yaw0)
        assert set(ego) == {"command", "velocity", "acceleration", "history"}, set(ego)  # no target point, no route
        assert world.spec["id"] == "underwood"
        self.calls.append(ego)
        s0 = route.centreline_projection(world, car.x, car.z)[0]
        fx, fz, lx, lz = _i._basis(car.yaw)
        poses = []
        for k in range(1, self.spec.poses + 1):
            x, z = route.centreline_point(world, s0 + self.speed * self.spec.dt * k)
            dx, dz = x - car.x, z - car.z
            poses.append([dx * fx + dz * fz, dx * lx + dz * lz, 0.0])
        return Plan(torch.tensor([poses], dtype=torch.float32), dt=self.spec.dt), {}, None


def run(speed: float, out: Path, **envv):
    renderer = RecordingRenderer()
    planner = HydraStandIn(speed, renderer)
    with env(SETUP="v2", SAME_START="1", ROUTE_CMD=None, PLAN_HOLD=None, **envv), contextlib.redirect_stdout(io.StringIO()):
        (out / "frames").mkdir(exist_ok=True)
        res = infer.run_mars(ROVER, cache=JOB / "cache", out=out, planner=planner, renderer=renderer)
    res["_calls"] = planner.calls
    return res, json.loads((out / f"mars_{res['output_tag']}.json").read_text())


def test_world_and_names():
    assert ms.WORLD_ID == "underwood" and route.world_id() == "underwood" and route.world_suffix() == "_underwood"
    with env(SETUP="v2", ROUTE_CMD=None):
        assert route.output_tag(ROVER, "auto") == TAG
        assert route.output_tag("vad", "auto") == "vad_nusc3s_v2_underwood"
    with env(SETUP=None, ROUTE_CMD=None):
        assert route.output_tag(ROVER, "route") == "hydra_mdp_underwood"
    assert route.world_file("trace.json") == "trace_underwood.json"
    assert route.world_file("trace_v2.json") == "trace_v2_underwood.json"
    with env(RANGE_WORLD="hellas"):
        assert route.world_suffix() == "" and route.world_file("trace_v2.json") == "trace_v2.json"
        with env(SETUP="v2", ROUTE_CMD=None):
            assert route.output_tag(ROVER, "auto") == "hydra_mdp_openscene_v2"
    with env(RANGE_WORLD="mars"):
        try:
            route.world_id()
        except SystemExit:
            pass
        else:
            raise AssertionError("unknown world must be refused")
    print(f"ok names: {TAG}; trace_underwood.json / trace_v2_underwood.json; Hellas names unchanged")


def test_geometry_and_profile():
    w = ms.World()
    assert w.spec["id"] == "underwood" and abs(w.length - 778.2385) < 1e-3, w.length
    with env(SAME_START="1"):
        car = ms.Car.spawn(w, ROVER)
        i0 = w.project_index(car.x, car.z)
    q = w.project(car.x, car.z)
    assert abs(q["s"] - 32.0) < 1.5 and q["dist"] < 0.5, q  # finish posts at s = 48, 16 m back, on the centreline
    assert abs(car.need - (16.0 + w.length)) < 1e-6, car.need
    segs = route.command_profile(w, i0, "openscene")
    got = [(g["command"], g["from_m"], round(g["to_m"], 1)) for g in segs]
    assert got == [("right", 0.0, 28.0), ("straight", 28.0, 234.0), ("right", 234.0, 298.0),
                   ("straight", 298.0, 378.0), ("right", 378.0, 446.0), ("straight", 446.0, 658.0),
                   ("right", 658.0, round(w.length, 1))], got
    right = sum(b - a for c, a, b in got if c == "right") / w.length
    assert abs(right - 0.360) < 2e-3, right
    assert all(c in ("right", "straight") for c, _, _ in got)  # the woods loop turns right only (no LEFT, no UNKNOWN)
    # nothing in the loop comes within 50 m of a non-neighbouring part, so the projection cannot jump across it
    print(f"ok underwood loop {w.length:.1f} m, start s={q['s']:.1f}, need {car.need:.1f} m; "
          f"{route.format_command_profile(w, i0, 'openscene')}")
    assert infer.default_max_steps(w.length, 0.5) == 2076  # the lap cap scales with the route: 2 x length / 1.5 m/s


def test_stub_lap_short():
    with tempfile.TemporaryDirectory(prefix="uw-v2-") as tmp:
        out = Path(tmp)
        # a Hellas trace already there must be left alone and never merged into
        (out / "trace_v2.json").write_text(json.dumps({"world": "hellas", "setup": "v2", "cars": {"keep": {}}}))
        (out / "manifest.json").write_text("{}")
        res, log = run(5.0, out, STEPS="12")
        files = sorted(p.name for p in out.iterdir())
        assert files == ["frames", "manifest.json", f"mars_{TAG}.json", "trace_v2.json", "trace_v2_underwood.json"], files
        assert json.loads((out / "trace_v2.json").read_text())["cars"] == {"keep": {}}
        tr = json.loads((out / "trace_v2_underwood.json").read_text())
        assert tr["world"] == "underwood" and list(tr["cars"]) == [TAG], tr.keys()
        assert res["output_tag"] == TAG and res["world"] == "underwood" and log["world"] == "underwood"
        assert res["route_cmd_mode"] == "openscene" and res["same_start"] and res["spawn"]["s"] < 40
        assert res["model_call_steps"] == list(range(12)) and res["plan_hold_rows"] == 1
        assert log["call0_command"] == [0.0, 0.0, 1.0, 0.0] or log["call0_command"] == [0.0, 0.0, 1.0], log["call0_command"]
        assert all(len(c["command_fed"]) == 4 and c["command_fed"][3] == 0.0 for c in log["calls"])  # never UNKNOWN
        assert res["scored_start"]["s"] > 0 and res["warmup_rows"] == 4
        assert res["input"].startswith("rendered Underwood frames"), res["input"]
        frames = sorted(p.name for p in (out / "frames").iterdir())
        assert frames and all(f.startswith(TAG + "_step") for f in frames), frames
        assert res["distance_m"] > 20 and res["on_road"], res["distance_m"]
    print(f"ok stub lap (12 rows): {len(frames)} frames named {TAG}_step*, trace_v2_underwood.json only, "
          f"Hellas trace_v2.json untouched, call0 command {log['call0_command']}")


def test_progress_finish_and_bounds():
    """Progress, the finish line and the 25 m bound on the woods centreline, kinematically (the physics of a full
    stub lap is Range Graphics' to change, so this does not drive the plant): a car walked along the centreline from the
    start slot finishes exactly when traveled >= 16 + length, one lap, never earlier; a point 26 m off the road is
    out_of_bounds under the default lap policy."""
    w = ms.World()
    with env(SAME_START="1"):
        car = ms.Car.spawn(w, ROVER)
    steps = 0
    s = car.prevS
    while car.finished is None and steps < 2000:
        s += 1.0
        x, z = route.centreline_point(w, s)
        car.x, car.z = x, z
        ms.update_progress(car, w, steps * 1.0)
        steps += 1
    assert car.finished is not None and abs(steps - car.need) <= 1.5, (steps, car.need)  # 794.2 m of travel, 1 m steps
    car2 = ms.Car.spawn(w, ROVER)
    mon = lap_policy.LapMonitor(lap_policy.LapPolicy.from_env(), 0.5)
    car2.x, car2.z = car2.x - 26.0 * math.cos(car2.yaw), car2.z + 26.0 * math.sin(car2.yaw)
    q = w.project(car2.x, car2.z)
    assert q["dist"] > 25.0 and mon.update(0, car2, q, 0.0, False) == "out_of_bounds", q["dist"]
    print(f"ok progress: finish after {steps} m of walking (need {car.need:.1f} m), 26 m off the road -> out_of_bounds")


def test_main_woods_manifest_and_meta():
    real_run_mars, real_job = infer.run_mars, infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "out").mkdir()
            infer.JOB = job
            (job / "out" / "manifest.json").write_text(json.dumps({"rovers": {ROVER: {"old": True}}}))
            (job / "out" / "run_meta.txt").write_text("hellas v1 meta")
            infer.run_mars = lambda r, cache, out: {"state": "loaded", "mode": "mars", "commands_fed": [route.RIGHT]}
            with env(MODE="mars", ROVER=ROVER, SETUP="v2", ROUTE_CMD=None), contextlib.redirect_stdout(io.StringIO()):
                infer.main()
            with env(MODE="mars", ROVER=ROVER, SETUP=None, ROUTE_CMD=None), contextlib.redirect_stdout(io.StringIO()):
                infer.main()  # a v1 woods lap must not use the legacy (Hellas) manifest / run_meta.txt slots
            manifest = json.loads((job / "out" / "manifest.json").read_text())
            names = sorted(p.name for p in (job / "out").glob("run_meta*"))
            meta = (job / "out" / f"run_meta_{TAG}.txt").read_text()
            assert (job / "out" / "run_meta.txt").read_text() == "hellas v1 meta"
    finally:
        infer.run_mars, infer.JOB = real_run_mars, real_job
    assert sorted(manifest["rovers"]) == sorted([ROVER, TAG, "hydra_mdp_underwood"]), manifest
    assert manifest["rovers"][ROVER] == {"old": True} and "input" not in manifest
    assert names == ["run_meta.txt", "run_meta_hydra_mdp_openscene_v2_underwood.txt", "run_meta_hydra_mdp_underwood.txt"]
    assert "world=underwood\n" in meta and "route_cmd_mode=openscene\n" in meta and "setup=v2\n" in meta, meta
    print("ok main(): manifest.rovers.hydra_mdp_openscene_v2_underwood + run_meta_<tag>.txt with world=underwood; "
          "Hellas entries and run_meta.txt untouched")


def main() -> None:
    test_world_and_names()
    test_geometry_and_profile()
    test_stub_lap_short()
    test_progress_finish_and_bounds()
    test_main_woods_manifest_and_meta()
    print("test_underwood_lap OK")


if __name__ == "__main__":
    main()
