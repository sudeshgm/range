#!/usr/bin/env python3
"""Local CPU test: SETUP=v3 on the woods world (RANGE_WORLD=underwood), stub model, blank frames. Own process
(RANGE_WORLD is read when mars_scene is imported).

  PYTHONPATH=/workspace/range-plans/setup-v2/overlay /workspace/range-video/venv/bin/python gpu_jobs/mars-three/test_setup_v3_underwood.py

Checks that v3 works on the underwood loop: names carry "_v3" and "_underwood" (trace_v3_underwood.json, Hellas files
never touched), the interpolated road height is continuous on the woods centreline, the cold-start arm and the
plan-follow metric run there, the crawl rule stops a slow lap, and the model's inputs stay camera + ego + command."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["RANGE_WORLD"] = "underwood"
for _k in ("SETUP", "ROUTE_CMD", "STEPS", "MAX_STEPS", "SAME_START", "START_V", "WARMUP_S", "WOODS_RENDERER"):
    os.environ.pop(_k, None)

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import route  # noqa: E402
from test_mars_finish import env  # noqa: E402
from test_setup_v2 import RecordingRenderer  # noqa: E402
from test_underwood_lap import HydraStandIn, ROVER  # noqa: E402

TAG = "hydra_mdp_openscene_v3_underwood"


def run(speed: float, out: Path, **envv):
    renderer = RecordingRenderer()
    planner = HydraStandIn(speed, renderer)
    with env(SETUP="v3", SAME_START="1", ROUTE_CMD=None, PLAN_HOLD=None, **envv), contextlib.redirect_stdout(io.StringIO()):
        (out / "frames").mkdir(exist_ok=True)
        res = infer.run_mars(ROVER, cache=JOB / "cache", out=out, planner=planner, renderer=renderer)
    res["_calls"] = planner.calls
    return res, json.loads((out / f"mars_{res['output_tag']}.json").read_text())


def test_names():
    with env(SETUP="v3", ROUTE_CMD=None, START_V=None):
        assert route.output_tag(ROVER, "auto") == TAG
        assert route.output_tag("vad", "auto") == "vad_nusc3s_v3_underwood"
    with env(SETUP="v3", ROUTE_CMD=None, START_V="0"):
        assert route.output_tag(ROVER, "auto") == "hydra_mdp_openscene_v3_sv0_underwood"
    assert route.world_file("trace_v3.json") == "trace_v3_underwood.json"
    print(f"ok names: {TAG}; trace_v3_underwood.json")


def test_road_height_interpolation():
    w = ms.World()
    assert w.spec["id"] == "underwood" and w.road_h_interp is False
    worst = {}
    for interp in (False, True):
        w.road_h_interp = interp
        prev, jump, s = None, 0.0, 0.0
        while s < w.length - 0.05:
            x, z = route.centreline_point(w, s)
            h = w.project(x, z)["roadH"]
            if prev is not None:
                jump = max(jump, abs(h - prev))
            prev, s = h, s + 0.05
        worst[interp] = jump
    w.road_h_interp = False
    assert worst[True] < 0.01 and worst[True] <= worst[False], worst
    print(f"ok road height on the woods loop: max jump per 0.05 m {worst[False]:.4f} -> {worst[True]:.4f} m")


def test_stub_lap_short_and_cold_start():
    with tempfile.TemporaryDirectory(prefix="uw-v3-") as tmp:
        out = Path(tmp)
        (out / "trace_v2.json").write_text(json.dumps({"world": "hellas", "setup": "v2", "cars": {"keep": {}}}))
        (out / "trace_v3.json").write_text(json.dumps({"world": "hellas", "setup": "v3", "cars": {"keep3": {}}}))
        res, log = run(5.0, out, STEPS="14")
        files = sorted(p.name for p in out.iterdir())
        assert files == ["frames", f"mars_{TAG}.json", "trace_v2.json", "trace_v3.json", "trace_v3_underwood.json"], files
        assert json.loads((out / "trace_v3.json").read_text())["cars"] == {"keep3": {}}  # Hellas traces untouched
        tr = json.loads((out / "trace_v3_underwood.json").read_text())
        assert tr["world"] == "underwood" and tr["setup"] == "v3" and list(tr["cars"]) == [TAG]
        assert res["output_tag"] == TAG and res["world"] == "underwood" and res["setup"] == "v3"
        assert all(set(e) == {"command", "velocity", "acceleration", "history"} for e in res["_calls"])  # no route point
        assert res["scored_start"]["v"] > 4.5, res["scored_start"]  # the warm start survives the start of the loop
        assert res["plan_follow"]["rows"] == 14 - 4 and res["plan_follow"]["median_err_m"] < 0.5, res["plan_follow"]
        c0 = log["steps"][0]["controls"][0]
        assert c0["lookahead_kind"] == "euclid" and c0["horizon_s"] == 2.0
        assert log["lap_events"]["policy"]["crawl_m"] == 30.0
    with tempfile.TemporaryDirectory(prefix="uw-v3-sv0-") as tmp:
        res0, log0 = run(3.0, Path(tmp), STEPS="8", START_V="0")
        assert res0["output_tag"] == "hydra_mdp_openscene_v3_sv0_underwood" and res0["start_v"] == 0.0
        assert res0["spawn"]["s"] == 32.0 and res0["_calls"][0]["velocity"] == [0.0, 0.0]
    print(f"ok stub lap (14 rows): {TAG}, trace_v3_underwood.json only, scored-start speed {res['scored_start']['v']} m/s, "
          f"plan_follow median {res['plan_follow']['median_err_m']} m; cold start _sv0 spawns at s=32, v=0")


def test_crawl_stop():
    with tempfile.TemporaryDirectory(prefix="uw-v3-crawl-") as tmp:
        res, _ = run(0.15, Path(tmp), STEPS="finish")
    assert res["stop_reason"] == "crawl" and 1200 <= res["steps"] < 1300, (res["stop_reason"], res["steps"])
    print(f"ok crawl stop in the woods: stop_reason crawl after {res['steps']} plant steps ({res['distance_m']} m)")


def main() -> None:
    test_names()
    test_road_height_interpolation()
    test_stub_lap_short_and_cold_start()
    test_crawl_stop()
    print("test_setup_v3_underwood OK")


if __name__ == "__main__":
    main()
