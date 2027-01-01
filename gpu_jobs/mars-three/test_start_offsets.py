#!/usr/bin/env python3
"""CPU check of evaluation-only start offsets (infer.py START_LAT_M, START_YAW_DEG, LAP_TAG). Stand-in planner only.

  python gpu_jobs/mars-three/test_start_offsets.py [--baseline <git ref>]

--baseline loads infer.py and route.py from that commit and compares the default lap files byte for byte.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import route  # noqa: E402
from test_mars_finish import env  # noqa: E402
from test_setup_v2 import RecordingRenderer, centreline_plan  # noqa: E402

ROVER = "visual_v63bevkinlat1"
CASES = (
    ("start_lat_p1p5", 1.5, 0.0),
    ("start_lat_m1p5", -1.5, 0.0),
    ("start_yaw_p5", 0.0, 5.0),
    ("start_yaw_m5", 0.0, -5.0),
)
CLEAR = dict(START_LAT_M=None, START_YAW_DEG=None, LAP_TAG=None, ROUTE_CMD=None, PLAN_HOLD=None,
             START_V=None, WARMUP_S=None, MAX_STEPS=None)


def load_baseline(ref: str):
    mods = {}
    saved = {name: sys.modules.get(name) for name in ("route", "infer")}
    try:
        for name in ("route", "infer"):
            src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:gpu_jobs/mars-three/{name}.py"])
            mod = types.ModuleType(name)
            mod.__file__ = str(JOB / f"{name}.py")
            sys.modules[name] = mod
            exec(compile(src, mod.__file__, "exec"), mod.__dict__)
            mods[name] = mod
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    return mods["infer"]


def run(out: Path, module=infer, setup: str | None = "v3", rover: str = ROVER, steps: int = 22,
        planner=None, **kwargs):
    out.mkdir(parents=True, exist_ok=True)
    renderer = RecordingRenderer()
    settings = {**CLEAR, "SETUP": setup, "STEPS": str(steps), "SAME_START": "1", **kwargs}
    with env(**settings), contextlib.redirect_stdout(io.StringIO()):
        res = module.run_mars(rover, cache=JOB / "cache", out=out, planner=planner or centreline_plan(6.0),
                              renderer=renderer)
        tag = res.get("output_tag", module.route.output_tag(rover, module.route.resolve_mode("route", rover)))
    path = out / f"mars_{tag}.json"
    if not path.exists():
        path = out / f"mars_{rover}.json"
    return path, json.loads(path.read_text()), renderer.poses


def load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def close(a, b, tol=1e-8):
    return abs(a - b) <= tol


def angle(a):
    return math.remainder(a, 2.0 * math.pi)


def files(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--comfort", default=str(JOB / "comfort_metrics.py"),
                    help="optional post-hoc comfort scorer; used when the file exists")
    a = ap.parse_args()
    baseline = load_baseline(a.baseline) if a.baseline else None
    world = ms.World()
    world.road_h_interp = True
    metrics = load_file("start_offset_lap_metrics",
                        JOB / "kaggle_b2_v6/kernel_cncb63het_v1/lap_metrics_cncb63het_v1.py")
    comfort = load_file("start_offset_comfort", Path(a.comfort)) if a.comfort and Path(a.comfort).is_file() else None
    hellas = comfort.load_hellas(str(JOB / "mars/hellas.json")) if comfort else None
    hazards = comfort.hazard_table(hellas) if comfort else None

    with tempfile.TemporaryDirectory(prefix="mars-start-") as tmp:
        root = Path(tmp)
        for setup in (None, "v2", "v3"):
            label = setup or "v1"
            p, d, poses = run(root / label / "default", setup=setup, steps=6)
            z, dz, zp = run(root / label / "zero", setup=setup, steps=6,
                            START_LAT_M="0", START_YAW_DEG="0.0", LAP_TAG="")
            assert p.name == z.name and p.read_bytes() == z.read_bytes() and poses == zp
            assert "meta" not in d
            if baseline is not None:
                b, _, bp = run(root / label / "baseline", module=baseline, setup=setup, steps=6)
                assert p.name == b.name and p.read_bytes() == b.read_bytes() and poses == bp
                assert files(root / label / "default") == files(root / label / "baseline")
            print(f"ok default {label}: unset and zero identical"
                  + (f" to {a.baseline} (all output files)" if baseline is not None else ""))

            for name, lat, yaw in CASES:
                q, e, ep = run(root / label / name, setup=setup, steps=6,
                               START_LAT_M=str(lat), START_YAW_DEG=str(yaw), LAP_TAG=name)
                assert q.name == f"mars_{p.stem[len('mars_'):]}_{name}.json", (q.name, p.name)
                s0, s1 = d["spawn"], e["spawn"]
                i = ms._sample_closest_to_s(world, s0["s"])
                tx, tz = float(world.s["tx"][i]), float(world.s["tz"][i])
                lx, lz = float(world.s["lx"][i]), float(world.s["lz"][i])
                dx, dz_ = s1["x"] - s0["x"], s1["z"] - s0["z"]
                assert close(dx * lx + dz_ * lz, lat) and close(dx * tx + dz_ * tz, 0.0), (name, dx, dz_)
                assert close(math.hypot(dx, dz_), abs(lat))
                assert lx * (-math.cos(s0["yaw"])) + lz * math.sin(s0["yaw"]) > 0.99
                assert close(angle(s1["yaw"] - s0["yaw"]), math.radians(yaw))
                # lateral component of the new forward direction: positive = left
                fx, fz, _, _ = ms.basis(s1["yaw"])
                assert close(fx * lx + fz * lz, math.sin(math.radians(yaw)), 1e-6)
                assert s1["s"] == s0["s"] and e["need_m"] == d["need_m"]
                assert close(s1["h"], world.height(s1["x"], s1["z"])) if lat else s1["h"] == s0["h"]
                m = e["meta"]["start_offset"]
                assert m["start_lat_m"] == lat and m["start_yaw_deg"] == yaw and m["evaluation_only"]
                assert m["base_spawn"] == s0 and m["spawn"] == s1 and m["lap_tag"] == name
                assert e["calls"][0]["pose"] == [round(s1["x"], 3), round(s1["z"], 3), round(s1["yaw"], 3)]
                assert (round(s1["x"], 6), round(s1["z"], 6), round(s1["yaw"], 6)) in ep
                for x, z0, y in ep[:1]:
                    # the first rendered pose is either the start or a pre-roll pose behind it along the new heading
                    px, pz = s1["x"] - x, s1["z"] - z0
                    assert abs(-px * fz + pz * fx) < 2e-5 and px * fx + pz * fz > -2e-5
                    assert close(y, round(s1["yaw"], 6), 1e-6)
            print(f"ok offsets {label}: lateral +/-1.5 m and yaw +/-5 deg")

        shared = root / "shared"
        base_path, _, _ = run(shared, steps=6)
        base_tag = base_path.stem[len("mars_"):]
        preserved = {p: p.read_bytes() for p in [base_path, *sorted((shared / "frames").glob(f"{base_tag}_step*.png"))]}
        outputs = []
        for name, lat, yaw in CASES:
            q, e, _ = run(shared, START_LAT_M=str(lat), START_YAW_DEG=str(yaw), LAP_TAG=name)
            outputs.append((q, e))
            auto, ae, _ = run(root / "auto", steps=5, START_LAT_M=str(lat), START_YAW_DEG=str(yaw))
            assert auto.name != base_path.name and ae["meta"]["start_offset"]["start_lat_m"] == lat
        assert len({q.name for q, _ in outputs}) == 4
        assert len(list((root / "auto").glob("mars_*.json"))) == 4
        for p, data in preserved.items():
            assert p.read_bytes() == data, p
        trace = json.loads((shared / "trace_v3.json").read_text())
        assert set(trace["cars"]) == {base_tag, *[q.stem[len("mars_"):] for q, _ in outputs]}
        print("ok outputs: four tagged laps and frames coexist with the unchanged baseline")

        for bad in (dict(START_LAT_M="nan"), dict(START_YAW_DEG="inf"), dict(START_LAT_M="x"),
                    dict(LAP_TAG="../escape"), dict(START_LAT_M="1.5", SAME_START="0")):
            try:
                with env(SAME_START="1", **bad) if "SAME_START" not in bad else env(**bad):
                    route.lap_tag_suffix()
                    car = ms.Car.spawn(world, ROVER)
                    infer.apply_start_offset(car, world, ms, "test")
            except SystemExit:
                pass
            else:
                raise AssertionError(f"accepted invalid settings {bad}")
        print("ok validation: invalid offsets, unsafe tags and offsets without SAME_START=1 rejected")

        # Push a perturbed lap off the road with a sideways stand-in plan, and score every output.
        def sideways(w, car, ego):
            tr, extra = centreline_plan(6.0)(w, car, ego)
            tr = tr.clone()
            for k in range(tr.shape[1]):
                tr[0, k, 1] = 0.8 * (k + 1)
            return tr, extra

        off = run(shared, START_LAT_M="1.5", LAP_TAG="offroad_check", planner=sideways, steps=30)[:2]
        assert off[1]["lap_events"]["off_road_s"] > 0
        for q, e in [*outputs, off]:
            m = metrics.evaluate_lap(q)
            assert m["off_road_s"] == e["lap_events"]["off_road_s"]
            assert m["off_road_rows"] == e["lap_events"]["off_road_rows"]
            line = f"{q.name}: off-road {m['off_road_s']} s, max |lat| {m['max_abs_lat_m']} m"
            if comfort is not None:
                c = comfort.score_trace(json.loads(q.read_text()), hellas, hazards, comfort.infer_plan_dt(e), path=str(q))
                stripped = {k: v for k, v in e.items() if k != "meta"}
                c0 = comfort.score_trace(stripped, hellas, hazards, comfort.infer_plan_dt(e), path=str(q))
                assert c == c0
                assert c["off_road_s"] == m["off_road_s"] and c["kinematic_comfort_0_100"] is not None
                line += f", kinematic comfort {c['kinematic_comfort_0_100']}, comfort {c['VLA_Mars_Comfort']}"
            print("ok scoring", line)


if __name__ == "__main__":
    main()
