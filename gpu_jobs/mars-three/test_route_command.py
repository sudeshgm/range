#!/usr/bin/env python3
"""Local test: the Mars route command follows NAVSIM's definition (centreline point 20 m ahead, +-2 m lateral).

  /workspace/range-prep/venv/bin/python gpu_jobs/mars-three/test_route_command.py
"""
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

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import infer  # noqa: E402
import mars_scene as ms  # noqa: E402
import replay  # noqa: E402
import route  # noqa: E402

LEFT, STRAIGHT, RIGHT = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]


def car_at(world, i, lateral, yaw_off=0.0):
    """A car on sample i, `lateral` m to the road's left (+) or right (-), heading along the road + yaw_off (left +)."""
    s = world.s
    yaw = math.atan2(-s["tx"][i], -s["tz"][i])
    return ms.Car(id="djepa", x=float(s["x"][i] + s["lx"][i] * lateral), z=float(s["z"][i] + s["lz"][i] * lateral),
                  yaw=yaw + yaw_off)


def straightest(world):
    best, best_i = 1e9, 0
    for i in range(0, world.n - 12):
        j = i + 10
        s = world.s
        y = (s["x"][j] - s["x"][i]) * s["lx"][i] + (s["z"][j] - s["z"][i]) * s["lz"][i]
        if abs(y) < best:
            best, best_i = abs(y), i
    return best_i, best


def main() -> None:
    w = ms.World()
    i, off = straightest(w)
    assert off < 0.5, off  # a near-straight stretch exists to test on
    # sample "left" is the plant's left of travel (checked in the investigation): sign sanity
    s = w.s
    yaw = math.atan2(-s["tx"][i], -s["tz"][i])
    assert abs(-math.cos(yaw) - s["lx"][i]) < 1e-9 and abs(math.sin(yaw) - s["lz"][i]) < 1e-9
    assert infer.mars_route_command(w, car_at(w, i, 0.0)) == STRAIGHT
    assert infer.mars_route_command(w, car_at(w, i, -1.5)) == STRAIGHT   # < 2 m off the line: still straight
    assert infer.mars_route_command(w, car_at(w, i, -3.0)) == LEFT       # 3 m right of centre -> route is to the left
    assert infer.mars_route_command(w, car_at(w, i, +3.0)) == RIGHT      # 3 m left of centre -> route is to the right
    # heading error counts too: pointing 0.2 rad right of the road (shifts the point ~4 m left in the ego frame)
    assert infer.mars_route_command(w, car_at(w, i, 0.0, yaw_off=-0.2)) == LEFT
    assert infer.mars_route_command(w, car_at(w, i, 0.0, yaw_off=+0.2)) == RIGHT
    # the old bearing rule (0.35 rad ~ 7 m) said STRAIGHT for a 3 m offset; this one must not
    print("ok route command: +-2 m NAVSIM rule, left/right signs, heading offset")
    test_turn_env_default_bit_identical()
    test_turn_env_non_default()
    test_turn_env_output_names()
    test_turn_env_main_manifest_and_run_meta()



# ---------------------------------------------------------------- ROUTE_CMD=turn look-ahead / threshold env
TURN_ENV = ("ROUTE_CMD", "TURN_LOOKAHEAD_M", "TURN_THRESHOLD_DEG")


@contextlib.contextmanager
def turn_env(**kwargs):
    old = {k: os.environ.get(k) for k in set(TURN_ENV) | set(kwargs)}
    try:
        for k in TURN_ENV:
            os.environ.pop(k, None)
        for k, v in kwargs.items():
            if v is not None:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _at_sample(world, i):
    return types.SimpleNamespace(x=float(world.s["x"][i]), z=float(world.s["z"][i]), yaw=0.0)


def _profile_string(world, i0):
    return route.format_turn_profile(world, i0)


def _reference_turn(world, car, lookahead, threshold):
    """The 6d73818 algorithm with the constants inlined (no env), for the bit-identical check."""
    sv, h = route._centreline_headings(world)
    n = len(sv)
    i = world.project_index(car.x, car.z)
    target = (sv[i] + lookahead) % world.length
    j = min(range(n), key=lambda k: min(abs(sv[k] - target), world.length - abs(sv[k] - target)))
    change = math.degrees(math.remainder(h[j] - h[i], 2 * math.pi))
    if change > threshold:
        return [1.0, 0.0, 0.0, 0.0], change
    if change < -threshold:
        return [0.0, 0.0, 1.0, 0.0], change
    return [0.0, 1.0, 0.0, 0.0], change


def test_turn_env_default_bit_identical():
    w = ms.World()
    with turn_env(ROUTE_CMD="turn"):
        assert route.turn_lookahead_m() == 30.0 and route.turn_threshold_deg() == 8.0
        assert route.turn_param_suffix() == "" and route.output_tag("ltf", "turn") == "ltf_turn"
        for i in range(w.n):
            for lat in (0.0, 4.0, -4.0):
                car = _at_sample(w, i)
                car.x += lat * float(w.s["lx"][i])
                car.z += lat * float(w.s["lz"][i])
                ref_cmd, ref_change = _reference_turn(w, car, 30.0, 8.0)
                assert route.turn_heading_change_deg(w, car) == ref_change  # exact float equality
                assert route.turn_command(w, car) == ref_cmd
                assert route.command("navsim4", w, car) == ref_cmd
    with turn_env(ROUTE_CMD="turn", TURN_LOOKAHEAD_M="30", TURN_THRESHOLD_DEG="8"):
        assert route.turn_param_suffix() == ""  # explicit defaults are still the default tag
    # route / straight modes never get a suffix
    with turn_env(TURN_LOOKAHEAD_M="15"):
        assert route.output_tag("ltf", "route") == "ltf" and route.output_tag("ltf", "straight") == "ltf_straight"
    print("ok turn env: unset / default 30 m, 8 deg -> bit-identical command, tag <rover>_turn")


def test_turn_env_non_default():
    w = ms.World()
    start = ms.Car.spawn(w, "ltf")
    i0 = w.project_index(start.x, start.z)
    with turn_env(ROUTE_CMD="turn", TURN_LOOKAHEAD_M="15"):
        assert route.turn_lookahead_m() == 15.0 and route.turn_threshold_deg() == 8.0
        assert route.output_tag("hydra_mdp", "turn") == "hydra_mdp_turn_la15"
        for i in range(w.n):
            car = _at_sample(w, i)
            ref_cmd, ref_change = _reference_turn(w, car, 15.0, 8.0)
            assert route.turn_heading_change_deg(w, car) == ref_change and route.turn_command(w, car) == ref_cmd
        p15 = _profile_string(w, i0)
    with turn_env(ROUTE_CMD="turn", TURN_LOOKAHEAD_M="15", TURN_THRESHOLD_DEG="4"):
        assert route.output_tag("hydra_mdp", "turn") == "hydra_mdp_turn_la15_th4"
    with turn_env(ROUTE_CMD="turn", TURN_THRESHOLD_DEG="6"):
        assert route.output_tag("hydra_mdp", "turn") == "hydra_mdp_turn_th6"
        for i in range(w.n):
            car = _at_sample(w, i)
            assert route.turn_command(w, car) == _reference_turn(w, car, 30.0, 6.0)[0]
    for bad in ("abc", "0", "-5", "nan", "inf"):
        with turn_env(ROUTE_CMD="turn", TURN_LOOKAHEAD_M=bad):
            try:
                route.turn_lookahead_m()
            except SystemExit:
                pass
            else:
                raise AssertionError(f"TURN_LOOKAHEAD_M={bad} accepted")
    with turn_env(ROUTE_CMD="turn"):
        p30 = _profile_string(w, i0)
    assert p30.endswith("RIGHT 0-96, STRAIGHT 98-262, RIGHT 264-572, STRAIGHT 574-736, RIGHT 738-930"), p30
    print("ok turn env: non-default -> _la15 / _th6 suffix; bad values rejected")
    print("  " + p30)
    print("  " + p15)
    return p15


def _lap(rover, out, **envv):
    import torch

    p = infer.registry.get(rover).plan
    plan = torch.tensor([[[4.0 * p.dt * (k + 1), 0.0, 0.0][:len(p.fields)] for k in range(p.poses)]],
                        dtype=torch.float32)

    def planner(world, car, ego):
        return plan.clone(), {}

    with turn_env(SAME_START="1", STEPS="24", ROUTE_CMD="turn", **envv):
        with contextlib.redirect_stdout(io.StringIO()):
            return infer.run_mars(rover, cache=out / "cache", out=out, planner=planner,
                                  renderer=replay.DummyRenderer())


def test_turn_env_output_names():
    """A 15 m lap writes <rover>_turn_la15 everywhere and leaves an existing <rover>_turn entry untouched."""
    rover = "ltf"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "trace.json").write_text(json.dumps({"world": "hellas", "dt": 0.5,
                                                    "cars": {f"{rover}_turn": [{"old": True}]}}))
        new = _lap(rover, out, TURN_LOOKAHEAD_M="15")  # non-default first: must not touch the old _turn entry
        assert json.loads((out / "trace.json").read_text())["cars"][f"{rover}_turn"] == [{"old": True}]
        base = _lap(rover, out)
        files = sorted(p.name for p in out.glob("mars_*.json"))
        cars = sorted(json.loads((out / "trace.json").read_text())["cars"])
        log_new = json.loads((out / f"mars_{rover}_turn_la15.json").read_text())
        log_base = json.loads((out / f"mars_{rover}_turn.json").read_text())
        frames = sorted({p.name.split("_step")[0] for p in (out / "frames").glob("*_step*.png")})
    assert files == [f"mars_{rover}_turn.json", f"mars_{rover}_turn_la15.json"], files
    assert cars == [f"{rover}_turn", f"{rover}_turn_la15"], cars
    assert frames == [f"{rover}_turn", f"{rover}_turn_la15"], frames
    assert base["output_tag"] == f"{rover}_turn" and new["output_tag"] == f"{rover}_turn_la15"
    for d in (base, new, log_base, log_new):
        assert "turn_lookahead_m" in d and "turn_threshold_deg" in d, sorted(d)
    assert base["turn_lookahead_m"] == 30.0 and base["turn_threshold_deg"] == 8.0
    assert new["turn_lookahead_m"] == 15.0 and new["turn_threshold_deg"] == 8.0
    assert log_new["turn_lookahead_m"] == 15.0 and log_base["turn_lookahead_m"] == 30.0
    # the command fed differs: at the spawn the 30 m window says RIGHT, check the logged commands
    print(f"  commands_fed 30 m: {sorted({tuple(c) for c in log_base['commands_fed']})}; "
          f"15 m: {sorted({tuple(c) for c in log_new['commands_fed']})}")
    print("ok turn env: 15 m lap -> mars_<rover>_turn_la15.json, cars.<rover>_turn_la15, frames; _turn kept")


def test_turn_env_main_manifest_and_run_meta():
    """infer.main() (MODE=mars): manifest.json rovers.<tag> and run_meta_<tag>.txt use the _la15 tag and record the values;
    an existing <rover>_turn entry in the manifest is kept."""
    rover = "ltf"
    real_run_mars, real_job = infer.run_mars, infer.JOB
    try:
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "out").mkdir()
            infer.JOB = job
            (job / "out" / "manifest.json").write_text(json.dumps({"rovers": {f"{rover}_turn": {"old": True}}}))

            def fake_run_mars(r, cache, out):
                return {"state": "loaded", "mode": "mars", "commands_fed": [RIGHT]}

            infer.run_mars = fake_run_mars
            for envv in ({"TURN_LOOKAHEAD_M": "15"}, {}):  # non-default first: must not touch the old _turn entry
                with turn_env(MODE="mars", ROVER=rover, ROUTE_CMD="turn", **envv), \
                        contextlib.redirect_stdout(io.StringIO()):
                    infer.main()
                if envv:
                    after_la15 = json.loads((job / "out" / "manifest.json").read_text())["rovers"]
                    assert after_la15[f"{rover}_turn"] == {"old": True}, after_la15
            manifest = json.loads((job / "out" / "manifest.json").read_text())["rovers"]
            meta_new = (job / "out" / f"run_meta_{rover}_turn_la15.txt").read_text()
            meta_base = (job / "out" / f"run_meta_{rover}_turn.txt").read_text()
            names = sorted(p.name for p in (job / "out").glob("run_meta*"))
    finally:
        infer.run_mars, infer.JOB = real_run_mars, real_job
    assert sorted(manifest) == [f"{rover}_turn", f"{rover}_turn_la15"], sorted(manifest)
    assert manifest[f"{rover}_turn"]["state"] == "loaded"  # rewritten by the default (30 m) run only
    assert names == [f"run_meta_{rover}_turn.txt", f"run_meta_{rover}_turn_la15.txt"], names
    assert "turn_lookahead_m=30\n" in meta_base and "turn_threshold_deg=8\n" in meta_base, meta_base
    assert "turn_lookahead_m=15\n" in meta_new and "turn_threshold_deg=8\n" in meta_new, meta_new
    print("ok turn env: main() manifest rovers.<rover>_turn_la15 + run_meta_<rover>_turn_la15.txt record 15 m / 8 deg")


if __name__ == "__main__":
    main()
