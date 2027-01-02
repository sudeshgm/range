#!/usr/bin/env python3
"""CPU checks for the r39 scene-evaluation wrapper: default Hellas, Underwood, seed 40, and reports.

  python gpu_jobs/mars-three/test_r39_scene_eval.py

Runs short stand-in laps with blank camera frames; no model weights or network are used.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
WRAPPER = JOB / "kaggle_b2_v6/kernel_v63bevkin_lat_v1/v63bevkin_lat_v1_scene_eval_gcp.py"
COMMIT = "1" * 40
CASES = {
    "default": ({}, "hellas", "visual_v63bevkinlat1_openscene_v3"),
    "underwood": ({"EVAL_SCENE": "underwood", "EVAL_LAP_TAG": "r39b"}, "underwood",
                  "visual_v63bevkinlat1_openscene_v3_underwood_r39b"),
    "s40": ({"EVAL_SCENE": "underwood", "EVAL_HEAD": "s40", "EVAL_LAP_TAG": "s40"}, "underwood",
            "visual_v63bevkinlat1s40_openscene_v3_underwood_s40"),
}


def child(case: str) -> None:
    tmp = Path(os.environ["TEST_TMP"])
    spec = importlib.util.spec_from_file_location("scene_eval", WRAPPER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.CNCB_BASE = tmp / "base"
    m.CNCB_IN = tmp / "base" / "input"
    m.CNCB_OUT = tmp / "base" / "out"
    for p in (m.CNCB_BASE, m.CNCB_IN, m.CNCB_OUT):
        p.mkdir(parents=True, exist_ok=True)
    m.sampler = lambda: None
    m.gcs_loop = lambda: None
    sys.path.insert(0, str(JOB))
    saved_env = dict(os.environ)
    os.environ.clear()
    os.environ.update(m.clean_env({}))
    os.environ.pop("RANGE_WORLD", None)
    if CASES[case][1] != "hellas":
        os.environ["RANGE_WORLD"] = CASES[case][1]
    import infer
    import torch
    from test_mars_finish import env
    from test_setup_v2 import RecordingRenderer, centreline_plan
    os.environ.clear()
    os.environ.update(saved_env)

    _, scene, expected_tag = CASES[case]
    assert m.EVAL_SCENE == scene and m.TAG == expected_tag, (m.EVAL_SCENE, m.TAG)
    rs = tmp / "rs"
    job = rs / "gpu_jobs/mars-three"

    def make_repo():
        (job / "mars").mkdir(parents=True)
        (job / "out" / "frames").mkdir(parents=True)
        for p in JOB.iterdir():
            if p.name not in ("mars", "out", "__pycache__"):
                (job / p.name).symlink_to(p)
        for name in ("hellas.json", "underwood.json"):
            (job / "mars" / name).symlink_to(JOB / "mars" / name)

    def download(src, dst):
        Path(dst).write_text(Path(dst).name)
        return True

    m.gcs_cp = download
    real_sha = m.sha256_file

    def sha(p):
        p = Path(p)
        if p.parent in (m.CNCB_IN, m.CNCB_OUT):
            if p.name == "head_B2v6_3.pt":
                return m.TRUNK_SHA256
            if p.name == m.HEAD_FILE:
                return m.EXPECTED_HEAD_SHA256
            raise AssertionError(p)
        return real_sha(p)

    m.sha256_file = sha
    tensor = torch.zeros(1)
    fake_ck = {"trunk_state_dict": {"w": tensor}, "state_dict": {"h": tensor}}
    real_run = subprocess.run

    def fake_run(argv, *a, **kw):
        if isinstance(argv, list) and argv and argv[0] == "git":
            value = m.ORIGIN_MAIN if argv[1:] == ["rev-parse", "origin/main"] else COMMIT
            return subprocess.CompletedProcess(argv, 0, stdout=value + chr(10), stderr="")
        return real_run(argv, *a, **kw)

    calls = []
    metric_worlds = []
    settings_seen = {}

    def stream(argv, cwd, e, log_path):
        calls.append(list(argv))
        if argv[:2] == ["git", "clone"]:
            make_repo()
            return 0, 0.0
        if "pip" in argv or "playwright" in argv:
            return 0, 0.0
        if len(argv) > 2 and argv[1] == "-c":
            assert e["RANGE_WORLD"] == "underwood"
            compile(argv[2], "<preflight>", "exec")
            return 0, 0.0
        if argv[-1] == "gpu_jobs/mars-three/infer.py":
            clean = dict(e)
            i = 1
            while argv[i] == "-u":
                clean.pop(argv[i + 1], None)
                i += 2
            settings = {}
            while argv[i] != sys.executable:
                k, v = argv[i].split("=", 1)
                settings[k] = v
                i += 1
            settings_seen.update(settings)
            for k in ("GOV", "RANGE_WORLD", "START_LAT_M", "START_YAW_DEG", "WOODS_RENDERER"):
                assert k not in clean, k
            rover = settings.pop("ROVER")
            assert settings.pop(m.HEAD_ENV).endswith(m.HEAD_FILE)
            assert settings["STEPS"] == "finish"
            settings["STEPS"] = "14"
            # mars_scene was imported in this process, so each case runs in its own process.
            with env(**settings), contextlib.redirect_stdout(io.StringIO()):
                infer.run_mars(rover, cache=tmp / "cache", out=job / "out", planner=centreline_plan(6.0),
                               renderer=RecordingRenderer())
            p = job / "out" / ("mars_" + m.TAG + ".json")
            d = json.loads(p.read_text())
            if m.EVAL_SCENE == "underwood":
                # Blank stand-in renderer; the GPU run uses the default three.js renderer.
                d["renderer_backend"] = "three"
                p.write_text(json.dumps(d))
            return 0, 0.0
        p = real_run(argv, cwd=str(cwd), env={**e, "PYTHONDONTWRITEBYTECODE": "1"},
                     capture_output=True, text=True)
        if p.returncode:
            print(p.stdout[-2000:], p.stderr[-4000:])
        metric_worlds.append(e.get("RANGE_WORLD", "hellas"))
        return p.returncode, 0.0

    m.stream_cmd = stream
    packed = []
    m.write_meta_and_pack = lambda rc: packed.append(rc)
    timm = types.ModuleType("timm")
    timm.__version__ = "1.0.32"
    with mock.patch.dict(sys.modules, {"timm": timm}), mock.patch.object(torch.cuda, "is_available", return_value=True), \
            mock.patch.object(torch.cuda, "get_device_name", return_value="test"), \
            mock.patch.object(torch, "load", return_value=fake_ck), mock.patch.object(subprocess, "run", side_effect=fake_run):
        rc = m.main()
    fatal = m.W / "fatal_traceback.txt"
    assert rc == 0 and packed == [0], (rc, packed, fatal.read_text() if fatal.exists() else "")
    assert ["pip" in c for c in calls if "timm==1.0.32" in c] == [True]
    installed = any("playwright==1.56.0" in c for c in calls)
    assert installed == (scene == "underwood")
    for k, v in {"SETUP": "v3", "MODE": "mars", "STEPS": "finish", "SAME_START": "1", "ROVER": m.ROVER}.items():
        assert settings_seen[k] == v, (k, settings_seen)
    assert "START_LAT_M" not in settings_seen and "START_YAW_DEG" not in settings_seen
    assert settings_seen.get("RANGE_WORLD") == ("underwood" if scene == "underwood" else None)
    assert metric_worlds == [scene, scene], metric_worlds
    out = m.W / "lap" / "out"
    assert (out / ("mars_" + expected_tag + ".json")).is_file()
    assert (out / ("trace_v3_underwood.json" if scene == "underwood" else "trace_v3.json")).is_file()
    rep = json.loads((m.W / "eval" / ("report_" + expected_tag + ".json")).read_text())
    lap = json.loads((m.W / "eval" / ("lap_metrics_" + expected_tag + ".json")).read_text())
    assert rep["scene"] == scene and rep["output_tag"] == expected_tag
    assert rep["stop_reason"] == lap["stop_reason"]
    assert abs(rep["max_abs_lat_m"] - lap["max_abs_lat_m"]) < 1e-3
    assert rep["plan_follow"]["rows"] == 10 and rep["exec_over_plan"] is not None
    assert rep["kinematic_comfort_0_100"] is not None
    assert abs(rep["route_length_m"] - (778.2385388277117 if scene == "underwood" else 930.3644439636964)) < 1e-6
    print("ok", case, expected_tag)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="r39-scene-") as td:
        for case, (extra, _, _) in {**CASES, "invalid": ({"EVAL_SCENE": "moon"}, "", "")}.items():
            t = Path(td) / case
            t.mkdir()
            e = dict(os.environ)
            for k in ("RANGE_WORLD", "EVAL_SCENE", "EVAL_HEAD", "EVAL_LAP_TAG", "LAP_TAG", "START_LAT_M",
                      "START_YAW_DEG", "GOV", "SETUP", "STEPS", "ROUTE_CMD"):
                e.pop(k, None)
            e.update(extra)
            e.update(TEST_TMP=str(t), GB_W=str(t / "work"), GB_RS=str(t / "rs"), GB_ZIP=str(t / "out.zip"),
                     GB_COMMIT=COMMIT, GB_GCS_PREFIX="", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
            # Keep the wrapper's initial scratch directories inside the test directory.
            code = (
                "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                "import test_r39_scene_eval as t; "
                "s=t.WRAPPER.read_text().replace('/var/tmp/v63bevkinlat1', sys.argv[3]); "
                "p=Path(sys.argv[3] + '_wrapper.py'); p.write_text(s); t.WRAPPER=p; t.child(sys.argv[2])"
            )
            p = subprocess.run([sys.executable, "-c", code, str(JOB), case, str(t / "initial")],
                               env=e, capture_output=True, text=True)
            if case == "invalid":
                assert p.returncode != 0 and "EVAL_SCENE must be" in p.stderr, p.stdout + p.stderr
                print("ok invalid scene rejected")
            elif p.returncode:
                print(p.stdout[-3000:])
                print(p.stderr[-5000:])
                raise SystemExit(case + " failed")
            else:
                print(p.stdout.strip().splitlines()[-1])
    print("test_r39_scene_eval OK")


if __name__ == "__main__":
    main()
