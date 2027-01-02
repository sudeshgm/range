#!/usr/bin/env python3
"""GCP L4: one normal preregistered evaluation lap of an existing r39 head; no retraining. Requires GB_COMMIT.

Default: r39b head 521a8e26... on Hellas.
EVAL_SCENE=underwood selects Underwood (RANGE_WORLD=underwood) and installs its default camera renderer's dependencies.
EVAL_HEAD=s40 selects the seed-40 replicate head 017af80b...
EVAL_LAP_TAG only changes output names.
The GCP runner does not forward the launch shell's environment; export these in the VM startup script.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

T0 = time.time()
JOB_ID = os.environ.get("GB_JOB_ID", "r39b-scene-eval")
W = Path(os.environ.get("GB_W", "/var/tmp/gb_job/work"))
RS = Path(os.environ.get("GB_RS", "/var/tmp/gb_job/range_src"))
ZIP_PATH = Path(os.environ.get("GB_ZIP", f"/var/tmp/gb_job/{JOB_ID}_out.zip"))
GCS_PREFIX = os.environ.get("GB_GCS_PREFIX", "").rstrip("/")

URL = "https://github.com/sudeshgm/range.git"
COMMIT = os.environ.get("GB_COMMIT", "").strip()
ORIGIN_MAIN = "ca447527fa0da9bfdba6e0283c71eeb8caee3c4c"
TRUNK_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
EVAL_SCENE = os.environ.get("EVAL_SCENE", "").strip() or "hellas"
EVAL_HEAD = os.environ.get("EVAL_HEAD", "").strip() or "r39b"
EVAL_LAP_TAG = os.environ.get("EVAL_LAP_TAG", "").strip()
if EVAL_SCENE not in ("hellas", "underwood"):
    raise SystemExit(f"EVAL_SCENE must be hellas or underwood, not {EVAL_SCENE!r}")
if EVAL_LAP_TAG and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", EVAL_LAP_TAG):
    raise SystemExit(f"invalid EVAL_LAP_TAG: {EVAL_LAP_TAG!r}")
HEADS = {
    "r39b": ("visual_v63bevkinlat1", "VISUAL_V63BEVKINLAT1_HEAD", "head_V63BEVKINLATv1.pt",
             "521a8e26b73d8a9a0fd60501477322ee05063934a5eabc0abb04e8afc8c52536"),
    "s40": ("visual_v63bevkinlat1s40", "VISUAL_V63BEVKINLAT1S40_HEAD", "head_V63BEVKINLATv1_s40.pt",
            "017af80b44b552758a99a8dcfe59a623e4b9dad07ee111be1e0a4038915918ea"),
}
if EVAL_HEAD not in HEADS:
    raise SystemExit(f"EVAL_HEAD must be r39b or s40, not {EVAL_HEAD!r}")
ROVER, HEAD_ENV, HEAD_FILE, EXPECTED_HEAD_SHA256 = HEADS[EVAL_HEAD]
WORLD_SUFFIX = "" if EVAL_SCENE == "hellas" else f"_{EVAL_SCENE}"
TAG = f"{ROVER}_openscene_v3{WORLD_SUFFIX}" + (f"_{EVAL_LAP_TAG}" if EVAL_LAP_TAG else "")
JOB_SUB = "gpu_jobs/mars-three"

CNCB_BASE = Path("/var/tmp/v63bevkinlat1")
CNCB_IN = CNCB_BASE / "input"
CNCB_OUT = CNCB_BASE / "out"
CNCB_TMP = CNCB_BASE / "tmp"

FORBIDDEN_ENV = [
    "GOV", "MIRROR_AVG", "TOAD", "EGO_CF", "ORACLE_EDGES",
    "RANGE_WORLD",
]
EXTRA_STRIP = [
    "GOV_STOP_SHARE", "GOV_KMAX_DEG_PER_M", "GOV_STOP_MIN_CALLS",
    "ORACLE_EDGE_W", "EGO_CF_CALLS", "ROUTE_CMD", "MAX_STEPS",
    "PLAN_HOLD", "STOP_AT_S", "STOP_GATE", "FRAME_EVERY",
    "OPENPILOT_DESIRE", "PROBE_GOV", "PROBE_GOV_KMAX", "PROBE_MIRROR",
    "PROBE_MEM_MODE", "PROBE_PRESET", "PROBE_TAG", "PROBE_S",
    "PROBE_LAT", "PROBE_HEAD", "PROBE_CMD", "PROBE_V",
    "PROBE_MAX_POINTS", "PROBE_BUDGET_H", "HEADING_MEM_V31_HEAD",
    "LAP_POLICY", "VISUAL_B2_HEAD", "VISUAL_SCR_HEAD",
    "START_LAT_M", "START_YAW_DEG", "LAP_TAG", "START_V", "WARMUP_S",
    "WOODS_RENDERER", "WOODS_LOOK", "WOODS_CAM_F0", "WOODS_CAM_CULL", "SUV_LOOK",
    "RANGE_CHROME", "RANGE_CHROME_GL", "MARS_LOOK",
    "VISUAL_V63BEVKINLAT1_HEAD", "VISUAL_V63BEVKINLAT1S40_HEAD",
]

W.mkdir(parents=True, exist_ok=True)
(W / "eval" / "probe").mkdir(parents=True, exist_ok=True)
(W / "train").mkdir(parents=True, exist_ok=True)
(W / "lap" / "out").mkdir(parents=True, exist_ok=True)
CNCB_IN.mkdir(parents=True, exist_ok=True)
CNCB_OUT.mkdir(parents=True, exist_ok=True)
CNCB_TMP.mkdir(parents=True, exist_ok=True)

LOG_FILE = W / f"{JOB_ID}.log"
PEAK = {"gpu_mib": 0, "ram_mib": 0}
STOP_EV = threading.Event()
GCS_STOP = threading.Event()
GCS_LOCK = threading.Lock()
META = {
    "rc": None,
    "train_rc": None,
    "train_wall_s": None,
    "precheck_rc": None,
    "precheck_verdict": None,
    "probe_rc": None,
    "probe_wall_s": None,
    "kink_rc": None,
    "gates_rc": None,
    "launch_rule_rc": None,
    "launch_ok": None,
    "lap_rc": None,
    "lap_wall_s": None,
    "lap_metrics_rc": None,
}


def log(msg: str) -> None:
    line = f"[{int(time.time() - T0):5d}s] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


def mark(phase: str) -> None:
    with open(W / "phase.txt", "a", encoding="utf-8") as f:
        f.write(f"{int(time.time() - T0)}s {phase}\n")
    log(f"GB_PHASE {phase}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gcs_cp(src: str, dst: str) -> bool:
    for cmd in (["gcloud", "storage", "cp", src, dst, "--quiet"], ["gsutil", "-q", "cp", src, dst]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode == 0:
                return True
        except Exception:
            pass
    return False


def sync_gcs(include_zip: bool = False) -> None:
    if not GCS_PREFIX:
        return
    with GCS_LOCK:
        for lp, rname in [
            (LOG_FILE, f"{JOB_ID}.log"),
            (W / "phase.txt", "phase.txt"),
            (W / "run_meta.txt", "run_meta.txt"),
        ]:
            if lp.is_file():
                gcs_cp(str(lp), f"{GCS_PREFIX}/{rname}")
        if include_zip and ZIP_PATH.is_file():
            gcs_cp(str(ZIP_PATH), f"{GCS_PREFIX}/{ZIP_PATH.name}")


def gcs_loop() -> None:
    while not GCS_STOP.wait(30):
        sync_gcs(include_zip=False)


def sampler() -> None:
    g = open(W / "gpu_mem_mib.csv", "a", encoding="utf-8")
    r = open(W / "ram_used_mib.csv", "a", encoding="utf-8")
    while not STOP_EV.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15
            ).stdout.split()
            if out:
                v = int(out[0])
                PEAK["gpu_mib"] = max(PEAK["gpu_mib"], v)
                g.write(f"{v}\n")
                g.flush()
        except Exception:
            pass
        try:
            mi = {
                l.split(":")[0]: int(l.split()[1])
                for l in open("/proc/meminfo", encoding="utf-8")
                if ":" in l and len(l.split()) > 1
            }
            v = (mi["MemTotal"] - mi["MemAvailable"]) // 1024
            PEAK["ram_mib"] = max(PEAK["ram_mib"], v)
            r.write(f"{v}\n")
            r.flush()
        except Exception:
            pass
        STOP_EV.wait(5)
    g.close()
    r.close()


def stream_cmd(argv: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> tuple[int, float]:
    t0 = time.time()
    p = subprocess.Popen(
        argv, cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    with open(log_path, "ab") as lf, open(LOG_FILE, "ab") as mf:
        assert p.stdout is not None
        for line in iter(p.stdout.readline, b""):
            lf.write(line)
            lf.flush()
            mf.write(line)
            mf.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
    rc = p.wait()
    return rc, time.time() - t0


PROBE_LAUNCHER = r'''
import json, os, runpy, sys
import torch as _torch
if hasattr(_torch, "torch_version") and hasattr(_torch.torch_version, "TorchVersion"):
    _torch.serialization.add_safe_globals([_torch.torch_version.TorchVersion])
JOBDIR = sys.argv[1]
OUT_JSONL = sys.argv[2]
ADAPTER_INFO = sys.argv[3]
sys.path.insert(0, JOBDIR)
import adapters.base as base
_orig_step = base.Adapter.step
def _step(self, frames, ego):
    plan, extra, prov = _orig_step(self, frames, ego)
    try:
        t = plan.trajectory.detach().float().cpu()
        rec = {
            "shape": list(t.shape),
            "dt": float(plan.dt),
            "cmd": [float(c) for c in ego["command"]],
            "vel": [float(x) for x in ego["velocity"]],
            "plan": t[0].tolist() if t.dim() == 3 else t.tolist(),
        }
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"error": repr(e)}) + "\n")
    return plan, extra, prov
base.Adapter.step = _step
_orig_open = base.Adapter.open
def _open(self, *a, **k):
    ret = _orig_open(self, *a, **k)
    try:
        info = getattr(self, "info", None)
        rec = {
            "adapter_class": type(self).__name__,
            "model_class": type(getattr(self, "model", None)).__name__,
            "info": info if isinstance(info, dict) else None,
        }
        with open(ADAPTER_INFO, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, default=str)
    except Exception as e:
        with open(ADAPTER_INFO, "w", encoding="utf-8") as f:
            json.dump({"error": repr(e)}, f)
    return ret
base.Adapter.open = _open
sys.argv = [os.path.join(JOBDIR, "probe_grid.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in FORBIDDEN_ENV + EXTRA_STRIP:
        env.pop(k, None)
    env.update(extra)
    return env


def write_meta_and_pack(rc: int) -> None:
    META["rc"] = rc
    STOP_EV.set()
    time.sleep(0.5)
    try:
        if RS.is_dir():
            r1 = subprocess.run(
                ["bash", "-c", "git rev-parse HEAD; git status --porcelain; git diff --stat"],
                cwd=str(RS), capture_output=True, text=True
            )
            (W / "commit_end.txt").write_text(r1.stdout + r1.stderr, encoding="utf-8")
            r2 = subprocess.run(
                ["git", "rev-parse", "origin/main"],
                cwd=str(RS), capture_output=True, text=True
            )
            (W / "origin_main_end.txt").write_text(r2.stdout.strip() + "\n", encoding="utf-8")
    except Exception:
        (W / "git_end_err.txt").write_text(traceback.format_exc(), encoding="utf-8")

    gpu_name = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True
    ).stdout.strip().replace("\n", "; ")
    lines = [
        f"rc={rc}",
        f"train_rc={META['train_rc']}",
        f"train_wall_s={META['train_wall_s']}",
        f"precheck_rc={META['precheck_rc']}",
        f"precheck_verdict={META['precheck_verdict']}",
        f"probe_rc={META['probe_rc']}",
        f"probe_wall_s={META['probe_wall_s']}",
        f"kink_rc={META['kink_rc']}",
        f"gates_rc={META['gates_rc']}",
        f"launch_rule_rc={META['launch_rule_rc']}",
        f"launch_ok={META['launch_ok']}",
        f"lap_rc={META['lap_rc']}",
        f"lap_wall_s={META['lap_wall_s']}",
        f"lap_metrics_rc={META['lap_metrics_rc']}",
        f"kernel_wall_s={int(time.time() - T0)}",
        f"gpu_mem_peak_mib={PEAK['gpu_mib']}",
        f"ram_peak_mib={PEAK['ram_mib']}",
        f"gpu_device={gpu_name}",
    ]
    (W / "run_meta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (W / "run_meta.json").write_text(json.dumps(META, indent=2) + "\n", encoding="utf-8")
    (W / "rc").write_text(f"{rc}\n", encoding="utf-8")
    mark(f"pack_start rc={rc}")

    # Write SHA256SUMS for every file in W (except SHA256SUMS itself)
    sums_path = W / "SHA256SUMS"
    entries = []
    for p in sorted(W.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(W).as_posix()
            entries.append((sha256_file(p), rel))
    with open(sums_path, "w", encoding="utf-8") as f:
        for digest, rel in entries:
            f.write(f"{digest}  {rel}\n")

    # Build zip with SHA256SUMS included
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for _, rel in entries:
            zf.write(W / rel, arcname=rel)
        zf.write(sums_path, arcname="SHA256SUMS")

    log(f"Packed {len(entries)} files + SHA256SUMS into {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes)")
    GCS_STOP.set()
    sync_gcs(include_zip=True)


def main() -> int:
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=gcs_loop, daemon=True).start()
    mark("start")

    try:
        # 1. Install timm without touching torch / torchvision / numpy
        mark("install_timm")
        import cv2
        import numpy as np
        import scipy
        import torch
        import torchvision
        pins = CNCB_BASE / "pip_constraints.txt"
        pins.write_text(
            f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={np.__version__}\n",
            encoding="utf-8",
        )
        rc_pip, _ = stream_cmd(
            [sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm==1.0.32"],
            CNCB_BASE, dict(os.environ), W / "pip_timm.log"
        )
        if rc_pip != 0:
            log(f"ERROR: pip install timm failed rc={rc_pip}")
            write_meta_and_pack(rc_pip)
            return rc_pip
        import timm
        env_info = (
            f"python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__} "
            f"timm={timm.__version__} cv2={cv2.__version__} scipy={scipy.__version__} "
            f"cuda={torch.cuda.is_available()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"
        )
        (W / "env_info.txt").write_text(env_info + "\n", encoding="utf-8")
        log(env_info)
        assert torch.cuda.is_available(), "CUDA not available"

        # 2. Clone repo and pin exact commit
        mark("clone_repo")
        if RS.exists():
            shutil.rmtree(RS)
        rc_git, _ = stream_cmd(
            ["git", "clone", "--branch", "generic-adapters", URL, str(RS)],
            CNCB_BASE, dict(os.environ), W / "git_clone.log"
        )
        if rc_git != 0:
            write_meta_and_pack(rc_git)
            return rc_git
        if COMMIT:
            subprocess.run(["git", "checkout", COMMIT], cwd=str(RS), check=True)
        head_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(RS), capture_output=True, text=True, check=True).stdout.strip()
        main_sha = subprocess.run(["git", "rev-parse", "origin/main"], cwd=str(RS), capture_output=True, text=True, check=True).stdout.strip()
        (W / "commit.txt").write_text(head_sha + "\n", encoding="utf-8")
        (W / "origin_main.txt").write_text(main_sha + "\n", encoding="utf-8")
        if COMMIT:
            assert head_sha == COMMIT, f"HEAD {head_sha} != {COMMIT}"
        assert main_sha == ORIGIN_MAIN, f"origin/main {main_sha} != {ORIGIN_MAIN}"
        log(f"Repo pinned at HEAD={head_sha}, origin/main={main_sha}")

        scene = RS / "gpu_jobs/mars-three/mars" / f"{EVAL_SCENE}.json"
        job_dir = RS / JOB_SUB

        # The default Underwood renderer draws cameras in headless Chrome. This installs software only.
        if EVAL_SCENE == "underwood":
            mark("install_underwood_renderer")
            for argv in (
                [sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "playwright==1.56.0"],
                [sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"],
            ):
                rc, _ = stream_cmd(argv, CNCB_BASE, dict(os.environ), W / "install_underwood_renderer.log")
                if rc != 0:
                    log(f"ERROR: Underwood renderer install failed rc={rc}")
                    write_meta_and_pack(rc)
                    return rc
            preflight = (
                "import sys; sys.path.insert(0, 'gpu_jobs/mars-three'); "
                "import mars_scene as ms, woods_three; "
                "w = ms.World(); "
                f"car = ms.Car.spawn(w, {ROVER!r}); "
                f"cams = ms.rover_cams({ROVER!r}, True); "
                "r = woods_three.ThreeWoods(); "
                "fr = r.render_many(car, list(cams), 0.0); "
                "print(w.spec['id'], r.describe(), [list(v.shape) for v in fr]); "
                "r.close()"
            )
            mark("underwood_renderer_preflight")
            rc, wall = stream_cmd(
                [sys.executable, "-c", preflight], RS,
                clean_env({"SETUP": "v3", "SAME_START": "1", "RANGE_WORLD": "underwood"}),
                W / "underwood_renderer_preflight.log",
            )
            (W / "underwood_renderer_preflight.json").write_text(
                json.dumps({"rc": rc, "wall_s": round(wall, 1)}) + "\n", encoding="utf-8")
            if rc != 0:
                log(f"ERROR: Underwood renderer preflight failed rc={rc}")
                write_meta_and_pack(rc)
                return rc

        # 3. Download frozen B2 v6.3 trunk and the previously selected head.
        mark("download_trunk")
        trunk_dst = CNCB_IN / "head_B2v6_3.pt"
        assert gcs_cp(f"{GCS_PREFIX}/input/head_B2v6_3.pt", str(trunk_dst)), "failed to download trunk head from GCS"
        got_trunk_sha = sha256_file(trunk_dst)
        assert got_trunk_sha == TRUNK_SHA256, f"trunk sha mismatch: {got_trunk_sha}"
        log(f"Trunk verified: {trunk_dst} sha256={got_trunk_sha}")

        assert COMMIT and head_sha == COMMIT, "GB_COMMIT pin missing or wrong"
        assert timm.__version__ == "1.0.32", f"expected timm 1.0.32, got {timm.__version__}"

        mark("download_head")
        head_path = (CNCB_OUT / HEAD_FILE).resolve()
        assert gcs_cp(f"{GCS_PREFIX}/input/{HEAD_FILE}", str(head_path)), "failed to download selected head"
        head_sha = sha256_file(head_path)
        assert head_sha == EXPECTED_HEAD_SHA256, head_sha
        (W / "head_sha256.txt").write_text(f"{head_sha}  {HEAD_FILE} ({head_path.stat().st_size} B)\n", encoding="utf-8")
        log(f"{HEAD_FILE} sha256={head_sha} bytes={head_path.stat().st_size}")

        ck = torch.load(head_path, map_location="cpu", weights_only=True)
        tr = torch.load(trunk_dst, map_location="cpu", weights_only=True)
        a, b = ck["trunk_state_dict"], tr["trunk_state_dict"]
        same = set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
        dtypes = sorted({str(v.dtype) for group in (ck["state_dict"], a) for v in group.values() if torch.is_tensor(v) and v.is_floating_point()})
        info = {"head_sha256": head_sha, "trunk_sha256": got_trunk_sha, "trunk_tensors": len(a),
                "trunk_bit_identical": same, "floating_dtypes": dtypes, "retrained": False,
                "scene": EVAL_SCENE, "rover": ROVER, "commit": COMMIT, "timm": timm.__version__}
        (W / "weights_verify.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        log("Weights verification: " + json.dumps(info))
        assert same, "head trunk differs from B2 v6.3"
        assert dtypes == ["torch.float32"], dtypes
        del ck, tr, a, b

        (W / f"{EVAL_SCENE}_sha256.txt").write_text(sha256_file(scene) + f"  mars/{EVAL_SCENE}.json\n", encoding="utf-8")

        # One normal evaluation lap; no start offsets, training or selection.
        META["lap_kind"] = "plain"
        META["scene"] = EVAL_SCENE
        META["rover"] = ROVER
        META["output_tag"] = TAG
        unset_args = []
        for key in FORBIDDEN_ENV + ["ROUTE_CMD"]:
            unset_args.extend(["-u", key])
        lap_argv = ["env", *unset_args, "SETUP=v3", "MODE=mars", "STEPS=finish", "SAME_START=1",
                    f"ROVER={ROVER}", f"{HEAD_ENV}={head_path}"]
        metric_env = {"PYTHONPATH": "gpu_jobs/mars-three"}
        if EVAL_SCENE != "hellas":
            lap_argv.append(f"RANGE_WORLD={EVAL_SCENE}")
            metric_env["RANGE_WORLD"] = EVAL_SCENE
        if EVAL_LAP_TAG:
            lap_argv.append(f"LAP_TAG={EVAL_LAP_TAG}")
        lap_argv += [sys.executable, "gpu_jobs/mars-three/infer.py"]
        (W / "lap" / "lap_argv.txt").write_text(" ".join(lap_argv) + "\n", encoding="utf-8")
        lap_env = clean_env({})
        (W / "lap" / "forbidden_env.txt").write_text(
            " ".join(f"{key}={lap_env.get(key)}" for key in FORBIDDEN_ENV + ["ROUTE_CMD"]) + "\n", encoding="utf-8")
        mark(f"lap_start {EVAL_SCENE} {TAG}")
        lap_rc, lap_wall = stream_cmd(lap_argv, RS, lap_env, W / "lap" / "lap_stdout.log")
        META["lap_rc"] = lap_rc
        META["lap_wall_s"] = round(lap_wall, 1)
        mark(f"lap_done rc={lap_rc} wall={lap_wall:.1f}s")

        # Private outputs only; nothing is pushed to GitHub.
        out_dir = job_dir / "out"
        for fn in [f"mars_{TAG}.json", f"trace_v3{WORLD_SUFFIX}.json", "manifest.json", f"run_meta_{TAG}.txt"]:
            src = out_dir / fn
            if src.is_file():
                shutil.copy2(src, W / "lap" / "out" / fn)
        frames = out_dir / "frames"
        (W / "lap" / "out" / "frames").mkdir(parents=True, exist_ok=True)
        for fp in sorted(frames.glob(f"{TAG}_step*.png")) if frames.is_dir() else []:
            if fp.is_file():
                shutil.copy2(fp, W / "lap" / "out" / "frames" / fp.name)

        trace_dst = W / "lap" / "out" / f"mars_{TAG}.json"
        failed = 0
        if lap_rc == 0 and trace_dst.is_file():
            d = json.loads(trace_dst.read_text())
            assert d["rover"] == ROVER and d["same_start"] and d["output_tag"] == TAG
            assert d.get("world", "hellas") == EVAL_SCENE, d.get("world")
            if EVAL_SCENE == "underwood":
                assert d.get("renderer_backend") == "three", d.get("renderer_backend")
            lm_env = clean_env(metric_env)
            for kind, argv in [
                ("lap_metrics", [sys.executable,
                                 "gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63het_v1/lap_metrics_cncb63het_v1.py",
                                 str(trace_dst), "--out", str(W / "eval" / f"lap_metrics_{TAG}.json")]),
                ("report", [sys.executable, __file__, "--report", str(RS), str(trace_dst),
                            str(W / "eval" / f"report_{TAG}.json")]),
            ]:
                rc, _ = stream_cmd(argv, RS, lm_env, W / "eval" / f"{kind}_{TAG}.log")
                if kind == "lap_metrics":
                    META["lap_metrics_rc"] = rc
                else:
                    META["report_rc"] = rc
                if rc != 0:
                    failed = failed or rc
        else:
            log("ERROR: lap failed or trace missing")
            failed = lap_rc or 1

        assert sha256_file(head_path) == head_sha, "head changed during lap"
        assert sha256_file(trunk_dst) == TRUNK_SHA256, "trunk changed during lap"
        write_meta_and_pack(failed)
        return failed
    except Exception:
        tb = traceback.format_exc()
        log(f"FATAL EXCEPTION:\n{tb}")
        (W / "fatal_traceback.txt").write_text(tb, encoding="utf-8")
        write_meta_and_pack(1)
        return 1


def report(rs: str, trace: str, out: str) -> int:
    """Post-hoc summary of a saved lap, scored against the scene recorded in that lap."""
    job = Path(rs) / "gpu_jobs" / "mars-three"
    sys.path.insert(0, str(job))
    import comfort_metrics as cm

    d = json.loads(Path(trace).read_text(encoding="utf-8"))
    world_name = d.get("world", "hellas")
    assert world_name in ("hellas", "underwood"), world_name
    world = json.loads((job / "mars" / f"{world_name}.json").read_text(encoding="utf-8"))
    import mars_scene as ms

    ms_world = ms.World(job / "mars" / f"{world_name}.json")
    comfort = cm.score_trace(d, world, plan_dt=cm.infer_plan_dt(d), path=trace)

    def side(lat: float) -> str:
        return "left" if lat > 0 else "right" if lat < 0 else "centre"

    events = []
    for e in (d.get("lap_events") or {}).get("events", []):
        ev = dict(e)
        ev["side"] = side(float(e.get("lateral_m", 0.0)))
        events.append(ev)
    lats = [float(ms_world.project(st["after"]["x"], st["after"]["z"])["lateral"]) for st in d["steps"]]
    le = d.get("lap_events") or {}
    pf = d.get("plan_follow") or {}
    result = {
        "evaluation_only": True,
        "selection": False,
        "scene": world_name,
        "rover": d["rover"],
        "output_tag": d["output_tag"],
        "renderer": d.get("renderer"),
        "finished": bool(d["finished"]),
        "stop_reason": d.get("stop_reason"),
        "lap_time_s": d.get("lap_time_s"),
        "sim_time_s": d["steps"][-1]["t"] if d["steps"] else 0.0,
        "scored_progress_m": d.get("scored_progress_m"),
        "scored_need_m": d.get("scored_need_m"),
        "route_length_m": d.get("route_length_m"),
        "progress_m": d.get("progress_m"),
        "need_m": d.get("need_m"),
        "off_road_s": le.get("off_road_s"),
        "max_abs_lat_m": round(max((abs(v) for v in lats), default=0.0), 4),
        "comfort": comfort.get("VLA_Mars_Comfort"),
        "kinematic_comfort_0_100": comfort.get("kinematic_comfort_0_100"),
        "comfort_detail": comfort,
        "solid_contact_rows": le.get("solid_contact_rows"),
        "events_convention": "s = station in metres; lateral > 0 is left, lateral < 0 is right",
        "events": events,
        "plan_follow": pf,
        "exec_over_plan": pf.get("exec_over_plan"),
        "gate2": {
            "diagnostic": True,
            "available": False,
            "reason": "This wrapper runs the lap only. probe_grid.py and its Gate 2 stations are defined for Hellas.",
        },
    }
    Path(out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: v for key, v in result.items() if key != "comfort_detail"}, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--report":
        raise SystemExit(report(*sys.argv[2:]))
    raise SystemExit(main())
