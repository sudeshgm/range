#!/usr/bin/env python3
"""GCP L4 end-to-end wrapper for V63-BEV-KIN v1.1 (r33b); set GB_COMMIT to pin the commit."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

T0 = time.time()
RUN_SEED = int(os.environ.get("SEED", os.environ.get("CNCB_SEED", "39")))
if RUN_SEED not in (39, 40):
    raise ValueError(f"SEED must be 39 or 40, got {RUN_SEED}")
_S = "" if RUN_SEED == 39 else f"_s{RUN_SEED}"
_R = "" if RUN_SEED == 39 else f"s{RUN_SEED}"
JOB_ID = os.environ.get("GB_JOB_ID", "v63bevkin-lat-v1-r39-20270101" if RUN_SEED == 39 else f"v63bevkin-lat-v1-r39-s{RUN_SEED}-20270101")
HEAD_FILE = f"head_V63BEVKINLATv1{_S}.pt"
HEAD_ENV = f"VISUAL_V63BEVKINLAT1{_R.upper()}_HEAD"
PRIVATE_DATASET = f"hiddenslave/v63bevkinlat1{_R}-head-private"
W = Path(os.environ.get("GB_W", "/var/tmp/gb_job/work"))
RS = Path(os.environ.get("GB_RS", "/var/tmp/gb_job/range_src"))
ZIP_PATH = Path(os.environ.get("GB_ZIP", f"/var/tmp/gb_job/{JOB_ID}_out.zip"))
GCS_PREFIX = os.environ.get("GB_GCS_PREFIX", "").rstrip("/")

URL = "https://github.com/sudeshgm/range.git"
COMMIT = os.environ.get("GB_COMMIT", "").strip()
ORIGIN_MAIN = "ca447527fa0da9bfdba6e0283c71eeb8caee3c4c"
TRUNK_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
ROVER = f"visual_v63bevkinlat1{_R}"
TAG = f"{ROVER}_openscene_v3"
JOB_SUB = "gpu_jobs/mars-three"

CNCB_BASE = Path(f"/var/tmp/v63bevkinlat1{_R}")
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


if RUN_SEED != 39:
    META.update({"seed": RUN_SEED, "rover": ROVER, "head_file": HEAD_FILE, "head_env": HEAD_ENV, "private_dataset": PRIVATE_DATASET})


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
        if os.environ.pop("GB_R39_PRECLONED", "") == "1" and (RS / ".git").is_dir():
            rc_git = 0
            (W / "git_clone.log").write_text("Reusing repository cloned by the seed-40 wrapper.", encoding="utf-8")
        else:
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

        # 3. Download frozen B2 v6.3 trunk and the same Mars render dirs used for r25/r26.
        mark("download_trunk")
        trunk_dst = CNCB_IN / "head_B2v6_3.pt"
        assert gcs_cp(f"{GCS_PREFIX}/input/head_B2v6_3.pt", str(trunk_dst)), "failed to download trunk head from GCS"
        got_trunk_sha = sha256_file(trunk_dst)
        assert got_trunk_sha == TRUNK_SHA256, f"trunk sha mismatch: {got_trunk_sha}"
        log(f"Trunk verified: {trunk_dst} sha256={got_trunk_sha}")

        mark("download_renders")
        rend = CNCB_IN / "renders"
        hrend = CNCB_IN / "head_renders"
        rend.mkdir(parents=True, exist_ok=True)
        hrend.mkdir(parents=True, exist_ok=True)
        assert gcs_cp(f"{GCS_PREFIX}/input/renders/*", str(rend) + "/"), "failed to download renders"
        assert gcs_cp(f"{GCS_PREFIX}/input/head_renders/*", str(hrend) + "/"), "failed to download head renders"
        log(f"renders files={len(list(rend.glob('*')))} head_renders files={len(list(hrend.glob('*')))}")

        job_dir = RS / JOB_SUB

        # 4. Gate 1 — Training
        mark("gate1_train_start")
        train_env = clean_env({
            "SEED": str(RUN_SEED),
            "CNCB_OUT": str(CNCB_OUT),
            "CNCB_TMP": str(CNCB_TMP),
            "CNCB_TRUNK_HEAD": str(trunk_dst),
            "ELR_PREP_CACHE": os.environ.get("GB_PREP_GCS", "gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar"),
            "ELR_PREP_CACHE_REQUIRED": "1",
        })
        for _k in ("CNCB_META_TGZ", "CNCB_META_DIR", "CNCB_SHARD_DIR", "CNCB_HF_BASE"):
            train_env.pop(_k, None)
        log("CNCB_META/SHARD/HF envs unset, same as r22 SCR-CNCB")
        train_rc, train_wall = stream_cmd(
            [sys.executable, "kaggle_b2_v6/kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1_kernel.py"],
            job_dir, train_env, W / "train" / "train_stdout.log"
        )
        META["train_rc"] = train_rc
        META["train_wall_s"] = round(train_wall, 1)
        mark(f"gate1_train_done rc={train_rc} wall={train_wall:.1f}s")

        # Copy key training artifacts to W/train
        for src in sorted(CNCB_OUT.iterdir()):
            if src.is_file() and src.name != "tokens.pt" and src.stat().st_size < 2_000_000_000:
                shutil.copy2(src, W / "train" / src.name)
            elif src.is_file():
                log(f"Skipping large training artifact {src.name} ({src.stat().st_size} B)")
        hellas = RS / "gpu_jobs/mars-three/mars/hellas.json"
        (W / "hellas_sha256.txt").write_text(sha256_file(hellas) + "  mars/hellas.json" + chr(10), encoding="utf-8")

        # Free temporary OpenScene shards to preserve disk space
        if CNCB_TMP.is_dir():
            shutil.rmtree(CNCB_TMP, ignore_errors=True)
            log(f"Cleaned {CNCB_TMP}")

        head_path = (CNCB_OUT / HEAD_FILE).resolve()
        results_path = (CNCB_OUT / "results.json").resolve()
        if train_rc != 0 or not head_path.is_file() or not results_path.is_file():
            log("ERROR: Gate 1 training failed or missing deliverables")
            write_meta_and_pack(train_rc if train_rc != 0 else 1)
            return train_rc if train_rc != 0 else 1

        head_sha = sha256_file(head_path)
        (W / "head_sha256.txt").write_text(f"{head_sha}  {HEAD_FILE} ({head_path.stat().st_size} B)\n", encoding="utf-8")
        log(f"{HEAD_FILE} sha256={head_sha} bytes={head_path.stat().st_size}")

        # 5. Gate 1 — CPU Precheck
        mark("gate1_precheck_start")
        precheck_json = W / "eval" / f"precheck_v63bevkin_lat_v1{_S}.json"
        precheck_rc, _ = stream_cmd(
            [
                sys.executable,
                "kaggle_b2_v6/kernel_v63bevkin_lat_v1/cpu_precheck_v63bevkin_lat_v1.py",
                "--head", str(head_path),
                "--v63", str(trunk_dst),
                "--results", str(results_path),
                "--renders", str(CNCB_IN / "renders"),
                "--head-renders", str(CNCB_IN / "head_renders"),
                "--epoch-heads", str(CNCB_OUT),
                "--out", str(precheck_json),
            ],
            job_dir, clean_env({"CUDA_VISIBLE_DEVICES": "", "SEED": str(RUN_SEED)}), W / "eval" / "precheck_stdout.log"
        )
        META["precheck_rc"] = precheck_rc
        if precheck_json.is_file():
            META["precheck_verdict"] = json.loads(precheck_json.read_text(encoding="utf-8")).get("verdict")
        mark(f"gate1_precheck_done rc={precheck_rc} verdict={META['precheck_verdict']}")

        if META["precheck_verdict"] != "PASS":
            log("Gate 1 precheck did not PASS; stopping before Gate 2.")
            write_meta_and_pack(0)
            return 0

        # 6. Gate 2 — Stage 2 Probe + kink_post_v611 + gates_v611 + launch_rule_elr_v1
        mark("gate2_probe_start")
        probe_launcher = CNCB_BASE / "launch_probe.py"
        probe_launcher.write_text(PROBE_LAUNCHER, encoding="utf-8")
        raw_plans = W / "eval" / "probe" / "raw_plans.jsonl"
        if raw_plans.exists():
            raw_plans.unlink()
        adapter_info = W / "eval" / "probe" / "adapter_info.json"
        probe_env = clean_env({
            "SETUP": "v3",
            "MODE": "mars",
            "ROVER": ROVER,
            "PROBE_PRESET": "auto",
            HEAD_ENV: str(head_path),
        })
        (W / "eval" / "probe" / "forbidden_env.txt").write_text(
            " ".join(f"{k}={probe_env.get(k)}" for k in FORBIDDEN_ENV) + "\n", encoding="utf-8"
        )
        probe_rc, probe_wall = stream_cmd(
            [sys.executable, str(probe_launcher), str(job_dir), str(raw_plans), str(adapter_info)],
            job_dir, probe_env, W / "eval" / "probe" / "probe_stdout.log"
        )
        META["probe_rc"] = probe_rc
        META["probe_wall_s"] = round(probe_wall, 1)
        mark(f"gate2_probe_done rc={probe_rc} wall={probe_wall:.1f}s")
        if probe_rc != 0:
            write_meta_and_pack(probe_rc)
            return probe_rc

        repo_probe_dir = job_dir / "out" / f"probe_grid_{ROVER}"
        probe_dir = W / "eval" / "probe"
        for ext in ("json", "csv", "md"):
            src = repo_probe_dir / f"full.{ext}"
            if src.is_file():
                shutil.copy2(src, probe_dir / f"full.{ext}")
                shutil.copy2(src, probe_dir / f"full_memzero.{ext}")

        # r33 Gate 2 diagnostic: log kappa at v = 2, 4, 6 m/s (speed-dependence watch)
        try:
            fmz = probe_dir / "full_memzero.json"
            if fmz.is_file():
                _rows = json.loads(fmz.read_text(encoding="utf-8")).get("rows", [])
                _by_v = {}
                for _v in (2.0, 4.0, 6.0):
                    _sub = [
                        r for r in _rows
                        if float(r.get("lat_req", 0.0)) == 0.0
                        and float(r.get("head_deg", 0.0)) == 0.0
                        and r.get("cmd") == "STRAIGHT"
                        and abs(float(r.get("v", -1.0)) - _v) < 1e-6
                    ]
                    _per_s = {str(int(round(float(r["s_req"])))): round(float(r["kappa_mean_deg_per_m"]), 4) for r in _sub}
                    _abs_k = [abs(float(r["kappa_mean_deg_per_m"])) for r in _sub]
                    _by_v[f"v{int(_v)}"] = {
                        "n": len(_sub),
                        "median_abs_kappa_deg_per_m": round(sorted(_abs_k)[len(_abs_k) // 2], 4) if _abs_k else None,
                        "mean_abs_kappa_deg_per_m": round(sum(_abs_k) / len(_abs_k), 4) if _abs_k else None,
                        "per_station": _per_s,
                    }
                # Spread across v=2, 4, 6 per station
                _spreads = {}
                for _st in sorted({k for _d in _by_v.values() for k in _d["per_station"]}):
                    _vals = [_by_v[f"v{int(_v)}"]["per_station"][_st] for _v in (2.0, 4.0, 6.0) if _st in _by_v[f"v{int(_v)}"]["per_station"]]
                    if len(_vals) == 3:
                        _spreads[_st] = round(max(_vals) - min(_vals), 4)
                _krep = {"by_speed": _by_v, "max_minus_min_per_station_deg_per_m": _spreads}
                (probe_dir / f"kappa_by_speed_v63bevkin_lat_v1{_S}.json").write_text(json.dumps(_krep, indent=2) + "\n", encoding="utf-8")
                META["kappa_by_speed"] = _krep
                log(f"Gate 2 kappa(v=2,4,6): {json.dumps(_krep)}")
        except Exception as _ke:
            log(f"WARN: kappa_by_speed diagnostic failed: {_ke}")

        # kink_post_v611.py
        mark("gate2_kink_start")
        kink_rc, _ = stream_cmd(
            [sys.executable, "kaggle_b2_v6/kernel_v611/kink_post_v611.py", str(RS), str(probe_dir), f"V63BEVKINLATv1{_S}"],
            job_dir, clean_env({}), probe_dir / "kink_stdout.log"
        )
        META["kink_rc"] = kink_rc
        kink_src = job_dir / "kaggle_b2_v6" / "kernel_v611" / f"kink_guard_V63BEVKINLATv1{_S}_post.json"
        kink_dst = probe_dir / f"kink_guard_V63BEVKINLATv1{_S}_post.json"
        if kink_src.is_file():
            shutil.move(str(kink_src), str(kink_dst))
        if kink_rc != 0 or not kink_dst.is_file():
            log("ERROR: kink_post_v611 failed")
            write_meta_and_pack(kink_rc if kink_rc != 0 else 1)
            return kink_rc if kink_rc != 0 else 1

        # gates_v611.py unchanged
        mark("gate2_gates_start")
        gates_rc, _ = stream_cmd(
            [sys.executable, "kaggle_b2_v6/kernel_v611/gates_v611.py", str(probe_dir), str(kink_dst), str(precheck_json)],
            job_dir, clean_env({}), probe_dir / "gates_stdout.log"
        )
        META["gates_rc"] = gates_rc
        gates_json = probe_dir / "gates_b2v611_stage2.json"
        if gates_rc != 0 or not gates_json.is_file():
            log("ERROR: gates_v611 failed")
            write_meta_and_pack(gates_rc if gates_rc != 0 else 1)
            return gates_rc if gates_rc != 0 else 1

        # launch_rule_elr_v1.py
        mark("gate2_launch_rule_start")
        launch_json = probe_dir / f"launch_v63bevkin_lat_v1{_S}_stage2.json"
        launch_rc, _ = stream_cmd(
            [
                sys.executable,
                "kaggle_b2_v6/kernel_v63bevkin_lat_v1/launch_rule_v63bevkin_lat_v1.py",
                str(gates_json),
                str(precheck_json),
                str(probe_dir / "full_memzero.json"),
                "--out", str(launch_json),
            ],
            job_dir, clean_env({}), probe_dir / "launch_rule_stdout.log"
        )
        META["launch_rule_rc"] = launch_rc
        if launch_json.is_file():
            META["launch_ok"] = bool(json.loads(launch_json.read_text(encoding="utf-8")).get("launch_ok"))
        mark(f"gate2_done launch_ok={META['launch_ok']}")

        # 7. Gate 3 — Plain Mars Lap if launch_ok is True, OR the preregistered r33b gate-validation lap:
        #    if Gate 2 has g2, g3, g5 and g7 passing with no kills, and g4 fails only as over-curvature with a
        #    ratio <= 1.60, run the Gate 3 lap anyway and label it a "gate-validation lap" (r21b precedent).
        #    If g4 > 1.60, or g2 or g3 fails, no lap. No gate threshold changes.
        lap_kind = "plain" if META["launch_ok"] else None
        train_results = CNCB_OUT / "results.json"
        if train_results.is_file():
            trj = json.loads(train_results.read_text(encoding="utf-8"))
            sel = trj.get("selection") or {}
            if sel.get("no_eligible_epoch") or trj.get("selected_epoch") is None:
                lap_kind = None
                META["no_eligible_epoch"] = True
                log("No held-public eligible epoch; skipping Gate 3 lap.")
        gv = {"rule": "gate-validation lap iff precheck PASS AND not launch_ok AND no kills AND g2_lat+, g3_lat-, "
                      "g5_right, g7_kink pass AND g4_straight fails only as over-curvature (sign 6/6, s40 <= 1.05, "
                      "s450 <= 0.65) AND 1.45 < g4 median_ratio <= 1.60; thresholds unchanged",
              "eligible": False}
        if not META["launch_ok"] and gates_json.is_file():
            gd = json.loads(gates_json.read_text(encoding="utf-8"))
            gm = gd.get("gates") or {}
            g4 = gm.get("g4_straight") or {}
            g4v = g4.get("values") or {}
            pre_ok = False
            if precheck_json.is_file():
                pre_ok = json.loads(precheck_json.read_text(encoding="utf-8")).get("verdict") == "PASS"
            n_st = len(gd.get("stations") or [])
            g4_only_over = (
                not bool(g4.get("pass", False))
                and g4v.get("sign_match") == f"{n_st}/{n_st}" and n_st == 6
                and g4v.get("s40_abs") is not None and float(g4v["s40_abs"]) <= 1.05
                and g4v.get("s450_abs") is not None and float(g4v["s450_abs"]) <= 0.65
                and g4v.get("median_ratio") is not None and float(g4v["median_ratio"]) > 1.45
            )
            ratio = None if g4v.get("median_ratio") is None else float(g4v["median_ratio"])
            gv.update({
                "precheck_pass": pre_ok,
                "any_kill": bool(gd.get("any_kill", True)),
                "g2_lat+_pass": bool((gm.get("g2_lat+") or {}).get("pass", False)),
                "g3_lat-_pass": bool((gm.get("g3_lat-") or {}).get("pass", False)),
                "g5_right_pass": bool((gm.get("g5_right") or {}).get("pass", False)),
                "g7_kink_pass": bool((gm.get("g7_kink") or {}).get("pass", False)),
                "g4_straight_pass": bool(g4.get("pass", False)),
                "g4_fails_only_as_over_curvature": bool(g4_only_over),
                "g4_median_ratio": ratio,
            })
            gv["eligible"] = bool(
                pre_ok and not gv["any_kill"] and gv["g2_lat+_pass"] and gv["g3_lat-_pass"]
                and gv["g5_right_pass"] and gv["g7_kink_pass"] and g4_only_over
                and ratio is not None and ratio <= 1.60
            )
            if False and gv["eligible"]:  # r38: normal launch_ok only
                lap_kind = "gate-validation"
        META["gate_validation"] = gv
        META["lap_kind"] = lap_kind
        (probe_dir / f"gate_validation_rule_v63bevkin_lat_v1{_S}.json").write_text(json.dumps(gv, indent=2) + "\n", encoding="utf-8")
        if lap_kind is not None:
            if lap_kind == "gate-validation":
                mark("gate3_gate_validation_lap_start")
                log("Gate 3: running preregistered gate-validation lap (launch_ok False; r33b rule, r21b precedent).")
                (W / "lap" / "GATE_VALIDATION_LAP.txt").write_text(
                    "gate-validation lap (r33b preregistered rule, r21b precedent)\n" + json.dumps(gv, indent=2) + "\n",
                    encoding="utf-8",
                )
            mark("gate3_lap_start")
            unset_args = []
            for k in FORBIDDEN_ENV + ["ROUTE_CMD"]:
                unset_args.extend(["-u", k])
            lap_argv = [
                "env", *unset_args,
                "SETUP=v3", "MODE=mars", "STEPS=finish", "SAME_START=1",
                f"ROVER={ROVER}", f"{HEAD_ENV}={head_path}",
                sys.executable, "gpu_jobs/mars-three/infer.py",
            ]
            (W / "lap" / "lap_argv.txt").write_text(" ".join(lap_argv) + "\n", encoding="utf-8")
            lap_env = clean_env({})
            (W / "lap" / "forbidden_env.txt").write_text(
                " ".join(f"{k}={lap_env.get(k)}" for k in FORBIDDEN_ENV + ["ROUTE_CMD"]) + "\n",
                encoding="utf-8",
            )
            lap_rc, lap_wall = stream_cmd(lap_argv, RS, lap_env, W / "lap" / "lap_stdout.log")
            META["lap_rc"] = lap_rc
            META["lap_wall_s"] = round(lap_wall, 1)
            mark(f"gate3_lap_done rc={lap_rc} wall={lap_wall:.1f}s")

            out_dir = job_dir / "out"
            for fn in [f"mars_{TAG}.json", "trace_v3.json", "manifest.json", f"run_meta_{TAG}.txt"]:
                src = out_dir / fn
                if src.is_file():
                    dst_name = fn.replace(".json", f"{_S}.json") if fn in ("trace_v3.json", "manifest.json") else fn
                    shutil.copy2(src, W / "lap" / "out" / dst_name)

            frames_dst = W / "lap" / "out" / "frames"
            frames_dst.mkdir(parents=True, exist_ok=True)
            for fp in sorted((out_dir / "frames").glob(f"{TAG}_*")):
                if fp.is_file():
                    shutil.copy2(fp, frames_dst / fp.name)

            trace_dst = W / "lap" / "out" / f"mars_{TAG}.json"
            if lap_rc == 0 and trace_dst.is_file():
                mark("gate3_metrics_start")
                lm_env = clean_env({"PYTHONPATH": "gpu_jobs/mars-three"})
                lm_rc, _ = stream_cmd(
                    [
                        sys.executable,
                        "gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63het_v1/lap_metrics_cncb63het_v1.py",
                        str(trace_dst),
                        "--out", str(W / "eval" / f"lap_metrics_v63bevkin_lat_v1{_S}.json"),
                    ],
                    RS, lm_env, W / "eval" / "lap_metrics_stdout.log"
                )
                META["lap_metrics_rc"] = lm_rc
                mark(f"gate3_metrics_done rc={lm_rc}")
            else:
                log("ERROR: Gate 3 lap failed or trace missing")
                write_meta_and_pack(lap_rc if lap_rc != 0 else 1)
                return lap_rc if lap_rc != 0 else 1
        else:
            log("launch_ok is False and the gate-validation rule is not met; skipping Gate 3 lap per protocol.")

        write_meta_and_pack(0)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log(f"FATAL EXCEPTION:\n{tb}")
        (W / "fatal_traceback.txt").write_text(tb, encoding="utf-8")
        write_meta_and_pack(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
