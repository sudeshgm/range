#!/usr/bin/env python3
"""GCP L4 job for r30 CNCB63-HET-CAL v1 (no retraining).

Order: calibrate tau_cal per saved r29b epoch on the public held split -> rerun held-only selection on the calibrated
plans -> precheck (r29b 27 checks + r30 tau_cal Gate 0 checks) -> Gate 2 (probe, kink_post_v611, gates_v611,
launch_rule_cncb63_v1, all unchanged) -> Gate 3 plain Mars lap only if launch_ok.

Env: GB_COMMIT (optional: pin the generic-adapters commit), GB_JOB_ID, GB_W, GB_RS, GB_ZIP, GB_GCS_PREFIX.
Inputs under <GB_GCS_PREFIX>/input/: head_B2v6_3.pt, renders/*, head_renders/*, heads/* (the 41 r29b heads +
heads_SHA256SUMS.txt + results.json + held_preds.npz), prep/elr_v1_prep.tar.
"""
import glob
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
JOB_ID = os.environ.get("GB_JOB_ID", "cncb63hetcal-v1-r30-20261231")
W = Path(os.environ.get("GB_W", "/var/tmp/gb_job/work"))
RS = Path(os.environ.get("GB_RS", "/var/tmp/gb_job/range_src"))
ZIP_PATH = Path(os.environ.get("GB_ZIP", f"/var/tmp/gb_job/{JOB_ID}_out.zip"))
GCS_PREFIX = os.environ.get("GB_GCS_PREFIX", "").rstrip("/")

URL = "https://github.com/sudeshgm/range.git"
COMMIT = os.environ.get("GB_COMMIT", "").strip()
PREP_GCS = os.environ.get("GB_PREP_GCS", "").strip()  # optional override; default <GB_GCS_PREFIX>/input/prep/elr_v1_prep.tar
ORIGIN_MAIN = "ca447527fa0da9bfdba6e0283c71eeb8caee3c4c"
TRUNK_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
ROVER = "visual_cncb63hetcal"
TAG = "visual_cncb63hetcal_openscene_v3"
JOB_SUB = "gpu_jobs/mars-three"

CNCB_BASE = Path("/var/tmp/cncb63hetcal")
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
    "calibrate_rc": None,
    "select_rc": None,
    "selected_epoch": None,
    "tau_cal_selected": None,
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
        f"calibrate_rc={META['calibrate_rc']}",
        f"select_rc={META['select_rc']}",
        f"selected_epoch={META['selected_epoch']}",
        f"tau_cal_selected={META['tau_cal_selected']}",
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
            [sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm>=1.0"],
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

        # 4. No training. Download the existing r29b heads and results, then verify sha256.
        mark("download_existing_heads")
        CNCB_OUT.mkdir(parents=True, exist_ok=True)
        assert gcs_cp(f"{GCS_PREFIX}/input/heads/*", str(CNCB_OUT) + "/"), "failed to download existing heads"
        expected = {}
        for line in (CNCB_OUT / "heads_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split()
                expected[Path(name).name] = digest
        bad = []
        for name, digest in sorted(expected.items()):
            p = CNCB_OUT / name
            got = sha256_file(p) if p.is_file() else "MISSING"
            if got != digest:
                bad.append(f"{name} got {got} expected {digest}")
        n_heads = len(list(CNCB_OUT.glob("head_CNCB63HETv1*.pt")))
        log(f"existing heads downloaded: {n_heads}; manifest entries: {len(expected)}; mismatches: {len(bad)}")
        (W / "heads_verify.txt").write_text(
            f"heads={n_heads}\nmanifest={len(expected)}\nmismatches={len(bad)}\n" + "\n".join(bad) + "\n",
            encoding="utf-8",
        )
        if bad or n_heads != 41 or len(expected) < 41:
            log("ERROR: existing head checksum verification failed")
            write_meta_and_pack(1)
            return 1
        META["train_rc"] = "skipped_no_retraining"
        for srcf in sorted(CNCB_OUT.iterdir()):
            if srcf.is_file() and srcf.name in ("results.json", "heads_SHA256SUMS.txt"):
                shutil.copy2(srcf, W / "train" / srcf.name)
        hellas = RS / "gpu_jobs/mars-three/mars/hellas.json"
        (W / "hellas_sha256.txt").write_text(sha256_file(hellas) + "  mars/hellas.json" + chr(10), encoding="utf-8")

        r29b_head = (CNCB_OUT / "head_CNCB63HETv1.pt").resolve()
        if not r29b_head.is_file() or not (CNCB_OUT / "results.json").is_file():
            log("ERROR: missing r29b selected head or results.json")
            write_meta_and_pack(1)
            return 1
        r29b_sha = sha256_file(r29b_head)
        if r29b_sha != "aa476cc16ad99cd074ff016d7e29d28acc5c91f48f0f37ade7d981e6705e99bb":
            log(f"ERROR: r29b selected head sha mismatch {r29b_sha}")
            write_meta_and_pack(1)
            return 1
        log(f"r29b head_CNCB63HETv1.pt sha256={r29b_sha}")

        # 4b. Public OpenScene prepared-data cache (same prep cache r29b restored)
        mark("download_prep_cache")
        prep_tar = CNCB_IN / "prep" / "elr_v1_prep.tar"
        prep_tar.parent.mkdir(parents=True, exist_ok=True)
        prep_src = PREP_GCS or f"{GCS_PREFIX}/input/prep/elr_v1_prep.tar"
        assert gcs_cp(prep_src, str(prep_tar)), f"failed to download prep cache from {prep_src}"
        log(f"prep cache {prep_tar} sha256={sha256_file(prep_tar)} bytes={prep_tar.stat().st_size}")

        CAL_DIR = CNCB_BASE / "cal"
        CAL_DIR.mkdir(parents=True, exist_ok=True)
        KCAL = "kaggle_b2_v6/kernel_cncb63hetcal_v1"

        # 4c. Step 1: calibrate tau_cal for each saved r29b epoch (public held split only)
        mark("calibrate_start")
        cal_rc, _ = stream_cmd(
            [sys.executable, f"{KCAL}/calibrate_cncb63hetcal_v1.py", "--heads-dir", str(CNCB_OUT),
             "--prep", str(prep_tar), "--out-dir", str(CAL_DIR), "--device", "cuda",
             "--work", str(CNCB_TMP)],
            job_dir, clean_env({}), W / "eval" / "calibrate_stdout.log"
        )
        META["calibrate_rc"] = cal_rc
        mark(f"calibrate_done rc={cal_rc}")
        if (CAL_DIR / "calibration_cncb63hetcal_v1.json").is_file():
            shutil.copy2(CAL_DIR / "calibration_cncb63hetcal_v1.json", W / "eval" / "calibration_cncb63hetcal_v1.json")
        if cal_rc != 0:
            log("ERROR: calibration failed")
            write_meta_and_pack(cal_rc)
            return cal_rc

        # 4d. Step 2: rerun held-only selection on the calibrated plans
        mark("select_start")
        sel_rc, _ = stream_cmd(
            [sys.executable, f"{KCAL}/select_cncb63hetcal_v1.py", "--cal-dir", str(CAL_DIR),
             "--prep", str(prep_tar), "--device", "cuda", "--work", str(CNCB_TMP)],
            job_dir, clean_env({}), W / "eval" / "select_stdout.log"
        )
        META["select_rc"] = sel_rc
        mark(f"select_done rc={sel_rc}")
        for fn in ("results.json", "held_preds.npz"):
            if (CAL_DIR / fn).is_file():
                shutil.copy2(CAL_DIR / fn, W / "eval" / (fn if fn != "results.json" else "results_cncb63hetcal_v1.json"))
        cal_heads = W / "cal_heads"
        cal_heads.mkdir(parents=True, exist_ok=True)
        with open(cal_heads / "SHA256SUMS.txt", "w", encoding="utf-8") as f:
            for hp in sorted(CAL_DIR.glob("head_CNCB63HETCALv1*.pt")):
                shutil.copy2(hp, cal_heads / hp.name)
                f.write(f"{sha256_file(hp)}  {hp.name}\n")
        if sel_rc != 0:
            log("ERROR: selection failed")
            write_meta_and_pack(sel_rc)
            return sel_rc
        head_path = (CAL_DIR / "head_CNCB63HETCALv1.pt").resolve()
        results_path = (CAL_DIR / "results.json").resolve()
        sel_doc = json.loads(results_path.read_text(encoding="utf-8"))
        META["selected_epoch"] = sel_doc.get("selected_epoch")
        META["tau_cal_selected"] = sel_doc.get("tau_cal_selected")
        head_sha = sha256_file(head_path)
        (W / "head_sha256.txt").write_text(f"{head_sha}  head_CNCB63HETCALv1.pt ({head_path.stat().st_size} B)\n", encoding="utf-8")
        log(f"selected epoch {META['selected_epoch']} tau_cal {META['tau_cal_selected']} head sha256={head_sha}")

        # 5. Gate 1: CPU Precheck (r29b 27 checks + r30 tau_cal checks)
        mark("gate1_precheck_start")
        precheck_json = W / "eval" / "precheck_cncb63hetcal_v1.json"
        precheck_rc, _ = stream_cmd(
            [
                sys.executable,
                f"{KCAL}/cpu_precheck_cncb63hetcal_v1.py",
                "--head", str(head_path),
                "--v63", str(trunk_dst),
                "--results", str(results_path),
                "--renders", str(CNCB_IN / "renders"),
                "--head-renders", str(CNCB_IN / "head_renders"),
                "--epoch-heads", str(CAL_DIR),
                "--out", str(precheck_json),
            ],
            job_dir, clean_env({"CUDA_VISIBLE_DEVICES": ""}), W / "eval" / "precheck_stdout.log"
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
            "VISUAL_CNCB63HETCAL_HEAD": str(head_path),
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

        # kink_post_v611.py
        mark("gate2_kink_start")
        kink_rc, _ = stream_cmd(
            [sys.executable, "kaggle_b2_v6/kernel_v611/kink_post_v611.py", str(RS), str(probe_dir), "CNCB63HETCALv1"],
            job_dir, clean_env({}), probe_dir / "kink_stdout.log"
        )
        META["kink_rc"] = kink_rc
        kink_src = job_dir / "kaggle_b2_v6" / "kernel_v611" / "kink_guard_CNCB63HETCALv1_post.json"
        kink_dst = probe_dir / "kink_guard_CNCB63HETCALv1_post.json"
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
        launch_json = probe_dir / "launch_cncb63het_v1_stage2.json"
        launch_rc, _ = stream_cmd(
            [
                sys.executable,
                "kaggle_b2_v6/kernel_cncb63het_v1/launch_rule_cncb63_v1.py",
                str(gates_json),
                str(precheck_json),
                "--out", str(launch_json),
            ],
            job_dir, clean_env({}), probe_dir / "launch_rule_stdout.log"
        )
        META["launch_rule_rc"] = launch_rc
        if launch_json.is_file():
            META["launch_ok"] = bool(json.loads(launch_json.read_text(encoding="utf-8")).get("launch_ok"))
        mark(f"gate2_done launch_ok={META['launch_ok']}")

        # 7. Gate 3 — Plain Mars Lap ONLY if launch_ok is True
        if META["launch_ok"]:
            mark("gate3_lap_start")
            unset_args = []
            for k in FORBIDDEN_ENV + ["ROUTE_CMD"]:
                unset_args.extend(["-u", k])
            lap_argv = [
                "env", *unset_args,
                "SETUP=v3", "MODE=mars", "STEPS=finish", "SAME_START=1",
                f"ROVER={ROVER}", f"VISUAL_CNCB63HETCAL_HEAD={head_path}",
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
                    shutil.copy2(src, W / "lap" / "out" / fn)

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
                        "--out", str(W / "eval" / "lap_metrics_cncb63het_v1.json"),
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
            log("launch_ok is False; skipping Gate 3 lap per protocol.")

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
