#!/usr/bin/env python3
"""$0 GCP L4 wrapper for r40 BEV-KIN-REC v1 (Branch A) training + Gate 1 & Gate 2 eval.

Preregistration: gpu_jobs/mars-three/r40/PREREG_r40.md (commit ab1892f76616b160ab4f5abf8d46c43eed62e8c9).
Uses streaming frozen B2 v6.3 trunk (peak host RAM < 8 GiB -> fits g2-standard-4 / g2-standard-8, NOT 128 GiB).
Outputs go to private GCS bucket gs://gpubot-e3bd1c1e/jobs/<JOB_ID>/ and private HF dataset pattern
hiddenslave/r40bevkinrec-head-private.
Zero simulation scenes or laps are prepared or run in this wrapper.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import zipfile
from pathlib import Path

T0 = time.time()
JOB_ID = os.environ.get("GB_JOB_ID", "r40-bevkinrec-v1-a-20270102")
PRIVATE_DATASET = "hiddenslave/r40bevkinrec-head-private"
W = Path(os.environ.get("GB_W", "/var/tmp/gb_job/work"))
RS = Path(os.environ.get("GB_RS", "/var/tmp/gb_job/range_src"))
ZIP_PATH = Path(os.environ.get("GB_ZIP", f"/var/tmp/gb_job/{JOB_ID}_out.zip"))
GCS_PREFIX = os.environ.get("GB_GCS_PREFIX", "").rstrip("/")

URL = "https://github.com/sudeshgm/range.git"
COMMIT = os.environ.get("GB_COMMIT", "641dbeae98821c33cf97d48d451d029e4a28d1d3").strip()
PREREG_COMMIT = "ab1892f76616b160ab4f5abf8d46c43eed62e8c9"

# Pinned SHA256s (must match PREREG_r40.md)
B2_HEAD_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"
R39B_HEAD_SHA256 = "521a8e26b73d8a9a0fd60501477322ee05063934a5eabc0abb04e8afc8c52536"
PREP_TAR_SHA256 = "7181e3503868958c680e0b42a1f033e2eff102c2a42d505a3d193067c2776662"
MINI_META_SHA256 = "c2e08867e062ba916eccd56df191e728d42fb94de854c28f2226eed14cecd8be"

PREP_TAR_GCS = os.environ.get(
    "R40_PREP_TAR_GCS",
    "gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar",
)
RUN_SEED = int(os.environ.get("SEED", "40"))
EPOCHS = int(os.environ.get("R40_EPOCHS", "6"))
BATCH_SIZE = int(os.environ.get("R40_BATCH_SIZE", "16"))
N_PERT = int(os.environ.get("R40_N_PERT", "3"))

BASE = Path("/var/tmp/r40_bevkinrec")
IN_DIR = BASE / "input"
PREP_DIR = BASE / "prep"
MINI_DIR = BASE / "mini_prep"
OUT_DIR = W / "train"

for d in (W, IN_DIR, PREP_DIR, MINI_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_FILE = W / f"{JOB_ID}.log"
PEAK = {"gpu_mib": 0, "ram_mib": 0}
STOP_EV = threading.Event()
GCS_STOP = threading.Event()
GCS_LOCK = threading.Lock()
META: dict = {
    "job_id": JOB_ID,
    "branch": "A",
    "seed": RUN_SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "n_pert": N_PERT,
    "prereg_commit": PREREG_COMMIT,
    "code_commit": COMMIT,
    "private_dataset": PRIVATE_DATASET,
    "rc": None,
    "gate0_rc": None,
    "train_rc": None,
    "train_wall_s": None,
    "launch_ok_public": None,
    "selected_epoch": None,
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


def assert_sha(p: Path, expected: str, label: str) -> None:
    got = sha256_file(p)
    if got != expected:
        raise RuntimeError(f"SHA256 mismatch for {label} ({p}): got {got}, expected {expected}")
    log(f"SHA256 OK {label}: {got}")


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
                capture_output=True, text=True, timeout=15,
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
            lf.write(line); lf.flush()
            mf.write(line); mf.flush()
            sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
    return p.wait(), time.time() - t0


def build_mini_prep(mini_tgz: Path, exclude_logs: set[str], out_dir: Path, max_frames: int = 240) -> bool:
    """Build 200+ untouched OpenScene mini moving frames from mini.tgz + HF sensor mini shards 0..3."""
    try:
        import cv2
        import numpy as np
        from huggingface_hub import hf_hub_download

        meta_dir = BASE / "mini_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(mini_tgz, "r:gz") as tf:
            tf.extractall(meta_dir)

        sensor_dir = BASE / "mini_sensor"
        sensor_dir.mkdir(parents=True, exist_ok=True)
        for shard in range(4):
            tgz = hf_hub_download(
                repo_id="OpenDriveLab/OpenScene",
                repo_type="dataset",
                filename=f"openscene-v1.1/openscene_sensor_mini_camera/openscene_sensor_mini_camera_{shard}.tgz",
                local_dir=str(BASE / "hf_mini"),
            )
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(sensor_dir)

        img_dir = out_dir / "frames"
        img_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        files = {}
        cams = ("CAM_L0", "CAM_F0", "CAM_R0")

        for pkl in sorted(meta_dir.rglob("*.pkl")):
            log_name = pkl.stem
            if log_name in exclude_logs:
                continue
            frames = pickle.load(pkl.open("rb"))
            for i in range(len(frames) - 8):
                if len(rows) >= max_frames:
                    break
                fr = frames[i]
                ego = fr.get("ego2global_translation")
                if ego is None:
                    continue
                vel = fr.get("ego_dynamic_state", [0, 0, 0, 0])
                vx, vy = float(vel[0]), float(vel[1])
                if vx < 1.5:
                    continue
                # Check all 3 cameras exist on disk
                c_imgs = []
                ok = True
                for c in cams:
                    rel = fr.get("cams", {}).get(c, {}).get("data_path", "")
                    cand = sensor_dir / rel
                    if not cand.is_file():
                        ok = False
                        break
                    im = cv2.imread(str(cand), cv2.IMREAD_COLOR)
                    if im is None:
                        ok = False
                        break
                    c_imgs.append(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA))
                if not ok:
                    continue
                # Build 8-step future trajectory in current ego frame
                import math
                from pyquaternion import Quaternion
                q0 = Quaternion(fr["ego2global_rotation"])
                t0 = np.asarray(fr["ego2global_translation"], dtype=np.float64)
                y_steps = []
                for k in range(1, 9):
                    fk = frames[i + k]
                    dt = np.asarray(fk["ego2global_translation"], dtype=np.float64) - t0
                    rel_xyz = q0.inverse.rotate(dt)
                    qk = q0.inverse * Quaternion(fk["ego2global_rotation"])
                    psi = float(qk.yaw_pitch_roll[0])
                    y_steps.append([float(rel_xyz[0]), float(rel_xyz[1]), psi])
                y_arr = np.asarray(y_steps, dtype=np.float32)
                if y_arr[7, 0] < 6.0:
                    continue
                tok = fr["token"]
                rel_out = f"frames/{tok}.jpg"
                cv2.imwrite(str(out_dir / rel_out), np.concatenate(c_imgs, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cmd = fr.get("driving_command", [0, 1, 0, 0])
                u = np.array([float(cmd[0]), float(cmd[1]), float(cmd[2]), float(cmd[3]), vx, vy, 0.0, 0.0], dtype=np.float32)
                rows.append({"token": tok, "log": log_name, "u": u, "y": y_arr, "held": True})
                files[tok] = rel_out
            if len(rows) >= max_frames:
                break

        if len(rows) < 200:
            log(f"WARNING: mini_prep built only {len(rows)} frames (< 200)")
            return False
        pickle.dump({"rows": rows, "files": files}, (out_dir / "prep.pkl").open("wb"))
        log(f"Built mini_prep with {len(rows)} untouched mini moving frames")
        return True
    except Exception as e:
        log(f"mini_prep build failed: {e!r}")
        return False


def main() -> int:
    t_s = threading.Thread(target=sampler, daemon=True)
    t_g = threading.Thread(target=gcs_loop, daemon=True)
    t_s.start()
    t_g.start()

    try:
        mark("init")
        if not COMMIT:
            raise RuntimeError("GB_COMMIT must be set to the pinned sudeshgm/range commit SHA")

        # 1. Install timm==1.0.32 & pyquaternion with torch/numpy pins
        mark("pip_deps")
        import numpy as _np
        import torch as _torch
        pins = W / "pip_pins.txt"
        pins.write_text(f"torch=={_torch.__version__}\nnumpy=={_np.__version__}\n")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "-c", str(pins), "timm==1.0.32", "pyquaternion"])

        # 2. Clone sudeshgm/range at exact pinned COMMIT
        mark("clone_repo")
        if RS.exists():
            shutil.rmtree(RS)
        subprocess.check_call(["git", "clone", "--quiet", URL, str(RS)])
        subprocess.check_call(["git", "-C", str(RS), "checkout", "--quiet", COMMIT])
        got_commit = subprocess.check_output(["git", "-C", str(RS), "rev-parse", "HEAD"], text=True).strip()
        log(f"Checked out sudeshgm/range @ {got_commit}")
        META["code_commit"] = got_commit

        # 3. Download & verify all pinned inputs from private GCS bucket
        mark("download_inputs")
        b2_dst = IN_DIR / "head_B2v6_3.pt"
        r39_dst = IN_DIR / "head_V63BEVKINLATv1.pt"
        prep_tar = IN_DIR / "elr_v1_prep.tar"
        mini_tgz = IN_DIR / "mini.tgz"

        assert gcs_cp(f"{GCS_PREFIX}/input/head_B2v6_3.pt", str(b2_dst)), "failed to download head_B2v6_3.pt"
        assert gcs_cp(f"{GCS_PREFIX}/input/head_V63BEVKINLATv1.pt", str(r39_dst)), "failed to download head_V63BEVKINLATv1.pt"
        assert gcs_cp(PREP_TAR_GCS, str(prep_tar)), f"failed to download {PREP_TAR_GCS}"
        has_mini = gcs_cp(f"{GCS_PREFIX}/input/mini.tgz", str(mini_tgz))

        assert_sha(b2_dst, B2_HEAD_SHA256, "head_B2v6_3.pt")
        assert_sha(r39_dst, R39B_HEAD_SHA256, "head_V63BEVKINLATv1.pt")
        assert_sha(prep_tar, PREP_TAR_SHA256, "elr_v1_prep.tar")
        if has_mini:
            assert_sha(mini_tgz, MINI_META_SHA256, "mini.tgz")

        # 4. Extract elr_v1_prep.tar
        mark("extract_prep")
        with tarfile.open(prep_tar, "r:*") as tf:
            tf.extractall(PREP_DIR)
        prep_meta = pickle.load((PREP_DIR / "prep.pkl").open("rb"))
        used_logs = {r["log"] for r in prep_meta["rows"]}
        log(f"Extracted elr_v1_prep.tar: {len(prep_meta['rows'])} rows across {len(used_logs)} logs")

        # 5. Build 200 untouched mini moving frames for Gate 2
        mini_ok = False
        if has_mini:
            mark("build_mini")
            mini_ok = build_mini_prep(mini_tgz, used_logs, MINI_DIR, max_frames=240)

        # 6. Run Gate 0 on VM before training
        mark("gate0")
        r40_dir = RS / "gpu_jobs" / "mars-three" / "r40"
        g0_env = dict(os.environ)
        g0_env["R40_B2_HEAD"] = str(b2_dst)
        rc_g0, _ = stream_cmd(
            [sys.executable, str(r40_dir / "cpu_precheck_r40.py")],
            cwd=r40_dir, env=g0_env, log_path=W / "gate0.log",
        )
        META["gate0_rc"] = rc_g0
        if rc_g0 != 0:
            raise RuntimeError(f"Gate 0 failed on VM (rc={rc_g0}); aborting before training")

        # 7. Run r40 Branch A training + Gate 1 & Gate 2 evaluation
        mark("train_and_eval")
        cmd = [
            sys.executable, str(r40_dir / "train_r40_bevkinrec.py"),
            "--prep-dir", str(PREP_DIR),
            "--b2-head", str(b2_dst),
            "--r39b-head", str(r39_dst),
            "--out-dir", str(OUT_DIR),
            "--epochs", str(EPOCHS),
            "--batch-size", str(BATCH_SIZE),
            "--n-pert", str(N_PERT),
            "--seed", str(RUN_SEED),
            "--device", "cuda",
        ]
        if mini_ok:
            cmd += ["--mini-prep-dir", str(MINI_DIR)]
        rc_tr, wall_tr = stream_cmd(cmd, cwd=r40_dir, env=dict(os.environ), log_path=W / "train.log")
        META["train_rc"] = rc_tr
        META["train_wall_s"] = round(wall_tr, 1)

        sum_p = OUT_DIR / "r40_train_summary.json"
        if sum_p.is_file():
            s = json.loads(sum_p.read_text())
            META["launch_ok_public"] = s.get("launch_ok_public")
            META["selected_epoch"] = s.get("selected_epoch")
            META["selected_ckpt_sha256"] = s.get("selected_ckpt_sha256")
        META["rc"] = rc_tr
        mark("done")
        return rc_tr
    except Exception:
        log("FATAL:\n" + traceback.format_exc())
        META["rc"] = 1
        return 1
    finally:
        STOP_EV.set()
        META["peak_gpu_mib"] = PEAK["gpu_mib"]
        META["peak_ram_mib"] = PEAK["ram_mib"]
        META["total_wall_s"] = round(time.time() - T0, 1)
        (W / "run_meta.txt").write_text(json.dumps(META, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(W.rglob("*")):
                if p.is_file() and p != ZIP_PATH:
                    zf.write(p, p.relative_to(W))
        GCS_STOP.set()
        sync_gcs(include_zip=True)


if __name__ == "__main__":
    sys.exit(main())
