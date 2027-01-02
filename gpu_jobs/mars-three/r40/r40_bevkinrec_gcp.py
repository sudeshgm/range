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
COMMIT = os.environ.get("GB_COMMIT", "fd1659cf79497c5f8c555f3c1146315938acbad4").strip()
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


MINI_SHARD_SHA256 = {
    0: "b49823d5faa909023707833f67ea4c36f0ef20a46135f4a9c5a79eaf18c768ba",
    1: "f133603b0c1541986ff63254d6f568581f28fcf9355b293c0c0699eed3ea3cef",
    2: "76151307753dfa5e735c821eb80a26fe0f4395a827896aefbf38160cc650a879",
    3: "8548e7ea2b2042211770cf629a9332cbbde5ff7553f203473e0df6b15f455f0f",
}
MINI_CAMS = ("CAM_L0", "CAM_F0", "CAM_R0")


def sensor_key(path: str) -> tuple[str, str, str]:
    """Metadata stores <log>/<camera>/<file>.jpg; shards add openscene-v1.1/sensor_blobs/mini/."""
    parts = Path(path).parts
    if len(parts) < 3 or parts[-2] not in MINI_CAMS or any(x in ("..", "/") for x in parts[-3:]):
        raise ValueError(f"invalid camera path {path!r}")
    return parts[-3], parts[-2], parts[-1]


def extract_mini_shard(tgz: Path, sensor_dir: Path, index: dict, wanted: set) -> int:
    kept = 0
    with tarfile.open(tgz, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 3 or parts[-2] not in MINI_CAMS:
                continue
            key = sensor_key(member.name)
            if key not in wanted:
                continue
            if key in index:
                raise RuntimeError(f"Duplicate mini sensor image {key}")
            dst = sensor_dir.joinpath(*key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError(f"Cannot read mini sensor image {member.name}")
            with src, dst.open("wb") as f:
                shutil.copyfileobj(src, f)
            index[key] = dst
            kept += 1
    if kept == 0:
        raise RuntimeError(f"Mini sensor shard {tgz} matched none of the metadata camera paths")
    return kept


def _load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def build_mini_prep(mini_tgz: Path, exclude_logs: set[str], out_dir: Path, max_frames: int = 240) -> bool:
    """Build 200+ untouched OpenScene mini moving frames. Any failure raises before training."""
    try:
        import cv2
        import numpy as np
        from huggingface_hub import hf_hub_download
        from pyquaternion import Quaternion

        if max_frames < 200:
            raise RuntimeError(f"max_frames={max_frames} is below the required 200")
        meta_dir = BASE / "mini_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(mini_tgz, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".pkl")]
            if not members:
                raise RuntimeError(f"No metadata logs in {mini_tgz}")
            for m in members:
                src = tf.extractfile(m)
                with src, (meta_dir / Path(m.name).name).open("wb") as f:
                    shutil.copyfileobj(src, f)

        candidates = []
        for pkl in sorted(meta_dir.rglob("*.pkl")):
            log_name = pkl.stem
            if log_name in exclude_logs:
                continue
            frames = _load_pickle(pkl)
            for i in range(len(frames) - 8):
                fr = frames[i]
                if fr.get("log_name", log_name) in exclude_logs:
                    raise RuntimeError(f"Mini frame {fr.get('token')} overlaps an existing log")
                if fr.get("ego2global_translation") is None:
                    continue
                # Require metadata fields; missing schema is an error, not a stationary frame.
                vel = fr["ego_dynamic_state"]
                vx, vy = float(vel[0]), float(vel[1])
                if vx < 1.5:
                    continue
                keys = tuple(sensor_key(fr["cams"][c]["data_path"]) for c in MINI_CAMS)
                q0 = Quaternion(fr["ego2global_rotation"])
                t0 = np.asarray(fr["ego2global_translation"], dtype=np.float64)
                inv = q0.inverse
                y_steps = []
                for k in range(1, 9):
                    fk = frames[i + k]
                    dt = np.asarray(fk["ego2global_translation"], dtype=np.float64) - t0
                    rel_xyz = inv.rotate(dt)
                    qk = inv * Quaternion(fk["ego2global_rotation"])
                    y_steps.append([float(rel_xyz[0]), float(rel_xyz[1]), float(qk.yaw_pitch_roll[0])])
                y_arr = np.asarray(y_steps, dtype=np.float32)
                if y_arr[7, 0] < 6.0:
                    continue
                cmd = fr["driving_command"]
                u = np.array([float(cmd[0]), float(cmd[1]), float(cmd[2]), float(cmd[3]), vx, vy, 0.0, 0.0], dtype=np.float32)
                candidates.append({"token": fr["token"], "log": log_name, "u": u, "y": y_arr, "held": True, "keys": keys})
            del frames

        # Download all four preregistered shards, but retain only the three cameras.
        sensor_dir = BASE / "mini_sensor"
        if sensor_dir.exists():
            shutil.rmtree(sensor_dir)
        sensor_dir.mkdir(parents=True, exist_ok=True)
        wanted = {key for c in candidates for key in c["keys"]}
        index = {}
        for shard, expected in MINI_SHARD_SHA256.items():
            tgz = Path(hf_hub_download(
                repo_id="OpenDriveLab/OpenScene",
                repo_type="dataset",
                filename=f"openscene-v1.1/openscene_sensor_mini_camera/openscene_sensor_mini_camera_{shard}.tgz",
                local_dir=str(BASE / "hf_mini"),
            ))
            assert_sha(tgz, expected, f"mini sensor shard {shard}")
            kept = extract_mini_shard(tgz, sensor_dir, index, wanted)
            log(f"Mini shard {shard}: extracted {kept} camera images")
            tgz.unlink()

        img_dir = out_dir / "frames"
        img_dir.mkdir(parents=True, exist_ok=True)
        rows, files = [], {}
        missing = 0
        try:
            for c in candidates:
                if not all(k in index for k in c["keys"]):
                    missing += 1  # metadata log belongs to another shard
                    continue
                c_imgs = []
                for k in c["keys"]:
                    im = cv2.imread(str(index[k]), cv2.IMREAD_COLOR)
                    if im is None:
                        raise RuntimeError(f"Unreadable mini camera image {index[k]}")
                    c_imgs.append(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA))
                tok = c["token"]
                if tok in files:
                    raise RuntimeError(f"Duplicate mini token {tok}")
                rel_out = f"frames/{tok}.jpg"
                if not cv2.imwrite(str(out_dir / rel_out), np.concatenate(c_imgs, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError(f"Failed to write mini frame {tok}")
                rows.append({k: v for k, v in c.items() if k != "keys"})
                files[tok] = rel_out
                if len(rows) >= max_frames:
                    break
        finally:
            shutil.rmtree(sensor_dir, ignore_errors=True)

        log(f"Mini counts: {len(candidates)} moving metadata candidates, {missing} examined without all images, {len(rows)} built")
        if len(rows) < 200:
            raise RuntimeError(f"mini_prep built only {len(rows)} frames (< 200)")
        with (out_dir / "prep.pkl").open("wb") as f:
            pickle.dump({"rows": rows, "files": files}, f)
        log(f"Built mini_prep with {len(rows)} untouched mini moving frames")
        return True
    except Exception as e:
        (out_dir / "prep.pkl").unlink(missing_ok=True)
        log(f"ERROR: mini_prep build failed: {e!r}; aborting before training")
        raise RuntimeError(f"Gate 2 mini preparation failed: {e}") from e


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
        # Verify the preregistration and saved comparator before downloading data or training.
        check = subprocess.run(
            [sys.executable, "-c",
             "import sys,json; sys.path.insert(0,sys.argv[1]); import comparator_r40 as c; print(json.dumps(c.load_r39b_comparator()))",
             str(RS / "gpu_jobs" / "mars-three" / "r40")],
            capture_output=True, text=True,
        )
        if check.returncode != 0:
            raise RuntimeError("Preregistered comparator verification failed: " + check.stderr)
        META["r39b_ref"] = json.loads(check.stdout)
        log("Verified r39b comparator: " + check.stdout.strip())

        # 3. Download & verify all pinned inputs from private GCS bucket
        mark("download_inputs")
        b2_dst = IN_DIR / "head_B2v6_3.pt"
        r39_dst = IN_DIR / "head_V63BEVKINLATv1.pt"
        prep_tar = IN_DIR / "elr_v1_prep.tar"
        mini_tgz = IN_DIR / "mini.tgz"

        assert gcs_cp(f"{GCS_PREFIX}/input/head_B2v6_3.pt", str(b2_dst)), "failed to download head_B2v6_3.pt"
        assert gcs_cp(f"{GCS_PREFIX}/input/head_V63BEVKINLATv1.pt", str(r39_dst)), "failed to download head_V63BEVKINLATv1.pt"
        assert gcs_cp(PREP_TAR_GCS, str(prep_tar)), f"failed to download {PREP_TAR_GCS}"
        if not gcs_cp(f"{GCS_PREFIX}/input/mini.tgz", str(mini_tgz)):
            raise RuntimeError("failed to download mini.tgz required by Gate 2")

        assert_sha(b2_dst, B2_HEAD_SHA256, "head_B2v6_3.pt")
        assert_sha(r39_dst, R39B_HEAD_SHA256, "head_V63BEVKINLATv1.pt")
        assert_sha(prep_tar, PREP_TAR_SHA256, "elr_v1_prep.tar")
        assert_sha(mini_tgz, MINI_META_SHA256, "mini.tgz")

        # 4. Extract elr_v1_prep.tar
        mark("extract_prep")
        with tarfile.open(prep_tar, "r:*") as tf:
            tf.extractall(PREP_DIR)
        prep_meta = pickle.load((PREP_DIR / "prep.pkl").open("rb"))
        used_logs = {r["log"] for r in prep_meta["rows"]}
        log(f"Extracted elr_v1_prep.tar: {len(prep_meta['rows'])} rows across {len(used_logs)} logs")

        # 5. Build 200 untouched mini moving frames for Gate 2
        mark("build_mini")
        if build_mini_prep(mini_tgz, used_logs, MINI_DIR, max_frames=240) is not True:
            raise RuntimeError("Gate 2 mini preparation failed; aborting before training")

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
