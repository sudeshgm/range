#!/usr/bin/env python3
"""Visual-First B2 v5 training kernel (Idea Creator's range_iter/r7_visual_b2_v5_20261220.md, 20 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2_v4.py (B2 v4, commit f19ffcb; that file is left untouched) with the v5 changes (everything that fixed
steering and donuts in v4 is kept: kinematic unicycle head, W_CONSIST 0.5 on logged-STRAIGHT, W_HINGE 0, zoom 1.30, K = 4):
  Fix 1a  moving-frame filter on TRAINING frames only: keep vx >= 1.5 m/s AND x4_gt >= 6.0 m; held-out frames unfiltered; frame counts
          before / after logged at step 0; class-balance check on the filtered train set; held_ade_moving_m reported
  Fix 1b  (ax, ay) masked to 0 inside the model (VisualB2Kinematic mask_accel=True) in training, timing and Stage 1
  Fix 1c  mirror-safe vx jitter / zero-speed dropout on 50 % of training frames (15 % vx = 0, 35 % vx + U(-2.5, +1.5) clamped >= 0),
          one draw per frame shared by the clean view, its perturbations and the mirrored branch; labels unchanged
  Fix 2   TRAIN_CAP_MIN 76.0, EVAL_CAP_S 420.0, restoring eval on 25 log-stratified near-straight frames; Stage 1 speed checks
          (zero-speed escape, braking immunity, cruise ratios)
Checkpoint head_B2v5.pt (format visual_b2-v5, arm B2v5, input_zoom 1.30, mask_accel True). Single file
kaggle_b2/kernel_v5/train_b2_v5_kernel.py, built by kaggle_b2/build_kernel_v5.py. Launch only by GPU Bot.
B2 v4 description follows.

Visual-First B2 v4 training kernel (Idea Creator's range_iter/r7_visual_b2_v4_20261219.md, 19 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2_v3.py (B2 v3, commit e9c3d62; that file is left untouched) with the three v4 changes:
  Change 1  consistency loss restored, W_CONSIST = 0.5, margin 0.5 m, on the clean view of training frames whose LOGGED command is
            STRAIGHT only (v2 form 0.5 * (hinge(L, S) + hinge(R, S))); W_HINGE stays 0
  Change 2  centred zoom Z = 1.60 -> 1.30 on every view; step-0 smear check: 0.00 % at +-1 m / +-5 deg, <= 2.0 % at +-2 m,
            <= 4.0 % at +-10 deg
  Change 3  Stage 1: 400-frame subset kept for ADE / mirror / report-only command check; clean + 5 OOD restoring_eval on a
            deterministic log-stratified 60-frame subset of the subset's near-straight frames; eval seconds per check logged
Checkpoint head_B2v4.pt (format visual_b2-v4, arm B2v4, input_zoom 1.30). Single file kaggle_b2/kernel_v4/train_b2_v4_kernel.py,
built by kaggle_b2/build_kernel_v4.py. Launch only by GPU Bot.
B2 v3 description follows.

Visual-First B2 v3 training kernel (Idea Creator's range_iter/r7_visual_b2_v3_20261219.md, 19 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2.py (B2 v2, commit dfc8612; that file is left untouched) with the four v3 fixes:
  Fix 1  kinematic unicycle head (KinematicHead + VisualB2Kinematic, format visual_b2-v3): mirror tie on (ds, dpsi) BEFORE midpoint
         integration; auxiliary heading + step arc-length L1 loss (W 0.5)
  Fix 2  command hinge and consistency losses removed (W_HINGE = W_CONSIST = 0); command one-hot input kept; command class counts per
         split and onset counts logged at step 0; mild class-balanced sampling only if train RIGHT or LEFT < 5 % (up to 10 %)
  Fix 3  centred zoom Z = 1.60 on every camera crop of every view (train, timing, Stage 1); perturbations dyaw +-5/+-10 deg and
         dlat +-1/+-2 m (no +-4 m); 0 replicated-border pixels asserted for 3 cameras x 8 perturbations
  Fix 4  fast Stage 1 on a fixed stratified 400-frame held-out subset, hard 5 min timeout -> verdict STAGE1_TIMEOUT, rc 0
Single file kaggle_b2/kernel_v3/train_b2_v3_kernel.py, built by kaggle_b2/build_kernel_v3.py. Launch only by GPU Bot.
Original v2 description follows.

Visual-First B2 training kernel (Idea Creator's range_iter/r7_visual_b2_20261219.md, data budget pinned 19 Dec 2026). Kaggle T4.

PUBLIC DATA ONLY: OpenScene v1.1 trainval (HF OpenDriveLab/OpenScene, cc-by-nc-sa-4.0, not gated), the 8 smallest camera shards
(146, 144, 143, 126, 58, 139, 128, 163: 49 logs, 0 overlap with mini). Nothing from Range, Mars, Hellas or our scenes is read, used for
training, tuning or checkpoint choice. Single file kaggle_b2/kernel/train_b2_kernel.py, built by kaggle_b2/build_kernel.py.
Launch only by GPU Bot.

  step 0  download openscene_metadata_trainval.tgz to TMP (resumable), keep only the 49 log pickles, delete it; download the 8 shards one at a time into /tmp/b2_tmp,
          keep CAM_F0 / CAM_L0 / CAM_R0 of the chosen logs, save each frame's three quarter-scale camera images (from which the
          256x1024 ltfv7 stitch is an exact crop) as one lossless PNG, delete raw JPEGs + .tgz;
          log exact frame count and free disk of /tmp and /kaggle/working
  step 0t timing: 20 warm-up + 200 training frames (full forward + backward, K = 4, fp16 AMP, real augmentation + decode path);
          s_frame (median), peak VRAM, peak RSS -> deterministic EPOCHS / N_EPOCH_FRAMES / K rule
  step 1  train the memory-free mirror-tied model (top K blocks + final LN unfrozen): imitation + pairwise restoring (W 1.0) +
          onset command hinge (W 0.5) + consistency hinge (W 0.5); no rollout loss. Last epoch kept.
  step 2  save head_B2v4.pt, then fast Stage 1 on a 400-frame held-out subset (restoring checks on 60 near-straight frames) -> verdict_B2v4.json, results.json
B2 v5: step 2 saves head_B2v5.pt, then Stage 1 (restoring checks on 25 near-straight frames, speed checks) -> verdict_B2v5.json.
Knobs (tests only): B2_OUT, B2_TMP, B2_FAKE (skip downloads), B2_EPOCHS_FORCE, B2_TIMING_FRAMES, B2_WARMUP_FRAMES, B2_MICRO, B2_WORKERS,
B2_EVAL_CAP_S (Stage 1 timeout, default 300 s).
B2 v5 knobs (tests only): B2_EVAL_CAP_S default 420 s.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import pickle
import resource
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import heading_mem_model as HM
import heading_mem_v3_model as V3
import visual_b2_model as B2
import train_b1 as B1

WORK = Path(os.environ.get("B2_OUT", "/kaggle/working"))
TMP = Path(os.environ.get("B2_TMP", "/tmp/b2_tmp"))
FRAMES = TMP / "frames"
FAKE = os.environ.get("B2_FAKE") == "1"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1"
META_URL = f"{HF}/openscene_metadata_trainval.tgz"
SHARD_URL = HF + "/openscene_sensor_trainval_camera/openscene_sensor_trainval_camera_{i}.tgz"
TRUNK_REVISION = B1.TRUNK_REVISION
TRUNK_URL = B1.TRUNK_URL
TRUNK_SHA256 = B1.TRUNK_SHA256
SHARDS = (146, 144, 143, 126, 58, 139, 128, 163)
SHARD_LOGS = {
    146: ["2021.07.16.21.17.55_veh-26_03860_03930", "2021.08.31.17.42.52_veh-40_01331_01444", "2021.09.15.15.34.53_veh-28_01533_01596",
          "2021.07.09.16.12.19_veh-26_07208_07271", "2021.07.16.23.22.27_veh-14_01383_01479", "2021.06.14.17.26.26_veh-38_04285_04392"],
    144: ["2021.06.14.13.27.42_veh-35_01342_01461", "2021.10.11.02.57.41_veh-50_00704_00776", "2021.09.15.13.16.40_veh-28_01473_01612",
          "2021.09.15.12.32.43_veh-28_00202_00323", "2021.06.14.18.13.35_veh-26_04412_04536", "2021.07.09.01.37.16_veh-26_01726_01793"],
    143: ["2021.06.14.16.32.09_veh-35_01710_01770", "2021.07.16.21.17.55_veh-26_00715_00781", "2021.08.17.18.43.12_veh-43_02784_02851",
          "2021.06.09.12.39.51_veh-26_03951_04180", "2021.06.09.14.50.36_veh-26_01124_01198", "2021.06.14.18.33.41_veh-35_00016_00213"],
    126: ["2021.06.14.20.14.09_veh-26_01121_01211", "2021.06.14.13.28.41_veh-12_03312_03409", "2021.08.31.16.37.21_veh-40_00798_00955",
          "2021.06.09.11.54.15_veh-12_04138_04355", "2021.10.01.19.16.42_veh-28_02447_02517", "2021.06.14.16.48.02_veh-12_00585_00672"],
    58: ["2021.05.12.23.36.44_veh-35_01585_01724", "2021.10.11.05.34.05_veh-50_00838_00947", "2021.06.23.14.54.32_veh-16_00421_00625",
         "2021.06.09.17.23.18_veh-38_02316_02391", "2021.06.09.14.58.55_veh-35_02580_02649", "2021.08.24.20.03.01_veh-45_00171_00238",
         "2021.06.14.18.33.41_veh-35_04768_04894"],
    139: ["2021.06.23.22.05.48_veh-16_00602_00800", "2021.06.14.20.14.09_veh-26_00024_00237", "2021.08.17.15.02.08_veh-45_00723_00823",
          "2021.06.09.14.58.55_veh-35_05655_05745", "2021.06.09.11.54.15_veh-12_03917_04069", "2021.08.31.12.54.56_veh-40_00024_00106"],
    128: ["2021.10.01.13.28.54_veh-28_01421_01615", "2021.10.11.08.31.07_veh-50_01576_01734", "2021.06.14.14.25.15_veh-26_04629_04724",
          "2021.06.14.14.25.15_veh-26_04735_04829", "2021.06.14.14.25.15_veh-26_01600_01699", "2021.10.06.13.21.47_veh-28_01002_01116"],
    163: ["2021.09.15.14.50.05_veh-28_01392_01458", "2021.08.17.18.43.12_veh-43_01611_01812", "2021.06.09.14.50.36_veh-26_05055_05138",
          "2021.06.14.16.32.09_veh-35_04749_05027", "2021.06.23.20.43.31_veh-16_00588_00792", "2021.07.09.01.37.16_veh-26_05710_05791"],
}
LOGS = sorted({lg for s in SHARDS for lg in SHARD_LOGS[s]})
DT = B1.DT
D1_PERTURB = list(B2.PERTURB_V3)  # v3: dyaw +-5, +-10 deg and dlat +-1, +-2 m (dlat +-4 m dropped)
N_PERT = 2
W_PAIR, W_AUX = 1.0, B2.W_AUX_V3
W_HINGE = 0.0
W_CONSIST, CONSIST_MARGIN = 0.5, 0.5  # v4 Change 1: consistency on logged-STRAIGHT frames only
CONSIST_FORM = "v2 form: l_cons = 0.5 * (consistency_hinge(y4_L, y4_S) + consistency_hinge(y4_R, y4_S)), mean over logged-STRAIGHT frames"
ZOOM = 1.30  # v4 Change 2
HEAD_FORMAT_V4, ARM_V4 = "visual_b2-v4", "B2v4"
SMEAR_BOUNDS = {"pm1m_pm5deg_max_frac": 0.0, "pm2m_max_frac": 0.02, "pm10deg_max_frac": 0.04}
HEAD_FORMAT_V5, ARM_V5 = "visual_b2-v5", "B2v5"
MASK_ACCEL = True  # v5 Fix 1b
MOVE_VX_MIN, MOVE_X4_MIN = 1.5, 6.0  # v5 Fix 1a
VX_DROP_P, VX_JITTER_P = 0.15, 0.35  # v5 Fix 1c
VX_JITTER_LO, VX_JITTER_HI = -2.5, 1.5
ZERO_ESCAPE_MIN_X4 = 4.0
RESTORE_FRAMES = 25  # v5 Fix 2 (v4: 60)
ONSET_S = 6.0
STAGE1_FRAMES, STAGE1_NEAR = 400, 200
EVAL_CAP_S = float(os.environ.get("B2_EVAL_CAP_S", 420.0))  # v5: 7 min
LR_TRUNK, WD_TRUNK, LR_HEAD, WD_HEAD = 2e-5, 0.05, 3e-4, 0.01
WARMUP_FRAC, MIN_LR_FRAC, GRAD_CLIP = 0.05, 0.1, 1.0
MICRO, ACCUM = int(os.environ.get("B2_MICRO", 16)), 4     # 16 frames x 4 = effective 64 frames
PREP_CAP_MIN, TRAIN_CAP_MIN, EVAL_CAP_MIN, ABORT_MIN = 25.0, 76.0, 7.0, 108.0  # v5: train cap 76 min, eval reserve 7 min
TIMING_FRAMES = int(os.environ.get("B2_TIMING_FRAMES", 200))
WARMUP_FRAMES = int(os.environ.get("B2_WARMUP_FRAMES", 20))
WORKERS = int(os.environ.get("B2_WORKERS", max(2, min(4, os.cpu_count() or 2))))
T0 = time.time()
LOG_LINES: list[str] = []


def log(*a):
    line = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG_LINES.append(line)
    try:
        (WORK / "log.txt").write_text("\n".join(LOG_LINES) + "\n")
    except OSError:
        pass


def wall_min() -> float:
    return (time.time() - T0) / 60


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # ru_maxrss is KiB on Linux


def free_gib(p: Path) -> float:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


class Abort(Exception):
    pass


def start_abort_timer():
    def boom():
        log(f"ABORT: kernel wall {ABORT_MIN} min reached")
        try:
            (WORK / "results.json").write_text(json.dumps({"status": f"ABORTED: {ABORT_MIN} min kernel wall", "log_tail": LOG_LINES[-50:]}, indent=1))
            (WORK / "rc").write_text("5\n")
        finally:
            os._exit(5)
    t = threading.Timer(max(1.0, ABORT_MIN * 60 - (time.time() - T0)), boom)
    t.daemon = True
    t.start()
    return t


# ------------------------------------------------------------------------------------------------------------ data prep
def download_metadata(tgz: Path, attempts: int = 3) -> None:
    """Resumable download of openscene_metadata_trainval.tgz (7.05 GB) to tgz; up to `attempts` curl runs, each resuming (-C -)."""
    last = None
    for k in range(1, attempts + 1):
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(tgz), META_URL])
        if r.returncode == 0:
            return
        last = r.returncode
        log(f"metadata download attempt {k}/{attempts} failed, curl rc {r.returncode}")
        time.sleep(2)
    raise RuntimeError(f"metadata download failed after {attempts} attempts, curl rc {last}")


def stream_metadata() -> dict[str, list[dict]]:
    """Download openscene_metadata_trainval.tgz (7.05 GB) to TMP, extract only the 49 chosen log pickles (stop as soon as all
    are found), and delete the archive."""
    d = TMP / "meta"
    d.mkdir(parents=True, exist_ok=True)
    tgz = TMP / "openscene_metadata_trainval.tgz"
    want = set(LOGS)
    kept = {}
    try:
        t0 = time.time()
        download_metadata(tgz)
        t_dl = time.time() - t0
        t1 = time.time()
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".pkl"):
                    continue
                parts = Path(m.name).parts
                stem = Path(m.name).stem
                if stem in want and stem not in kept and "test" not in parts and "mini" not in parts:
                    data = tf.extractfile(m).read()
                    (d / f"{stem}.pkl").write_bytes(data)
                    kept[stem] = pickle.loads(data)
                    if len(kept) == len(want):
                        break
        t_ex = time.time() - t1
        log(f"metadata: download {t_dl:.1f} s ({tgz.stat().st_size} B), extraction {t_ex:.1f} s, kept {len(kept)}/{len(want)} logs")
    finally:
        tgz.unlink(missing_ok=True)
    missing = sorted(want - set(kept))
    if missing:
        raise RuntimeError(f"metadata: {len(missing)} chosen logs not found, e.g. {missing[:3]}")
    return kept


def stack_views(paths: dict[str, str]) -> np.ndarray:
    """(810, 480, 3) uint8 RGB: the three quarter-scale camera images (IMREAD_REDUCED_COLOR_4, as B1) stacked vertically
    L0 / F0 / R0. The 256x1024 ltfv7 stitch is an exact crop + concat of this (see stitch_of), and the B1 / D1 perturbation warps
    the full quarter-scale image before the crop, so the stored frame keeps the rows / columns the warp can pull in."""
    import cv2

    outs = []
    for cam in B1.CAMS:
        img = cv2.imread(paths[cam], cv2.IMREAD_REDUCED_COLOR_4)
        if img is None or img.shape[:2] != (270, 480):
            raise ValueError(f"{paths[cam]}: unexpected image {None if img is None else img.shape}")
        outs.append(img[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(outs, 0))


def stitch_of(stack: np.ndarray) -> np.ndarray:
    """Un-zoomed ltfv7 stitch (v2 behaviour); v3 views go through zoom_np (perturb_stack applies it to clean views too)."""
    outs = []
    for k, cam in enumerate(B1.CAMS):
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(stack[k * 270:(k + 1) * 270][r0:r1, c0:c1])
    st = np.concatenate(outs, 1)
    assert st.shape == (256, 1024, 3)
    return np.ascontiguousarray(st)


def zoom_source_samples(cam: str, dyaw: float, dlat: float, zoom: float = ZOOM) -> tuple[np.ndarray, np.ndarray]:
    """Source pixel coordinates (in the 480x270 quarter-scale image) that the centred-zoom crop pixels of `cam` sample after the
    perturbation warp. warpPerspective maps dst(x, y) = src(H^-1 [x, y, 1]); the zoom maps output pixel i to crop coordinate
    (size - size/zoom)/2 + (i + 0.5)/zoom - 0.5 (bilinear, align_corners=False), offset by the ltfv7 crop origin."""
    Hi = np.linalg.inv(B1.perturb_homography(cam, dyaw, dlat))
    r0, r1, c0, c1 = B1.CROP[cam]
    h, w = r1 - r0, c1 - c0
    def axis(size, off):
        win = size / zoom
        return off + (size - win) / 2 + (np.arange(size) + 0.5) / zoom - 0.5
    ys, xs = np.meshgrid(axis(h, r0), axis(w, c0), indexing="ij")
    p = Hi @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    return (p[0] / p[2]).reshape(ys.shape), (p[1] / p[2]).reshape(ys.shape)


def border_smear_check(zoom: float = ZOOM) -> dict:
    """3 cameras x 8 perturbations: count zoomed-crop pixels whose bilinear source footprint (floor / ceil of the sample, and the
    sample itself beyond the half-pixel replicate band) lies outside the 480x270 image, i.e. uses BORDER_REPLICATE pixels."""
    per, total, worst_margin = {}, 0, float("inf")
    for dy, dl in D1_PERTURB:
        key = f"dyaw {math.degrees(dy):+.0f} dlat {dl:+.0f}"
        per[key] = {}
        for cam in B1.CAMS:
            sx, sy = zoom_source_samples(cam, dy, dl, zoom)
            bad = (sx < 0) | (sx > 479) | (sy < 0) | (sy > 269)
            margin = float(min(sx.min(), 479 - sx.max(), sy.min(), 269 - sy.max()))
            per[key][cam] = {"replicated_px": int(bad.sum()), "replicated_frac": float(bad.mean()), "border_margin_px": margin}
            total += int(bad.sum())
            worst_margin = min(worst_margin, margin)
    n_px = len(D1_PERTURB) * 256 * 1024
    # v4: per-perturbation share of the 256x1024 stitch that is replicated; bounds from the v4 spec section 3
    frac = {}
    for (dy, dl), key in zip(D1_PERTURB, per):
        frac[key] = sum(d["replicated_px"] for d in per[key].values()) / (256 * 1024)
    checks = {}
    for (dy, dl), key in zip(D1_PERTURB, per):
        if abs(dl) == 1.0 or round(abs(math.degrees(dy))) == 5:
            lim = SMEAR_BOUNDS["pm1m_pm5deg_max_frac"]
        elif abs(dl) == 2.0:
            lim = SMEAR_BOUNDS["pm2m_max_frac"]
        else:
            lim = SMEAR_BOUNDS["pm10deg_max_frac"]
        checks[key] = {"replicated_frac": frac[key], "limit": lim, "pass": frac[key] <= lim + 1e-12}
    return {"zoom": zoom, "cameras": list(B1.CAMS), "perturbations": len(D1_PERTURB), "replicated_px_total": total,
            "replicated_frac": total / n_px, "min_border_margin_px": worst_margin,
            "per_perturbation_frac": frac, "bounds": SMEAR_BOUNDS, "bound_checks": checks,
            "pass": all(c["pass"] for c in checks.values()), "zero_smear": total == 0, "per_case": per}


def perturb_stack(stack: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """The stored frame as seen after the rover moved dlat m LEFT and yawed dyaw rad LEFT: B1.stitch_from_files' perturbation
    (per-camera homography, INTER_LINEAR, border replicate) applied to the stored quarter-scale images, then the ltfv7 crop,
    then (v3) the centred zoom Z = 1.60 on every camera crop."""
    if not dyaw and not dlat:
        return zoom_np(stitch_of(stack))
    import cv2

    outs = []
    for k, cam in enumerate(B1.CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        img = cv2.warpPerspective(img, B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    st = np.ascontiguousarray(np.concatenate(outs, 1))
    return zoom_np(st)


def zoom_np(st: np.ndarray) -> np.ndarray:
    """Centred zoom Z on a (256, 1024, 3) stitch (uint8 or float), same maths as B2.centered_zoom_stitch."""
    t = torch.from_numpy(np.ascontiguousarray(st)).permute(2, 0, 1)[None]
    z = B2.centered_zoom_stitch(t.float(), ZOOM)[0].permute(1, 2, 0)
    return np.ascontiguousarray(z.numpy().astype(np.float32))  # float32 in [0, 255]: no uint8 re-quantisation of the zoom


def prepare_shard(i: int, logs: dict, samples_by_log: dict, store: dict) -> dict:
    """Download shard i to /tmp/b2_tmp, extract only CAM_F0/L0/R0, save stitches of the chosen logs as PNG, delete raw + archive."""
    import cv2

    blobs = TMP / f"blobs_{i}"
    shutil.rmtree(blobs, ignore_errors=True)
    blobs.mkdir(parents=True)
    arc = TMP / f"shard_{i}.tgz"
    subprocess.run(f"curl -sfL --retry 3 -o {arc} {SHARD_URL.format(i=i)}", shell=True, check=True)
    arc_bytes = arc.stat().st_size
    subprocess.run(f"tar -xzf {arc} -C {blobs} --wildcards '*CAM_F0*' '*CAM_L0*' '*CAM_R0*'", shell=True, check=True)
    arc.unlink()
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    chosen = set(SHARD_LOGS[i])
    n, png_bytes, missing = 0, 0, 0
    for lg in sorted(chosen):
        for s in samples_by_log[lg]:
            if not all(s["keys"][c] in idx for c in B1.CAMS):
                missing += 1
                continue
            st = stack_views({c: idx[s["keys"][c]] for c in B1.CAMS})
            out = FRAMES / lg / f"{s['token']}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), st[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            store[s["token"]] = str(out)
            png_bytes += out.stat().st_size
            n += 1
    shutil.rmtree(blobs, ignore_errors=True)
    return {"shard": i, "archive_bytes": arc_bytes, "images_extracted": len(idx), "frames_saved": n, "frames_missing_images": missing,
            "png_bytes": png_bytes, "png_mean_bytes": png_bytes / max(n, 1), "free_tmp_gib": round(free_gib(TMP), 2)}


def frame_png(token: str, store: dict) -> np.ndarray:
    import cv2

    st = cv2.imread(store[token], cv2.IMREAD_COLOR)
    if st is None or st.shape != (810, 480, 3):
        raise ValueError(f"{store[token]}: bad stored frame {None if st is None else st.shape}")
    return np.ascontiguousarray(st[:, :, ::-1])


def onset_times(frames: list[dict]) -> dict[str, float]:
    """token -> seconds since the last logged command change (D1's t)."""
    out, t_last, prev = {}, 0.0, None
    for k, f in enumerate(frames):
        c = tuple(float(v) for v in np.asarray(f["driving_command"], dtype=np.float32))
        if prev is None or c != prev:
            t_last = k * DT
        prev = c
        out[f["token"]] = k * DT - t_last
    return out


# --------------------------------------------------------------------------------------------------------- frame table
class FrameTable:
    """One entry per usable frame: sample, split, png path, onset t, the 2 D1-style perturbations (train) / fixed D1 perturbations on
    near-straight STRAIGHT frames (held-out, as D1's restoring check)."""

    def __init__(self):
        self.rows: list[dict] = []

    def build(self, samples_by_log, store, tmap, rng):
        fid = 0
        for lg in sorted(samples_by_log):
            held = B1.is_held_out(lg)
            for s in samples_by_log[lg]:
                if s["token"] not in store:
                    continue
                if held:
                    perts = list(D1_PERTURB) if B1.near_straight(s) else []
                else:
                    perts = [D1_PERTURB[int(rng.integers(len(D1_PERTURB)))] for _ in range(N_PERT)]
                self.rows.append({"fid": fid, "log": lg, "token": s["token"], "held": held, "u": s["u"], "y": s["plan"],
                                  "t": tmap.get(s["token"], 0.0), "perts": perts, "near_straight": B1.near_straight(s)})
                fid += 1
        return self


# -------------------------------------------------------------------------------------------------------- batch building
def to_tensor01(stitches: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(stitches)).permute(0, 3, 1, 2).float() / 255.0


class Loader:
    """Decodes PNGs and builds perturbed views on CPU worker threads."""

    def __init__(self, table: FrameTable, store: dict):
        self.table, self.store = table, store
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)

    def views(self, fid: int, views: list[tuple[float, float]]) -> list[np.ndarray]:
        r = self.table.rows[fid]
        st = frame_png(r["token"], self.store)
        return [perturb_stack(st, dy, dl) for dy, dl in views]

    def batch(self, fids: list[int], view_lists: list[list[tuple[float, float]]]) -> list[list[np.ndarray]]:
        return list(self.pool.map(self.views, fids, view_lists))


def augment_views(views01: list[torch.Tensor], augs: list[dict]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """views01: list over view slots of (B, 3, 256, 1024) [0, 1]; augs: per-frame A (one per frame, shared by all its views).
    Returns trunk inputs of S and of F S for each view slot. The flipped branch gets the SAME A in mirrored coordinates."""
    xs, xf = [], []
    for v in views01:
        va = torch.stack([B2.apply_aug(v[i:i + 1], augs[i])[0] for i in range(v.shape[0])])
        xa = MT.stitch_to_trunk_input(va)
        xs.append(xa)
        # the model's own F: flip AFTER resize + normalisation (MirrorTied.forward), so the tie is exact. Because A commutes with
        # the flip (F(A(S)) = A(F(S))) and the bilinear resize commutes with it, this equals resize(A_mirrored(F S)).
        xf.append(torch.flip(xa, dims=[-1]))
    return xs, xf


def label_for(y: np.ndarray, dy: float, dl: float) -> torch.Tensor:
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    return MT.perturb_target(yt, DT, dy, dl) if (dy or dl) else yt


# ------------------------------------------------------------------------------------------------------------- training
def lr_factor(step: int, total: int) -> float:
    warm = max(1, int(round(WARMUP_FRAC * total)))
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def size_for_k_v5(s_frame: float, n_train: int) -> dict:
    """B2.size_for_k with the v5 train cap: E = floor(76 min / t_epoch); E >= 5 -> min(E, 8) epochs on all (moving) train frames;
    else 6 epochs on a rotating stratified subset sized for 76/6 min per epoch."""
    cap = TRAIN_CAP_MIN * 60
    t_epoch = s_frame * n_train
    E = int(math.floor(cap / t_epoch)) if t_epoch > 0 else 0
    if E >= 5:
        return {"E": E, "epochs": min(E, 8), "n_epoch_frames": int(n_train), "rotating_subset": False}
    n_ep = int(math.floor(cap / 6 / s_frame)) if s_frame > 0 else 0
    return {"E": E, "epochs": 6, "n_epoch_frames": int(min(n_ep, n_train)), "rotating_subset": n_ep < n_train}


def choose_budget_v5(timing: dict, n_train: int) -> dict:
    """B2.choose_budget (K = 2 fallback rule) with size_for_k_v5."""
    t4 = timing[4]
    if not t4.get("oom"):
        s4 = size_for_k_v5(t4["s_frame"], n_train)
        if s4["n_epoch_frames"] >= 0.5 * n_train:
            return {"K": 4, **s4, "fallback_reason": None}
        reason = f"K=4 subset {s4['n_epoch_frames']} < 50% of {n_train} train frames"
    else:
        reason = "K=4 OOM"
    if 2 not in timing:
        return {"K": 2, "needs_k2_timing": True, "fallback_reason": reason}
    t2 = timing[2]
    if t2.get("oom"):
        return {"K": 2, "abort": "K=2 OOM", "fallback_reason": reason}
    return {"K": 2, **size_for_k_v5(t2["s_frame"], n_train), "fallback_reason": reason}


def make_model(trunk_file: Path | None, k: int, device: str, seed: int = 0):
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(str(trunk_file) if trunk_file else None, k=k)
    head = B2.KinematicHead()
    return B2.VisualB2Kinematic(trunk, head, mask_accel=MASK_ACCEL).to(device)  # v5 Fix 1b


# ---------------------------------------------------------------------------------------------------- v5 training filters
def is_moving(r: dict) -> bool:
    """v5 Fix 1a: logged ego speed vx >= 1.5 m/s AND ground-truth 4 s forward displacement x4_gt >= 6.0 m."""
    return float(r["u"][4]) >= MOVE_VX_MIN and float(np.asarray(r["y"], dtype=np.float32)[7, 0]) >= MOVE_X4_MIN


def moving_filter(table) -> tuple[list[int], dict]:
    """Training frame ids kept by the moving filter (train split only), plus counts before / after per split."""
    train = [r for r in table.rows if not r["held"]]
    held = [r for r in table.rows if r["held"]]
    keep = [r["fid"] for r in train if is_moving(r)]
    info = {"rule": f"train frames kept if vx >= {MOVE_VX_MIN} m/s and x4_gt >= {MOVE_X4_MIN} m; held-out frames unfiltered",
            "train_frames_before": len(train), "train_frames_after": len(keep),
            "train_kept_frac": len(keep) / max(1, len(train)),
            "train_removed_vx_lt_min": sum(float(r["u"][4]) < MOVE_VX_MIN for r in train),
            "train_removed_x4_lt_min_only": sum(float(r["u"][4]) >= MOVE_VX_MIN
                                                and float(np.asarray(r["y"])[7, 0]) < MOVE_X4_MIN for r in train),
            "held_frames": len(held), "held_moving_frames": sum(is_moving(r) for r in held)}
    return keep, info


def vx_jitter(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, list[str]]:
    """v5 Fix 1c: mirror-safe vx jitter / zero-speed dropout. One draw per (seed, epoch, fid), so the clean view, its
    perturbations and the mirrored branch (which all use this one status tensor; mirror_status keeps vx) see the same vx.
    p 0.15: vx = 0; p 0.35: vx + Uniform(-2.5, +1.5) clamped >= 0; p 0.50: unchanged. Returns a new tensor; labels untouched."""
    out = u.clone()
    modes = []
    for i, f in enumerate(fids):
        rng = np.random.default_rng([seed, 7000 + int(epoch), int(f)])
        q = float(rng.random())
        if q < VX_DROP_P:
            out[i, 4] = 0.0
            modes.append("zero")
        elif q < VX_DROP_P + VX_JITTER_P:
            d = float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
            out[i, 4] = max(0.0, float(u[i, 4]) + d)
            modes.append("jitter")
        else:
            modes.append("keep")
    return out, modes


def amp_ctx(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


def frame_loss(model, loader, table, fids, augs, device, train: bool, vx_aug: tuple[int, int] | None = None):
    """Loss of a micro-batch of frames: each frame = original view + its perturbations (train: 2; here generic list)."""
    rows = [table.rows[f] for f in fids]
    view_lists = [[(0.0, 0.0)] + list(r["perts"]) for r in rows] if train else None
    n_slots = 1 + N_PERT
    vl = [[(0.0, 0.0)] + (list(r["perts"]) + [(0.0, 0.0)] * N_PERT)[:N_PERT] for r in rows]
    batch = loader.batch(fids, vl)
    slots = [to_tensor01([b[s] for b in batch]).to(device) for s in range(n_slots)]
    xs, xf = augment_views(slots, augs)
    u = torch.from_numpy(np.stack([r["u"] for r in rows])).float().to(device)
    if train and vx_aug is not None:  # v5 Fix 1c: same jittered status for every view slot and both mirror branches
        u, _ = vx_jitter(u, fids, vx_aug[0], vx_aug[1])
    t = torch.tensor([r["t"] for r in rows], dtype=torch.float32, device=device)
    onehot = torch.eye(4, device=device)
    preds, labels, valid = [], [], []
    with amp_ctx(device):
        for s in range(n_slots):
            a, b = model.trunk(xs[s]), model.trunk(xf[s])
            preds.append((a, b))
    plans, ys = [], []
    for s in range(n_slots):
        a, b = preds[s]
        plans.append(model.combine(a.float(), b.float(), u))
        lab = []
        for i, r in enumerate(rows):
            if s == 0:
                lab.append(label_for(r["y"], 0.0, 0.0)); valid.append(True)
            elif s - 1 < len(r["perts"]):
                lab.append(label_for(r["y"], *r["perts"][s - 1]))
            else:
                lab.append(torch.from_numpy(np.asarray(r["y"], dtype=np.float32)))
        ys.append(torch.stack(lab).to(device))
    l_imit = sum(B1.loss_fn(plans[s], ys[s]) for s in range(n_slots)) / n_slots
    pair_terms = []
    for s in range(1, n_slots):
        m = torch.tensor([s - 1 < len(r["perts"]) for r in rows])
        if m.any():
            pair_terms.append(HM.pairwise_gain_loss(plans[s][m.to(device)], plans[0][m.to(device)], ys[s][m.to(device)], ys[0][m.to(device)]))
    l_pair = torch.stack(pair_terms).mean() if pair_terms else torch.zeros((), device=device)
    # v3 Fix 1: auxiliary heading + step arc-length loss on every view slot
    l_aux = sum(B2.kinematic_aux_loss(plans[s_], ys[s_]) for s_ in range(n_slots)) / n_slots
    # v4 Change 1: consistency loss on the clean view of frames whose LOGGED command is STRAIGHT (no hinge, W_HINGE = 0)
    l_cons = consistency_straight_loss(model, preds[0][0].float(), preds[0][1].float(), u, device)
    loss = l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons
    return loss, {"imit": float(l_imit.detach()), "pair": float(l_pair.detach()), "aux": float(l_aux.detach()),
                  "consist": float(l_cons.detach())}


def consistency_straight_loss(model, a0, b0, u, device):
    """v2-form consistency loss on the frames of the micro-batch whose logged command is STRAIGHT (one-hot index 1):
    0.5 * (mean relu(|y4(L) - y4(S)| - 0.5) + mean relu(|y4(R) - y4(S)| - 0.5)). Zero (no graph) if no such frame."""
    straight = u[:, 1] == 1
    if not straight.any():
        return torch.zeros((), device=device)
    onehot = torch.eye(4, device=u.device, dtype=u.dtype)
    yy = {}
    for c in (0, 1, 2):
        uc = u.clone()
        uc[:, :4] = onehot[c]
        yy[c] = model.combine(a0[straight], b0[straight], uc[straight])[:, 7, 1]
    return 0.5 * (V3.consistency_hinge(yy[0], yy[1], CONSIST_MARGIN) + V3.consistency_hinge(yy[2], yy[1], CONSIST_MARGIN))


def frame_augs(fids, epoch, seed=0):
    out = []
    for f in fids:
        rng = np.random.default_rng([seed, epoch, int(f)])  # independent per frame and per epoch, shared by the frame's views
        out.append(B2.sample_aug(rng))
    return out


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def timing_step(trunk_file, table, loader, train_fids, k, device) -> dict:
    """20 warm-up + TIMING_FRAMES training frames, full forward + backward at micro-batch MICRO. Median s per frame."""
    model = make_model(trunk_file, k, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    rng = np.random.default_rng(0)
    order = [int(train_fids[i]) for i in rng.permutation(len(train_fids))]
    per_frame, idx, done_warm, measured = [], 0, 0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        while measured < TIMING_FRAMES:
            fids = [order[(idx + j) % len(order)] for j in range(MICRO)]
            idx += MICRO
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            loss, _ = frame_loss(model, loader, table, fids, frame_augs(fids, 0), device, True, vx_aug=(0, 0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t
            if done_warm < WARMUP_FRAMES:
                done_warm += len(fids)
                continue
            per_frame.append(dt / len(fids))
            measured += len(fids)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            del model, opt
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            return {"K": k, "oom": True, "error": str(e)[:300]}
        raise
    res = {"K": k, "oom": False, "s_frame": float(np.median(per_frame)), "s_frame_mean": float(np.mean(per_frame)),
           "micro_batches_measured": len(per_frame), "frames_measured": measured, "warmup_frames": done_warm,
           "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None,
           "peak_vram_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if device == "cuda" else None,
           "peak_rss_gib": rss_gib(), "micro_batch": MICRO}
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def train(model, loader, table, epoch_frames_fn, epochs, device, deadline_min, seed=0, balance: dict | None = None,
          classes_by_fid: dict | None = None):
    trunk_params = model.trunk.unfrozen_parameters()
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": trunk_params, "lr": LR_TRUNK, "weight_decay": WD_TRUNK, "base_lr": LR_TRUNK},
                             {"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD, "base_lr": LR_HEAD}])
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    plan = [epoch_frames_fn(ep) for ep in range(epochs)]
    total_steps = sum(max(1, math.ceil(len(p) / (MICRO * ACCUM))) for p in plan)
    step = 0
    hist, completed = [], 0
    last_state = None
    t_train = time.time()
    for ep in range(epochs):
        fids = plan[ep]
        if ep > 0 and hist:
            est_next = max(h["epoch_minutes"] for h in hist)
            if (time.time() - t_train) / 60 + est_next > TRAIN_CAP_MIN or wall_min() + est_next > deadline_min:
                log(f"training cap: next epoch ~{est_next:.1f} min does not fit; stopping after {completed} epochs")
                break
        ep_start = time.time()
        model.train()
        rng = np.random.default_rng([seed, 1000 + ep])
        if balance is not None and balance.get("resample"):  # v3 Fix 2: mild class-balanced sampling (seeded per epoch)
            fids = B2.balanced_epoch_frames(fids, classes_by_fid, balance, np.random.default_rng([seed, 2000 + ep]))
        order = [fids[i] for i in rng.permutation(len(fids))]
        tot = {"loss": 0.0, "imit": 0.0, "pair": 0.0, "aux": 0.0, "consist": 0.0}
        te = time.time()
        micro_in_step = 0
        opt.zero_grad(set_to_none=True)
        n_micro = math.ceil(len(order) / MICRO)
        for mb in range(n_micro):
            fb = order[mb * MICRO:(mb + 1) * MICRO]
            loss, parts = frame_loss(model, loader, table, fb, frame_augs(fb, ep + 1, seed), device, True,
                                     vx_aug=(ep + 1, seed))
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            tot["loss"] += float(loss.detach()) * len(fb)
            for kk, v in parts.items():
                tot[kk] += v * len(fb)
            if micro_in_step == ACCUM or mb == n_micro - 1:
                f = lr_factor(step, total_steps)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trunk_params + head_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                micro_in_step = 0
            # stop mid-epoch (keep the last completed epoch = the current weights only if no epoch finished yet) when the
            # 76 min training cap (v5) or the eval reserve before the 108 min abort would be exceeded
            if (time.time() - t_train) / 60 > TRAIN_CAP_MIN or wall_min() > deadline_min:
                if completed == 0:
                    log(f"training cap hit inside epoch 1 at wall {wall_min():.1f} min: keeping the partially trained weights")
                    model.eval()
                    hist.append({"epoch": 1, "partial": True, "frames": (mb + 1) * MICRO,
                                 "epoch_minutes": (time.time() - te) / 60})
                    return hist, completed
                log(f"training cap hit inside epoch {ep + 1} at wall {wall_min():.1f} min: restoring the last completed epoch")
                model.load_state_dict(last_state)
                model.eval()
                return hist, completed
        model.eval()
        completed += 1
        last_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        h = {"epoch": ep + 1, "frames": len(order), "epoch_minutes": (time.time() - te) / 60,
             **{f"train_{kk}": v / max(1, len(order)) for kk, v in tot.items()}, "optimiser_steps": step}
        hist.append(h)
        log(f"B2 epoch {ep + 1}/{epochs}: " + " ".join(f"{kk} {v / max(1, len(order)):.4f}" for kk, v in tot.items())
            + f" ({len(order)} frames, {h['epoch_minutes']:.1f} min)")
    return hist, completed


# ---------------------------------------------------------------------------------------------------------- Stage 1 eval
@torch.no_grad()
def predict_views(model, loader, table, items, device, transform=None, u_override=None, flip=False, half=False, bs=16,
                  u_set: dict | None = None):
    """items: list of (fid, (dyaw, dlat)). Returns plans (n, 8, 3) fp32 CPU."""
    out = []
    for k in range(0, len(items), bs):
        chunk = items[k:k + bs]
        views = loader.batch([f for f, _ in chunk], [[p] for _, p in chunk])
        x01 = to_tensor01([v[0] for v in views]).to(device)
        if transform is not None:
            x01 = transform(x01)
        x = MT.stitch_to_trunk_input(x01)
        if flip:  # the model's own F: flip the trunk input (after resize), exactly as VisualB2.tokens does
            x = torch.flip(x, dims=[-1])
        u = torch.from_numpy(np.stack([table.rows[f]["u"] for f, _ in chunk])).float().to(device)
        if u_override is not None:
            u = u.clone(); u[:, :4] = 0; u[:, u_override] = 1
        if u_set:  # v5 speed checks: override status columns, e.g. {4: 0.0, 6: 0.0, 7: 0.0}
            u = u.clone()
            for col, val in u_set.items():
                u[:, col] = float(val)
        if flip:
            u = MT.mirror_status(u)
        was = next(model.trunk.parameters()).dtype
        if half:
            model.trunk.half(); x = x.half()
        with amp_ctx(device) if half else torch.autocast(device_type=device, enabled=False):
            p = model(x, u)
        if half:
            model.trunk.to(was)
        out.append(p.float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def restoring_eval(model, loader, table, device, transform=None, fids: set | None = None) -> dict:
    held0 = [r for r in table.rows if r["held"] and r["near_straight"] and (fids is None or r["fid"] in fids)]
    res = {}
    for nm in B2.SIDES:
        items_p, items_0, mags = [], [], []
        for r in held0:
            for dy, dl in r["perts"]:
                if (nm == "yaw+" and dy > 0) or (nm == "yaw-" and dy < 0) or (nm == "lat+" and dl > 0) or (nm == "lat-" and dl < 0):
                    items_p.append((r["fid"], (dy, dl))); items_0.append((r["fid"], (0.0, 0.0)))
                    mags.append(dl if nm.startswith("lat") else dy)
        if not items_p:
            continue
        p0 = predict_views(model, loader, table, items_0, device, transform)
        pp = predict_views(model, loader, table, items_p, device, transform)
        mags = torch.tensor(mags)
        if nm.startswith("lat"):
            rr = (pp[:, 5, 1] - p0[:, 5, 1]) / (-mags)
        else:
            rr = (pp[:, 5, 2] - p0[:, 5, 2]) / (-mags)
        res[nm] = {"n": len(items_p), "sign_correct_frac": float((rr > 0).float().mean()), "median_R": float(rr.median())}
    return res


def restoring_subset(table, subset: list[int] | None, n: int = RESTORE_FRAMES, seed: int = 0) -> list[int]:
    """v4 Change 3: deterministic subset of up to n near-straight frames from the Stage 1 subset (all held-out near-straight frames
    if subset is None), stratified by held-out log with the largest-remainder rule of B2.stratified_stage1_subset, seed 0."""
    sub = set(subset) if subset is not None else None
    near = [r for r in table.rows if r["held"] and r["near_straight"] and (sub is None or r["fid"] in sub)]
    if len(near) <= n:
        return sorted(r["fid"] for r in near)
    # reuse the stratified rule: ask for n_total = n with n_near = n, so only the near-straight log-stratified draw is taken
    return B2.stratified_stage1_subset(near, n, n, seed)


def stage1(model, loader, table, device, subset: list[int] | None = None, progress: dict | None = None) -> dict:
    """Fast Stage 1 on the fixed stratified subset (all held-out frames if subset is None). `progress` (same dict) is updated after
    every check so a timeout can report whatever finished."""
    model.eval()
    c: dict = progress if progress is not None else {}
    held_all = [r for r in table.rows if r["held"]]
    sub = set(subset) if subset is not None else None
    held = [r for r in held_all if sub is None or r["fid"] in sub]
    c.update({"held_frames_total": len(held_all), "held_frames": len(held),
              "held_near_straight_frames_total": sum(r["near_straight"] for r in held_all),
              "held_near_straight_frames": sum(r["near_straight"] for r in held),
              "subset_logs": sorted({r["log"] for r in held}),
              "subset_command_counts": {B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in held) for k in range(4)},
              "completed_checks": []})
    secs: dict = {}
    c["eval_seconds"] = secs
    t_chk = time.time()
    items = [(r["fid"], (0.0, 0.0)) for r in held]
    p = predict_views(model, loader, table, items, device)
    y = torch.from_numpy(np.stack([r["y"] for r in held])).float()
    c["held_ade_xy_m"] = float((p[..., :2] - y[..., :2]).norm(dim=-1).mean())
    mv = torch.tensor([is_moving(r) for r in held])
    c["held_moving_frames"] = int(mv.sum())
    c["held_ade_moving_m"] = float((p[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean()) if mv.any() else None
    c["completed_checks"].append("held_ade")
    secs["held_ade"] = time.time() - t_chk
    t_chk = time.time()
    h = items[:200]  # mirror check on min(200, subset)
    pm = predict_views(model, loader, table, h, device, flip=True)
    p0 = predict_views(model, loader, table, h, device)
    c["oddness_fp32"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["oddness_frames"] = len(h)
    if device == "cuda":
        pm = predict_views(model, loader, table, h, device, flip=True, half=True)
        p0 = predict_views(model, loader, table, h, device, half=True)
        c["oddness_fp16_trunk"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["completed_checks"].append("oddness")
    secs["oddness"] = time.time() - t_chk
    rsub = restoring_subset(table, subset)
    rset = set(rsub)
    c["restoring_subset_fids"] = rsub
    c["restoring_subset_frames"] = len(rsub)
    c["restoring_subset_logs"] = {lg: sum(table.rows[f]["log"] == lg for f in rsub) for lg in sorted({table.rows[f]["log"] for f in rsub})}
    t_chk = time.time()
    c["clean"] = restoring_eval(model, loader, table, device, fids=rset)
    c["completed_checks"].append("clean_restoring")
    secs["clean_restoring"] = time.time() - t_chk
    c["ood"] = {}
    for nm in B2.OOD_NAMES:
        t_chk = time.time()
        c["ood"][nm] = restoring_eval(model, loader, table, device, transform=(lambda x, nm=nm: B2.ood_transform(x, nm)), fids=rset)
        c["completed_checks"].append(f"ood_{nm}")
        secs[f"ood_{nm}"] = time.time() - t_chk
    t_chk = time.time()
    onset = [r for r in held if r["t"] < ONSET_S]
    ys = {}
    it = [(r["fid"], (0.0, 0.0)) for r in onset]
    for nm, cc in (("L", 0), ("S", 1), ("R", 2)):
        ys[nm] = predict_views(model, loader, table, it, device, u_override=cc)[:, 7, 1]
    ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"])
    c["command_onset"] = {"frames": len(onset), "order_pass_frac": float(ok.float().mean()) if len(onset) else None,
                          "spread_abs_mean_left_minus_right_m": float((ys["L"] - ys["R"]).mean().abs()) if len(onset) else None,
                          "right_minus_straight_y4_spread_m": float((ys["R"] - ys["S"]).median()) if len(onset) else None,
                          "right_minus_straight_y4_mean_m": float((ys["R"] - ys["S"]).mean()) if len(onset) else None,
                          "report_only": True}
    c["completed_checks"].append("command_onset_report_only")
    secs["command_onset_report_only"] = time.time() - t_chk
    # kinematic consistency on the subset's clean views: plan y minus the y implied by the plan's own headings is 0 by construction
    imp = kinematic_implied_y(p)
    c["kinematic_y_vs_heading_max_abs_m"] = float((p[..., 1] - imp).abs().max())
    t_chk = time.time()
    c["speed_checks"] = speed_checks(model, loader, table, device, subset)
    c["completed_checks"].append("speed_checks")
    secs["speed_checks"] = time.time() - t_chk
    return c


def speed_checks(model, loader, table, device, subset: list[int] | None) -> dict:
    """v5 Stage 1 speed-collapse checks on the moving frames (vx >= 1.5 and x4_gt >= 6.0) of the 400-frame held-out subset:
    zero-speed escape (vx = 0, ax = ay = 0 -> median plan x4 >= 4.0 m), braking immunity (ax = -2 vs native -> max |diff| == 0),
    cruise ratios at native vx (median x4 / (4 vx), median arc2s / (2 vx))."""
    sub = set(subset) if subset is not None else None
    mv = [r for r in table.rows if r["held"] and (sub is None or r["fid"] in sub) and is_moving(r)]
    it = [(r["fid"], (0.0, 0.0)) for r in mv]
    out: dict = {"frames": len(mv), "rule": f"moving held-out subset frames: vx >= {MOVE_VX_MIN} and x4_gt >= {MOVE_X4_MIN}"}
    if not mv:
        out.update({"zero_speed_escape": {"pass": False}, "braking_immunity": {"pass": False}})
        return out
    p_nat = predict_views(model, loader, table, it, device)
    p_zero = predict_views(model, loader, table, it, device, u_set={4: 0.0, 6: 0.0, 7: 0.0})
    p_brake = predict_views(model, loader, table, it, device, u_set={6: -2.0})
    z = float(p_zero[:, 7, 0].median())
    out["zero_speed_escape"] = {"median_x4_m": z, "limit_m": ZERO_ESCAPE_MIN_X4, "pass": z >= ZERO_ESCAPE_MIN_X4,
                                "override": "vx = 0, ax = ay = 0"}
    d_nat = float((p_brake - p_nat).abs().max())
    p_ax0 = predict_views(model, loader, table, it, device, u_set={6: 0.0})
    d_ax0 = float((p_brake - p_ax0).abs().max())
    out["braking_immunity"] = {"max_abs_diff_vs_native_m": d_nat, "max_abs_diff_vs_ax0_m": d_ax0,
                               "pass": d_nat == 0.0 and d_ax0 == 0.0, "override": "ax = -2 (ay native / ay 0)"}
    vx = torch.tensor([float(r["u"][4]) for r in mv])
    arc2 = B2.plan_step_lengths(p_nat)[:, :4].sum(1)
    out["cruise"] = {"median_x4_over_4vx": float((p_nat[:, 7, 0] / (4 * vx)).median()),
                     "median_arc2s_over_2vx": float((arc2 / (2 * vx)).median()),
                     "median_x4_m": float(p_nat[:, 7, 0].median()), "median_vx": float(vx.median()), "report_only": True}
    return out


def stage1_verdict_v5(c: dict) -> dict:
    """v4 Stage 1 criteria (stage1_verdict_v3: 1-4, criterion 5 report-only) plus the v5 speed checks 6 and 7."""
    v = B2.stage1_verdict_v3(c)
    crit = dict(v["criteria"])
    sc = c.get("speed_checks") or {}
    crit["6_zero_speed_escape_median_x4_ge_4.0m"] = bool((sc.get("zero_speed_escape") or {}).get("pass", False))
    crit["7_braking_immunity_max_diff_eq_0"] = bool((sc.get("braking_immunity") or {}).get("pass", False))
    return {**v, "verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit}


def kinematic_implied_y(p: torch.Tensor) -> torch.Tensor:
    """y_t reconstructed from the plan polyline headings by midpoint integration of the step lengths (diagnostic)."""
    ds = B2.plan_step_lengths(p)
    psi = p[..., 2].float()
    prev = torch.cat([torch.zeros_like(psi[:, :1]), psi[:, :-1]], 1)
    return torch.cumsum(ds * torch.sin(0.5 * (prev + psi)), 1)


class Stage1Timeout(Exception):
    pass


def run_stage1_guarded(fn, cap_s: float):
    """Run fn() with a hard wall-clock cap. POSIX timer (main thread) raises Stage1Timeout inside fn, even inside torch code."""
    import signal

    def handler(signum, frame):
        raise Stage1Timeout(f"Stage 1 exceeded {cap_s:.0f} s")

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, cap_s))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def save_checkpoint(path, model, k, data_meta, train_meta):
    n = len(model.trunk.vit.blocks)
    ck = {"format": HEAD_FORMAT_V5, "arm": ARM_V5, "symmetric": True, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
          "head_type": "kinematic_unicycle", "perturbations": [[dy, dl] for dy, dl in D1_PERTURB],
          "state_dict": {kk: v.detach().cpu() for kk, v in model.head.state_dict().items()},
          "trunk_state_dict": {kk: v.detach().cpu() for kk, v in model.trunk.state_dict().items()},
          "trunk": {"model": MT.TRUNK_MODEL, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256,
                    "unfrozen": f"blocks {n - k}-{n - 1} + norm", "K": k, "input": [MT.TRUNK_H, MT.TRUNK_W]},
          "data": data_meta, "train": train_meta}
    torch.save(ck, path)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ main
def load_fake():
    """B2_FAKE=1: metadata pickles and pre-extracted shards under B2_TMP/fake (tests)."""
    root = TMP / "fake"
    logs = {}
    for p in sorted((root / "meta").glob("*.pkl")):
        with open(p, "rb") as fh:
            logs[p.stem] = pickle.load(fh)
    return logs


def fake_shard(i, samples_by_log, store):
    import cv2

    blobs = TMP / "fake" / f"shard_{i}"
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    n = 0
    for lg in sorted(set(SHARD_LOGS[i]) & set(samples_by_log)):
        for s in samples_by_log[lg]:
            if not all(s["keys"][c] in idx for c in B1.CAMS):
                continue
            st = stack_views({c: idx[s["keys"][c]] for c in B1.CAMS})
            out = FRAMES / lg / f"{s['token']}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), st[:, :, ::-1])
            store[s["token"]] = str(out)
            n += 1
    return {"shard": i, "frames_saved": n, "images_extracted": len(idx), "fake": True}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    start_abort_timer()
    rc = 0
    results: dict = {"device": device, "torch": torch.__version__, "kernel": "b2-visual-first-v5", "format": HEAD_FORMAT_V5, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
                     "vx_jitter": {"zero_p": VX_DROP_P, "jitter_p": VX_JITTER_P, "uniform": [VX_JITTER_LO, VX_JITTER_HI],
                                   "clamp_min": 0.0},
                     "loss_weights": {"pair": W_PAIR, "aux": W_AUX, "hinge": W_HINGE, "consist": W_CONSIST},
                     "consist_form": CONSIST_FORM, "consist_frames": "clean view of training frames with logged command STRAIGHT",
                     "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); no Range / Mars data",
                     "gpus": torch.cuda.device_count() if device == "cuda" else 0}
    try:
        assert len(LOGS) == 49, len(LOGS)
        held_logs = [lg for lg in LOGS if B1.is_held_out(lg)]
        train_logs = [lg for lg in LOGS if not B1.is_held_out(lg)]
        results["split"] = {"train_logs": train_logs, "held_logs": held_logs}
        log(f"B2 start: device {device}, gpus {results['gpus']}, {len(train_logs)} train logs / {len(held_logs)} held-out logs")
        trunk_file = TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors"
        if os.environ.get("B2_TRUNK"):
            trunk_file = Path(os.environ["B2_TRUNK"])
        else:
            trunk_file = B1.download_trunk(trunk_file)
        assert hashlib.sha256(Path(trunk_file).read_bytes()).hexdigest() == TRUNK_SHA256
        logs = load_fake() if FAKE else stream_metadata()
        samples_by_log, tmap = {}, {}
        for lg in LOGS:
            if lg in logs:
                samples_by_log[lg] = B1.build_samples(logs[lg], lg)
                tmap.update(onset_times(logs[lg]))
        del logs
        gc.collect()
        store: dict = {}
        shard_info = []
        for i in SHARDS:
            if wall_min() > PREP_CAP_MIN:
                raise Abort(f"data prep exceeded {PREP_CAP_MIN} min before shard {i}")
            info = fake_shard(i, samples_by_log, store) if FAKE else prepare_shard(i, None, samples_by_log, store)
            shard_info.append(info)
            log(f"shard {i}: {info}")
        table = FrameTable().build(samples_by_log, store, tmap, np.random.default_rng(0))
        n_train = sum(not r["held"] for r in table.rows)
        n_held = sum(r["held"] for r in table.rows)
        png_total = sum(Path(p).stat().st_size for p in store.values())
        results["step0"] = {"frames_total": len(table.rows), "train_frames": n_train, "held_frames": n_held, "shards": shard_info,
                            "png_total_bytes": png_total, "png_mean_bytes": png_total / max(1, len(store)),
                            "free_tmp_gib": round(free_gib(TMP), 2), "free_work_gib": round(free_gib(WORK), 2),
                            "prep_minutes": wall_min()}
        log("step0", json.dumps({k: v for k, v in results["step0"].items() if k != "shards"}))
        # v3 step 0 logs: command class counts per split (+ onset t < 6 s), near-straight held count, border-smear assertion
        cmd_counts = {}
        for split, flag in (("train", False), ("held", True)):
            rr = [r for r in table.rows if r["held"] == flag]
            cmd_counts[split] = {"frames": len(rr),
                                 **{B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in rr) for k in range(4)},
                                 "onset_t_lt_6s": {B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k and r["t"] < ONSET_S
                                                                        for r in rr) for k in range(4)}}
        cmd_counts["held_near_straight_frames"] = sum(r["near_straight"] for r in table.rows if r["held"])
        results["command_counts"] = cmd_counts
        log("command counts", json.dumps(cmd_counts))
        smear = border_smear_check()
        results["border_smear"] = smear
        log("border smear", json.dumps({k: v for k, v in smear.items() if k != "per_case"}))
        if not smear["pass"]:
            raise RuntimeError(f"border smear bounds failed at zoom {ZOOM}: "
                               + json.dumps({k: v for k, v in smear["bound_checks"].items() if not v["pass"]}))
        # v5 Fix 1a: moving-frame filter on training frames only (held-out unfiltered)
        train_fids, mf = moving_filter(table)
        results["moving_filter"] = mf
        log("moving filter", json.dumps(mf))
        keep = set(train_fids)
        cmd_counts["train_moving"] = {"frames": len(train_fids),
                                      **{B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in table.rows
                                                              if r["fid"] in keep) for k in range(4)}}
        log("command counts (filtered train)", json.dumps(cmd_counts["train_moving"]))
        train_classes = [B2.command_class(table.rows[f]["u"]) for f in train_fids]  # class balance on the filtered train set
        balance = B2.class_balance_weights(train_classes)
        classes_by_fid = {r["fid"]: B2.command_class(r["u"]) for r in table.rows}
        results["class_balance"] = {k: v for k, v in balance.items() if k != "weights_by_index"}
        log("class balance", json.dumps(results["class_balance"]))
        n_train_all = n_train
        n_train = len(train_fids)
        if n_train == 0 or n_held == 0:
            raise RuntimeError(f"no frames: train {n_train} (of {n_train_all}), held {n_held}")
        loader = Loader(table, store)
        by_log: dict = {}
        for f in train_fids:
            by_log.setdefault(table.rows[f]["log"], []).append(f)
        # timing
        timing = {4: timing_step(trunk_file, table, loader, train_fids, 4, device)}
        log("timing K=4", json.dumps(timing[4]))
        budget = choose_budget_v5(timing, n_train)
        if budget.get("needs_k2_timing"):
            timing[2] = timing_step(trunk_file, table, loader, train_fids, 2, device)
            log("timing K=2", json.dumps(timing[2]))
            budget = choose_budget_v5(timing, n_train)
        if budget.get("abort"):
            raise Abort(budget["abort"])
        results["timing"], results["budget"] = {str(k): v for k, v in timing.items()}, budget
        results["prep_and_timing_minutes"] = wall_min()
        log("budget", json.dumps(budget), f"prep+timing {wall_min():.1f} min")
        if wall_min() > PREP_CAP_MIN:
            log(f"WARNING: data prep + timing took {wall_min():.1f} min > {PREP_CAP_MIN} min cap")
        K = budget["K"]
        epochs, n_ep_frames, rotating = budget["epochs"], budget["n_epoch_frames"], budget["rotating_subset"]
        if os.environ.get("B2_EPOCHS_FORCE"):
            epochs = int(os.environ["B2_EPOCHS_FORCE"])
        if rotating:
            def epoch_frames(ep):
                return B2.rotating_subset(by_log, n_ep_frames, ep, seed=0)
        else:
            def epoch_frames(ep):
                return list(train_fids)
        model = make_model(trunk_file, K, device)
        results["unfrozen_trunk_params"] = sum(p.numel() for p in model.trunk.unfrozen_parameters())
        results["head_params"] = sum(p.numel() for p in model.head.parameters())
        deadline = ABORT_MIN - EVAL_CAP_MIN - 1
        try:
            hist, completed = train(model, loader, table, epoch_frames, epochs, device, deadline, balance=balance,
                                    classes_by_fid=classes_by_fid)
        except Abort as e:
            log("training stopped:", e)
            hist, completed = [], 0
        results["history"], results["epochs_completed"] = hist, completed
        train_meta = {"K": K, "epochs_planned": epochs, "epochs_completed": completed, "n_epoch_frames": n_ep_frames,
                      "rotating_subset": rotating, "s_frame": timing[K]["s_frame"], "micro_batch": MICRO, "accum": ACCUM,
                      "lr_trunk": LR_TRUNK, "wd_trunk": WD_TRUNK, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "data_parallel": False}
        data_meta = {"shards": list(SHARDS), "train_logs": train_logs, "held_logs": held_logs, "frames_total": len(table.rows),
                     "train_frames": n_train, "held_frames": n_held}
        train_meta.update({"input_zoom": ZOOM, "w_pair": W_PAIR, "w_aux": W_AUX, "w_hinge": W_HINGE, "w_consist": W_CONSIST,
                           "consist_margin": CONSIST_MARGIN, "consist_form": CONSIST_FORM,
                           "consist_frames": "clean view of training frames with logged command STRAIGHT",
                           "class_balance": results.get("class_balance"),
                           "mask_accel": MASK_ACCEL, "moving_filter": results.get("moving_filter"),
                           "vx_jitter": results.get("vx_jitter"), "train_cap_min": TRAIN_CAP_MIN, "eval_cap_s": EVAL_CAP_S})
        data_meta["train_frames_moving"] = len(train_fids)
        sha = save_checkpoint(WORK / "head_B2v5.pt", model, K, data_meta, train_meta)  # saved BEFORE Stage 1
        results["head_sha256"] = sha
        log("head_B2v5.pt sha256", sha)
        held_rows = [r for r in table.rows if r["held"]]
        subset = B2.stratified_stage1_subset(held_rows, STAGE1_FRAMES, STAGE1_NEAR, seed=0)
        results["stage1_subset_fids"] = subset
        log(f"Stage 1 subset: {len(subset)} of {len(held_rows)} held-out frames, "
            f"{sum(table.rows[f]['near_straight'] for f in subset)} near-straight; cap {EVAL_CAP_S:.0f} s")
        t_eval = time.time()
        c: dict = {}
        timed_out = False
        try:
            run_stage1_guarded(lambda: stage1(model, loader, table, device, subset, c), EVAL_CAP_S)
        except Stage1Timeout as e:
            timed_out = True
            log("Stage 1 timeout:", e)
        c["eval_minutes"] = (time.time() - t_eval) / 60
        if timed_out:
            v = {"verdict": "STAGE1_TIMEOUT", "criteria": {}, "completed_checks": list(c.get("completed_checks", [])),
                 "note": f"Stage 1 exceeded {EVAL_CAP_S:.0f} s; partial checks kept; head_B2v5.pt is saved."}
        else:
            v = stage1_verdict_v5(c)
        results["stage1"] = c
        results["stage1_verdict"] = v["verdict"]
        (WORK / "verdict_B2v5.json").write_text(json.dumps({"verdict": v["verdict"], **v, "checks": c, "head": "head_B2v5.pt",
                                                            "head_sha256": sha, "format": HEAD_FORMAT_V5, "arm": ARM_V5,
                                                            "K": K, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
                                                            "moving_filter": results.get("moving_filter"),
                                                            "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v5 + "
                                                                           "input_zoom + mask_accel); Stage 2 = probe_grid PROBE_MEM_MODE=zero"},
                                                           indent=1, default=float))
        log(f"B2 v5 STAGE 1 VERDICT: {v['verdict']} {json.dumps(v.get('criteria'))}")
        results["status"] = "complete" if not timed_out else "complete (Stage 1 timeout, head saved)"
    except Abort as e:
        rc = 3
        results["status"] = f"ABORTED: {e}"
        log(results["status"])
    except Exception as e:  # noqa: BLE001
        rc = 1
        results["status"] = f"ERROR: {type(e).__name__}: {e}"
        results["traceback"] = traceback.format_exc()
        log(results["status"])
    results["wall_minutes"] = wall_min()
    results["peak_rss_gib"] = rss_gib()
    (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (WORK / "rc").write_text(f"{rc}\n")
    log("done rc", rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
