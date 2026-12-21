#!/usr/bin/env python3
"""Visual-Only B2 v6.4 training kernel (Idea Creator, 21 Dec 2026): FROZEN adapted DINOv2 trunk of head_B2v6_3.pt (sha256
f7810fa2..., private dataset hiddenslave/b2v63-head-private) + a FRESH randomly initialised MLP head (seed 64, NOT warm-started from
head_B2v6_2.pt / head_B2v6_3.pt); trunk features cached once (B2 v6.2 frozen-trunk feature cache, no appearance randomization);
10 head-only epochs (V64_EPOCHS), Stage 1 skipped. Smear-clean PERTURB dlat (-2, -1, +1, +2) m at Z 1.30; L_pair 1.0 / 1.0.
W_SMOOTH 0.1 -> 0.05; new mirror-exact curvature-matching loss L_curv = mean(|kap4_pred - kap4_gt|) on clean rows, W_CURV 0.5,
both kap4 in deg/m (kap4 = rad2deg(psi_8) / arc length; psi_8 is stored in radians for plans AND labels). The per-epoch held-out
curvature gain median(|kap4_pred| / |kap4_gt|) is logged with both medians in deg/m plus a unit cross-check.
Outputs head_B2v6_4.pt (format visual_b2-v6, arm B2v6, ablation B2v6.4, trunk_state_dict = head_B2v6_3.pt's, verbatim),
verdict_B2v6_4.json, results.json. Kaggle free T4.

B2 v6.2 description follows (the v6.2 source this file was copied from).
Visual-Only B2 v6 training kernel (Idea Creator's range_iter/r9_visual_b2_v6_20261220.md, 20 Dec 2026). Kaggle free T4.

Goal: remove B2 v5's step-1 heading kink on the FROZEN head_B2v5.pt seeing trunk, memory-free (no FiLM, no heading memory).
Model = B2 v5 VisualB2Kinematic (KinematicHead, mask_accel True, centred zoom 1.30); head initialised from head_B2v5.pt.

PUBLIC DATA ONLY: OpenScene v1.1 trainval, the 8 smallest camera shards (146, 144, 143, 126, 58, 139, 128, 163: 49 logs), the same
42 / 7 log split as B2 v5 (data prep reused from kaggle_b2/train_b2_v5.py). Nothing from Range, Mars, Hellas or our scenes is read.

  step 0  data prep as B2 v5; moving-only TRAIN filter vx >= 1.5 and x4_gt >= 6.0 (held-out unfiltered)
  step 1  locate head_B2v5.pt (V6_B2V5_HEAD, /kaggle/input/b2v5-head-private/, /kaggle/input/datasets/hiddenslave/b2v5-head-private/,
          any /kaggle/input/**/head_B2v5.pt, the box copy), verify sha256 8d5d47cf...; frozen trunk (174 tensors); head init (46)
  step 2  feature cache of the frozen trunk: perturbed views rendered from images (per-camera homography, then centred zoom 1.30,
          as Stage 3), tokens (a = T(S), b = T(F S)) fp16 on CPU. Views: train moving frames original + N_PERT 2 random draws from
          the v5 set; held near-straight original + all 8; other held original. No degraded twins, no full_flatten, no appearance aug.
  step 2b CPU label check: v5 vs v6 perturbed targets (per-step dpsi, heading-implied y violation, dyaw max |diff|)
  step 3  train the head only (20 epochs, LR 3e-4, wd 0.01, fp16 AMP, micro 16 x accum 4, grad clip 1.0, seed 0):
          imitation B1.loss_fn + W_PAIR 1.0 pairwise restoring + W_AUX 0.5 kinematic aux + W_CONSIST 0.5 full-horizon L_cons6
          (y and psi, t = 1..8, clean logged-STRAIGHT) + W_SMOOTH 0.1 heading-jerk L_smooth; W_HINGE 0; vx jitter with zero-speed
          p 0.05 / jitter 0.35 / keep 0.60; labels of perturbed rows = unicycle-consistent v6 target
  step 4  save head_B2v6.pt (format visual_b2-v6, arm B2v6) BEFORE Stage 1
  step 5  Stage 1 on CPU (B2 v5 gates + kink sanity) -> verdict_B2v6.json, results.json
Visual-Only B2 v6.2 (Idea Creator, 20 Dec 2026): standalone copy of kaggle_b2_v6/train_b2_v6.py (a2a6bc3) with the B2 v6.1
settings as defaults (V6_VARIANT=v6.1, V6_TARGET=v5 B2 v5 perturbed labels, V6_EPOCHS=10, V6_SKIP_STAGE1=1) and ONLY these changes:
  1  consistency: B2 v5 y_8-endpoint form consistency_straight_loss_y8 on clean logged-STRAIGHT rows (instead of L_cons6),
     W_CONSIST 1.0, CONSIST_MARGIN_Y 0.25 m; W_SMOOTH stays 0.1
  2  PERTURB dlat (-2, -1, +1, +2) -> (-3.0, -2.0, +2.0, +3.0) m (the +-3.5 m candidate has Z 1.30 BORDER_REPLICATE smear > 5 %,
     and so does +-3.0 m; +-3.0 m is the clamp the spec names), still 8 perturbations; held-out views keep the v5 set
  3  L_pair row weights W_PAIR_DLAT 2.0 (dlat rows) and W_PAIR_DYAW 1.0 (dyaw rows): sum(w_i l_i) / n_pair
Outputs head_B2v6_2.pt (format visual_b2-v6, arm B2v6, ablation B2v6.2, train_target v5_perturbed_labels_v62), verdict_B2v6_2.json.

Knobs (tests only): V6_OUT, V6_TMP, V6_FAKE=1 (B2 fake shards under V6_TMP/fake), V6_B2V5_HEAD, V6_EPOCHS (20), V6_MICRO (16),
V6_ACCUM (4), V6_HARD_CAP_MIN (330), V6_EVAL_CAP_S (420), V6_SKIP_STAGE1.

B2 v6.1 ablation (Idea Creator, 20 Dec 2026): opt-in knobs, all defaulting to exact B2 v6 behaviour (with the defaults the code
paths, outputs and file names below are those of B2 v6):
  V6_TARGET=v5      training labels of perturbed rows = B2 v5 perturbed labels (MT.perturb_target, v5_target) instead of the v6
                    unicycle-consistent atan2 headings; everything else unchanged
  V6_VARIANT=v6.1   outputs head_B2v6_1.pt / verdict_B2v6_1.json, results kernel b2-visual-v6-1, checkpoint metadata
                    train_target "v5_perturbed_labels_v61" (V6_TARGET=v5) and ablation "B2v6.1"; format visual_b2-v6, arm B2v6 so
                    adapters/visual_b2.py (which requires arm B2v6 for format visual_b2-v6) loads it unchanged
  V6_EPOCHS=10      (existing knob) 10 epochs; V6_SKIP_STAGE1=1 (existing knob) skips Stage 1; with V6_VARIANT=v6.1 the skip writes
                    verdict_B2v6_1.json with stage1_skipped true
The kernel_v61/ build sets these defaults (kernel_v61/build_kernel_v61.py); kernel/ is built from the frozen v6 source
train_b2_v6_frozen_v6.py and stays bit-identical.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(os.environ.get("V6_OUT", "/kaggle/working"))
TMP = Path(os.environ.get("V6_TMP", "/tmp/b2_tmp"))
# B2 v5 data prep reads B2_OUT / B2_TMP / B2_FAKE at import: point it at the v6 paths
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():  # running the source file: make the job modules importable
    _here = Path(__file__).resolve().parent
    if _here.name in ("kernel_v62", "kernel_v64"):  # standalone v6.2 / v6.4 source lives one level below kaggle_b2_v6
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402  (B2 v5 data prep, frame table, loader, moving filter, Stage 1 helpers)

# In the single-file kernel train_b2_v5 is executed BEFORE this file, so its TMP / FRAMES came from the B2_* defaults.
T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
ZOOM = 1.30
HEAD_FORMAT_V6, ARM_V6 = "visual_b2-v6", "B2v6"
SOURCE_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"  # head_B2v6_3.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")
PERTURB = [(dy, dl) for dy, dl in B2.PERTURB_V3 if dl == 0.0] + [(0.0, dl) for dl in (-2.0, -1.0, 1.0, 2.0)]  # v6.3 / v6.4 dlat
W_PAIR_DLAT, W_PAIR_DYAW = 1.0, 1.0  # v6.3 balanced L_pair row weights (kept)
HELD_PERTURB = list(B2.PERTURB_V3)
N_PERT = 2
W_PAIR, W_AUX, W_CONSIST, W_HINGE, W_SMOOTH = 1.0, 0.5, 1.0, 0.0, 0.05  # v6.4: W_SMOOTH 0.1 -> 0.05
W_CURV = 0.5  # v6.4: L_curv = mean(|kap4_pred - kap4_gt|) on clean rows, kap4 in deg/m
HEAD_INIT_SEED = 64  # v6.4: fresh random MLP head (not copied from head_B2v6_2.pt / head_B2v6_3.pt)
KAPPA_GAIN_MIN = 0.10  # deg/m: held-out rows with |kap4_gt| below this are left out of the curvature-gain median
CONSIST_MARGIN_Y, CONSIST_MARGIN_PSI = 0.25, math.radians(2.0)  # v6.2: y_8 endpoint margin 0.25 m
SIGMA_J = math.radians(1.0)
VX_ZERO_P, VX_JITTER_P, VX_KEEP_P = 0.05, 0.35, 0.60  # v6 3.1 (v5: 0.15 / 0.35 / 0.50)
VX_JITTER_LO, VX_JITTER_HI = T5.VX_JITTER_LO, T5.VX_JITTER_HI
EPOCHS = int(os.environ.get("V6_EPOCHS", 20))
MICRO, ACCUM = int(os.environ.get("V6_MICRO", 16)), int(os.environ.get("V6_ACCUM", 4))
LR_HEAD, WD_HEAD = 3e-4, 0.01
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", 330))
EVAL_CAP_S = float(os.environ.get("V6_EVAL_CAP_S", 420.0))  # v5 Stage 1 cap
TOKEN_ROW_BYTES = 2 * 324 * 384 * 2
RESTORE_FRAMES = 25
STAGE1_FRAMES, STAGE1_NEAR = T5.STAGE1_FRAMES, T5.STAGE1_NEAR
KINK_KAPPA_MIN = 0.05  # deg/m
KINK_STAGE1_MAX = 2.5
KINK_FLAT_MIN = 0.5  # W_SMOOTH guard (spec 3.3)
HEAD_NAME = "head_B2v6.pt"
# B2 v6.2: the B2 v6.1 settings are the defaults of this standalone file (an explicit environment value still wins)
for _k, _v in (("V6_VARIANT", "v6.1"), ("V6_TARGET", "v5"), ("V6_SKIP_STAGE1", "1")):
    os.environ.setdefault(_k, _v)
EPOCHS = int(os.environ.get("V64_EPOCHS", os.environ.get("V6_EPOCHS", 10)))
TARGET_MODE = os.environ.get("V6_TARGET", "v6")  # v6.1 knob: "v5" = B2 v5 perturbed labels
if TARGET_MODE not in ("v6", "v5"):
    raise ValueError(f"V6_TARGET {TARGET_MODE!r}, expected v6 or v5")
VARIANT = os.environ.get("V6_VARIANT", "v6")  # v6.1 knob: "v6.1" = ablation output names / metadata
if VARIANT not in ("v6", "v6.1"):
    raise ValueError(f"V6_VARIANT {VARIANT!r}, expected v6 or v6.1")
ABLATION = VARIANT == "v6.1"
if ABLATION:
    HEAD_NAME = "head_B2v6_4.pt"
VERDICT_NAME = "verdict_B2v6_4.json" if ABLATION else "verdict_B2v6.json"
KERNEL_NAME = "b2-visual-v6-4" if ABLATION else "b2-visual-v6"
ABLATION_NAME = "B2v6.4"
TRAIN_TARGET = ("v5_perturbed_labels_v64" if TARGET_MODE == "v5" else "unicycle_consistent_v6_v64") if ABLATION else \
    "unicycle_consistent_v6"
T0 = time.time()
LOG_LINES: list[str] = []


def log(*a):
    line = f"[{(time.time() - T0) / 60:7.2f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG_LINES.append(line)
    try:
        with open(WORK / "log.txt", "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def wall_min() -> float:
    return (time.time() - T0) / 60


def rss_gib() -> float:
    return T5.rss_gib()


class Abort(Exception):
    pass


def check_budget(where: str):
    if wall_min() > HARD_CAP_MIN:
        raise Abort(f"{where}: wall {wall_min():.1f} min > {HARD_CAP_MIN} min")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ source head
def find_source_head() -> tuple[Path, list[str]]:
    """Locate head_B2v6_3.pt (v6.4: only its adapted trunk is used). Returns (path, candidates tried). The sha256 is verified by
    load_source_head unless V6_FAKE=1 (CPU smoke test with a synthetic checkpoint)."""
    tried: list[str] = []
    cands: list[Path] = []
    if os.environ.get("V64_TRUNK_CKPT"):
        cands.append(Path(os.environ["V64_TRUNK_CKPT"]))
    cands += [Path("/kaggle/input/b2v63-head-private/head_B2v6_3.pt"),
              Path("/kaggle/input/datasets/hiddenslave/b2v63-head-private/head_B2v6_3.pt")]
    if Path("/kaggle/input").is_dir():
        cands += [Path(p) for p in sorted(glob.glob("/kaggle/input/**/head_B2v6_3.pt", recursive=True))]
    cands.append(SOURCE_LOCAL)
    for c in cands:
        tried.append(str(c))
        if c.is_file():
            return c, tried
    raise FileNotFoundError(f"head_B2v6_3.pt not found; tried {tried}. Attach dataset hiddenslave/b2v63-head-private.")


def load_source_head() -> tuple[dict, dict]:
    p, tried = find_source_head()
    sha = sha256_file(p)
    sha_ok = sha == SOURCE_SHA256
    if not sha_ok and not FAKE:
        raise RuntimeError(f"{p}: sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if ck.get("format") != HEAD_FORMAT_V6 or ck.get("arm") != ARM_V6 or ck.get("ablation") != "B2v6.3":
        raise RuntimeError(f"{p}: format {ck.get('format')} arm {ck.get('arm')} ablation {ck.get('ablation')}, "
                           "expected visual_b2-v6 / B2v6 / B2v6.3")
    if abs(float(ck.get("input_zoom", -1)) - ZOOM) > 1e-9 or ck.get("mask_accel") is not True:
        raise RuntimeError(f"{p}: input_zoom {ck.get('input_zoom')} mask_accel {ck.get('mask_accel')}, expected 1.30 / True")
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    info = {"name": "head_B2v6_3.pt", "path": str(p), "sha256": sha, "sha256_matches_expected": sha_ok,
            "candidates_tried": tried,
            "trunk_tensors": len(ck["trunk_state_dict"]), "head_tensors": len(ck["state_dict"]), "trunk": ck.get("trunk", {})}
    return ck, info


def make_model(src: dict, device: str = "cpu", seed: int = HEAD_INIT_SEED):
    """v6.4: FROZEN adapted trunk from head_B2v6_3.pt trunk_state_dict; the MLP head is FRESH and randomly initialised with
    torch seed `seed` (HEAD_INIT_SEED 64). The head state_dict of head_B2v6_3.pt is NOT loaded."""
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    torch.manual_seed(seed)
    head = B2.KinematicHead()
    model = B2.VisualB2Kinematic(trunk, head, mask_accel=True).to(device)
    assert not any(p.requires_grad for p in model.trunk.parameters())
    copied = sum(1 for k, v in head.state_dict().items() if torch.equal(v.detach().cpu().float(),
                                                                        src["state_dict"][k].detach().cpu().float()))
    assert copied == 0, f"head init copied {copied} tensors from the source head"
    return model, len(head.state_dict())


def head_init_report(model, src: dict) -> dict:
    hs = model.head.state_dict()
    diff = [k for k in hs if not torch.equal(hs[k].detach().cpu().float(), src["state_dict"][k].detach().cpu().float())]
    trunk_same = all(torch.equal(v.detach().cpu().float(), src["trunk_state_dict"][k].detach().cpu().float())
                     for k, v in model.trunk.state_dict().items())
    return {"head_init": "fresh_random", "head_init_seed": HEAD_INIT_SEED, "head_tensors": len(hs),
            "head_tensors_differing_from_source_head": len(diff),
            "trunk_equals_source_trunk_at_init": trunk_same,
            "trunk_frozen": not any(p.requires_grad for p in model.trunk.parameters())}


# ------------------------------------------------------------------------------------------------------ v6 targets (3.4)
def unwrap_from_zero(theta: torch.Tensor) -> torch.Tensor:
    """Unwrap angles (..., 8) along the last axis; theta_1 is kept in (-pi, pi] (continues from the start heading 0)."""
    out = [theta[..., :1]]
    for t in range(1, theta.shape[-1]):
        d = theta[..., t:t + 1] - theta[..., t - 1:t]
        d = torch.atan2(torch.sin(d), torch.cos(d))
        out.append(out[-1] + d)
    return torch.cat(out, -1)


def unicycle_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """v6 3.4 unicycle-consistent perturbed target. y (N, 8, 3) logged labels; dyaw, dlat (N,).
    Positions q_t from MT.perturb_target (3 s smoothstep, new ego frame); headings psi~_t = unwrap(atan2(dy, dx)) of the target
    polyline with q_0 = (0, 0). Unperturbed rows (dyaw = dlat = 0) keep the logged label unchanged.
    Mirror exact: negating y, psi of the label and dyaw, dlat negates q.y and theta."""
    y = y.float()
    out = []
    for i in range(y.shape[0]):
        dy, dl = float(dyaw[i]), float(dlat[i])
        if dy == 0.0 and dl == 0.0:
            out.append(y[i])
            continue
        q = MT.perturb_target(y[i], T5.DT, dy, dl)[:, :2]
        prev = torch.cat([torch.zeros(1, 2, dtype=q.dtype), q[:-1]], 0)
        d = q - prev
        theta = torch.atan2(d[:, 1], d[:, 0])
        psi = unwrap_from_zero(theta)
        out.append(torch.cat([q, psi[:, None]], -1))
    return torch.stack(out)


def v5_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """The B2 v5 training label (T5.label_for): perturb_target for perturbed rows, logged label otherwise."""
    y = y.float()
    out = []
    for i in range(y.shape[0]):
        dy, dl = float(dyaw[i]), float(dlat[i])
        out.append(MT.perturb_target(y[i], T5.DT, dy, dl) if (dy or dl) else y[i])
    return torch.stack(out)


def heading_implied_y(label: torch.Tensor) -> torch.Tensor:
    """y_t implied by the label's own headings and polyline step lengths: each step moves ds_t along the label heading psi_t
    (the v6 target heading IS the direction of travel of step t, so v6 targets give ~0; midpoint integration would not)."""
    ds = B2.plan_step_lengths(label)
    return torch.cumsum(ds * torch.sin(label[..., 2].float()), 1)


def dpsi_of(p: torch.Tensor) -> torch.Tensor:
    """Step heading increments dpsi_t = wrap(psi_t - psi_{t-1}), psi_0 = 0, of plans / labels (N, 8, 3)."""
    psi = p[..., 2].float()
    prev = torch.cat([torch.zeros_like(psi[:, :1]), psi[:, :-1]], 1)
    d = psi - prev
    return torch.atan2(torch.sin(d), torch.cos(d))


def label_check(d: dict, n_rows: int = 200, seed: int = 0) -> dict:
    """Spec 3.4 CPU check before training on cached perturbed TRAIN rows."""
    rows = torch.nonzero((d["split"] == 0) & (d["cond"] == 1)).flatten()
    if len(rows) == 0:
        return {"rows": 0}
    g = torch.Generator().manual_seed(seed)
    rows = rows[torch.randperm(len(rows), generator=g)[:n_rows]]
    y, dy, dl = d["y"][rows], d["dyaw"][rows], d["dlat"][rows]
    t5, t6 = v5_target(y, dy, dl), unicycle_target(y, dy, dl)
    assert torch.equal(t5[..., :2], t6[..., :2]), "v6 keeps the v5 target positions"
    dlat_rows = (dl != 0) & (dy == 0)
    dyaw_rows = dy != 0

    def viol(t):
        return ((t[..., 1] - heading_implied_y(t)).abs() > 0.1).any(1)

    res = {"rows": int(len(rows)), "dlat_rows": int(dlat_rows.sum()), "dyaw_rows": int(dyaw_rows.sum()),
           "positions_identical_to_v5": True,
           "v5_target_dpsi_deg_mean_per_step": torch.rad2deg(dpsi_of(t5)).mean(0).tolist(),
           "v6_target_dpsi_deg_mean_per_step": torch.rad2deg(dpsi_of(t6)).mean(0).tolist()}
    if dlat_rows.any():
        res["dlat_rows_v5_dpsi_deg_mean_per_step"] = torch.rad2deg(dpsi_of(t5[dlat_rows])).mean(0).tolist()
        res["dlat_rows_v6_dpsi_deg_mean_per_step"] = torch.rad2deg(dpsi_of(t6[dlat_rows])).mean(0).tolist()
        res["dlat_violation_frac_v5"] = float(viol(t5)[dlat_rows].float().mean())
        res["dlat_violation_frac_v6"] = float(viol(t6)[dlat_rows].float().mean())
    if dyaw_rows.any():
        res["dyaw_rows_max_abs_heading_diff_v5_v6_deg"] = float(torch.rad2deg((t5[dyaw_rows][..., 2] - t6[dyaw_rows][..., 2]).abs()).max())
        res["dyaw_rows_mean_abs_heading_diff_v5_v6_deg"] = float(torch.rad2deg((t5[dyaw_rows][..., 2] - t6[dyaw_rows][..., 2]).abs()).mean())
    # unperturbed rows keep the logged label
    clean = torch.nonzero((d["split"] == 0) & (d["cond"] == 0)).flatten()[:n_rows]
    if len(clean):
        res["unperturbed_rows_keep_logged_label"] = bool(torch.equal(unicycle_target(d["y"][clean], d["dyaw"][clean], d["dlat"][clean]),
                                                                  d["y"][clean].float()))
    return res


# ------------------------------------------------------------------------------------------------------ feature cache
class FrozenFeaturizer:
    def __init__(self, trunk: nn.Module, device: str):
        self.dev = device
        self.half = device == "cuda"
        self.trunk = trunk.to(device).eval()
        if self.half:
            self.trunk.half()

    @torch.no_grad()
    def tokens_np(self, stitches: list[np.ndarray]):
        """float32 [0, 255] zoomed stitches -> fp16 CPU tokens (n, 324, 384) of S and flipped S."""
        x = torch.from_numpy(np.stack(stitches)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = MT.stitch_to_trunk_input(x)
        x = x.half() if self.half else x
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.half):
            a = self.trunk(x)
            b = self.trunk(torch.flip(x, dims=[-1]))
        return a.half().cpu(), b.half().cpu()


class Cache:
    """Feature cache (one preallocated fp16 pair) for clean / perturbed image-space views."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.A = torch.empty((self.capacity, 324, 384), dtype=torch.float16)
        self.B = torch.empty((self.capacity, 324, 384), dtype=torch.float16)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near")}

    def add(self, a, b, r, split, dyaw, dlat, cond):
        if self.n >= self.capacity:
            raise RuntimeError(f"feature cache capacity {self.capacity} exceeded")
        self.A[self.n].copy_(a)
        self.B[self.n].copy_(b)
        self.n += 1
        for k, v in (("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split), ("dyaw", dyaw), ("dlat", dlat),
                     ("cond", cond), ("moving", T5.is_moving(r)), ("near", r["near_straight"])):
            self.meta[k].append(v)

    def __len__(self):
        return self.n

    def tensors(self) -> dict:
        M, n = self.meta, self.n
        d = {"a": self.A[:n], "b": self.B[:n], "u": torch.from_numpy(np.stack(M["u"])).float(),
             "y": torch.from_numpy(np.stack(M["y"])).float()}
        for k in ("frame", "split", "cond", "moving", "near"):
            d[k] = torch.tensor([int(v) for v in M[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor([float(v) for v in M[k]])
        return d


def frame_views(r: dict, rng) -> list[tuple[float, float, int]]:
    """(dyaw, dlat, cond) views of a frame: original + perturbations (train: N_PERT random from the v5 set; held near-straight: all
    8; other held: none)."""
    out = [(0.0, 0.0, 0)]
    if r["held"]:
        if r["near_straight"]:
            out += [(dy, dl, 1) for dy, dl in HELD_PERTURB]
    else:
        for _ in range(N_PERT):
            dy, dl = PERTURB[int(rng.integers(len(PERTURB)))]
            out.append((dy, dl, 1))
    return out


def cache_capacity(rows: list[dict]) -> int:
    n = 0
    for r in rows:
        n += 1 + (len(HELD_PERTURB) if (r["held"] and r["near_straight"]) else (0 if r["held"] else N_PERT))
    return n


def cache_frames(feat: FrozenFeaturizer, loader, rows: list[dict], cache: Cache, rng, bs_views: int = 24):
    jobs = []  # (row, dyaw, dlat, cond)
    for r in rows:
        jobs += [(r, dy, dl, c) for dy, dl, c in frame_views(r, rng)]
    for k in range(0, len(jobs), bs_views):
        check_budget("feature cache")
        chunk = jobs[k:k + bs_views]
        views = loader.batch([j[0]["fid"] for j in chunk], [[(j[1], j[2])] for j in chunk])
        st = [v[0] if v[0].dtype != np.uint8 else v[0].astype(np.float32) for v in views]  # loader zooms (B2 v5 perturb_stack)
        a, b = feat.tokens_np(st)
        for n, (r, dy, dl, cond) in enumerate(chunk):
            cache.add(a[n], b[n], r, int(r["held"]), dy, dl, cond)
        del a, b, st


# ------------------------------------------------------------------------------------------------------ training rows
def gather_to(t, ids, device, chunk: int = 1024):
    out = torch.empty((len(ids), *t.shape[1:]), dtype=t.dtype, device=device)
    for k in range(0, len(ids), chunk):
        out[k:k + chunk] = t[ids[k:k + chunk]].to(device)
    return out


def partner_of(d: dict, ids: torch.Tensor) -> torch.Tensor:
    """For each training row: the training-row index of the clean (original) row of the same frame if the row is perturbed and
    that clean row exists, else itself (B2 v5 pairs each perturbation with the clean view of its frame)."""
    clean = {}
    for n, r in enumerate(ids.tolist()):
        if int(d["cond"][r]) == 0:
            clean[int(d["frame"][r])] = n
    out = []
    for n, r in enumerate(ids.tolist()):
        c = clean.get(int(d["frame"][r]))
        out.append(c if (int(d["cond"][r]) == 1 and c is not None) else n)
    return torch.tensor(out, dtype=torch.long)


# ------------------------------------------------------------------------------------------------------ vx jitter (3.1)
def vx_draw_v6(fid: int, epoch: int, seed: int = 0) -> tuple[str, float]:
    """v6 vx draw for (seed, epoch, fid): ('zero', 0) p 0.05 | ('jitter', U(-2.5, +1.5)) p 0.35 | ('keep', 0) p 0.60.
    Same generator / stream as B2 v5 (np.random.default_rng([seed, 7000 + epoch, fid])); only the zero-speed probability differs."""
    rng = np.random.default_rng([seed, 7000 + int(epoch), int(fid)])
    q = float(rng.random())
    if q < VX_ZERO_P:
        return "zero", 0.0
    if q < VX_ZERO_P + VX_JITTER_P:
        return "jitter", float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
    return "keep", 0.0


def vx_jitter_v6(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """One draw per frame, shared by the clean view, its perturbations and the mirrored branch (mirror_status keeps vx).
    Returns a new status tensor; labels untouched."""
    out = u.clone()
    modes = {"zero": 0, "jitter": 0, "keep": 0}
    for i, f in enumerate(fids):
        m, dlt = vx_draw_v6(int(f), epoch, seed)
        modes[m] += 1
        if m == "zero":
            out[i, 4] = 0.0
        elif m == "jitter":
            out[i, 4] = max(0.0, float(u[i, 4]) + dlt)
    return out, modes


# ------------------------------------------------------------------------------------------------------ losses (3.2, 3.3)
def full_horizon_consistency_loss(plans: dict, m_y: float = CONSIST_MARGIN_Y, m_psi: float = CONSIST_MARGIN_PSI):
    """plans: {0: L, 1: S, 2: R} plans (N, 8, 3) of the clean view under each command. Returns (L_cons6, L_y, L_psi).
        L_y   = mean_t 0.5 [relu(|y_t(L) - y_t(S)| - m_y t/8) + relu(|y_t(R) - y_t(S)| - m_y t/8)]
        L_psi = mean_t 0.5 [relu(|psi_t(L) - psi_t(S)| - m_psi t/8) + relu(|psi_t(R) - psi_t(S)| - m_psi t/8)]
        L_cons6 = 0.5 (L_y + L_psi).   Mirror (swap L / R, negate y and psi) maps the loss to itself."""
    T = plans[1].shape[1]
    scale = torch.arange(1, T + 1, dtype=torch.float32, device=plans[1].device) / T
    ly = 0.5 * (torch.relu((plans[0][..., 1] - plans[1][..., 1]).abs() - m_y * scale)
                + torch.relu((plans[2][..., 1] - plans[1][..., 1]).abs() - m_y * scale))
    dl_ = plans[0][..., 2] - plans[1][..., 2]
    dr_ = plans[2][..., 2] - plans[1][..., 2]
    dl_, dr_ = torch.atan2(torch.sin(dl_), torch.cos(dl_)).abs(), torch.atan2(torch.sin(dr_), torch.cos(dr_)).abs()
    lp = 0.5 * (torch.relu(dl_ - m_psi * scale) + torch.relu(dr_ - m_psi * scale))
    L_y, L_psi = ly.mean(), lp.mean()
    return 0.5 * (L_y + L_psi), L_y, L_psi


def consistency_straight_loss_y8(plans: dict, margin: float = CONSIST_MARGIN_Y) -> torch.Tensor:
    """v6.2: B2 v5 endpoint consistency on the clean logged-STRAIGHT rows of the micro-batch (selection done by the caller):
    0.5 * (mean relu(|y_8(L) - y_8(S)| - margin) + mean relu(|y_8(R) - y_8(S)| - margin)), y_8 = pose index 7 (+4 s).
    plans: {0: L, 1: S, 2: R} plans (N, 8, 3). Mirror (swap L / R, negate y) maps the loss to itself."""
    yl, ys, yr = plans[0][:, 7, 1], plans[1][:, 7, 1], plans[2][:, 7, 1]
    return 0.5 * (torch.relu((yl - ys).abs() - margin).mean() + torch.relu((yr - ys).abs() - margin).mean())


def pairwise_gain_rows(p_pert: torch.Tensor, p_orig: torch.Tensor, y_pert: torch.Tensor, y_orig: torch.Tensor,
                       idx: int = 1) -> torch.Tensor:
    """Per-row HM.pairwise_gain_loss terms (the mean of these rows is HM.pairwise_gain_loss)."""
    dp, dy = p_pert[:, idx] - p_orig[:, idx], y_pert[:, idx] - y_orig[:, idx]
    return (dp[:, 1] - dy[:, 1]).abs() + 0.5 * (dp[:, 2] - dy[:, 2]).abs()


def weighted_pair_loss(rows: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """v6.2: sum_i w_i l_i / n over the pair rows, w_i = W_PAIR_DLAT for dlat rows (dlat != 0), W_PAIR_DYAW otherwise."""
    w = torch.where(dlat != 0, torch.full_like(rows, W_PAIR_DLAT), torch.full_like(rows, W_PAIR_DYAW))
    return (w * rows).sum() / len(rows)


def smoothness_loss(plan: torch.Tensor, sigma: float = SIGMA_J) -> torch.Tensor:
    """L_smooth = mean_{t=2..8} ((dpsi_t - dpsi_{t-1}) / sigma)^2 on the mirror-tied plan headings (odd under mirror)."""
    d = dpsi_of(plan)
    return ((d[:, 1:] - d[:, :-1]) / sigma).pow(2).mean()


def amp_ctx(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


def fwd(model, a, b, u, device):
    with amp_ctx(device):
        return model.combine(a, b, u)


# ------------------------------------------------------------------------------------------------------ kink metrics
def kink_metrics(p: torch.Tensor) -> dict:
    """Per plan (N, 8, 3): ds_t = ||p_t - p_{t-1}|| (p_0 = 0), dpsi_t = wrap(psi_t - psi_{t-1}) (psi_0 = 0),
    k1 = deg(dpsi_1) / ds_1, kap4 = deg(psi_8) / sum ds_t, kink = |k1 / kap4|, share = |dpsi_1| / sum_t |dpsi_t|."""
    ds = B2.plan_step_lengths(p)
    d = dpsi_of(p)
    arc = ds.sum(1)
    k1 = torch.rad2deg(d[:, 0]) / ds[:, 0].clamp(min=1e-6)
    kap4 = torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)
    kink = (k1 / torch.where(kap4.abs() < 1e-12, torch.full_like(kap4, float("nan")), kap4)).abs()
    share = d[:, 0].abs() / d.abs().sum(1).clamp(min=1e-12)
    return {"ds": ds, "dpsi": d, "k1": k1, "kap4": kap4, "kink": kink, "share": share, "arc": arc}


def kink_summary(p: torch.Tensor, min_frames: int = 5) -> dict:
    m = kink_metrics(p)
    use = m["kap4"].abs() >= KINK_KAPPA_MIN
    n = int(use.sum())
    out = {"frames": int(len(p)), "usable_frames": n, "kappa_min_deg_per_m": KINK_KAPPA_MIN}
    if n:
        out["median_abs_k1_over_kap4"] = float(m["kink"][use].median())
        out["median_dpsi1_share"] = float(m["share"][use].median())
        out["per_frame_kink"] = [round(float(v), 4) for v in m["kink"].tolist()]
    out["report_only"] = n < min_frames
    out["pass"] = (out.get("median_abs_k1_over_kap4", float("inf")) <= KINK_STAGE1_MAX) if n >= min_frames else None
    return out


def stage2_kink_guard(plans_by_cmd: dict) -> dict:
    """Stage 2 Kink Guard (spec 6) from plans at lat 0, head 0, v = 4, keyed by command 'RIGHT' / 'STRAIGHT' (each (n, 8, 3),
    one plan per station). RIGHT: median kink over the stations <= 1.8; STRAIGHT: median over stations with |kap4| >= 0.05 <= 1.8;
    KILL if the RIGHT median > 4.0. Pure function; probe_grid is not modified."""
    out = {}
    for cmd in ("RIGHT", "STRAIGHT"):
        p = plans_by_cmd.get(cmd)
        if p is None or len(p) == 0:
            out[cmd] = {"stations": 0, "median": None}
            continue
        m = kink_metrics(torch.as_tensor(p).float())
        use = torch.ones(len(p), dtype=torch.bool) if cmd == "RIGHT" else (m["kap4"].abs() >= KINK_KAPPA_MIN)
        if cmd == "RIGHT":
            use = use & torch.isfinite(m["kink"])
        vals = m["kink"][use]
        out[cmd] = {"stations": int(len(p)), "usable": int(use.sum()),
                    "median": float(vals.median()) if len(vals) else None,
                    "per_station_kink": [round(float(v), 4) for v in m["kink"].tolist()],
                    "per_station_kap4": [round(float(v), 4) for v in m["kap4"].tolist()],
                    "median_dpsi1_share": float(m["share"][use].median()) if len(vals) else None}
    r, s = out["RIGHT"]["median"], out["STRAIGHT"]["median"]
    out["right_pass"] = r is not None and r <= 1.8
    out["straight_pass"] = s is not None and s <= 1.8
    out["kill_right_gt_4"] = r is not None and r > 4.0
    out["pass"] = bool(out["right_pass"] and out["straight_pass"])
    return out


def kink_from_probe_step1(plan_h1_ego_deg, plan_x1_m, plan_y1_m, kap4_deg_per_m) -> float:
    """Fallback for probe outputs without raw plans: k1 = plan_h1_ego_deg / hypot(plan_x1_m, plan_y1_m)."""
    k1 = float(plan_h1_ego_deg) / max(1e-9, math.hypot(float(plan_x1_m), float(plan_y1_m)))
    return abs(k1 / float(kap4_deg_per_m))


# ------------------------------------------------------------------------------------------------------ training
def kap4_deg_per_m(p: torch.Tensor) -> torch.Tensor:
    """v6.4: signed kap4 in deg/m of plans / labels (N, 8, 3) = rad2deg(psi_8) / sum_t ds_t. The heading channel psi is stored in
    RADIANS for both the model output (unicycle_integrate cumsums dpsi in rad) and the OpenScene labels (wrap of yaw differences),
    so the SAME rad -> deg conversion is applied to kap4_pred and kap4_gt. Mirror: psi -> -psi, arc unchanged -> kap4 -> -kap4."""
    arc = B2.plan_step_lengths(p).sum(1)
    return torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)


def curvature_match_loss(p: torch.Tensor, y: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """v6.4 L_curv = mean_{clean rows} |kap4_pred - kap4_gt|, both in deg/m. Mirror-exact:
    |(-kap4_pred) - (-kap4_gt)| == |kap4_pred - kap4_gt|. clean: bool (N,) mask of the unperturbed (cond 0) rows of the batch."""
    if not bool(clean.any()):
        return p.sum() * 0.0
    kp, kg = kap4_deg_per_m(p[clean]), kap4_deg_per_m(y[clean].float())
    return (kp - kg).abs().mean()


@torch.no_grad()
def curvature_gain(p: torch.Tensor, y: torch.Tensor, thr: float = KAPPA_GAIN_MIN) -> dict:
    """median(|kap4_pred| / |kap4_gt|) over rows with |kap4_gt| >= thr deg/m, with both kap4 from kap4_deg_per_m (deg/m).
    Unit cross-check: median |psi_8| of predictions and labels in rad and in deg, and kap4 computed WITHOUT rad2deg (rad/m);
    median_abs_kap4_*_deg_per_m must equal 180/pi x the rad/m value (ratio logged, expected 57.29578)."""
    kp, kg = kap4_deg_per_m(p), kap4_deg_per_m(y)
    use = (kg.abs() >= thr) & torch.isfinite(kp) & torch.isfinite(kg)
    r = kp[use].abs() / kg[use].abs()
    out = {"median_abs_kap4_pred_over_gt": float(r.median()) if len(r) else None, "n": int(use.sum()),
           "rows": int(len(p)), "min_abs_kap4_gt_deg_per_m": thr, "units": "kap4_pred and kap4_gt in deg/m",
           "median_abs_kap4_pred_deg_per_m": float(kp[use].abs().median()) if len(r) else None,
           "median_abs_kap4_gt_deg_per_m": float(kg[use].abs().median()) if len(r) else None}
    if len(r):
        ap, ag = B2.plan_step_lengths(p).sum(1), B2.plan_step_lengths(y).sum(1)
        kp_rad = p[:, 7, 2].float() / ap.clamp(min=1e-6)
        kg_rad = y[:, 7, 2].float() / ag.clamp(min=1e-6)
        out.update({
            "median_abs_psi8_pred_rad": float(p[use, 7, 2].abs().median()),
            "median_abs_psi8_pred_deg": float(torch.rad2deg(p[use, 7, 2].float()).abs().median()),
            "median_abs_psi8_gt_rad": float(y[use, 7, 2].abs().median()),
            "median_abs_psi8_gt_deg": float(torch.rad2deg(y[use, 7, 2].float()).abs().median()),
            "median_abs_kap4_pred_rad_per_m": float(kp_rad[use].abs().median()),
            "median_abs_kap4_gt_rad_per_m": float(kg_rad[use].abs().median()),
            "deg_over_rad_check_pred": float(kp[use].abs().median() / kp_rad[use].abs().median().clamp(min=1e-12)),
            "deg_over_rad_check_gt": float(kg[use].abs().median() / kg_rad[use].abs().median().clamp(min=1e-12)),
            "median_abs_kap4_pred_over_gt_all_rows": float((kp.abs() / kg.abs().clamp(min=1e-12)).median()),
        })
    return out


def held_epoch_report(model, d, device) -> dict:
    """Per-epoch log (spec 3.3): kink on held-out clean views, logged STRAIGHT and RIGHT, plus a road-following sign proxy
    (sign of plan psi_8 equals sign of logged psi_8 on frames with |logged psi_8| >= 2 deg)."""
    was = model.head.training
    model.head.eval()
    res = {}
    base = (d["split"] == 1) & (d["cond"] == 0)
    ks = []
    gains_p, gains_y = [], []
    for nm, c in (("STRAIGHT", 1), ("RIGHT", 2)):
        rows = torch.nonzero(base & (d["u"][:, c] == 1)).flatten()
        if not len(rows):
            continue
        p = predict_cached(model, d, rows, device)
        gains_p.append(p)
        gains_y.append(d["y"][rows])
        s = kink_summary(p, min_frames=1)
        res[f"kink_{nm}"] = s.get("median_abs_k1_over_kap4")
        if s.get("median_abs_k1_over_kap4") is not None:
            ks.append(s["median_abs_k1_over_kap4"])
        y = d["y"][rows]
        m = y[:, 7, 2].abs() >= math.radians(2.0)
        if m.any():
            res[f"road_sign_{nm}"] = float((torch.sign(p[m, 7, 2]) == torch.sign(y[m, 7, 2])).float().mean())
    res["kink_median_straight_right"] = float(np.median(ks)) if ks else None
    signs = [v for k, v in res.items() if k.startswith("road_sign_")]
    res["road_sign_mean"] = float(np.mean(signs)) if signs else None
    res["curvature_gain"] = curvature_gain(torch.cat(gains_p), torch.cat(gains_y)) if gains_p else \
        {"median_abs_kap4_pred_over_gt": None, "n": 0}
    if was:
        model.head.train()
    return res


def log_curvature_gain(tag: str, kg: dict):
    """Held-out curvature gain log; kap4_pred and kap4_gt both printed in deg/m."""
    log(f"{tag} curvature gain: median(|kap4_pred| / |kap4_gt|) = {kg.get('median_abs_kap4_pred_over_gt')} over n = "
        f"{kg.get('n')} held-out clean rows with |kap4_gt| >= {KAPPA_GAIN_MIN} deg/m; median |kap4_pred| = "
        f"{kg.get('median_abs_kap4_pred_deg_per_m')} deg/m, median |kap4_gt| = {kg.get('median_abs_kap4_gt_deg_per_m')} deg/m"
        + (f"; unit check median |psi8_pred| = {kg['median_abs_psi8_pred_rad']:.5f} rad = {kg['median_abs_psi8_pred_deg']:.4f} deg,"
           f" median |psi8_gt| = {kg['median_abs_psi8_gt_rad']:.5f} rad = {kg['median_abs_psi8_gt_deg']:.4f} deg,"
           f" deg/rad {kg['deg_over_rad_check_pred']:.4f} / {kg['deg_over_rad_check_gt']:.4f}"
           if kg.get("median_abs_psi8_pred_rad") is not None else ""))


def training_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, mode: str | None = None) -> torch.Tensor:
    """Training labels of the cached rows: v6 unicycle-consistent targets (default), or the B2 v5 perturbed labels (V6_TARGET=v5)."""
    mode = TARGET_MODE if mode is None else mode
    return v5_target(y, dyaw, dlat) if mode == "v5" else unicycle_target(y, dyaw, dlat)


def train(model, d, device, epochs: int = EPOCHS, seed: int = 0):
    torch.manual_seed(seed)
    head = model.head
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    a, b = gather_to(d["a"], ids, device), gather_to(d["b"], ids, device)
    y = training_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)  # v6 3.4 labels (V6_TARGET=v5: B2 v5 labels)
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    consist_rows = ((cond == 0) & (u0[:, 1].cpu() == 1)).to(device)  # clean view of logged-STRAIGHT training frames
    clean_rows = (cond == 0).to(device)  # v6.4: L_curv rows
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD_HEAD)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    onehot = torch.eye(4, device=device)
    w_smooth = W_SMOOTH
    base_kink = base_sign = None
    hist = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    smooth_events = []
    for ep in range(epochs):
        check_budget(f"epoch {ep}")
        t_ep = time.time()
        head.train()
        model.trunk.eval()
        u_ep, modes = vx_jitter_v6(u0, frames.tolist(), ep + 1, seed)  # epoch numbering as B2 v5 (ep + 1)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "imit", "pair", "aux", "consist", "smooth", "curv")}
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            p = fwd(model, a[j], b[j], u_ep[j], device)
            l_imit = B1.loss_fn(p, y[j])
            jp_mask = is_pair[j]
            jp = j[jp_mask]
            if len(jp):
                po = pair_d[jp]
                p_o = fwd(model, a[po], b[po], u_ep[po], device)  # same frame -> same vx draw
                l_pair = weighted_pair_loss(pairwise_gain_rows(p[jp_mask], p_o, y[jp], y[po]), dlat_rows[jp])
            else:
                l_pair = torch.zeros((), device=device)
            l_aux = B2.kinematic_aux_loss(p, y[j])
            jcons = j[consist_rows[j]]
            if len(jcons):
                pp = {}
                for c in (0, 1, 2):
                    uc = u_ep[jcons].clone()
                    uc[:, :4] = onehot[c]
                    pp[c] = fwd(model, a[jcons], b[jcons], uc, device)
                l_cons = consistency_straight_loss_y8(pp)
            else:
                l_cons = torch.zeros((), device=device)
            l_smooth = smoothness_loss(p)
            l_curv = curvature_match_loss(p, y[j], clean_rows[j])  # v6.4, deg/m, clean rows only
            loss = (l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons + w_smooth * l_smooth
                    + W_CURV * l_curv)  # W_HINGE = 0
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("aux", l_aux), ("consist", l_cons),
                          ("smooth", l_smooth), ("curv", l_curv)):
                tot[nm] += float(v.detach()) * len(j)
        rep = held_epoch_report(model, d, device)
        if ep == 0:
            base_kink, base_sign = rep.get("kink_median_straight_right"), rep.get("road_sign_mean")
        elif (rep.get("kink_median_straight_right") is not None and rep["kink_median_straight_right"] < KINK_FLAT_MIN
              and rep.get("road_sign_mean") is not None and base_sign is not None and rep["road_sign_mean"] < base_sign):
            w_smooth = w_smooth / 2
            smooth_events.append({"epoch": ep + 1, "w_smooth_after": w_smooth, **rep})
            log(f"W_SMOOTH guard: kink {rep['kink_median_straight_right']:.3f} < {KINK_FLAT_MIN} and road sign fell -> "
                f"W_SMOOTH halved to {w_smooth}")
        h = {"epoch": ep + 1, **{f"train_{nm}": v / n for nm, v in tot.items()}, "w_smooth": w_smooth,
             "held_report": rep, "optimiser_steps": n_opt, "epoch_minutes": (time.time() - t_ep) / 60}
        hist.append(h)
        log(f"B2 v6.4 epoch {ep + 1}/{epochs}: " + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | held {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != 'curvature_gain'})}"
            + f" ({n} rows, {h['epoch_minutes']:.2f} min)")
        log_curvature_gain(f"B2 v6.4 epoch {ep + 1}/{epochs}", rep.get("curvature_gain", {}))
    info = {"train_rows": int(n), "clean_rows": int((cond == 0).sum()), "perturbed_rows": int((cond == 1).sum()),
            "consistency_rows_clean_logged_straight": int(consist_rows.sum()), "pair_rows": int(is_pair.sum()),
            "curvature_rows_clean": int(clean_rows.sum()),
            "vx_modes_rows_summed_over_epochs": vx_modes_total, "w_smooth_final": w_smooth,
            "w_smooth_halving_events": smooth_events, "micro": MICRO, "accum": ACCUM}
    log(f"B2 v6.4 rows: {info}")
    return hist, info


# ------------------------------------------------------------------------------------------------------ Stage 1 (CPU)
def module_devices(m: nn.Module) -> set:
    return {p.device for p in m.parameters()} | {b.device for b in m.buffers()}


def assert_same_device(where: str, model: nn.Module, *tensors, expect: str | None = None) -> str:
    """Explicit device assertion before every Stage 1 check: all parameters, buffers and tensor inputs share one device."""
    devs = module_devices(model)
    for t in tensors:
        if torch.is_tensor(t):
            devs.add(t.device)
    types = {dv.type for dv in devs}
    if len(devs) != 1:
        raise AssertionError(f"{where}: mixed devices {sorted(str(x) for x in devs)}")
    dev = next(iter(devs))
    if expect is not None and dev.type != expect:
        raise AssertionError(f"{where}: device {dev}, expected {expect}")
    assert len(types) == 1
    return str(dev)


def cpu_eval_model(model) -> B2.VisualB2Kinematic:
    """Stage 1 evaluation model: a fresh copy built from CPU state dicts (fp32), so it can never hold CUDA tensors."""
    head = B2.KinematicHead()
    head.load_state_dict({k: v.detach().cpu().float() for k, v in model.head.state_dict().items()}, strict=True)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict({k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()}, strict=True)
    m = B2.VisualB2Kinematic(trunk, head, mask_accel=True).cpu().float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    assert module_devices(m) == {torch.device("cpu")}
    return m


@torch.no_grad()
def predict_cached(model, d, ids, device="cpu", u_override: int | None = None, u_set: dict | None = None,
                   flip: bool = False, tokens: tuple | None = None, where: str = "predict"):
    assert_same_device(where, model, expect="cpu" if device == "cpu" else None)
    out = []
    for k in range(0, len(ids), 128):
        j = ids[k:k + 128]
        if tokens is None:
            a, b = d["a"][j].float().to(device), d["b"][j].float().to(device)
        else:
            a, b = tokens[0][k:k + 128].float().to(device), tokens[1][k:k + 128].float().to(device)
        u = d["u"][j].clone()
        if u_override is not None:
            u[:, :4] = 0
            u[:, u_override] = 1
        if u_set:
            for col, val in u_set.items():
                u[:, col] = float(val)
        if flip:
            a, b = b, a
            u = MT.mirror_status(u)
        u = u.to(device)
        assert_same_device(where, model, a, b, u)
        out.append(model.combine(a, b, u).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def _sgn(pp, p0, mags, lat: bool):
    r = (pp[:, 5, 1] - p0[:, 5, 1]) / (-mags) if lat else (pp[:, 5, 2] - p0[:, 5, 2]) / (-mags)
    return {"n": int(len(r)), "sign_correct_frac": float((r > 0).float().mean()), "median_R": float(r.median())}


def restoring_cached(model, d, device, frames: set, tokens_of: dict | None = None) -> dict:
    """Held-out near-straight frames: perturbed held rows vs the original row of the same frame (v5 sign definitions)."""
    base_rows = torch.nonzero((d["split"] == 1) & (d["cond"] == 0)).flatten()
    base = {int(d["frame"][i]): int(i) for i in base_rows.tolist() if int(d["frame"][i]) in frames}
    res = {}
    for nm in B2.SIDES:
        rows = []
        for r in torch.nonzero((d["split"] == 1) & (d["cond"] == 1)).flatten().tolist():
            if int(d["frame"][r]) not in base:
                continue
            dy, dl = float(d["dyaw"][r]), float(d["dlat"][r])
            if (nm == "yaw+" and dy > 0) or (nm == "yaw-" and dy < 0) or (nm == "lat+" and dl > 0) or (nm == "lat-" and dl < 0):
                rows.append(r)
        if not rows:
            continue
        rt = torch.tensor(rows)
        b0 = torch.tensor([base[int(d["frame"][r])] for r in rows])
        tk_p = tk_0 = None
        if tokens_of is not None:
            tk_p = (torch.stack([tokens_of[int(r)][0] for r in rows]), torch.stack([tokens_of[int(r)][1] for r in rows]))
            tk_0 = (torch.stack([tokens_of[int(r)][0] for r in b0.tolist()]), torch.stack([tokens_of[int(r)][1] for r in b0.tolist()]))
        p0 = predict_cached(model, d, b0, device, tokens=tk_0, where=f"restoring {nm} base")
        pp = predict_cached(model, d, rt, device, tokens=tk_p, where=f"restoring {nm} pert")
        mags = d["dlat"][rt] if nm.startswith("lat") else d["dyaw"][rt]
        res[nm] = _sgn(pp, p0, mags, nm.startswith("lat"))
    return res


@torch.no_grad()
def ood_tokens(feat: FrozenFeaturizer, loader, d, rows: list[int], name: str) -> dict:
    """Cached-row -> (a, b) tokens of the OOD-transformed zoomed view (transform after the zoom, as B2 v5 predict_views)."""
    out = {}
    for k in range(0, len(rows), 16):
        chunk = rows[k:k + 16]
        views = loader.batch([int(d["frame"][r]) for r in chunk], [[(float(d["dyaw"][r]), float(d["dlat"][r]))] for r in chunk])
        x01 = torch.from_numpy(np.stack([v[0] for v in views])).permute(0, 3, 1, 2).float() / 255.0
        x01 = B2.ood_transform(x01, name)
        st = [np.ascontiguousarray((x01[i].permute(1, 2, 0).numpy() * 255.0).astype(np.float32)) for i in range(len(chunk))]
        a, b = feat.tokens_np(st)
        for i, r in enumerate(chunk):
            out[int(r)] = (a[i], b[i])
    return out


def stage1(model, feat, loader, table, d) -> dict:
    """Full Stage 1 on CPU (B2 v5 checks and definitions, evaluation labels = logged / v5 labels) + kink sanity."""
    device = "cpu"
    m = cpu_eval_model(model)
    assert_same_device("stage1 start", m, expect="cpu")
    c: dict = {"device": "cpu", "eval_model": "fresh CPU fp32 copy built from CPU state dicts",
               "device_assertions": []}
    held_rows = [r for r in table.rows if r["held"]]
    subset = B2.stratified_stage1_subset(held_rows, STAGE1_FRAMES, STAGE1_NEAR, seed=0)
    subset_set = set(subset)
    orig = torch.nonzero((d["split"] == 1) & (d["cond"] == 0)).flatten()
    sub_rows = torch.tensor([int(i) for i in orig.tolist() if int(d["frame"][i]) in subset_set], dtype=torch.long)
    sub_fids = [int(d["frame"][i]) for i in sub_rows.tolist()]
    c.update({"held_frames_total": len(held_rows), "held_frames": len(subset), "stage1_subset_rows_found": int(len(sub_rows)),
              "completed_checks": []})
    secs: dict = {}
    c["eval_seconds"] = secs
    t_chk = time.time()
    p = predict_cached(m, d, sub_rows, device, where="held_ade")
    y = d["y"][sub_rows]
    c["held_ade_xy_m"] = float((p[..., :2] - y[..., :2]).norm(dim=-1).mean())
    mv = torch.tensor([T5.is_moving(table.rows[f]) for f in sub_fids])
    c["held_moving_frames"] = int(mv.sum())
    c["held_ade_moving_m"] = float((p[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean()) if mv.any() else None
    c["completed_checks"].append("held_ade")
    secs["held_ade"] = time.time() - t_chk
    t_chk = time.time()
    h = sub_rows[:200]
    pm = predict_cached(m, d, h, device, flip=True, where="oddness flip")
    p0 = predict_cached(m, d, h, device, where="oddness")
    c["oddness_fp32"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["oddness_frames"] = int(len(h))
    c["oddness_fp16_trunk_note"] = "Stage 1 runs on CPU in fp32; the fp16-trunk oddness is the CUDA path (exact by the mirror tie)"
    c["completed_checks"].append("oddness")
    secs["oddness"] = time.time() - t_chk
    rsub = T5.restoring_subset(table, subset, RESTORE_FRAMES, seed=0)
    rset = set(rsub)
    c["restoring_subset_fids"] = rsub
    c["restoring_subset_frames"] = len(rsub)
    t_chk = time.time()
    c["clean"] = restoring_cached(m, d, device, rset)
    c["completed_checks"].append("clean_restoring")
    secs["clean_restoring"] = time.time() - t_chk
    c["ood"] = {}
    need = [int(i) for i in torch.nonzero((d["split"] == 1) & ((d["cond"] == 0) | (d["cond"] == 1))).flatten().tolist()
            if int(d["frame"][i]) in rset]
    feat_cpu = FrozenFeaturizer(m.trunk, "cpu")
    for nm in B2.OOD_NAMES:
        t_chk = time.time()
        tk = ood_tokens(feat_cpu, loader, d, need, nm)
        c["ood"][nm] = restoring_cached(m, d, device, rset, tokens_of=tk)
        c["completed_checks"].append(f"ood_{nm}")
        secs[f"ood_{nm}"] = time.time() - t_chk
    t_chk = time.time()
    onset = [k for k, f in enumerate(sub_fids) if table.rows[f]["t"] < T5.ONSET_S]
    it = sub_rows[torch.tensor(onset, dtype=torch.long)] if onset else sub_rows[:0]
    ys = {nm: predict_cached(m, d, it, device, u_override=cc, where="command onset")[:, 7, 1]
          for nm, cc in (("L", 0), ("S", 1), ("R", 2))}
    ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"])
    c["command_onset"] = {"frames": len(onset), "order_pass_frac": float(ok.float().mean()) if len(onset) else None,
                          "spread_abs_mean_left_minus_right_m": float((ys["L"] - ys["R"]).mean().abs()) if len(onset) else None,
                          "right_minus_straight_y4_spread_m": float((ys["R"] - ys["S"]).median()) if len(onset) else None,
                          "right_minus_straight_y4_mean_m": float((ys["R"] - ys["S"]).mean()) if len(onset) else None,
                          "report_only": True}
    c["completed_checks"].append("command_onset_report_only")
    secs["command_onset_report_only"] = time.time() - t_chk
    c["kinematic_y_vs_heading_max_abs_m"] = float((p[..., 1] - T5.kinematic_implied_y(p)).abs().max())
    # speed checks (v5) on the moving frames of the subset
    t_chk = time.time()
    mvr = sub_rows[mv]
    sc: dict = {"frames": int(len(mvr)), "rule": f"moving held-out subset frames: vx >= {T5.MOVE_VX_MIN} and x4_gt >= {T5.MOVE_X4_MIN}"}
    if len(mvr):
        p_nat = predict_cached(m, d, mvr, device, where="speed native")
        p_zero = predict_cached(m, d, mvr, device, u_set={4: 0.0, 6: 0.0, 7: 0.0}, where="speed zero")
        p_brake = predict_cached(m, d, mvr, device, u_set={6: -2.0}, where="speed brake")
        p_ax0 = predict_cached(m, d, mvr, device, u_set={6: 0.0}, where="speed ax0")
        z = float(p_zero[:, 7, 0].median())
        sc["zero_speed_escape"] = {"median_x4_m": z, "limit_m": T5.ZERO_ESCAPE_MIN_X4, "pass": z >= T5.ZERO_ESCAPE_MIN_X4,
                                  "override": "vx = 0, ax = ay = 0"}
        dn = float((p_brake - p_nat).abs().max())
        d0 = float((p_brake - p_ax0).abs().max())
        sc["braking_immunity"] = {"max_abs_diff_vs_native_m": dn, "max_abs_diff_vs_ax0_m": d0, "pass": dn == 0.0 and d0 == 0.0,
                                 "override": "ax = -2 (ay native / ay 0)"}
        vx = d["u"][mvr][:, 4]
        arc2 = B2.plan_step_lengths(p_nat)[:, :4].sum(1)
        sc["cruise"] = {"median_x4_over_4vx": float((p_nat[:, 7, 0] / (4 * vx)).median()),
                        "median_arc2s_over_2vx": float((arc2 / (2 * vx)).median()),
                        "median_x4_m": float(p_nat[:, 7, 0].median()), "median_vx": float(vx.median()), "report_only": True}
    else:
        sc.update({"zero_speed_escape": {"pass": False}, "braking_immunity": {"pass": False}})
    c["speed_checks"] = sc
    c["completed_checks"].append("speed_checks")
    secs["speed_checks"] = time.time() - t_chk
    # kink sanity on the 25-frame restoring subset, clean views, logged STRAIGHT and RIGHT
    t_chk = time.time()
    rr = torch.tensor([int(i) for i in orig.tolist() if int(d["frame"][i]) in rset], dtype=torch.long)
    kink = {}
    for nm, cc in (("STRAIGHT", 1), ("RIGHT", 2)):
        sel = rr[d["u"][rr][:, cc] == 1] if len(rr) else rr
        kink[nm] = kink_summary(predict_cached(m, d, sel, device, where=f"kink {nm}")) if len(sel) else \
            {"frames": 0, "usable_frames": 0, "report_only": True, "pass": None}
    c["kink_sanity"] = kink
    c["completed_checks"].append("kink_sanity")
    secs["kink_sanity"] = time.time() - t_chk
    c["device_assertions"].append("all Stage 1 predictions asserted: model parameters / buffers and inputs on cpu")
    return c


def stage1_verdict_v6(c: dict) -> dict:
    """B2 v5 Stage 1 verdict (T5.stage1_verdict_v5) plus oddness fp32 == 0.0 and the kink sanity (<= 2.5 where >= 5 usable
    frames; report-only otherwise)."""
    v = T5.stage1_verdict_v5(c)
    crit = dict(v["criteria"])
    crit["1b_oddness_fp32_eq_0"] = c.get("oddness_fp32") == 0.0
    ks = c.get("kink_sanity") or {}
    for nm in ("STRAIGHT", "RIGHT"):
        blk = ks.get(nm) or {}
        if blk.get("pass") is not None:
            crit[f"8_kink_sanity_{nm}_median_le_2.5"] = bool(blk["pass"])
    return {**v, "verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit,
            "kink_sanity_report_only": {nm: (ks.get(nm) or {}).get("report_only") for nm in ("STRAIGHT", "RIGHT")}}


def save_checkpoint(path, model, src_info, data_meta, train_meta, src_trunk: dict | None = None):
    """v6.4: trunk_state_dict is the SOURCE head_B2v6_3.pt trunk, copied verbatim (same dtype / values; the trunk is frozen, and on
    CUDA the featurizer runs it in fp16, so the model's own trunk tensors are not the ones to save)."""
    trunk_sd = src_trunk if src_trunk is not None else model.trunk.state_dict()
    ck = {"format": HEAD_FORMAT_V6, "arm": ARM_V6, "symmetric": True, "input_zoom": ZOOM, "mask_accel": True,
          "head_type": "kinematic_unicycle",
          "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
          "trunk_state_dict": {k: v.detach().cpu().clone() for k, v in trunk_sd.items()},
          "trunk": {**{k: v for k, v in (src_info.get("trunk") or {}).items()}, "frozen": True,
                    "source": "trunk_state_dict of head_B2v6_3.pt (v6.3-adapted DINOv2 trunk), frozen, saved verbatim"},
          "source_head": {"name": "head_B2v6_3.pt", "sha256": src_info["sha256"]},
          "head_init": {"init": "fresh_random", "seed": HEAD_INIT_SEED,
                        "note": "MLP head randomly initialised; not warm-started from head_B2v6_2.pt / head_B2v6_3.pt"},
          "perturbations": [[dy, dl] for dy, dl in PERTURB], "data": data_meta, "train": train_meta}
    if ABLATION:
        ck.update({"ablation": ABLATION_NAME, "train_target": TRAIN_TARGET, "epochs": int(train_meta.get("epochs", EPOCHS))})
    torch.save(ck, path)
    return sha256_file(path)


# ------------------------------------------------------------------------------------------------------ main
def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    (WORK / "log.txt").write_text("")
    rc = 0
    results: dict = {"device": device, "torch": torch.__version__, "kernel": KERNEL_NAME, "format": HEAD_FORMAT_V6,
                     "arm": ARM_V6, "input_zoom": ZOOM, "mask_accel": True,
                     "loss_weights": {"pair": W_PAIR, "pair_dlat": W_PAIR_DLAT, "pair_dyaw": W_PAIR_DYAW, "aux": W_AUX,
                                   "consist": W_CONSIST, "hinge": W_HINGE, "smooth": W_SMOOTH, "curv": W_CURV},
                     "consistency": "y8_endpoint_v5_form", "held_perturbation_pool": [[dy, dl] for dy, dl in HELD_PERTURB],
                     "consist_margins": {"y_m": CONSIST_MARGIN_Y, "psi_deg": 2.0}, "sigma_j_deg": 1.0,
                     "vx_jitter": {"zero_p": VX_ZERO_P, "jitter_p": VX_JITTER_P, "keep_p": VX_KEEP_P,
                                   "uniform": [VX_JITTER_LO, VX_JITTER_HI]},
                     "perturbation_pool": [[dy, dl] for dy, dl in PERTURB], "epochs": EPOCHS, "appearance_aug": "none",
                     "variant": "v6.4", "trunk_training": {"frozen": True, "source": "head_B2v6_3.pt trunk_state_dict",
                                                          "lr_head": LR_HEAD, "wd_head": WD_HEAD},
                     "head_init": {"init": "fresh_random", "seed": HEAD_INIT_SEED},
                     "curvature_loss": {"form": "mean(|kap4_pred - kap4_gt|) on clean rows", "units": "deg/m",
                                        "kap4": "rad2deg(psi_8) / arc length; psi_8 in radians for plans and labels"},
                     "curvature_gain_min_abs_kap4_gt_deg_per_m": KAPPA_GAIN_MIN,
                     "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); no Range / Mars data"}
    try:
        assert abs(T5.ZOOM - ZOOM) < 1e-12
        src, src_info = load_source_head()
        results["source_head"] = src_info
        log("source head", json.dumps({k: v for k, v in src_info.items() if k != "trunk"}))
        held_logs = [lg for lg in T5.LOGS if B1.is_held_out(lg)]
        train_logs = [lg for lg in T5.LOGS if not B1.is_held_out(lg)]
        results["split"] = {"train_logs": train_logs, "held_logs": held_logs}
        logs = T5.load_fake() if FAKE else T5.stream_metadata()
        samples_by_log, tmap = {}, {}
        for lg in T5.LOGS:
            if lg in logs:
                samples_by_log[lg] = B1.build_samples(logs[lg], lg)
                tmap.update(T5.onset_times(logs[lg]))
        del logs
        gc.collect()
        store: dict = {}
        for i in T5.SHARDS:
            info = T5.fake_shard(i, samples_by_log, store) if FAKE else T5.prepare_shard(i, None, samples_by_log, store)
            log(f"shard {i}: {info}")
        table = T5.FrameTable().build(samples_by_log, store, tmap, np.random.default_rng(0))
        train_fids, mf = T5.moving_filter(table)
        results["moving_filter"] = mf
        log("moving filter", json.dumps(mf))
        keep = set(train_fids)
        rows = [r for r in table.rows if r["held"] or r["fid"] in keep]
        if not rows:
            raise RuntimeError("no frames")
        results["prep_minutes"] = wall_min()
        model, loaded = make_model(src, device)
        src_trunk = {k: v.detach().cpu().clone() for k, v in src["trunk_state_dict"].items()}
        results["head_init"] = head_init_report(model, src)
        results["head_tensors"] = loaded
        head_init_sd = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
        log("head init", json.dumps(results["head_init"]))
        feat = FrozenFeaturizer(model.trunk, device)
        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = Cache(cap)
        log(f"feature cache: capacity {cap} rows = {cap * TOKEN_ROW_BYTES / 1e9:.2f} GB fp16 tokens; frames {len(rows)}")
        t_feat = time.time()
        cache_frames(feat, loader, rows, cache, np.random.default_rng(0))
        results["feature_cache_minutes"] = (time.time() - t_feat) / 60
        d = cache.tensors()
        results["cache"] = {"rows": len(cache), "frames": len(rows), "gib_fp16": (d["a"].numel() + d["b"].numel()) * 2 / 2**30,
                            "minutes": results["feature_cache_minutes"], "peak_rss_gib": rss_gib()}
        log("feature cache done", json.dumps(results["cache"]))
        del cache
        gc.collect()
        m0 = cpu_eval_model(model)
        results["held_curvature_gain_initial"] = held_epoch_report(m0, d, "cpu").get("curvature_gain")
        log_curvature_gain("B2 v6.4 initial (fresh random head)", results["held_curvature_gain_initial"] or {})
        del m0
        results["label_check"] = label_check(d)
        log("label check", json.dumps(results["label_check"]))
        t = time.time()
        hist, info = train(model, d, device, EPOCHS)
        final_trunk = {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()}
        results["trunk_check"] = {
            "saved_trunk_source": "head_B2v6_3.pt trunk_state_dict verbatim",
            "model_trunk_changed_tensors_vs_source": sum(
                1 for k in src_trunk if final_trunk[k].dtype != src_trunk[k].dtype
                or not torch.equal(final_trunk[k].float(), src_trunk[k].float()))}
        results["head_change"] = {"head_tensors_changed_vs_fresh_init": sum(
            1 for k, v in model.head.state_dict().items() if not torch.equal(v.detach().cpu(), head_init_sd[k]))}
        log("trunk check", json.dumps(results["trunk_check"]), "head change", json.dumps(results["head_change"]))
        results["held_curvature_gain_by_epoch"] = [
            {"epoch": h["epoch"], **(h["held_report"].get("curvature_gain") or {})} for h in hist]
        results["history"], results["train"] = hist, info
        results["train_minutes"] = (time.time() - t) / 60
        train_meta = {**info, "epochs": EPOCHS, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "moving_filter": mf, "vx_jitter": results["vx_jitter"], "loss_weights": results["loss_weights"],
                      "consist_margins": results["consist_margins"], "sigma_j_deg": 1.0,
                      "target": TRAIN_TARGET if ABLATION else "unicycle_consistent_v6", "appearance_aug": "none",
                      "label_check": results["label_check"], "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}
        data_meta = {"shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
                     "frames_total": len(table.rows), "cached_frames": len(rows)}
        sha = save_checkpoint(WORK / HEAD_NAME, model, src_info, data_meta, train_meta, src_trunk)
        saved = torch.load(WORK / HEAD_NAME, map_location="cpu", weights_only=True)["trunk_state_dict"]
        results["trunk_check"]["saved_trunk_bit_identical_to_source"] = (
            set(saved) == set(src_trunk) and all(saved[k].dtype == src_trunk[k].dtype and torch.equal(saved[k], src_trunk[k])
                                                 for k in src_trunk))
        log("saved trunk_state_dict bit-identical to head_B2v6_3.pt:",
            results["trunk_check"]["saved_trunk_bit_identical_to_source"])
        results["head_sha256"] = sha
        log(HEAD_NAME, "sha256", sha)
        (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
        if ABLATION:
            results.update({"variant": "v6.4", "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET,
                            "target_mode": TARGET_MODE, "head": HEAD_NAME})
        if os.environ.get("V6_SKIP_STAGE1") == "1" and ABLATION:
            results["stage1"] = {}
            results["stage1_skipped"] = True
            results["stage1_verdict"] = "STAGE1_SKIPPED"
            (WORK / VERDICT_NAME).write_text(json.dumps(
                {"verdict": "STAGE1_SKIPPED", "stage1_skipped": True, "criteria": {}, "checks": {},
                 "note": "Stage 1 skipped in the training kernel (V6_SKIP_STAGE1=1); " + HEAD_NAME + " is saved. "
                          "Next: Stage 2 probe_grid PROBE_MEM_MODE=zero + Kink Guard.",
                 "head": HEAD_NAME, "head_sha256": sha, "format": HEAD_FORMAT_V6, "arm": ARM_V6, "ablation": ABLATION_NAME,
                 "train_target": TRAIN_TARGET, "epochs": EPOCHS, "input_zoom": ZOOM, "mask_accel": True,
                 "moving_filter": mf,
                 "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v6 as the visual_b2-v5 path); Stage 2 = "
                                 "probe_grid PROBE_MEM_MODE=zero + Kink Guard"}, indent=1, default=float))
            log("B2 v6.4 STAGE 1 SKIPPED; wrote", VERDICT_NAME)
        elif os.environ.get("V6_SKIP_STAGE1") != "1":
            t = time.time()
            model.cpu()
            c: dict = {}
            timed_out = False
            try:
                c = T5.run_stage1_guarded(lambda: stage1(model, feat, loader, table, d), EVAL_CAP_S)
            except T5.Stage1Timeout as e:
                timed_out = True
                log("Stage 1 timeout:", e)
            results["stage1"] = c
            results["stage1_minutes"] = (time.time() - t) / 60
            if timed_out:
                v = {"verdict": "STAGE1_TIMEOUT", "criteria": {}, "completed_checks": list(c.get("completed_checks", [])),
                     "note": f"Stage 1 exceeded {EVAL_CAP_S:.0f} s; partial checks kept; {HEAD_NAME} is saved."}
            else:
                v = stage1_verdict_v6(c)
            results["stage1_verdict"] = v["verdict"]
            (WORK / "verdict_B2v6.json").write_text(json.dumps({"verdict": v["verdict"], **v, "checks": c, "head": HEAD_NAME,
                                                                "head_sha256": sha, "format": HEAD_FORMAT_V6, "arm": ARM_V6,
                                                                "input_zoom": ZOOM, "mask_accel": True,
                                                                "moving_filter": mf,
                                                                "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v6 as "
                                                                                "the visual_b2-v5 path); Stage 2 = probe_grid "
                                                                                "PROBE_MEM_MODE=zero + Kink Guard"},
                                                               indent=1, default=float))
            log("B2 v6 STAGE 1 VERDICT:", v["verdict"], json.dumps(v.get("criteria")))
        results["status"] = "complete"
    except Abort as e:
        rc = 3
        results["status"] = f"ABORTED: {e}"
        log(results["status"])
    except Exception as e:  # noqa: BLE001
        rc = 1
        results["status"] = f"ERROR: {type(e).__name__}: {e}"
        results["traceback"] = traceback.format_exc()
        log(results["status"])
        print(results["traceback"], flush=True)
    results["wall_minutes"] = wall_min()
    results["peak_rss_gib"] = rss_gib()
    (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (WORK / "rc").write_text(f"{rc}\n")
    log("done rc", rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
