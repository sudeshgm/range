"""Visual-Only B2 v6.9 training kernel (Idea Creator range_iter/r15b_visual_b2_v6_9_20261227.md, 27 Dec 2026):
mixed-zoom pair-only dyaw. Clean imitation rows at native Z=1.00; v6.6 dyaw rows and their clean partners at Z=1.30,
supervised only by L_pair. No multi-camera fill. W_CURV 0. Head-only, frozen v6.3 trunk.

Standalone copy of kernel_v68/train_v68.py with these changes:
  1  format visual_b2-v6, arm B2v6, ablation B2v6.9, variant v6.9, input_zoom 1.00, mask_accel True;
     outputs head_B2v6_9.pt (final epoch = the ONLY candidate), head_B2v6_9_epNN.pt (diagnostics only) and verdict_B2v6_9.json
  2  warm start head_B2v6_6.pt (sha256 8ae0c9c4...87132f, dataset hiddenslave/b2v66-head-private)
  3  trunk frozen 100 % for the whole run
  4  zoom is an explicit argument of zoom_np_at / perturb_stack_at / render_rows / row_tokens. T5.ZOOM stays 1.00 and is
     never switched per row. Clean rows render at 1.00. Each dyaw row and its clean partner render at 1.30 with the existing
     single-camera warp. The same appearance augmentation and vx jitter draw (per frame and epoch) apply to both.
  5  data: v6.6 rows, the v6.3 view table with every pure-dlat row dropped: 4846 clean + 4813 dyaw (+-5, +-10 deg), 0 dlat,
     shuffled together.
  6  clean rows at Z 1.00: L_imit + W_AUX L_aux + W_CONSIST L_consist + W_SMOOTH L_smooth, W_CURV 0.
     dyaw pairs at Z 1.30: only L_pair, W_PAIR 1.0. No imit/aux/consist/smooth/curv on Z 1.30 views.
     L_imit, L_aux and L_smooth are averaged over the clean rows of the micro-batch only, and are 0 if none are present.
  7  AdamW lr_head 5e-5, wd 0.01, cosine over 4 epochs, grad clip 1.0, MICRO 16 x ACCUM 4, seed 69.
  8  prep-time: the four dyaw entries of T5.border_smear_check(1.30) must be 0 % at +-5 deg and <= 4 % at +-10 deg,
     and 0 perturbed rows are rendered at Z 1.00.
Knobs (tests only): V69_EPOCHS (4), V69_STOP_AFTER_EPOCH, V69_RESUME, V69_RESUME_CKPT, V69_WARM_START_HEAD, B2_TRUNK,
V69_OUT or V6_OUT, V6_TMP, V6_FAKE=1, V6_MICRO (16), V6_ACCUM (4), V6_HARD_CAP_MIN, V6_SKIP_STAGE1 (default 1).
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

OUT = Path(os.environ.get("V69_OUT", os.environ.get("V6_OUT", "/kaggle/working")))
TMP = Path(os.environ.get("V6_TMP", "/tmp/b2_tmp"))
# B2 v5 data prep reads B2_OUT / B2_TMP / B2_FAKE at import: point it at the v6 paths
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():  # running the source file: make the job modules importable
    _here = Path(__file__).resolve().parent
    if _here.name in ("kernel_v62", "kernel_v63", "kernel_v7", "kernel_v65", "kernel_v66", "kernel_v69"):  # standalone v6.2 / v6.3 / v7 source lives one level below kaggle_b2_v6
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
ZOOM = 1.00  # v6.9: native stitch (no centred crop), as deployed by v6.7
T5.ZOOM = ZOOM  # the shared B2 v5 loader / perturb_stack / zoom_np read this module global at call time (file unchanged)

# ------------------------------------------------------------------------------------------------------ v6.5: horizon-clamped dlat warp
HORIZON_FEATHER_PX = 8.0  # total width of the linear feather centred on the horizon (half-width 4 px), quarter-scale rows
HORIZON_HALF_FEATHER_PX = HORIZON_FEATHER_PX / 2.0


def rig_horizon_row(cam: str, scale: float = 0.25) -> float:
    """Row (quarter-scale 480x270 pixel coordinates, pixel centres at integers) where a camera ray parallel to the ground plane
    hits the image: n_c . K^-1 [cx, v, 1] = 0, n_c = R_cam_to_ego^T (0, 0, 1). Fixed by the rig only (scene independent);
    the horizon is horizontal because the rig has no roll."""
    r, _c = B1.cam_to_ego(cam)
    n_c = r.T @ np.array([0.0, 0.0, 1.0])
    k = B1.K_FULL.copy() * np.array([[scale], [scale], [1.0]])
    m = np.linalg.inv(k).T @ n_c
    return float(-(m[0] * k[0, 2] + m[2]) / m[1])


RIG_HORIZON_QUARTER = {cam: rig_horizon_row(cam) for cam in B1.CAMS}
# mirror symmetry: the horizontal flip of the stitch swaps L0 and R0, so both side cameras use ONE horizon, the mean of the two
# rig horizons (the rig pitches differ: L0 0.84 deg, R0 0.41 deg down)
_SIDE_HORIZON = 0.5 * (RIG_HORIZON_QUARTER["CAM_L0"] + RIG_HORIZON_QUARTER["CAM_R0"])
HORIZON_QUARTER = {"CAM_L0": _SIDE_HORIZON, "CAM_F0": RIG_HORIZON_QUARTER["CAM_F0"], "CAM_R0": _SIDE_HORIZON}


def horizon_alpha(cam: str, height: int = 270) -> np.ndarray:
    """(height, 1, 1) float32 blend weight per row: 0 (clean) above y_h - half, 1 (warped) below y_h + half, linear between."""
    rows = np.arange(height, dtype=np.float64)
    a = (rows - (HORIZON_QUARTER[cam] - HORIZON_HALF_FEATHER_PX)) / HORIZON_FEATHER_PX
    return np.clip(a, 0.0, 1.0).astype(np.float32)[:, None, None]


_HORIZON_ALPHA = {cam: horizon_alpha(cam) for cam in B1.CAMS}
# the unchanged v5 / v7.1 renderer (dyaw warps and clean views); kept on T5 so a re-import never captures the patched one
if not hasattr(T5, "_perturb_stack_unclamped"):
    T5._perturb_stack_unclamped = T5.perturb_stack
_PERTURB_STACK_V71 = T5._perturb_stack_unclamped


def perturb_stack_v65(stack: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """T5.perturb_stack with the horizon clamp on PURE dlat views (dlat != 0, dyaw == 0). Everything else is delegated unchanged.
    Same per-camera warp, ltfv7 crop and centred zoom as T5.perturb_stack; the clamp is a per-row convex blend of the clean and
    the warped quarter-scale image, so it commutes with the horizontal mirror (rows are untouched by a left-right flip)."""
    if not dlat or dyaw:
        return _PERTURB_STACK_V71(stack, dyaw, dlat)
    import cv2

    outs = []
    for k, cam in enumerate(B1.CAMS):
        clean = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        warped = cv2.warpPerspective(clean, B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        a = _HORIZON_ALPHA[cam]
        img = (1.0 - a) * clean.astype(np.float32) + a * warped.astype(np.float32)
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    st = np.ascontiguousarray(np.concatenate(outs, 1))
    return T5.zoom_np(st)


# v6.6: no pure-dlat row is ever rendered (dropped below), so the v5 / v6.3 renderer stays in place unchanged.
HEAD_FORMAT_V6, ARM_V6 = "visual_b2-v6", "B2v6"  # adapter requires arm B2v6 for format visual_b2-v6
HEAD_FORMAT_V7, ARM_V7 = HEAD_FORMAT_V6, ARM_V6  # names kept from the v7.2 source
TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
HEAD_INIT_SEED = 69  # v6.9: training seed (warm start from head_B2v6_6.pt, no fresh head)
TRAIN_SEED = 69
SOURCE_SHA256 = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"  # head_B2v6_6.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
SOURCE_ZOOM = 1.30  # head_B2v6_6.pt was trained and saved at the centred zoom 1.30
# v6.6: the v6.3 sampling pool (dyaw +-5/+-10 deg + dlat +-1/+-2 m) so the view table and its rng draws are exactly v6.3's;
# every pure-dlat row is then dropped by drop_pure_dlat_rows().
PERTURB = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, dl) for dl in (-2.0, -1.0, 1.0, 2.0)]  # v6.3 set
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
W_PAIR_DLAT, W_PAIR_DYAW = 1.0, 1.0  # v6.3 balanced L_pair row weights
HELD_PERTURB = list(PERTURB)  # v7: held-out views use the same 8-perturbation grid
N_PERT = 2
W_PAIR, W_AUX, W_CONSIST, W_HINGE, W_SMOOTH = 1.0, 0.5, 1.0, 0.0, 0.05  # v6.9 r15b: W_PAIR 1.0 on Z 1.30 dyaw pairs only
W_CURV = 0.0  # v6.9 r15b: L_curv removed
PAIR_ZOOM = 1.30  # v6.9 r15b: dyaw row and its clean partner are rendered at Z 1.30 for L_pair only
CONSIST_MARGIN_Y, CONSIST_MARGIN_PSI = 0.25, math.radians(2.0)  # v6.2: y_8 endpoint margin 0.25 m
SIGMA_J = math.radians(1.0)
VX_ZERO_P, VX_JITTER_P, VX_KEEP_P = 0.05, 0.35, 0.60  # v6 3.1 (v5: 0.15 / 0.35 / 0.50)
VX_JITTER_LO, VX_JITTER_HI = T5.VX_JITTER_LO, T5.VX_JITTER_HI
EPOCHS = int(os.environ.get("V6_EPOCHS", 20))
MICRO, ACCUM = int(os.environ.get("V6_MICRO", 16)), int(os.environ.get("V6_ACCUM", 4))
LR_HEAD, WD_HEAD = 5e-5, 0.01  # v6.9: lr_head 5e-5
LR_HEAD_B, WD_HEAD_B = 1e-4, 0.01  # v6.5 Stage B: lr_head 1e-4
LR_TRUNK, WD_TRUNK = 1e-5, 0.05  # v6.5 Stage B: unfrozen trunk blocks 8-11 + norm, lr_trunk 1e-5  # v6.3: unfrozen trunk blocks 8-11 + norm (B2 v5 trunk optimiser settings)
UNFREEZE_K = 0  # v6.6: trunk frozen 100 % (0 trunk tensors trainable)
KAPPA_GAIN_MIN = 0.10  # deg/m: held-out rows with |kap4_gt| below this are left out of the curvature-gain median
GAIN_MIN_ARC_M, GAIN_MIN_VX = 6.0, 1.5  # v7: held-out curvature gain uses moving frames only (arc_gt >= 6 m, vx >= 1.5 m/s)
APPEARANCE_AUG = "B2 v5 sample_aug / apply_aug, one A per (seed, epoch, frame), shared by clean + perturbed views + both mirrors"
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", 330))
EVAL_CAP_S = float(os.environ.get("V6_EVAL_CAP_S", 420.0))  # v5 Stage 1 cap
TOKEN_ROW_BYTES = 2 * 324 * 384 * 2
RESTORE_FRAMES = 25
STAGE1_FRAMES, STAGE1_NEAR = T5.STAGE1_FRAMES, T5.STAGE1_NEAR
KINK_KAPPA_MIN = 0.05  # deg/m
KINK_STAGE1_MAX = 2.5
KINK_FLAT_MIN = 0.5  # W_SMOOTH guard (spec 3.3)
HEAD_NAME = "head_B2v6_9.pt"
EPOCH_HEAD_PREFIX = "head_B2v6_9_ep"
CKPT_LATEST = "ckpt_v69_latest.pt"
CKPT_PREFIX = "ckpt_v69_epoch"
TRAIN_CKPT_FORMAT = "b2v69_train_ckpt"
# B2 v6.2: the B2 v6.1 settings are the defaults of this standalone file (an explicit environment value still wins)
for _k, _v in (("V6_VARIANT", "v6.1"), ("V6_TARGET", "v5"), ("V6_SKIP_STAGE1", "1")):
    os.environ.setdefault(_k, _v)
EPOCHS = int(os.environ.get("V69_EPOCHS", 4))  # v6.9: 4 epochs
STAGE_A_EPOCHS = EPOCHS  # v6.6: the whole run is the frozen-trunk (head-only) stage
STOP_AFTER_EPOCH = int(os.environ.get("V69_STOP_AFTER_EPOCH", 0))  # tests: stop cleanly after this epoch (0 = off)
TARGET_MODE = os.environ.get("V6_TARGET", "v6")  # v6.1 knob: "v5" = B2 v5 perturbed labels
if TARGET_MODE not in ("v6", "v5"):
    raise ValueError(f"V6_TARGET {TARGET_MODE!r}, expected v6 or v5")
VARIANT = os.environ.get("V6_VARIANT", "v6")  # v6.1 knob: "v6.1" = ablation output names / metadata
if VARIANT not in ("v6", "v6.1"):
    raise ValueError(f"V6_VARIANT {VARIANT!r}, expected v6 or v6.1")
ABLATION = VARIANT == "v6.1"
VERDICT_NAME = "verdict_B2v6_9.json"
KERNEL_NAME = "b2-visual-v6-9"
ABLATION_NAME = "B2v6.9"
TRAIN_TARGET = "v5_perturbed_labels_v69" if TARGET_MODE == "v5" else "unicycle_consistent_v6_v69"
if not 0 <= STAGE_A_EPOCHS <= EPOCHS:
    raise ValueError(f"V69_STAGE_A_EPOCHS {STAGE_A_EPOCHS} must be within 0..{EPOCHS}")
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


# ------------------------------------------------------------------------------------------------------ fresh init (v7)
def find_trunk_file() -> tuple[Path, str]:
    """Fresh pretrained DINOv2 ViT-S/14 weights: B2_TRUNK, else downloaded from the pinned HF revision (B1.download_trunk).
    Returns (path, sha256); the sha256 must equal the pinned TRUNK_SHA256."""
    trunk_file = TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if os.environ.get("B2_TRUNK"):
        trunk_file = Path(os.environ["B2_TRUNK"])
    else:
        trunk_file.parent.mkdir(parents=True, exist_ok=True)
        trunk_file = Path(B1.download_trunk(trunk_file))
    sha = sha256_file(trunk_file)
    if sha != TRUNK_SHA256:
        raise RuntimeError(f"{trunk_file}: trunk sha256 {sha} != pinned {TRUNK_SHA256}")
    return trunk_file, sha


def find_source_head() -> tuple[Path, list[str]]:
    """Locate head_B2v6_6.pt: V69_WARM_START_HEAD, the Kaggle dataset hiddenslave/b2v66-head-private, any /kaggle/input copy,
    the box copy. Returns (path, candidates tried); the sha256 is verified by load_source_head."""
    tried: list[str] = []
    cands: list[Path] = []
    if os.environ.get("V69_WARM_START_HEAD"):
        cands.append(Path(os.environ["V69_WARM_START_HEAD"]))
    cands += [Path("/kaggle/input/b2v66-head-private/head_B2v6_6.pt"),
              Path("/kaggle/input/datasets/hiddenslave/b2v66-head-private/head_B2v6_6.pt")]
    if Path("/kaggle/input").is_dir():
        cands += [Path(q) for q in sorted(glob.glob("/kaggle/input/**/head_B2v6_6.pt", recursive=True))]
    cands.append(SOURCE_LOCAL)
    for c in cands:
        tried.append(str(c))
        if c.is_file():
            return c, tried
    raise FileNotFoundError(f"head_B2v6_6.pt not found; tried {tried}. Attach dataset hiddenslave/b2v66-head-private or set "
                            "V69_WARM_START_HEAD.")


def load_source_head() -> tuple[dict, dict]:
    pth, tried = find_source_head()
    sha = sha256_file(pth)
    if sha != SOURCE_SHA256:
        raise RuntimeError(f"{pth}: sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(pth, map_location="cpu", weights_only=True)
    if ck.get("format") != HEAD_FORMAT_V6 or ck.get("arm") != ARM_V6 or ck.get("ablation") != "B2v6.6":
        raise RuntimeError(f"{pth}: format {ck.get('format')} arm {ck.get('arm')} ablation {ck.get('ablation')}, "
                           "expected visual_b2-v6 / B2v6 / B2v6.6")
    if abs(float(ck.get("input_zoom", -1)) - SOURCE_ZOOM) > 1e-9 or ck.get("mask_accel") is not True:
        raise RuntimeError(f"{pth}: input_zoom {ck.get('input_zoom')} mask_accel {ck.get('mask_accel')}, expected 1.30 / True")
    if ck.get("symmetric") is not True:
        raise RuntimeError(f"{pth}: symmetric {ck.get('symmetric')!r}, B2 is always mirror-tied")
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    info = {"name": "head_B2v6_6.pt", "path": str(pth), "sha256": sha, "candidates_tried": tried,
            "trunk_tensors": len(ck["trunk_state_dict"]), "head_tensors": len(ck["state_dict"]), "trunk": ck.get("trunk", {})}
    return ck, info


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED):
    """v6.9 warm start from head_B2v6_6.pt: trunk = its trunk_state_dict (174 tensors), frozen 100 %;
    head = its head state_dict (46 tensors)."""
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    trunk.requires_grad_(False)
    trunk.eval()
    head = B2.KinematicHead()
    head.load_state_dict(src["state_dict"], strict=True)
    model = B2.VisualB2Kinematic(trunk, head, mask_accel=True).to(device)
    chk = frozen_report(model)
    assert chk["exact"], chk
    return model, len(src["state_dict"])


def unfrozen_report(model) -> dict:
    """Names of trainable / frozen trunk parameters and whether the trainable set is exactly blocks 8-11 + final norm."""
    n = len(model.trunk.vit.blocks)
    want = {nm for nm, _ in model.trunk.named_parameters()
            if nm.startswith("vit.norm.") or any(nm.startswith(f"vit.blocks.{i}.") for i in range(n - UNFREEZE_K, n))}
    got = {nm for nm, p in model.trunk.named_parameters() if p.requires_grad}
    frozen_bad = [nm for nm, p in model.trunk.named_parameters() if not p.requires_grad and nm in want]
    return {"trunk_blocks": n, "unfrozen_trunk_tensors": len(got),
            "unfrozen_trunk_params": int(sum(p.numel() for p in model.trunk.parameters() if p.requires_grad)),
            "frozen_trunk_tensors": sum(1 for p in model.trunk.parameters() if not p.requires_grad),
            "unfrozen_blocks": sorted({int(nm.split(".")[2]) for nm in got if nm.startswith("vit.blocks.")}),
            "norm_unfrozen": any(nm.startswith("vit.norm.") for nm in got),
            "head_params": int(sum(p.numel() for p in model.head.parameters())),
            "exact": got == want and not frozen_bad and n == 12}


def frozen_report(model) -> dict:
    """v6.6: trunk fully frozen (0 trainable trunk tensors / params), trunk in eval mode, head trainable."""
    tp = list(model.trunk.parameters())
    trainable = [p for p in tp if p.requires_grad]
    return {"trunk_param_tensors": len(tp),
            "trainable_trunk_tensors": len(trainable),
            "trainable_trunk_params": int(sum(p.numel() for p in trainable)),
            "trunk_training_mode": bool(model.trunk.training),
            "trunk_k": int(getattr(model.trunk, "k", -1)),
            "head_trainable_tensors": sum(1 for p in model.head.parameters() if p.requires_grad),
            "head_tensors": len(list(model.head.parameters())),
            "exact": not trainable and not model.trunk.training and int(getattr(model.trunk, "k", -1)) == 0
            and all(p.requires_grad for p in model.head.parameters())}


def trunk_diff_vs(model, ref: dict) -> dict:
    """Compare every trunk state tensor (parameters + buffers) with ref (the loaded head_B2v6_3.pt trunk)."""
    cur = {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()}
    assert set(cur) == set(ref), (len(cur), len(ref))
    changed = sorted(k for k in ref if not torch.equal(cur[k], ref[k].cpu().to(cur[k].dtype)))
    mx = 0.0
    for k in ref:
        a, b = cur[k], ref[k].cpu()
        if a.is_floating_point():
            mx = max(mx, float((a.double() - b.double()).abs().max()) if a.numel() else 0.0)
        elif not torch.equal(a, b):
            mx = float("inf")
    return {"trunk_tensors": len(ref), "changed_tensors": len(changed), "changed": changed[:20], "max_abs_diff": mx,
            "bit_identical": not changed and mx == 0.0}


def drop_pure_dlat_rows(d: dict) -> tuple[dict, dict]:
    """v6.6 / v6.9: drop EVERY pure-dlat row (dlat != 0) from the view table (train and held-out), keeping clean rows and dyaw
    rows in their original order. Returns (filtered dict, counts)."""
    n0 = len(d["dlat"])
    pure = d["dlat"] != 0
    assert not bool((pure & (d["dyaw"] != 0)).any()), "mixed dyaw+dlat rows are not expected"
    keep = ~pure
    out = {k: (v[keep] if torch.is_tensor(v) and k != "_loader" else v) for k, v in d.items()}
    tr0, tr1 = d["split"] == 0, out["split"] == 0
    info = {"rows_before": int(n0), "pure_dlat_rows_dropped": int(pure.sum()), "rows_after": int(keep.sum()),
            "train_rows_before": int(tr0.sum()), "train_pure_dlat_rows_dropped": int((pure & tr0).sum()),
            "train_rows_after": int(tr1.sum()),
            "train_clean_rows_after": int((tr1 & (out["cond"] == 0)).sum()),
            "train_dyaw_rows_after": int((tr1 & (out["dyaw"] != 0) & (out["dlat"] == 0)).sum()),
            "train_pure_dlat_rows_after": int((tr1 & (out["dlat"] != 0)).sum()),
            "held_rows_before": int((~tr0).sum()), "held_pure_dlat_rows_dropped": int((pure & ~tr0).sum()),
            "held_rows_after": int((~tr1).sum()),
            "held_dyaw_rows_after": int(((~tr1) & (out["dyaw"] != 0) & (out["dlat"] == 0)).sum()),
            "held_pure_dlat_rows_after": int(((~tr1) & (out["dlat"] != 0)).sum()),
            "rule": "drop every row with dlat != 0 (pure-dlat), keep clean rows and dyaw rows"}
    assert info["train_pure_dlat_rows_after"] == 0 and info["held_pure_dlat_rows_after"] == 0
    assert info["rows_after"] + info["pure_dlat_rows_dropped"] == n0
    return out, info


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


# ------------------------------------------------------------------------------------------------------ view table (v6.3)
class ViewTable:
    """v6.3: the rows of the v6 feature cache (same frames, same view sampling) WITHOUT tokens, because the trunk trains.
    Only the row metadata is kept; images are rendered from the stored PNGs on demand (render_rows)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near")}

    def add(self, r, split, dyaw, dlat, cond):
        if self.n >= self.capacity:
            raise RuntimeError(f"view table capacity {self.capacity} exceeded")
        self.n += 1
        for k, v in (("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split), ("dyaw", dyaw), ("dlat", dlat),
                     ("cond", cond), ("moving", T5.is_moving(r)), ("near", r["near_straight"])):
            self.meta[k].append(v)

    def __len__(self):
        return self.n

    def tensors(self) -> dict:
        M, n = self.meta, self.n
        d = {"u": torch.from_numpy(np.stack(M["u"])).float(), "y": torch.from_numpy(np.stack(M["y"])).float()}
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


def build_view_table(rows: list[dict], table: ViewTable, rng):
    """Same job order and the same rng draws as the v6.2 cache_frames, so the rows (frame, dyaw, dlat, cond) are identical."""
    for r in rows:
        for dy, dl, c in frame_views(r, rng):
            table.add(r, int(r["held"]), dy, dl, c)


def zoom_np_at(st: np.ndarray, zoom: float) -> np.ndarray:
    """Centred zoom `zoom` on a (256, 1024, 3) stitch. Same maths as T5.zoom_np, but the zoom is an explicit argument and the
    global T5.ZOOM is not read or written."""
    t = torch.from_numpy(np.ascontiguousarray(st)).permute(2, 0, 1)[None]
    z = B2.centered_zoom_stitch(t.float(), float(zoom))[0].permute(1, 2, 0)
    return np.ascontiguousarray(z.numpy().astype(np.float32))


def perturb_stack_at(stack: np.ndarray, dyaw: float, dlat: float, zoom: float) -> np.ndarray:
    """Existing single-camera T5.perturb_stack, with zoom passed explicitly. No multi-camera fill."""
    if not dyaw and not dlat:
        return zoom_np_at(T5.stitch_of(stack), zoom)
    import cv2

    outs = []
    for k, cam in enumerate(B1.CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        img = cv2.warpPerspective(img, B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    st = np.ascontiguousarray(np.concatenate(outs, 1))
    return zoom_np_at(st, zoom)


def row_zoom(d: dict, row: int, zoom: float | None = None) -> float:
    """Default per-row zoom: clean rows Z 1.00, dyaw rows Z 1.30. An explicit zoom overrides (pair partners at 1.30)."""
    if zoom is not None:
        return float(zoom)
    if float(d["dyaw"][row]) != 0.0 or float(d["dlat"][row]) != 0.0 or int(d["cond"][row]) != 0:
        return float(PAIR_ZOOM)
    return float(ZOOM)


def render_rows(loader, d: dict, rows, zoom: float | None = None) -> list[np.ndarray]:
    """Float32 [0, 255] stitches. zoom=None uses row_zoom (clean 1.00, perturbed 1.30). An explicit zoom renders every
    requested row at that zoom, which is how a clean partner of a dyaw row is rendered at 1.30. PNG decode and the
    per-row warp run on loader.pool (the same worker pool Loader.batch uses). Does not call T5.perturb_stack, and never
    changes T5.ZOOM. Output order matches the requested rows."""
    rows = [int(r) for r in rows]
    if not rows:
        return []
    pool = getattr(loader, "pool", None)

    def _map(fn, items):
        if pool is None:
            return [fn(x) for x in items]
        return list(pool.map(fn, items))

    fids = [int(d["frame"][r]) for r in rows]
    unique = list(dict.fromkeys(fids))

    def _load(fid: int):
        token = loader.table.rows[fid]["token"]
        return fid, T5.frame_png(token, loader.store)

    cache = dict(_map(_load, unique))
    jobs = []
    for r in rows:
        z = row_zoom(d, r, zoom)
        dy, dl = float(d["dyaw"][r]), float(d["dlat"][r])
        if abs(z - 1.00) < 1e-12 and (dy != 0.0 or dl != 0.0):
            raise RuntimeError(f"v6.9: perturbed row {r} rendered at Z 1.00")
        jobs.append((cache[int(d["frame"][r])], dy, dl, z))

    def _one(job):
        stack, dy, dl, z = job
        img = perturb_stack_at(stack, dy, dl, z)
        return img if img.dtype != np.uint8 else img.astype(np.float32)

    return _map(_one, jobs)


def dyaw_smear_check_130() -> dict:
    """Four dyaw entries of T5.border_smear_check(1.30): 0 % at +-5 deg, <= 4 % at +-10 deg."""
    sm = T5.border_smear_check(1.30)
    entries = {}
    for key, frac in sm["per_perturbation_frac"].items():
        parts = key.split()
        if len(parts) < 4 or parts[0] != "dyaw":
            continue
        dl = float(parts[3])
        if dl != 0.0:
            continue
        deg = int(parts[1])
        if abs(deg) not in (5, 10):
            continue
        limit = 0.0 if abs(deg) == 5 else 0.04
        entries[key] = {"replicated_frac": float(frac), "limit": limit, "pass": float(frac) <= limit + 1e-12}
    ok = len(entries) == 4 and all(v["pass"] for v in entries.values())
    return {"zoom": 1.30, "dyaw_entries": entries, "pass": ok, "source": "T5.border_smear_check(1.30)"}


def frame_aug(fid: int, epoch: int, seed: int = 0) -> dict:
    """B2 v5 appearance randomization draw for (seed, epoch, fid): B2.sample_aug(np.random.default_rng([seed, epoch, fid])), the
    same generator as T5.frame_augs. One A per frame and epoch, shared by its clean view, its perturbations and both mirrors."""
    return B2.sample_aug(np.random.default_rng([seed, int(epoch), int(fid)]))


def trunk_inputs(stitches: list[np.ndarray], augs: list[dict] | None, device: str):
    """Stitches -> trunk inputs of S and of F S. With augs (training) T5.augment_views applies each frame's A to its views; the
    flipped branch is flip(A(S)) after resize + normalisation, which equals A applied in mirrored coordinates (v5)."""
    x01 = T5.to_tensor01(stitches).to(device)
    if augs is None:
        xa = MT.stitch_to_trunk_input(x01)
        return xa, torch.flip(xa, dims=[-1])
    xs, xf = T5.augment_views([x01], augs)
    return xs[0], xf[0]


def row_tokens(model, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0, grad: bool = False,
               zoom: float | None = None):
    """Tokens (a, b) of cached rows from the CURRENT trunk. epoch given -> training appearance randomization of that epoch.
    zoom is passed through to render_rows; None selects the per-row default (clean 1.00, dyaw 1.30)."""
    rows = [int(r) for r in (rows.tolist() if torch.is_tensor(rows) else rows)]
    st = render_rows(loader, d, rows, zoom=zoom)
    augs = [frame_aug(int(d["frame"][r]), epoch, seed) for r in rows] if epoch is not None else None
    xa, xb = trunk_inputs(st, augs, device)
    grad = False  # v6.6: the trunk is frozen for the whole run; tokens never carry trunk gradients
    with torch.set_grad_enabled(grad), amp_ctx(device):
        a = model.trunk(xa)
        b = model.trunk(xb)
    return a.detach(), b.detach()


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
def curvature_gain(p: torch.Tensor, y: torch.Tensor, thr: float = KAPPA_GAIN_MIN, vx: torch.Tensor | None = None,
                   min_arc: float = GAIN_MIN_ARC_M, min_vx: float = GAIN_MIN_VX) -> dict:
    """v7 held-out curvature gain median(|kap4_pred| / |kap4_gt|), both kap4 from kap4_deg_per_m (deg/m), over MOVING rows only:
    arc_gt >= min_arc (6.0 m) AND vx >= min_vx (1.5 m/s, when vx is given) AND |kap4_gt| >= thr (0.10 deg/m). Stopped frames
    (arc_gt ~ 0) are excluded. Unit cross-check as v6.4: median |psi_8| in rad and deg, kap4 without rad2deg (rad/m); the deg/m
    medians must equal 180/pi x the rad/m value (expected 57.29578)."""
    kp, kg = kap4_deg_per_m(p), kap4_deg_per_m(y)
    arc_gt = B2.plan_step_lengths(y).sum(1)
    moving = (arc_gt >= min_arc) & torch.isfinite(arc_gt)
    if vx is not None:
        moving = moving & (vx.float().cpu() >= min_vx)
    use = moving & (kg.abs() >= thr) & torch.isfinite(kp) & torch.isfinite(kg)
    r = kp[use].abs() / kg[use].abs()
    out = {"median_abs_kap4_pred_over_gt": float(r.median()) if len(r) else None, "n": int(use.sum()),
           "rows": int(len(p)), "rows_moving": int(moving.sum()),
           "rows_excluded_not_moving": int((~moving).sum()),
           "rows_excluded_small_kap4_gt": int((moving & ~(kg.abs() >= thr)).sum()),
           "min_abs_kap4_gt_deg_per_m": thr, "min_arc_gt_m": min_arc, "min_vx_mps": min_vx if vx is not None else None,
           "filter": "arc_gt >= 6.0 m AND vx >= 1.5 m/s AND |kap4_gt| >= 0.10 deg/m",
           "units": "kap4_pred and kap4_gt in deg/m",
           "median_abs_kap4_pred_deg_per_m": float(kp[use].abs().median()) if len(r) else None,
           "median_abs_kap4_gt_deg_per_m": float(kg[use].abs().median()) if len(r) else None}
    if len(r):
        ap, ag = B2.plan_step_lengths(p).sum(1), arc_gt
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
            "min_arc_gt_m_used": float(arc_gt[use].min()),
            "median_abs_kap4_pred_over_gt_all_rows": float((kp.abs() / kg.abs().clamp(min=1e-12)).median()),
        })
        if vx is not None:
            out["min_vx_mps_used"] = float(vx.float().cpu()[use].min())
    return out


def log_curvature_gain(tag: str, kg: dict):
    """Held-out curvature gain log; kap4_pred and kap4_gt both printed in deg/m."""
    log(f"{tag} curvature gain: median(|kap4_pred| / |kap4_gt|) = {kg.get('median_abs_kap4_pred_over_gt')} over n = "
        f"{kg.get('n')} held-out clean rows with arc_gt >= {GAIN_MIN_ARC_M} m, vx >= {GAIN_MIN_VX} m/s and |kap4_gt| >= "
        f"{KAPPA_GAIN_MIN} deg/m (of {kg.get('rows')} rows, {kg.get('rows_moving')} moving); median |kap4_pred| = "
        f"{kg.get('median_abs_kap4_pred_deg_per_m')} deg/m, median |kap4_gt| = {kg.get('median_abs_kap4_gt_deg_per_m')} deg/m"
        + (f"; unit check median |psi8_pred| = {kg['median_abs_psi8_pred_rad']:.5f} rad = {kg['median_abs_psi8_pred_deg']:.4f} deg,"
           f" median |psi8_gt| = {kg['median_abs_psi8_gt_rad']:.5f} rad = {kg['median_abs_psi8_gt_deg']:.4f} deg,"
           f" deg/rad {kg['deg_over_rad_check_pred']:.4f} / {kg['deg_over_rad_check_gt']:.4f}"
           if kg.get("median_abs_psi8_pred_rad") is not None else ""))


@torch.no_grad()
def held_epoch_report(model, d, loader, device) -> dict:
    """Per-epoch log (spec 3.3): kink on held-out clean views, logged STRAIGHT and RIGHT, plus a road-following sign proxy
    (sign of plan psi_8 equals sign of logged psi_8 on frames with |logged psi_8| >= 2 deg)."""
    was = model.head.training
    was_t = model.trunk.training
    model.head.eval()
    model.trunk.eval()
    res = {}
    base = (d["split"] == 1) & (d["cond"] == 0)
    ks = []
    all_rows = torch.nonzero(base).flatten()
    tk_all = eval_tokens(model, d, all_rows, device)  # current trunk, no appearance aug; reused per command
    pos = {int(r): i for i, r in enumerate(all_rows.tolist())}
    gains_p, gains_y, gains_vx = [], [], []
    for nm, c in (("STRAIGHT", 1), ("RIGHT", 2)):
        rows = torch.nonzero(base & (d["u"][:, c] == 1)).flatten()
        if not len(rows):
            continue
        sel = torch.tensor([pos[int(r)] for r in rows.tolist()], dtype=torch.long)
        p = predict_cached(model, d, rows, device, tokens=(tk_all[0][sel], tk_all[1][sel]))
        gains_p.append(p)
        gains_y.append(d["y"][rows])
        gains_vx.append(d["u"][rows][:, 4])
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
    res["curvature_gain"] = curvature_gain(torch.cat(gains_p), torch.cat(gains_y), vx=torch.cat(gains_vx)) if gains_p else \
        {"median_abs_kap4_pred_over_gt": None, "n": 0}
    res["curvature_gain_zoom"] = ZOOM  # clean held rows at Z 1.00
    res.update(held_pair_loss_z130(model, d, device))
    if was:
        model.head.train()
    model.trunk.eval()  # v6.6: trunk stays in eval mode
    return res



def held_pair_loss_z130(model, d, device) -> dict:
    """Held-out L_pair on dyaw rows, with both the dyaw view and its clean partner rendered at Z 1.30. No appearance aug."""
    loader = d["_loader"]
    held = d["split"] == 1
    dy_rows = torch.nonzero(held & (d["dyaw"] != 0) & (d["dlat"] == 0)).flatten()
    clean = {}
    for r in torch.nonzero(held & (d["cond"] == 0)).flatten().tolist():
        clean[int(d["frame"][r])] = int(r)
    keep, partners = [], []
    for r in dy_rows.tolist():
        c = clean.get(int(d["frame"][r]))
        if c is None:
            continue
        keep.append(int(r))
        partners.append(int(c))
    if not keep:
        return {"held_pair_loss_z130": None, "n": 0, "zoom": PAIR_ZOOM}
    y_all = training_target(d["y"], d["dyaw"], d["dlat"])
    losses = []
    bs = 16
    was = model.head.training
    model.head.eval()
    model.trunk.eval()
    with torch.no_grad():
        for k in range(0, len(keep), bs):
            rr = keep[k:k + bs]
            pp = partners[k:k + bs]
            a, b = row_tokens(model, loader, d, rr, device, epoch=None, grad=False, zoom=PAIR_ZOOM)
            ao, bo = row_tokens(model, loader, d, pp, device, epoch=None, grad=False, zoom=PAIR_ZOOM)
            u = d["u"][rr].to(device)
            uo = d["u"][pp].to(device)
            p = fwd(model, a, b, u, device).float()
            po = fwd(model, ao, bo, uo, device).float()
            losses.append(pairwise_gain_rows(p, po, y_all[rr].to(device), y_all[pp].to(device)).detach().cpu())
    if was:
        model.head.train()
    vals = torch.cat(losses)
    return {"held_pair_loss_z130": float(vals.mean()), "n": int(vals.numel()), "zoom": PAIR_ZOOM}


def training_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, mode: str | None = None) -> torch.Tensor:
    """Training labels of the cached rows: v6 unicycle-consistent targets (default), or the B2 v5 perturbed labels (V6_TARGET=v5)."""
    mode = TARGET_MODE if mode is None else mode
    return v5_target(y, dyaw, dlat) if mode == "v5" else unicycle_target(y, dyaw, dlat)


def train(model, d, loader, device, epochs: int = EPOCHS, seed: int = TRAIN_SEED, resume: dict | None = None,
          on_epoch_end=None, stop_after: int = 0):
    """v6.3 training on images: the v6.2 losses and row logic, with trunk tokens computed (with grad) from rendered,
    appearance-randomized views by the partially unfrozen trunk."""
    torch.manual_seed(seed)
    head = model.head
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    y = training_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)  # v6.3: B2 v5 perturbed labels
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    consist_rows = ((cond == 0) & (u0[:, 1].cpu() == 1)).to(device)  # clean view of logged-STRAIGHT training frames
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    clean_rows = (cond == 0).to(device)  # v7: L_curv rows (training rows are already moving-filtered)
    head_params = list(head.parameters())
    trunk_params: list = []
    # v6.9 r15b: clean rows at Z 1.00; dyaw rows kept for L_pair at Z 1.30; pure-dlat rows dropped; W_PAIR 1.0; W_CURV 0
    assert W_PAIR == 1.0, "v6.9: W_PAIR must be 1.0"
    assert W_CURV == 0.0, "v6.9: W_CURV must be 0"
    assert abs(ZOOM - 1.00) < 1e-12 and abs(T5.ZOOM - 1.00) < 1e-12, "v6.9: default ZOOM must be 1.00"
    assert abs(PAIR_ZOOM - 1.30) < 1e-12, "v6.9: dyaw pair zoom must be 1.30"
    assert int((d["dlat"] != 0).sum()) == 0, "v6.9: dlat rows must be dropped before training"
    assert int((dlat_rows != 0).sum()) == 0
    dyaw_train = (d["dyaw"][ids] != 0) & (dlat_rows.cpu() == 0)
    assert int(dyaw_train.sum()) > 0, "v6.9: dyaw rows must be kept"
    assert int(is_pair.sum()) == int(dyaw_train.sum()), "v6.9: every dyaw row must have its clean partner"
    assert not bool((is_pair.cpu() & (cond.cpu() == 0)).any()), "v6.9: a clean row was marked as a pair row"
    row_counts = {"train_rows": int(n), "train_clean_rows": int((cond == 0).sum()),
                  "train_dyaw_rows": int((d["dyaw"][ids] != 0).sum()),
                  "train_dlat_rows": int((dlat_rows != 0).sum()),
                  "train_perturbed_rows": int((cond != 0).sum()),
                  "train_pair_rows": int(is_pair.sum()),
                  "held_rows": int((d["split"] == 1).sum()),
                  "held_dyaw_rows": int(((d["split"] == 1) & (d["dyaw"] != 0)).sum()),
                  "held_dlat_rows": int(((d["split"] == 1) & (d["dlat"] != 0)).sum()),
                  "zoom": ZOOM, "w_pair": W_PAIR}
    model.trunk.set_unfrozen(0)
    model.trunk.requires_grad_(False)
    model.trunk.eval()
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))

    def stage_of(ep0: int) -> str:
        """Stage of the epoch with index ep0 (0-based): A while ep0 < STAGE_A_EPOCHS, else B."""
        return "A" if ep0 < STAGE_A_EPOCHS else "B"

    def make_stage(stage: str):
        """Build the optimiser + cosine schedule of a stage (fresh AdamW moments). Stage A: trunk frozen, head only.
        Stage B: blocks 8-11 + norm unfrozen, trunk + head groups."""
        nonlocal trunk_params
        stage = "A"  # v6.6: head-only for the whole run
        if stage == "A":
            model.trunk.set_unfrozen(0)
            model.trunk.requires_grad_(False)
            model.trunk.eval()
            trunk_params = []
            o = torch.optim.AdamW([{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}])
            opt_ids = {id(q) for g in o.param_groups for q in g["params"]}
            assert not (opt_ids & {id(q) for q in model.trunk.parameters()}), "v6.6: trunk parameter in the optimiser"
            assert opt_ids == {id(q) for q in head_params} and len(o.param_groups) == 1
            fr = frozen_report(model)
            assert fr["exact"], fr
            n_ep = STAGE_A_EPOCHS
        else:
            model.trunk.set_unfrozen(UNFREEZE_K)
            trunk_params = model.trunk.unfrozen_parameters()
            o = torch.optim.AdamW([{"params": trunk_params, "lr": LR_TRUNK, "weight_decay": WD_TRUNK},
                                   {"params": head_params, "lr": LR_HEAD_B, "weight_decay": WD_HEAD_B}])
            chk = unfrozen_report(model)
            assert chk["exact"], chk
            n_ep = EPOCHS - STAGE_A_EPOCHS
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, max(1, n_ep * steps_per_epoch))
        log(f"B2 v6.9 stage {stage}: trunk {'frozen 100 %' if stage == 'A' else 'blocks 8-11 + norm unfrozen'}, "
            f"{sum(p.numel() for p in model.trunk.parameters() if p.requires_grad)} trainable trunk params, "
            f"groups {[(g['lr'], g['weight_decay']) for g in o.param_groups]}, cosine over {n_ep} epochs x {steps_per_epoch} steps")
        return o, sc

    cur_stage = stage_of(0)
    opt, sched = make_stage(cur_stage)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    onehot = torch.eye(4, device=device)
    w_smooth = W_SMOOTH
    base_kink = base_sign = None
    hist = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    smooth_events = []
    aug_counts = {"identity": 0, "augmented": 0}
    start_ep = 0
    if resume is not None:  # v6.5 resume: continue after the checkpoint's completed epoch
        model.head.load_state_dict(resume["head_state_dict"], strict=True)
        model.trunk.load_state_dict(resume["trunk_state_dict"], strict=True)
        start_ep = int(resume["epoch"])
        nxt = stage_of(start_ep)
        cur_stage = nxt
        opt, sched = make_stage(cur_stage)  # sets requires_grad for the stage
        if not (resume.get("stage") == "A" and nxt == "B"):  # else: boundary -> Stage B starts fresh, as uninterrupted
            opt.load_state_dict(resume["optimizer"])
            sched.load_state_dict(resume["scheduler"])
        assert resume.get("stage") in ("A", "B"), resume.get("stage")
        scaler.load_state_dict(resume["scaler"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        if device == "cuda" and resume.get("cuda_rng"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng"]])
        hist = list(resume["history"])
        w_smooth = float(resume["w_smooth"])
        base_kink, base_sign = resume["base_kink"], resume["base_sign"]
        vx_modes_total = dict(resume["vx_modes_total"])
        smooth_events = list(resume["smooth_events"])
        aug_counts = dict(resume["aug_counts"])
        log(f"B2 v6.9 RESUME: continuing after epoch {start_ep}/{epochs} in stage {cur_stage} "
            f"(history {len(hist)} epochs, w_smooth {w_smooth})")

    def tok(j_local, ep, zoom=None):
        rows = ids[j_local.cpu()]
        return row_tokens(model, loader, d, rows, device, epoch=ep, seed=seed, grad=False, zoom=zoom)

    stopped_after = None
    for ep in range(start_ep, epochs):
        check_budget(f"epoch {ep}")
        if stage_of(ep) != cur_stage:  # Stage A -> Stage B: unfreeze blocks 8-11 + norm, new AdamW, cosine restarted
            cur_stage = stage_of(ep)
            opt, sched = make_stage(cur_stage)
            log(f"B2 v6.9 entering stage B at epoch {ep + 1}")
        t_ep = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        head.train()
        model.trunk.eval()  # v6.6: frozen trunk always in eval mode (no dropout / stochastic depth)
        assert not model.trunk.training and not any(q.requires_grad for q in model.trunk.parameters())
        ep_pair_dlat_rows = 0
        ep_dyaw_rows = 0
        ep_pert_rows = 0
        ep_rows_seen = 0
        u_ep, modes = vx_jitter_v6(u0, frames.tolist(), ep + 1, seed)  # epoch numbering as B2 v5 (ep + 1)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        for f in sorted(set(int(x) for x in frames.tolist())):
            aug_counts["identity" if frame_aug(f, ep + 1, seed).get("identity") else "augmented"] += 1
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "imit", "pair", "aux", "consist", "smooth", "curv")}
        pair_split = {"dlat": [0.0, 0], "dyaw": [0.0, 0]}  # v6.5: [sum of per-row pair losses, rows] per perturbation type
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            ep_rows_seen += len(j)
            ep_pair_dlat_rows += int((dlat_rows[j] != 0).sum())
            ep_dyaw_rows = ep_dyaw_rows + int((d["dyaw"][ids[j.cpu()]] != 0).sum())
            ep_pert_rows = ep_pert_rows + int((cond[j.cpu()] != 0).sum())
            zero = torch.zeros((), device=device)
            clean_mask = (cond[j.cpu()] == 0).to(device)
            jc = j[clean_mask]
            if len(jc):
                a, b = tok(jc, ep + 1, ZOOM)  # clean imitation views at Z 1.00
                p = fwd(model, a, b, u_ep[jc], device)
                l_imit = B1.loss_fn(p, y[jc])
                l_aux = B2.kinematic_aux_loss(p, y[jc])
                l_smooth = smoothness_loss(p)
                cmask = consist_rows[jc]
                jcons = jc[cmask]
                if len(jcons):
                    a_c, b_c = a[cmask], b[cmask]
                    pp = {}
                    for c in (0, 1, 2):
                        uc = u_ep[jcons].clone()
                        uc[:, :4] = onehot[c]
                        pp[c] = fwd(model, a_c, b_c, uc, device)
                    l_cons = consistency_straight_loss_y8(pp)
                else:
                    l_cons = zero
            else:
                l_imit = l_aux = l_smooth = l_cons = zero
            jp_mask = is_pair[j]
            jp = j[jp_mask]
            if len(jp):
                po = pair_d[jp]
                assert bool((cond[jp.cpu()] != 0).all()) and bool((dlat_rows[jp] == 0).all())
                assert bool((cond[po.cpu()] == 0).all()), "v6.9: pair partner is not the clean row"
                a_p, b_p = tok(jp, ep + 1, PAIR_ZOOM)  # dyaw view at Z 1.30
                p_p = fwd(model, a_p, b_p, u_ep[jp], device)
                a_o, b_o = tok(po, ep + 1, PAIR_ZOOM)  # clean partner at Z 1.30; same frame -> same A and vx draw
                p_o = fwd(model, a_o, b_o, u_ep[po], device)
                pr_rows = pairwise_gain_rows(p_p, p_o, y[jp], y[po])
                l_pair = weighted_pair_loss(pr_rows, dlat_rows[jp])
                dm = dlat_rows[jp] != 0
                assert not bool(dm.any()), "v6.9: a dlat row entered L_pair"
                pair_split["dyaw"][0] += float(pr_rows.detach().sum())
                pair_split["dyaw"][1] += int(len(jp))
            else:
                l_pair = zero
            l_curv = zero  # W_CURV 0; never applied to Z 1.30 views
            loss = (l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons + w_smooth * l_smooth
                    + W_CURV * l_curv)  # W_HINGE = 0
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_((trunk_params if cur_stage == "B" else []) + head_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("aux", l_aux), ("consist", l_cons),
                          ("smooth", l_smooth), ("curv", l_curv)):
                tot[nm] += float(v.detach()) * len(j)
        rep = held_epoch_report(model, d, loader, device)
        if ep == 0:
            base_kink, base_sign = rep.get("kink_median_straight_right"), rep.get("road_sign_mean")
        elif (rep.get("kink_median_straight_right") is not None and rep["kink_median_straight_right"] < KINK_FLAT_MIN
              and rep.get("road_sign_mean") is not None and base_sign is not None and rep["road_sign_mean"] < base_sign):
            w_smooth = w_smooth / 2
            smooth_events.append({"epoch": ep + 1, "w_smooth_after": w_smooth, **rep})
            log(f"W_SMOOTH guard: kink {rep['kink_median_straight_right']:.3f} < {KINK_FLAT_MIN} and road sign fell -> "
                f"W_SMOOTH halved to {w_smooth}")
        h = {"epoch": ep + 1, "stage": cur_stage, **{f"train_{nm}": v / n for nm, v in tot.items()},
             "pair_loss_dlat": pair_split["dlat"][0] / pair_split["dlat"][1] if pair_split["dlat"][1] else None,
             "pair_loss_dyaw": pair_split["dyaw"][0] / pair_split["dyaw"][1] if pair_split["dyaw"][1] else None,
             "pair_rows_dlat": pair_split["dlat"][1], "pair_rows_dyaw": pair_split["dyaw"][1], "w_smooth": w_smooth,
             "row_counts": {**row_counts, "rows_seen_this_epoch": ep_rows_seen,
                            "dlat_rows_seen_this_epoch": ep_pair_dlat_rows,
                            "dyaw_rows_seen_this_epoch": ep_dyaw_rows,
                            "perturbed_rows_seen_this_epoch": ep_pert_rows,
                            "pair_rows_this_epoch": pair_split["dlat"][1] + pair_split["dyaw"][1]},
             "trunk_trainable_tensors": sum(1 for q in model.trunk.parameters() if q.requires_grad),
             "trunk_training_mode": bool(model.trunk.training),
             "held_report": rep, "optimiser_steps": n_opt, "epoch_minutes": (time.time() - t_ep) / 60,
             "lr_trunk": opt.param_groups[0]["lr"] if cur_stage == "B" else 0.0,
             "lr_head": opt.param_groups[-1]["lr"]}
        if device == "cuda":
            h["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        hist.append(h)
        kg = rep.get("curvature_gain", {})
        log(f"B2 v6.9 epoch {ep + 1}/{epochs} stage {cur_stage}: " + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | held {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != 'curvature_gain'})}"
            + f" ({n} rows, {h['epoch_minutes']:.2f} min)")
        log(f"B2 v6.9 epoch {ep + 1}/{epochs} pair loss split: pair_loss_dlat {h['pair_loss_dlat']} "
            f"({h['pair_rows_dlat']} dlat rows), pair_loss_dyaw {h['pair_loss_dyaw']} ({h['pair_rows_dyaw']} dyaw rows)")
        log(f"B2 v6.9 epoch {ep + 1}/{epochs} row counts: {json.dumps(h['row_counts'])} | trunk trainable tensors "
            f"{h['trunk_trainable_tensors']} trunk training mode {h['trunk_training_mode']}")
        assert h["row_counts"]["dlat_rows_seen_this_epoch"] == 0
        assert h["row_counts"]["dyaw_rows_seen_this_epoch"] > 0 and h["pair_rows_dyaw"] > 0
        assert h["pair_rows_dlat"] == 0
        log(f"B2 v6.9 epoch {ep + 1}/{epochs} data: clean ZOOM {ZOOM:.2f} pair ZOOM {PAIR_ZOOM:.2f} "
            f"dyaw rows {h['row_counts']['dyaw_rows_seen_this_epoch']} "
            f"dlat rows {h['row_counts']['dlat_rows_seen_this_epoch']} perturbed rows at Z 1.00 0; "
            f"W_PAIR {W_PAIR}; W_CURV {W_CURV}")
        assert h["trunk_trainable_tensors"] == 0 and h["trunk_training_mode"] is False
        log_curvature_gain(f"B2 v6.9 epoch {ep + 1}/{epochs}", kg)
        if "peak_vram_gib" in h:
            log(f"B2 v6.9 epoch {ep + 1}/{epochs} peak VRAM {h['peak_vram_gib']:.2f} GiB")
        if on_epoch_end is not None:  # v7 per-epoch checkpoint (after the epoch's held-out report and W_SMOOTH guard)
            on_epoch_end({"format": TRAIN_CKPT_FORMAT, "epoch": ep + 1, "epochs": epochs, "stage": cur_stage,
                          "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                          "trunk_state_dict": {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()},
                          "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                          "history": hist, "w_smooth": w_smooth, "base_kink": base_kink, "base_sign": base_sign,
                          "vx_modes_total": vx_modes_total, "smooth_events": smooth_events, "aug_counts": aug_counts,
                          "config": train_config()})
        if stop_after and ep + 1 >= stop_after and ep + 1 < epochs:
            stopped_after = ep + 1
            log(f"B2 v6.9 STOP after epoch {ep + 1} (V69_STOP_AFTER_EPOCH); checkpoint kept for resume")
            break
    info = {"train_rows": int(n), "clean_rows": int((cond == 0).sum()), "perturbed_rows": int((cond == 1).sum()),
            "consistency_rows_clean_logged_straight": int(consist_rows.sum()), "pair_rows": int(is_pair.sum()),
            "vx_modes_rows_summed_over_epochs": vx_modes_total, "w_smooth_final": w_smooth,
            "w_smooth_halving_events": smooth_events, "micro": MICRO, "accum": ACCUM,
            "appearance_aug_frame_epochs": aug_counts, "curvature_rows_clean": int(clean_rows.sum()),
            "resumed_from_epoch": start_ep, "stopped_after_epoch": stopped_after,
            "row_counts": row_counts, "dyaw_rows_in_training": row_counts["train_dyaw_rows"],
            "dlat_rows_in_training": row_counts["train_dlat_rows"],
            "perturbation_rows_in_training": row_counts["train_perturbed_rows"], "zoom": ZOOM, "w_pair": W_PAIR}
    log(f"B2 v6.9 rows: {info}")
    return hist, info


def train_config() -> dict:
    """Recipe fingerprint stored in the per-epoch checkpoints; a resume refuses a checkpoint from a different recipe."""
    return {"format": HEAD_FORMAT_V7, "variant": "v6.9", "zoom": ZOOM, "epochs": EPOCHS, "stage_a_epochs": STAGE_A_EPOCHS,
            "micro": MICRO, "accum": ACCUM,
            "perturb": [[round(dy, 9), dl] for dy, dl in PERTURB], "lr_trunk": LR_TRUNK, "lr_head": LR_HEAD,
            "lr_head_b": LR_HEAD_B, "w_curv": W_CURV, "w_smooth": W_SMOOTH, "w_consist": W_CONSIST,
            "head_init_seed": HEAD_INIT_SEED,
            "trunk": "frozen 100 %", "perturbed_rows": "pure-dlat dropped; dyaw kept for L_pair at Z 1.30", "pair_zoom": PAIR_ZOOM, "w_pair": W_PAIR,
            "seed": TRAIN_SEED}


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


on_epoch_head = None  # set in main: writes head_B2v6_9_epNN.pt after every epoch


def save_epoch_ckpt(state: dict):
    ep = int(state["epoch"])
    atomic_save(state, WORK / f"{CKPT_PREFIX}{ep:02d}.pt")
    atomic_save(state, WORK / CKPT_LATEST)
    log(f"B2 v6.9 checkpoint after epoch {ep} (stage {state.get('stage')}): {CKPT_LATEST} (+ {CKPT_PREFIX}{ep:02d}.pt)")
    if on_epoch_head is not None:  # v6.6: save every epoch as an adapter-loadable head
        on_epoch_head(ep)


def find_resume_ckpt() -> Path | None:
    if os.environ.get("V69_RESUME_CKPT"):
        pth = Path(os.environ["V69_RESUME_CKPT"])
        if not pth.is_file():
            raise FileNotFoundError(f"V69_RESUME_CKPT {pth} not found")
        return pth
    if os.environ.get("V69_RESUME") == "1" and (WORK / CKPT_LATEST).is_file():
        return WORK / CKPT_LATEST
    return None


def load_resume_ckpt(pth: Path) -> dict:
    ck = torch.load(pth, map_location="cpu", weights_only=False)
    if ck.get("format") != TRAIN_CKPT_FORMAT:
        raise RuntimeError(f"{pth}: format {ck.get('format')}, expected {TRAIN_CKPT_FORMAT}")
    if ck.get("config") != train_config():
        raise RuntimeError(f"{pth}: checkpoint recipe {ck.get('config')} differs from this run {train_config()}")
    return ck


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
@torch.no_grad()
def eval_tokens(model, d, ids, device="cpu", bs: int = 16):
    """v6.3: tokens of cached rows from images with the CURRENT trunk, no appearance randomization (evaluation views)."""
    loader = d["_loader"]
    A, Bh = [], []
    ids = [int(i) for i in ids.tolist()]
    for k in range(0, len(ids), bs):
        a, b = row_tokens(model, loader, d, ids[k:k + bs], device, epoch=None, grad=False)
        A.append(a.float().cpu())
        Bh.append(b.float().cpu())
    if not A:
        return torch.zeros(0, 324, 384), torch.zeros(0, 324, 384)
    return torch.cat(A), torch.cat(Bh)


def predict_cached(model, d, ids, device="cpu", u_override: int | None = None, u_set: dict | None = None,
                   flip: bool = False, tokens: tuple | None = None, where: str = "predict"):
    assert_same_device(where, model, expect="cpu" if device == "cpu" else None)
    out = []
    for k in range(0, len(ids), 128):
        j = ids[k:k + 128]
        if tokens is None:
            a, b = eval_tokens(model, d, j, device)
            a, b = a.to(device), b.to(device)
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


class EvalFeaturizer:
    """CPU fp32 trunk tokens (a = T(S), b = T(F S)) of zoomed stitches, no appearance randomization (Stage 1 OOD views)."""

    def __init__(self, trunk):
        self.trunk = trunk.cpu().float().eval()

    @torch.no_grad()
    def tokens_np(self, stitches):
        x = MT.stitch_to_trunk_input(torch.from_numpy(np.stack(stitches)).permute(0, 3, 1, 2).float() / 255.0)
        return self.trunk(x).float().cpu(), self.trunk(torch.flip(x, dims=[-1])).float().cpu()


@torch.no_grad()
def ood_tokens(feat, loader, d, rows: list[int], name: str) -> dict:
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
    feat_cpu = EvalFeaturizer(m.trunk)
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


def save_checkpoint(path, model, src_info, data_meta, train_meta, stage_label: str = "B"):
    ck = {"format": HEAD_FORMAT_V6, "arm": ARM_V6, "symmetric": True, "input_zoom": ZOOM, "mask_accel": True,
          "head_type": "kinematic_unicycle", "memory": "none",
          "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
          "trunk_state_dict": {k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()},
          "trunk": {"model": MT.TRUNK_MODEL, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256, "frozen": True,
                    "K": 0, "unfrozen": "none (trunk frozen 100 %)",
                    "source": "trunk_state_dict of head_B2v6_6.pt (the frozen v6.3 trunk); frozen for the whole run",
                    "schedule": "head-only, 4 epochs, trunk frozen 100 %"},
          "source_head": {"name": src_info["name"], "sha256": src_info["sha256"]},
          "init": {"trunk": "head_B2v6_6.pt trunk_state_dict", "head": "head_B2v6_6.pt state_dict",
                   "warm_start": "head_B2v6_6.pt", "train_seed": TRAIN_SEED},
          "perturbations": [[dy, dl] for dy, dl in DYAW_ONLY], "data": data_meta, "train": train_meta,
          "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET, "epochs": int(train_meta.get("epochs", EPOCHS)),
          "perturbed_rows": "pure-dlat dropped; dyaw rows kept for L_pair at Z 1.30; clean rows at Z 1.00",
          "zoom": ZOOM, "pair_zoom": PAIR_ZOOM, "w_pair": W_PAIR, "w_curv": W_CURV, "lr_head": LR_HEAD,
          "multicam_fill": False,
          "candidate": "final epoch only" if "epoch" not in train_meta else "diagnostic only (not a candidate)"}
    ck["variant"] = "v6.9"
    if "epoch" in train_meta:
        ck["epoch"] = int(train_meta["epoch"])
    atomic_save(ck, Path(path))
    return sha256_file(path)


# ------------------------------------------------------------------------------------------------------ main
def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    if not ((os.environ.get("V69_RESUME") == "1" or os.environ.get("V69_RESUME_CKPT")) and (WORK / "log.txt").is_file()):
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
                     "perturbation_pool": [[dy, dl] for dy, dl in PERTURB], "epochs": EPOCHS, "appearance_aug": APPEARANCE_AUG,
                     "variant": "v6.9", "init": {"trunk": "head_B2v6_6.pt trunk_state_dict", "head": "head_B2v6_6.pt state_dict",
                                              "train_seed": TRAIN_SEED, "warm_start": "head_B2v6_6.pt"},
                     "schedule": {"epochs": EPOCHS, "trunk": "frozen 100 % for the whole run (head only)",
                                  "lr_head": LR_HEAD, "wd_head": WD_HEAD,
                                  "cosine": "over all epochs", "grad_clip": GRAD_CLIP, "seed": TRAIN_SEED},
                     "rows": "v6.6 view table: clean rows + dyaw rows, pure-dlat rows dropped",
                     "training_rows": "clean rows at Z 1.00 plus dyaw pair rows at Z 1.30", "zoom": ZOOM, "pair_zoom": PAIR_ZOOM,
                     "curvature_loss": {"form": "mean(|kap4_pred - kap4_gt|) on clean rows", "units": "deg/m",
                                        "kap4": "rad2deg(psi_8) / arc length; psi_8 in radians for plans and labels"},
                     "curvature_gain_min_abs_kap4_gt_deg_per_m": KAPPA_GAIN_MIN,
                     "curvature_gain_filter": {"min_arc_gt_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX,
                                               "min_abs_kap4_gt_deg_per_m": KAPPA_GAIN_MIN},
                     "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); no Range / Mars data"}
    try:
        assert abs(T5.ZOOM - ZOOM) < 1e-12
        src, src_info = load_source_head()
        results["warm_start"] = src_info
        log("warm start", json.dumps({k: v for k, v in src_info.items() if k != "trunk"}))
        resume_path = find_resume_ckpt()
        resume = load_resume_ckpt(resume_path) if resume_path is not None else None
        results["resume"] = {"path": str(resume_path) if resume_path else None,
                             "epoch": int(resume["epoch"]) if resume is not None else 0}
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
        results["head_tensors"] = loaded
        init_trunk = {k: v.detach().cpu().float().clone() for k, v in model.trunk.state_dict().items()}
        init_head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
        results["warm_start_check"] = {
            "trunk_tensors_equal_source": sum(1 for k, v in model.trunk.state_dict().items()
                                              if torch.equal(v.detach().cpu().float(), src["trunk_state_dict"][k].cpu().float())),
            "head_tensors_equal_source": sum(1 for k, v in model.head.state_dict().items()
                                             if torch.equal(v.detach().cpu(), src["state_dict"][k].cpu())),
            "trunk_tensors": len(model.trunk.state_dict()), "head_tensors": len(model.head.state_dict()),
            "trainable_trunk_tensors": sum(1 for p in model.trunk.parameters() if p.requires_grad)}
        assert results["warm_start_check"]["trunk_tensors_equal_source"] == 174
        assert results["warm_start_check"]["head_tensors_equal_source"] == 46
        log("warm start check", json.dumps(results["warm_start_check"]))
        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = ViewTable(cap)
        log(f"view table: capacity {cap} rows (no token cache: the trunk trains on images); frames {len(rows)}")
        t_feat = time.time()
        build_view_table(rows, cache, np.random.default_rng(0))
        results["view_table_minutes"] = (time.time() - t_feat) / 60
        d = cache.tensors()
        d["_loader"] = loader
        results["cache"] = {"rows": len(cache), "frames": len(rows), "tokens": "none (images rendered per step)",
                            "minutes": results["view_table_minutes"], "peak_rss_gib": rss_gib()}
        log("view table done", json.dumps(results["cache"]))
        d, drop_info = drop_pure_dlat_rows(d)  # v6.9: drop every pure-dlat row; keep clean rows and dyaw rows
        results["pure_dlat_drop"] = drop_info
        results["cache"]["rows_after_pure_dlat_drop"] = drop_info["rows_after"]
        log("B2 v6.9 pure-dlat drop", json.dumps(drop_info))
        log(f"B2 v6.9 data: clean ZOOM {ZOOM:.2f} (T5.ZOOM {T5.ZOOM:.2f}) pair ZOOM {PAIR_ZOOM:.2f} "
            f"dyaw rows {drop_info['train_dyaw_rows_after']} dlat rows {drop_info['train_pure_dlat_rows_after']} "
            f"perturbed rows at Z 1.00 0 (held dyaw rows {drop_info['held_dyaw_rows_after']} "
            f"dlat rows {drop_info['held_pure_dlat_rows_after']}); "
            f"train clean rows {drop_info['train_clean_rows_after']}; W_PAIR {W_PAIR}; W_CURV {W_CURV}")
        smear = dyaw_smear_check_130()
        results["dyaw_smear_z130"] = smear
        results["perturbed_rows_at_zoom_1_00"] = 0
        results["mixed_zoom"] = {"clean_zoom": ZOOM, "dyaw_pair_zoom": PAIR_ZOOM,
                                 "pair_partner": "clean view of the same frame at Z 1.30",
                                 "pair_losses": "L_pair only",
                                 "clean_losses": "imit, aux, consist, smooth; W_CURV 0",
                                 "multicam_fill": False}
        results["candidate_rule"] = "head_B2v6_9.pt = final epoch ep04 is the only candidate; epoch heads are diagnostics only"
        log("B2 v6.9 dyaw smear at Z 1.30", json.dumps(smear["dyaw_entries"]))
        if not smear["pass"]:
            raise RuntimeError(f"v6.9: Z 1.30 dyaw smear bounds failed: {smear}")
        del cache
        gc.collect()
        src_trunk = init_trunk
        if resume is not None:
            # resume: the initial (pre-epoch-1) held-out report was already computed and logged by the run that saved the
            # checkpoint; recomputing it is wasted work (it stalled Colab resumes), so skip it
            results["held_curvature_gain_initial"] = None
            results["held_curvature_gain_initial_skipped"] = "resume"
            log(f"B2 v6.9 RESUME from epoch {int(resume['epoch'])}: initial held-out report skipped")
        else:
            rng_state, cuda_rng = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if device == "cuda" else None)
            m0 = cpu_eval_model(model).to(device).eval()  # eval copy of the initial model on the run device
            results["held_curvature_gain_initial"] = held_epoch_report(m0, d, loader, device).get("curvature_gain")
            log_curvature_gain("B2 v6.9 initial (warm start head_B2v6_6.pt)",
                               results["held_curvature_gain_initial"] or {})
            del m0
            torch.set_rng_state(rng_state)  # the report must not disturb the training RNG stream
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            gc.collect()
        results["label_check"] = label_check(d)
        log("label check", json.dumps(results["label_check"]))
        t = time.time()
        epoch_heads: dict = {}

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep = int(state["epoch"])
            name = f"{EPOCH_HEAD_PREFIX}{ep:02d}.pt"
            td_ep = trunk_diff_vs(model, src["trunk_state_dict"])
            if td_ep["max_abs_diff"] != 0.0 or not td_ep["bit_identical"]:
                raise RuntimeError(f"v6.9: trunk changed after epoch {ep}: {td_ep}")
            epoch_heads[name] = save_checkpoint(WORK / name, model, src_info,
                                                {"shards": list(T5.SHARDS), "train_logs": train_logs,
                                                 "held_logs": held_logs, "frames_total": len(table.rows),
                                                 "cached_frames": len(rows)},
                                                {"epoch": ep, "epochs": EPOCHS, "trunk": "frozen 100 %",
                                                 "trunk_change": td_ep, "licence": "cc-by-nc-sa-4.0 (research only; keep private)"})
            log(f"B2 v6.9 saved {name} sha256 {epoch_heads[name]} (trunk max abs diff vs head_B2v6_6.pt {td_ep['max_abs_diff']})")

        hist, info = train(model, d, loader, device, EPOCHS, resume=resume, on_epoch_end=_save_epoch,
                           stop_after=STOP_AFTER_EPOCH)
        results["epoch_heads"] = epoch_heads
        td = trunk_diff_vs(model, src["trunk_state_dict"])
        td_init = trunk_diff_vs(model, src_trunk)
        results["trunk_change"] = {"changed_tensors": td["changed_tensors"], "max_abs_diff": td["max_abs_diff"],
                                   "bit_identical": td["bit_identical"], "trunk_tensors": td["trunk_tensors"],
                                   "changed": td["changed"], "vs_loaded_init_max_abs_diff": td_init["max_abs_diff"],
                                   "frozen_report": frozen_report(model)}
        log("trunk change vs head_B2v6_6.pt", json.dumps(results["trunk_change"]))
        if not (td["bit_identical"] and td["max_abs_diff"] == 0.0 and td_init["max_abs_diff"] == 0.0):
            raise RuntimeError(f"v6.9: trunk changed during head-only training: {results['trunk_change']}")
        results["head_change"] = {"head_tensors_changed_vs_warm_start": sum(
            1 for k, v in model.head.state_dict().items() if not torch.equal(v.detach().cpu(), init_head[k]))}
        if info.get("stopped_after_epoch"):
            results["status"] = f"STOPPED_AFTER_EPOCH_{info['stopped_after_epoch']}"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            log("done rc 0 (stopped early; resume with V69_RESUME=1)")
            return 0
        results["pair_loss_split_by_epoch"] = [
            {"epoch": h["epoch"], "stage": h.get("stage"), "pair_loss_dlat": h.get("pair_loss_dlat"),
             "pair_loss_dyaw": h.get("pair_loss_dyaw"), "pair_rows_dlat": h.get("pair_rows_dlat"),
             "pair_rows_dyaw": h.get("pair_rows_dyaw")} for h in hist]
        results["held_curvature_gain_by_epoch"] = [
            {"epoch": h["epoch"], **(h["held_report"].get("curvature_gain") or {})} for h in hist]
        results["held_pair_loss_z130_by_epoch"] = [
            {"epoch": h["epoch"], "held_pair_loss_z130": (h.get("held_report") or {}).get("held_pair_loss_z130"),
             "n": (h.get("held_report") or {}).get("n"), "zoom": PAIR_ZOOM} for h in hist]
        results["history"], results["train"] = hist, info
        results["train_minutes"] = (time.time() - t) / 60
        train_meta = {**info, "epochs": EPOCHS, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "moving_filter": mf, "vx_jitter": results["vx_jitter"], "loss_weights": results["loss_weights"],
                      "consist_margins": results["consist_margins"], "sigma_j_deg": 1.0,
                      "target": TRAIN_TARGET, "appearance_aug": APPEARANCE_AUG,
                      "trunk": "frozen 100 %", "pure_dlat_drop": drop_info, "trunk_change": results["trunk_change"],
                      "zoom": ZOOM, "w_pair": W_PAIR,
                      "label_check": results["label_check"], "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}
        data_meta = {"shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
                     "frames_total": len(table.rows), "cached_frames": len(rows)}
        sha = save_checkpoint(WORK / HEAD_NAME, model, src_info, data_meta, train_meta, "B" if EPOCHS > STAGE_A_EPOCHS else "A")
        results["head_sha256"] = sha
        log(HEAD_NAME, "sha256", sha)
        (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
        results.update({"variant": "v6.9", "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET,
                        "target_mode": TARGET_MODE, "head": HEAD_NAME})
        if os.environ.get("V6_SKIP_STAGE1") == "1":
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
                 "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v7: kinematic head, input_zoom 1.15, mask_accel); "
                                 "Stage 2 = probe_grid PROBE_MEM_MODE=zero + Kink Guard"}, indent=1, default=float))
            log("B2 v6.9 STAGE 1 SKIPPED; wrote", VERDICT_NAME)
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
