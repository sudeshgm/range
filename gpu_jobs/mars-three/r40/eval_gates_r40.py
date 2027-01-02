"""Scene-free Gate 1 and Gate 2 evaluator for r40 BEV-KIN-REC v1 (Branch A).

Preregistration: gpu_jobs/mars-three/r40/PREREG_r40.md.
Zero references to any Range simulation scene. Public OpenScene data only.

Gate 1 (held_logs, 1,059 moving frames, comparator = r39b):
  - Suite 1 (real unwarped returns, n = 119):
      (a) median R_real >= 0.45 and sign_acc >= 0.80 on both sides
      (b) 95% bootstrap lower bound > r39b point value
      (c) side symmetry: 95% bootstrap CIs of left_start and right_start R_real overlap
  - Suite 2B (border-masked pure dlat = +-2 m, n = 576):
      (a) median R_lat_2B >= 0.50 and delta R_mask <= 0.25
      (b) 95% bootstrap LB of R_lat_2B > r39b point value AND 95% bootstrap UB of delta R_mask < r39b point value
  - Suite 3 (border-masked combined (+-2.5 m, +-6 deg), outside-of-curve, n = 88):
      (a) median R_comb >= 0.40 and divergence <= 0.15
      (b) 95% bootstrap LB of R_comb > r39b point value AND 95% bootstrap UB of divergence < r39b point value
  - kap4_gain (held moving curves |kap_gt| >= 0.10 deg/m):
      (b) only: 95% bootstrap LB > r39b point value

Gate 2 (launch_ok_public):
  - 400 public kinematic rollouts (N = 100 held moving frames: 50 straight + 50 curved |kap| >= 0.25 deg/m;
    4 starts (+-2 m, 0 deg), (+-2 m, +-5 deg); 12 steps = 6.0 s, dt = 0.5 s):
      convergence = |e_lat(t)| < 0.5 * |e_lat(0)| within t_rec = 3.0 s
      divergence = |e_lat(t)| > 3.0 m at any step <= 6.0 s
      Pass: 95% bootstrap LB of convergence > r39b point value on each side (+ and -),
            95% bootstrap UB of divergence < r39b point value,
            left/right convergence 95% CIs overlap.
  - 200 untouched OpenScene mini moving frames:
      median R_lat_2B >= 0.50 (|dlat| = 2 m) and median R_comb >= 0.40 ((+-2.5 m, +-6 deg)).
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

import comparator_r40 as CMP
import mirror_tied_model as MT
import visual_b2_model as B2
import visual_r40bevkinrec_model as R40
import visual_v63bevkin11_model as BEVKIN11
import warp_mask_r40 as WM

BOOT_N = 2000
BOOT_SEED = 40
N_STRAIGHT = 200


def token_key(tok: str) -> str:
    return hashlib.sha1(tok.encode()).hexdigest()


def arc_len(y: np.ndarray) -> float:
    pts = np.vstack([np.zeros((1, 2)), np.asarray(y, dtype=np.float64)[:, :2]])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def kap_deg_per_m(y: np.ndarray) -> float:
    return math.degrees(float(y[7, 2])) / max(arc_len(y), 1e-6)


def bootstrap_ci(vals: np.ndarray, stat_fn, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    pt = float(stat_fn(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    samples = stat_fn(vals[idx], axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return pt, float(lo), float(hi)


def bootstrap_diff_median_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED
) -> tuple[float, float, float]:
    """95% bootstrap CI for median(a) - median(b) paired over the same items."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    pt = float(np.median(a) - np.median(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return pt, float(lo), float(hi)


def ci_overlap(lo1: float, hi1: float, lo2: float, hi2: float) -> bool:
    return bool(max(lo1, lo2) <= min(hi1, hi2))


def load_stack(path: Path) -> np.ndarray:
    st = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if st is None or st.shape != (810, 480, 3):
        raise ValueError(f"bad frame {path}")
    return np.ascontiguousarray(st[:, :, ::-1])


def make_raw_view(stack: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """Raw BORDER_REPLICATE view used only to measure delta R_mask (2A vs 2B)."""
    outs = []
    for k, cam in enumerate(WM.CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        if dyaw != 0.0 or dlat != 0.0:
            img = cv2.warpPerspective(
                img, WM.perturb_homography(cam, dyaw, dlat), (480, 270),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
        r0, r1, c0, c1 = WM.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    return np.ascontiguousarray(np.concatenate(outs, axis=1)).astype(np.float32)


@torch.no_grad()
def infer_batch(
    model,
    stitches: list[np.ndarray],
    us: np.ndarray,
    bev_masks: list[torch.Tensor] | None,
    device: str,
    bs: int = 32,
) -> np.ndarray:
    """Run fp32 mirror-tied inference for either VisualR40BevKinRec or VisualV63BevKin11."""
    out = []
    is_r40 = isinstance(model, R40.VisualR40BevKinRec)
    for i in range(0, len(stitches), bs):
        batch = np.stack(stitches[i:i + bs]).astype(np.float32) / 255.0
        x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device)
        xin = MT.stitch_to_trunk_input(x).float()
        u = torch.from_numpy(np.asarray(us[i:i + bs], dtype=np.float32)).to(device)
        if is_r40 and bev_masks is not None:
            vm = torch.cat(bev_masks[i:i + bs], dim=0).to(device)
            p = model(xin, u, bev_valid_mask=vm)
        else:
            p = model(xin, u)
        out.append(p.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def build_held_eval_sets(prep_dir: Path):
    meta = pickle.load((prep_dir / "prep.pkl").open("rb"))
    files = {tok: prep_dir / rel for tok, rel in meta["files"].items()}
    held = []
    for r in meta["rows"]:
        if not r["held"]:
            continue
        y = np.asarray(r["y"], dtype=np.float64)
        u = np.asarray(r["u"], dtype=np.float64)
        if not (u[4] >= 1.5 and y[7, 0] >= 6.0):
            continue
        held.append({
            "fid": int(r["fid"]),
            "token": r["token"],
            "log": r["log"],
            "u": u,
            "y": y,
            "vx": float(u[4]),
            "x4": float(y[7, 0]),
            "y4": float(y[7, 1]),
            "psi4_deg": math.degrees(float(y[7, 2])),
            "straight_cmd": bool(u[1] == 1.0),
            "kap": kap_deg_per_m(y),
        })
    suite1 = [
        f for f in held
        if f["vx"] >= 3.0 and f["x4"] >= 12.0 and abs(f["psi4_deg"]) <= 6.0
        and 1.0 <= abs(f["y4"]) <= 4.0 and f["straight_cmd"]
    ]
    pool = [f for f in held if f["vx"] >= 3.0 and f["x4"] >= 12.0 and f["straight_cmd"]]
    straight = sorted([f for f in pool if abs(f["kap"]) < 0.10], key=lambda f: token_key(f["token"]))[:N_STRAIGHT]
    curved = sorted([f for f in pool if abs(f["kap"]) >= 0.25], key=lambda f: token_key(f["token"]))
    return files, held, suite1, straight, curved


def evaluate_gate1(
    model_r40: R40.VisualR40BevKinRec,
    prep_dir: Path,
    device: str,
    r39b_ref: dict,
    bs: int = 32,
) -> dict:
    """Evaluate Gate 1 on held_logs against preregistered diagnostic lines and r39b comparator point values."""
    CMP.validate_r39b_comparator(r39b_ref)
    files, held, suite1, straight, curved = build_held_eval_sets(prep_dir)
    sample = [("straight", f) for f in straight] + [("curved", f) for f in curved]
    stack_cache: dict[str, np.ndarray] = {}

    def get_stack(tok: str) -> np.ndarray:
        if tok not in stack_cache:
            stack_cache[tok] = load_stack(files[tok])
        return stack_cache[tok]

    # 1. Clean held moving frames (B1 imitation loss + kap4_gain)
    clean_st = [WM.warp_and_mask_stack(get_stack(f["token"]), 0.0, 0.0)[0] for f in held]
    clean_vm = [WM.symmetric_warp_mask(0.0, 0.0)[1] for _ in held]
    clean_u = np.stack([f["u"] for f in held])
    clean_y = np.stack([f["y"] for f in held])
    clean_p = infer_batch(model_r40, clean_st, clean_u, clean_vm, device, bs=bs)

    # moving_held_b1 (L1 on x, y + heading, matching B1/r39b)
    p_t = torch.from_numpy(clean_p).float()
    y_t = torch.from_numpy(clean_y).float()
    moving_held_b1 = float((p_t - y_t).abs().mean().item())

    # kap4_gain on held moving curves |kap_gt| >= 0.10 deg/m
    arc_p = B2.plan_step_lengths(p_t).sum(1).clamp(min=1e-6)
    arc_y = B2.plan_step_lengths(y_t).sum(1).clamp(min=1e-6)
    kp = (torch.rad2deg(p_t[:, 7, 2]) / arc_p).numpy()
    ky = (torch.rad2deg(y_t[:, 7, 2]) / arc_y).numpy()
    cm = (np.abs(ky) >= 0.10) & (arc_y.numpy() >= 6.0) & (clean_u[:, 4] >= 1.5)
    kap_ratios = np.abs(kp[cm]) / np.abs(ky[cm])
    kap_pt, kap_lo, kap_hi = bootstrap_ci(kap_ratios, np.median)
    kap_sign = float(np.mean(np.sign(kp[cm]) == np.sign(ky[cm])))

    # 2. Suite 1 (real unwarped returns)
    fid_to_clean = {f["fid"]: clean_p[i] for i, f in enumerate(held)}
    r_real_all, sign_all = [], []
    r_left, sign_left, r_right, sign_right = [], [], [], []
    for f in suite1:
        p = fid_to_clean[f["fid"]]
        yp, yg = float(p[7, 1]), f["y4"]
        R = yp / yg
        sok = float(np.sign(yp) == np.sign(yg))
        r_real_all.append(R)
        sign_all.append(sok)
        if -yg > 0:
            r_left.append(R)
            sign_left.append(sok)
        else:
            r_right.append(R)
            sign_right.append(sok)
    s1_pt, s1_lo, s1_hi = bootstrap_ci(np.array(r_real_all), np.median)
    s1_l_pt, s1_l_lo, s1_l_hi = bootstrap_ci(np.array(r_left), np.median)
    s1_r_pt, s1_r_lo, s1_r_hi = bootstrap_ci(np.array(r_right), np.median)
    s1_sign_l = float(np.mean(sign_left))
    s1_sign_r = float(np.mean(sign_right))
    s1_sym_ok = ci_overlap(s1_l_lo, s1_l_hi, s1_r_lo, s1_r_hi)

    # 3. Suite 2A vs 2B at |dlat| = 2.0 m
    st_2a_c, st_2a_p, st_2a_m = [], [], []
    st_2b_c, st_2b_p, st_2b_m = [], [], []
    vm_2b_c, vm_2b_p, vm_2b_m = [], [], []
    u_s2 = []
    for _, f in sample:
        stk = get_stack(f["token"])
        u_s2.append(f["u"])
        st_2a_c.append(make_raw_view(stk, 0.0, 0.0))
        st_2a_p.append(make_raw_view(stk, 0.0, 2.0))
        st_2a_m.append(make_raw_view(stk, 0.0, -2.0))
        c2b, vm = WM.warp_and_mask_stack(stk, 0.0, 0.0, mask_dyaw=0.0, mask_dlat=2.0)
        p2b, _ = WM.warp_and_mask_stack(stk, 0.0, 2.0, mask_dyaw=0.0, mask_dlat=2.0)
        m2b, _ = WM.warp_and_mask_stack(stk, 0.0, -2.0, mask_dyaw=0.0, mask_dlat=2.0)
        st_2b_c.append(c2b); st_2b_p.append(p2b); st_2b_m.append(m2b)
        vm_2b_c.append(vm); vm_2b_p.append(vm); vm_2b_m.append(vm)
    u_s2_arr = np.stack(u_s2)
    ones_vm = [torch.ones((1, 1, 33, 25), dtype=torch.float32) for _ in sample]
    p2a_c = infer_batch(model_r40, st_2a_c, u_s2_arr, ones_vm, device, bs=bs)
    p2a_p = infer_batch(model_r40, st_2a_p, u_s2_arr, ones_vm, device, bs=bs)
    p2a_m = infer_batch(model_r40, st_2a_m, u_s2_arr, ones_vm, device, bs=bs)
    p2b_c = infer_batch(model_r40, st_2b_c, u_s2_arr, vm_2b_c, device, bs=bs)
    p2b_p = infer_batch(model_r40, st_2b_p, u_s2_arr, vm_2b_p, device, bs=bs)
    p2b_m = infer_batch(model_r40, st_2b_m, u_s2_arr, vm_2b_m, device, bs=bs)

    r2a = np.concatenate([-(p2a_p[:, 7, 1] - p2a_c[:, 7, 1]) / 2.0, -(p2a_m[:, 7, 1] - p2a_c[:, 7, 1]) / (-2.0)])
    r2b = np.concatenate([-(p2b_p[:, 7, 1] - p2b_c[:, 7, 1]) / 2.0, -(p2b_m[:, 7, 1] - p2b_c[:, 7, 1]) / (-2.0)])
    r2b_pt, r2b_lo, r2b_hi = bootstrap_ci(r2b, np.median)
    dm_pt, dm_lo, dm_hi = bootstrap_diff_median_ci(r2a, r2b)

    # 4. Suite 3 severe (+-2.5 m, +-6 deg) outside-of-curve (curved frames, n = 88)
    dy6 = math.radians(6.0)
    st_3_c, st_3_p, vm_3 = [], [], []
    u_3, dls_3, dys_3 = [], [], []
    for f in curved:
        # outside of curve: dlat * kap < 0
        dl = 2.5 if f["kap"] < 0.0 else -2.5
        dy = dy6 if dl > 0 else -dy6
        stk = get_stack(f["token"])
        c3, vm = WM.warp_and_mask_stack(stk, 0.0, 0.0, mask_dyaw=dy6, mask_dlat=2.5)
        p3, _ = WM.warp_and_mask_stack(stk, dy, dl, mask_dyaw=dy6, mask_dlat=2.5)
        st_3_c.append(c3); st_3_p.append(p3); vm_3.append(vm)
        u_3.append(f["u"]); dls_3.append(dl); dys_3.append(dy)
    u_3_arr = np.stack(u_3)
    p3_c = infer_batch(model_r40, st_3_c, u_3_arr, vm_3, device, bs=bs)
    p3_p = infer_batch(model_r40, st_3_p, u_3_arr, vm_3, device, bs=bs)

    r3_vals, div3_vals = [], []
    for i in range(len(curved)):
        dl, dy = dls_3[i], dys_3[i]
        x4, y4 = float(p3_p[i, 7, 0]), float(p3_p[i, 7, 1])
        x4c, y4c = float(p3_c[i, 7, 0]), float(p3_c[i, 7, 1])
        y_road = dl + x4 * math.sin(dy) + y4 * math.cos(dy)
        e0 = dl + x4c * math.sin(dy)
        e_end = y_road - y4c
        r3_vals.append(1.0 - e_end / e0 if abs(e0) > 1e-6 else float("nan"))
        div3_vals.append(float(abs(e_end) > abs(dl)))
    r3_pt, r3_lo, r3_hi = bootstrap_ci(np.array(r3_vals), np.median)
    d3_pt, d3_lo, d3_hi = bootstrap_ci(np.array(div3_vals), np.mean)

    # Preregistered checks against diagnostic line (a) AND r39b bootstrap (b)
    checks_result = {
        "moving_held_b1": moving_held_b1,
        "kap4_gain": {"pt": kap_pt, "ci95": [kap_lo, kap_hi], "sign_match": kap_sign, "n": int(cm.sum())},
        "suite1": {
            "all": {"pt": s1_pt, "ci95": [s1_lo, s1_hi], "n": len(r_real_all)},
            "left_start": {"pt": s1_l_pt, "ci95": [s1_l_lo, s1_l_hi], "sign_acc": s1_sign_l, "n": len(r_left)},
            "right_start": {"pt": s1_r_pt, "ci95": [s1_r_lo, s1_r_hi], "sign_acc": s1_sign_r, "n": len(r_right)},
            "side_ci_overlap": s1_sym_ok,
        },
        "suite2B": {
            "median_R_lat_2B": {"pt": r2b_pt, "ci95": [r2b_lo, r2b_hi]},
            "delta_R_mask": {"pt": dm_pt, "ci95": [dm_lo, dm_hi]},
        },
        "suite3_outside": {
            "median_R_comb": {"pt": r3_pt, "ci95": [r3_lo, r3_hi]},
            "divergence": {"pt": d3_pt, "ci95": [d3_lo, d3_hi]},
            "n": len(curved),
        },
        "r39b_ref": r39b_ref,
    }
    checks_result["checks"] = CMP.gate1_checks(checks_result, r39b_ref)
    checks_result["gate1_pass"] = bool(all(checks_result["checks"].values()))
    return checks_result


def _run_public_rollouts(model, frames: list[dict], files: dict[str, Path], device: str, bs: int = 32) -> dict:
    """400 public kinematic rollouts: 100 frames (50 straight + 50 curved) x 4 starts x 12 steps (6.0 s, dt = 0.5 s).
    Convergence: |e_lat(t)| < 0.5 * |e_lat(0)| within t_rec = 3.0 s (steps 1..6).
    Divergence: |e_lat(t)| > 3.0 m at any step <= 6.0 s (steps 1..12)."""
    starts = [
        ("left", 2.0, 0.0),
        ("right", -2.0, 0.0),
        ("left", 2.0, math.radians(5.0)),
        ("right", -2.0, math.radians(-5.0)),
    ]
    stacks = {f["token"]: load_stack(files[f["token"]]) for f in frames}
    state = []
    for f in frames:
        for side, dl0, dy0 in starts:
            state.append({
                "f": f,
                "side": side,
                "e_lat0": dl0,
                "e_lat": dl0,
                "e_yaw": dy0,
                "conv": False,
                "div": abs(dl0) > 3.0,
            })

    for step in range(1, 13):
        st_list, vm_list, u_list = [], [], []
        for s in state:
            # Clamp homography warp to +-3.5 m, +-15 deg to avoid singular projections after divergence
            dl_w = max(-3.5, min(3.5, s["e_lat"]))
            dy_w = max(-math.radians(15.0), min(math.radians(15.0), s["e_yaw"]))
            st, vm = WM.warp_and_mask_stack(stacks[s["f"]["token"]], dy_w, dl_w)
            st_list.append(st); vm_list.append(vm); u_list.append(s["f"]["u"])
        plans = infer_batch(model, st_list, np.stack(u_list), vm_list, device, bs=bs)
        for s, p in zip(state, plans):
            # Advance by first 0.5 s step relative to clean road tangent
            dx, dy_ego, dpsi = float(p[0, 0]), float(p[0, 1]), float(p[0, 2])
            s["e_lat"] = s["e_lat"] + dx * math.sin(s["e_yaw"]) + dy_ego * math.cos(s["e_yaw"])
            s["e_yaw"] = s["e_yaw"] + dpsi
            if step <= 6 and abs(s["e_lat"]) < 0.5 * abs(s["e_lat0"]):
                s["conv"] = True
            if abs(s["e_lat"]) > 3.0:
                s["div"] = True

    conv_l = np.array([float(s["conv"]) for s in state if s["side"] == "left"])
    conv_r = np.array([float(s["conv"]) for s in state if s["side"] == "right"])
    div_all = np.array([float(s["div"]) for s in state])
    return {
        "n_rollouts": len(state),
        "conv_left": bootstrap_ci(conv_l, np.mean),
        "conv_right": bootstrap_ci(conv_r, np.mean),
        "divergence": bootstrap_ci(div_all, np.mean),
    }


def require_mini_frames(mini_frames, mini_files, required: int = 200) -> None:
    """Gate 2 cannot run or pass without 200 distinct, readable mini frames."""
    if not mini_frames or not mini_files:
        raise RuntimeError(f"Gate 2 requires {required} mini frames; mini data is missing")
    tokens = [f["token"] for f in mini_frames]
    if len(tokens) < required:
        raise RuntimeError(f"Gate 2 requires {required} mini frames; got {len(tokens)}")
    if len(set(tokens)) != len(tokens):
        raise RuntimeError("Gate 2 mini frames contain duplicate tokens")
    missing = [t for t in tokens if t not in mini_files or not Path(mini_files[t]).is_file()]
    if missing:
        raise RuntimeError(f"Gate 2 mini images missing for {len(missing)} frames, e.g. {missing[0]}")


def evaluate_gate2(
    model_r40: R40.VisualR40BevKinRec,
    model_r39b: BEVKIN11.VisualV63BevKin11,
    prep_dir: Path,
    device: str,
    mini_frames: list[dict] | None = None,
    mini_files: dict[str, Path] | None = None,
    bs: int = 32,
) -> dict:
    """Evaluate Gate 2 (launch_ok_public): 400 public kinematic rollouts vs r39b + 200 untouched mini frames."""
    require_mini_frames(mini_frames, mini_files)
    files, _held, _s1, straight, curved = build_held_eval_sets(prep_dir)
    rollout_frames = straight[:50] + curved[:50]
    r40_ro = _run_public_rollouts(model_r40, rollout_frames, files, device, bs=bs)
    r39_ro = _run_public_rollouts(model_r39b, rollout_frames, files, device, bs=bs)

    cl_pt, cl_lo, cl_hi = r40_ro["conv_left"]
    cr_pt, cr_lo, cr_hi = r40_ro["conv_right"]
    dv_pt, dv_lo, dv_hi = r40_ro["divergence"]

    rollout_checks = {
        "conv_left_beats_r39b": bool(cl_lo > r39_ro["conv_left"][0]),
        "conv_right_beats_r39b": bool(cr_lo > r39_ro["conv_right"][0]),
        "divergence_below_r39b": bool(dv_hi < r39_ro["divergence"][0]),
        "conv_side_ci_overlap": bool(ci_overlap(cl_lo, cl_hi, cr_lo, cr_hi)),
    }

    mini_out = {"evaluated": False}
    mini_ok = False
    if mini_frames and mini_files:
        mf = mini_frames[:200]
        dy6 = math.radians(6.0)
        st_c2, st_p2, st_m2, vm2 = [], [], [], []
        st_c3, st_p3, st_m3, vm3 = [], [], [], []
        us = []
        for f in mf:
            stk = load_stack(mini_files[f["token"]])
            us.append(f["u"])
            c2, v2 = WM.warp_and_mask_stack(stk, 0.0, 0.0, mask_dyaw=0.0, mask_dlat=2.0)
            p2, _ = WM.warp_and_mask_stack(stk, 0.0, 2.0, mask_dyaw=0.0, mask_dlat=2.0)
            m2, _ = WM.warp_and_mask_stack(stk, 0.0, -2.0, mask_dyaw=0.0, mask_dlat=2.0)
            st_c2.append(c2); st_p2.append(p2); st_m2.append(m2); vm2.append(v2)
            c3, v3 = WM.warp_and_mask_stack(stk, 0.0, 0.0, mask_dyaw=dy6, mask_dlat=2.5)
            p3, _ = WM.warp_and_mask_stack(stk, dy6, 2.5, mask_dyaw=dy6, mask_dlat=2.5)
            m3, _ = WM.warp_and_mask_stack(stk, -dy6, -2.5, mask_dyaw=dy6, mask_dlat=2.5)
            st_c3.append(c3); st_p3.append(p3); st_m3.append(m3); vm3.append(v3)
        u_arr = np.stack(us)
        pc2 = infer_batch(model_r40, st_c2, u_arr, vm2, device, bs=bs)
        pp2 = infer_batch(model_r40, st_p2, u_arr, vm2, device, bs=bs)
        pm2 = infer_batch(model_r40, st_m2, u_arr, vm2, device, bs=bs)
        r2_mini = np.concatenate([-(pp2[:, 7, 1] - pc2[:, 7, 1]) / 2.0, -(pm2[:, 7, 1] - pc2[:, 7, 1]) / (-2.0)])
        pc3 = infer_batch(model_r40, st_c3, u_arr, vm3, device, bs=bs)
        pp3 = infer_batch(model_r40, st_p3, u_arr, vm3, device, bs=bs)
        pm3 = infer_batch(model_r40, st_m3, u_arr, vm3, device, bs=bs)
        r3_mini = []
        for i in range(len(mf)):
            for dl, dy, pp in ((2.5, dy6, pp3[i]), (-2.5, -dy6, pm3[i])):
                y_road = dl + float(pp[7, 0]) * math.sin(dy) + float(pp[7, 1]) * math.cos(dy)
                e0 = dl + float(pc3[i, 7, 0]) * math.sin(dy)
                e_end = y_road - float(pc3[i, 7, 1])
                r3_mini.append(1.0 - e_end / e0 if abs(e0) > 1e-6 else float("nan"))
        m_r2 = float(np.nanmedian(r2_mini))
        m_r3 = float(np.nanmedian(r3_mini))
        mini_ok = bool(m_r2 >= 0.50 and m_r3 >= 0.40)
        mini_out = {"evaluated": True, "n": len(mf), "median_R_lat_2B": m_r2, "median_R_comb": m_r3, "pass": mini_ok}

    launch_ok = bool(all(rollout_checks.values()) and mini_ok)
    return {
        "rollouts_r40": {
            "conv_left": {"pt": cl_pt, "ci95": [cl_lo, cl_hi]},
            "conv_right": {"pt": cr_pt, "ci95": [cr_lo, cr_hi]},
            "divergence": {"pt": dv_pt, "ci95": [dv_lo, dv_hi]},
        },
        "rollouts_r39b": {
            "conv_left_pt": r39_ro["conv_left"][0],
            "conv_right_pt": r39_ro["conv_right"][0],
            "divergence_pt": r39_ro["divergence"][0],
        },
        "rollout_checks": rollout_checks,
        "mini": mini_out,
        "launch_ok_public": launch_ok,
    }
