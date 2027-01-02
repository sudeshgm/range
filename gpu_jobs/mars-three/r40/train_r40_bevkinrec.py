"""Branch A trainer for r40 BEV-KIN-REC v1 (frozen B2 v6.3 trunk, public OpenScene only).

Preregistration: gpu_jobs/mars-three/r40/PREREG_r40.md.
Design: /workspace/idea_creator/research/range_iter/r40_design_20270102.md (with revised constants).

Memory note: Streams the frozen B2 v6.3 ViT-S/14 trunk on GPU inside torch.no_grad()
instead of caching 77 GiB of patch tokens in host RAM. Peak host RAM stays < 12 GiB,
fitting g2-standard-8 (32 GiB RAM, 1x NVIDIA L4 24 GiB VRAM).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
MARS_THREE = HERE.parent
if str(MARS_THREE) not in sys.path:
    sys.path.insert(0, str(MARS_THREE))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import comparator_r40 as CMP
import eval_gates_r40 as EV
import mirror_tied_model as MT
import visual_b2_model as B2
import visual_r40bevkinrec_model as R40
import visual_v63bevkin11_model as BEVKIN11
import warp_mask_r40 as WM

TRUNK_MODEL_ID = "timm/vit_small_patch14_dinov2.lvd142m"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"

MOVE_VX_MIN = 1.5
MOVE_X4_MIN = 6.0
CURVED_KAP_DEG_M = 0.25
STRAIGHT_KAP_DEG_M = 0.10
T_REC = R40.T_REC
L_FLOOR = T_REC * MOVE_VX_MIN  # 4.5 m

# 18 preregistered perturbations (dyaw_deg, dlat_m)
PERTURB_R40 = [
    (-2.0, -0.5), (2.0, 0.5),
    (-3.0, -1.0), (3.0, 1.0),
    (-4.0, -1.5), (4.0, 1.5),
    (-5.0, -2.0), (5.0, 2.0),
    (-6.0, -2.5), (6.0, 2.5),
    (0.0, -1.0), (0.0, 1.0),
    (0.0, -2.0), (0.0, 2.0),
    (0.0, -2.5), (0.0, 2.5),
    (-5.0, 0.0), (5.0, 0.0),
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def transform_gt_plan(y_clean: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """Exact ground-truth plan in the perturbed ego frame (shifted by dlat, rotated by dyaw)."""
    x = y_clean[:, 0]
    y = y_clean[:, 1] - dlat
    c, s = math.cos(dyaw), math.sin(dyaw)
    xp = c * x + s * y
    yp = -s * x + c * y
    psip = y_clean[:, 2] - dyaw
    return np.stack([xp, yp, psip], axis=-1).astype(np.float32)


def gt_kap_ramp(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute target road curvature kap (rad/m) and ramp (rad/m^2) from ground-truth 8-step plan."""
    ds = B2.plan_step_lengths(y)
    s_cum = torch.cumsum(ds, dim=1).clamp(min=1e-3)
    s_total = s_cum[:, -1].clamp(min=1e-3)
    kap = (y[:, 7, 2] / s_total).clamp(-R40.K_SCALE, R40.K_SCALE)
    kap_mid = y[:, 3, 2] / s_cum[:, 3].clamp(min=1e-3)
    ramp = ((kap - kap_mid) / (0.5 * s_total).clamp(min=1e-3)).clamp(-R40.RAMP_SCALE, R40.RAMP_SCALE)
    return kap, ramp


def compute_public_constants(meta: dict) -> dict:
    train_rows, held_rows = [], []
    n_curved = 0
    n_noncurved = 0
    n_straight = 0
    held_over_kscale = 0
    train_max_kap = 0.0
    held_max_kap = 0.0

    for r in meta["rows"]:
        y = np.asarray(r["y"], dtype=np.float64)
        u = np.asarray(r["u"], dtype=np.float64)
        if not (u[4] >= MOVE_VX_MIN and y[7, 0] >= MOVE_X4_MIN):
            continue
        arc = EV.arc_len(y)
        kap_rad = abs(float(y[7, 2])) / max(arc, 1e-6)
        kap_deg = math.degrees(kap_rad)
        if r["held"]:
            held_rows.append(r)
            held_max_kap = max(held_max_kap, kap_rad)
            if kap_rad > R40.K_SCALE:
                held_over_kscale += 1
        else:
            train_rows.append(r)
            train_max_kap = max(train_max_kap, kap_rad)
            if kap_deg >= CURVED_KAP_DEG_M:
                n_curved += 1
            else:
                n_noncurved += 1
            if kap_deg < STRAIGHT_KAP_DEG_M:
                n_straight += 1

    curve_weight = n_noncurved / max(n_curved, 1)
    return {
        "n_train_moving": len(train_rows),
        "n_held_moving": len(held_rows),
        "n_train_curved": n_curved,
        "n_train_noncurved": n_noncurved,
        "n_train_straight_lt_010": n_straight,
        "curve_weight": curve_weight,
        "curve_weight_strict_straight_ratio": n_straight / max(n_curved, 1),
        "K_SCALE_rad_m": R40.K_SCALE,
        "E_LAT_MAX_m": R40.E_LAT_MAX,
        "E_YAW_MAX_deg": math.degrees(R40.E_YAW_MAX),
        "t_rec_s": T_REC,
        "L_FLOOR_m": L_FLOOR,
        "train_moving_max_kap_rad_m": train_max_kap,
        "held_moving_max_kap_rad_m": held_max_kap,
        "held_moving_over_K_SCALE": held_over_kscale,
        "train_rows": train_rows,
        "held_rows": held_rows,
    }


def make_batch_views(
    batch_rows: list[dict],
    files: dict[str, Path],
    n_pert: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    apply_jitter: bool = True,
):
    st_clean, vm_clean, u_clean, y_clean, is_curved = [], [], [], [], []
    st_pert, vm_pert, u_pert, y_pert, dlat_t, dyaw_t, parent_idx = [], [], [], [], [], [], []

    for b_idx, r in enumerate(batch_rows):
        stk = EV.load_stack(files[r["token"]])
        u = np.asarray(r["u"], dtype=np.float32)
        y = np.asarray(r["y"], dtype=np.float32)
        kap_deg = abs(EV.kap_deg_per_m(y))
        curved_flag = 1.0 if kap_deg >= CURVED_KAP_DEG_M else 0.0

        c_st, c_vm = WM.warp_and_mask_stack(stk, 0.0, 0.0)
        # photometric jitter is applied on tensor batch in compute_r40_loss
        st_clean.append(c_st); vm_clean.append(c_vm)
        u_clean.append(u); y_clean.append(y); is_curved.append(curved_flag)

        chosen = rng.sample(PERTURB_R40, k=n_pert)
        for dy_deg, dl in chosen:
            dy = math.radians(dy_deg)
            p_st, p_vm = WM.warp_and_mask_stack(stk, dy, dl)
            # photometric jitter is applied on tensor batch in compute_r40_loss
            st_pert.append(p_st); vm_pert.append(p_vm)
            u_pert.append(u)
            y_pert.append(transform_gt_plan(y, dy, dl))
            dlat_t.append(dl); dyaw_t.append(dy); parent_idx.append(b_idx)

    return {
        "st_clean": np.stack(st_clean),
        "vm_clean": torch.cat(vm_clean, dim=0),
        "u_clean": np.stack(u_clean),
        "y_clean": np.stack(y_clean),
        "is_curved": np.array(is_curved, dtype=np.float32),
        "st_pert": np.stack(st_pert),
        "vm_pert": torch.cat(vm_pert, dim=0),
        "u_pert": np.stack(u_pert),
        "y_pert": np.stack(y_pert),
        "dlat": np.array(dlat_t, dtype=np.float32),
        "dyaw": np.array(dyaw_t, dtype=np.float32),
        "parent_idx": np.array(parent_idx, dtype=np.int64),
    }


def compute_r40_loss(
    model: R40.VisualR40BevKinRec,
    batch: dict,
    curve_weight: float,
    device: str,
    np_rng: np.random.Generator | None = None,
    apply_jitter: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute all 6 preregistered r40 Branch A losses with frozen trunk under torch.no_grad()."""
    _rng = np_rng if np_rng is not None else np.random.default_rng()
    def prep_x(arr: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2).to(device, non_blocking=True)
        if apply_jitter:
            x = WM.apply_photometric_jitter(x, WM.sample_photometric_params(_rng))
        return MT.stitch_to_trunk_input(x).float()

    x_c = prep_x(batch["st_clean"])
    x_p = prep_x(batch["st_pert"])
    vm_c = batch["vm_clean"].to(device, non_blocking=True)
    vm_p = batch["vm_pert"].to(device, non_blocking=True)
    u_c = torch.from_numpy(batch["u_clean"]).to(device, non_blocking=True)
    u_p = torch.from_numpy(batch["u_pert"]).to(device, non_blocking=True)
    y_c = torch.from_numpy(batch["y_clean"]).to(device, non_blocking=True)
    y_p = torch.from_numpy(batch["y_pert"]).to(device, non_blocking=True)
    is_curved = torch.from_numpy(batch["is_curved"]).to(device, non_blocking=True)
    dlat = torch.from_numpy(batch["dlat"]).to(device, non_blocking=True)
    dyaw = torch.from_numpy(batch["dyaw"]).to(device, non_blocking=True)
    pidx = torch.from_numpy(batch["parent_idx"]).to(device, non_blocking=True)

    # Frozen trunk forward (no gradients through trunk)
    with torch.no_grad():
        tok_c = model.tokens(x_c)
        tok_cm = model.tokens(torch.flip(x_c, dims=[-1]))
        tok_p = model.tokens(x_p)
        tok_pm = model.tokens(torch.flip(x_p, dims=[-1]))

    # Trainable head forward (exact mirror-tie)
    parts_c = model.head.parts(tok_c, tok_cm, u_c, mask_accel=True, bev_valid_mask=vm_c)
    parts_p = model.head.parts(tok_p, tok_pm, u_p, mask_accel=True, bev_valid_mask=vm_p)
    plan_c = R40.integrate_hermite_unicycle(
        parts_c["ds"], parts_c["kap_road"], parts_c["ramp_road"],
        parts_c["e_lat"], parts_c["e_yaw"], parts_c["dpsi_bias"],
    )
    plan_p = R40.integrate_hermite_unicycle(
        parts_p["ds"], parts_p["kap_road"], parts_p["ramp_road"],
        parts_p["e_lat"], parts_p["e_yaw"], parts_p["dpsi_bias"],
    )
    z0_c = torch.zeros_like(parts_c["e_lat"])
    plan_geom_c = R40.integrate_hermite_unicycle(
        parts_c["ds"], parts_c["kap_road"], parts_c["ramp_road"], z0_c, z0_c, parts_c["dpsi_bias"],
    )

    # 1. L_imit: weighted imitation on clean + perturbed
    w_curve_c = 1.0 + (curve_weight - 1.0) * is_curved
    w_curve_p = w_curve_c[pidx]

    def imit_err(pred: torch.Tensor, tgt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ex = (pred[:, :, 0] - tgt[:, :, 0]).abs().mean(dim=1)
        ey = 1.5 * (pred[:, :, 1] - tgt[:, :, 1]).abs().mean(dim=1)
        ep = 1.0 * (pred[:, :, 2] - tgt[:, :, 2]).abs().mean(dim=1)
        return ((ex + ey + ep) * w).mean()

    l_imit = 1.0 * imit_err(plan_c, y_c, w_curve_c) + 0.7 * imit_err(plan_p, y_p, w_curve_p)

    # 2. L_pair: counterfactual pairing loss on delta plan (pert - clean)
    dp_pred = plan_p - plan_c[pidx]
    dp_tgt = y_p - y_c[pidx]
    l_pair = (
        (dp_pred[:, :, 0] - dp_tgt[:, :, 0]).abs().mean()
        + 1.5 * (dp_pred[:, :, 1] - dp_tgt[:, :, 1]).abs().mean()
        + 1.0 * (dp_pred[:, :, 2] - dp_tgt[:, :, 2]).abs().mean()
    )

    # 3. L_ego_state: Huber supervision on (e_lat, e_yaw) for perturbed rows (+ zero on clean)
    l_ego = (
        F.smooth_l1_loss(parts_p["e_lat"], dlat, beta=0.25)
        + 2.0 * F.smooth_l1_loss(parts_p["e_yaw"], dyaw, beta=0.05)
        + 0.25 * F.smooth_l1_loss(parts_c["e_lat"], torch.zeros_like(parts_c["e_lat"]), beta=0.25)
        + 0.50 * F.smooth_l1_loss(parts_c["e_yaw"], torch.zeros_like(parts_c["e_yaw"]), beta=0.05)
    )

    # 4. L_kap_inv: road curvature invariance across perturbations
    l_kinv = (
        F.mse_loss(parts_p["kap_road"], parts_c["kap_road"][pidx].detach()) * 100.0
        + 0.5 * F.mse_loss(parts_p["ramp_road"], parts_c["ramp_road"][pidx].detach()) * 1000.0
    )

    # 5. L_curv: road curvature & ramp supervision on clean ground truth
    kap_gt, ramp_gt = gt_kap_ramp(y_c)
    l_curv = (
        2.0 * (F.smooth_l1_loss(parts_c["kap_road"], kap_gt, beta=0.01, reduction="none") * w_curve_c).mean() * 20.0
        + (F.smooth_l1_loss(parts_c["ramp_road"], ramp_gt, beta=0.002, reduction="none") * w_curve_c).mean() * 50.0
    )

    # 6. L_consist + L_smooth
    l_consist = F.smooth_l1_loss(plan_geom_c, y_c, beta=0.25)
    d2_c = (plan_c[:, 2:, :2] - 2.0 * plan_c[:, 1:-1, :2] + plan_c[:, :-2, :2]).pow(2).mean()
    d2_p = (plan_p[:, 2:, :2] - 2.0 * plan_p[:, 1:-1, :2] + plan_p[:, :-2, :2]).pow(2).mean()
    l_smooth = d2_c + d2_p

    total = l_imit + 0.7 * l_pair + 1.0 * l_ego + 1.0 * l_kinv + 0.5 * l_curv + 0.25 * l_consist + 0.05 * l_smooth
    stats = {
        "total": float(total.item()),
        "imit": float(l_imit.item()),
        "pair": float(l_pair.item()),
        "ego": float(l_ego.item()),
        "kinv": float(l_kinv.item()),
        "curv": float(l_curv.item()),
        "consist": float(l_consist.item()),
    }
    return total, stats


def save_head_checkpoint(model: R40.VisualR40BevKinRec, path: Path, extra_meta: dict) -> str:
    payload = {
        "format": R40.HEAD_FORMAT,
        "arm": R40.ARM,
        "symmetric": True,
        "input_zoom": R40.INPUT_ZOOM,
        "train_zoom": R40.TRAIN_ZOOM,
        "mask_accel": True,
        "distillation": False,
        "teacher": None,
        "torch_version": str(torch.__version__),
        "trunk": {"model_id": TRUNK_MODEL_ID, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256},
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "trunk_state_dict": {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()},
        "constants": {
            "K_SCALE": R40.K_SCALE,
            "RAMP_SCALE": R40.RAMP_SCALE,
            "E_LAT_MAX": R40.E_LAT_MAX,
            "E_YAW_MAX_DEG": math.degrees(R40.E_YAW_MAX),
            "T_REC": R40.T_REC,
            "L_FLOOR": R40.L_FLOOR,
        },
        "meta": extra_meta,
    }
    torch.save(payload, str(path))
    return sha256_file(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-dir", required=True, type=Path)
    ap.add_argument("--b2-head", required=True, type=Path)
    ap.add_argument("--r39b-head", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--mini-prep-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-pert", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    r39b_ref = CMP.load_r39b_comparator()
    if sha256_file(args.r39b_head) != CMP.R39B_HEAD_SHA256:
        raise RuntimeError('r39b comparator head SHA256 mismatch')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    meta = pickle.load((args.prep_dir / "prep.pkl").open("rb"))
    files = {tok: args.prep_dir / rel for tok, rel in meta["files"].items()}
    consts = compute_public_constants(meta)
    train_rows = consts.pop("train_rows")
    consts.pop("held_rows")
    print("[r40] public constants:", json.dumps(consts, indent=2), flush=True)

    ck_b2 = torch.load(args.b2_head, map_location="cpu", weights_only=True)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(ck_b2["trunk_state_dict"], strict=True)
    for p in trunk.parameters():
        p.requires_grad_(False)
    head = R40.R40BevKinRecHead()
    model = R40.VisualR40BevKinRec(trunk, head, mask_accel=True).to(args.device).float()
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[r40] trainable params (head only): {n_train_params:,}", flush=True)

    ck_39 = torch.load(args.r39b_head, map_location="cpu", weights_only=True)
    trunk_39 = B2.TrainableTrunk(None, k=0)
    trunk_39.load_state_dict(ck_39["trunk_state_dict"], strict=True)
    head_39 = BEVKIN11.V63BevKin11Head()
    head_39.load_state_dict(ck_39["state_dict"], strict=True)
    model_r39b = BEVKIN11.VisualV63BevKin11(trunk_39, head_39, mask_accel=True).to(args.device).float().eval()

    mini_path = args.mini_prep_dir / "prep.pkl"
    if not mini_path.is_file():
        raise RuntimeError(f"Gate 2 mini data missing: {mini_path}")
    with mini_path.open("rb") as fh:
        mmeta = pickle.load(fh)
    mini_files = {tok: args.mini_prep_dir / rel for tok, rel in mmeta["files"].items()}
    mini_frames = [
        {"token": r["token"], "u": np.asarray(r["u"], dtype=np.float64), "y": np.asarray(r["y"], dtype=np.float64)}
        for r in mmeta["rows"]
        if float(r["u"][4]) >= MOVE_VX_MIN and float(r["y"][7, 0]) >= MOVE_X4_MIN
    ]
    mini_frames.sort(key=lambda f: EV.token_key(f["token"]))
    EV.require_mini_frames(mini_frames, mini_files)
    used_logs = {r["log"] for r in meta["rows"]}
    overlapping = {r.get("log") for r in mmeta["rows"]} & used_logs
    if overlapping or any(not r.get("log") for r in mmeta["rows"]):
        raise RuntimeError(f"Gate 2 mini logs overlap training/held data or are missing: {sorted(x for x in overlapping if x)}")
    if set(mini_files) & set(meta["files"]):
        raise RuntimeError("Gate 2 mini frames overlap training/held data")
    print(f"[r40] loaded {len(mini_frames)} untouched mini moving frames for Gate 2", flush=True)
    print("[r40] preregistered r39b comparator:", json.dumps(r39b_ref), flush=True)

    opt = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * math.ceil(len(train_rows) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.05)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    history = []
    passing_epochs = []

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        model.trunk.eval()
        order = list(train_rows)
        rng.shuffle(order)
        ep_losses = []

        for step_i in range(0, len(order), args.batch_size):
            batch_rows = order[step_i:step_i + args.batch_size]
            batch = make_batch_views(batch_rows, files, args.n_pert, rng, np_rng, apply_jitter=True)
            opt.zero_grad(set_to_none=True)
            loss, stats = compute_r40_loss(model, batch, consts["curve_weight"], args.device, np_rng=np_rng, apply_jitter=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_losses.append(stats)

        mean_loss = {k: float(np.mean([d[k] for d in ep_losses])) for k in ep_losses[0]}
        model.eval()
        ckpt_path = args.out_dir / f"head_R40BEVKINREC_ep{ep:02d}.pt"
        ckpt_sha = save_head_checkpoint(model, ckpt_path, {"epoch": ep, "seed": args.seed, "constants": consts})

        g1 = EV.evaluate_gate1(model, args.prep_dir, args.device, r39b_ref, bs=32)
        g2 = None
        if g1["gate1_pass"] or ep == args.epochs:
            g2 = EV.evaluate_gate2(model, model_r39b, args.prep_dir, args.device, mini_frames, mini_files, bs=32)

        rec = {
            "epoch": ep,
            "elapsed_s": round(time.time() - t0, 1),
            "train_loss": mean_loss,
            "ckpt_file": ckpt_path.name,
            "ckpt_sha256": ckpt_sha,
            "gate1": g1,
            "gate2": g2,
        }
        history.append(rec)
        if g1["gate1_pass"] and g2 is not None and g2["launch_ok_public"]:
            passing_epochs.append(rec)

        print(
            f"[r40 ep{ep:02d}] loss={mean_loss['total']:.4f} held_b1={g1['moving_held_b1']:.4f} "
            f"kap4={g1['kap4_gain']['pt']:.3f} S1={g1['suite1']['all']['pt']:.3f} "
            f"S2B={g1['suite2B']['median_R_lat_2B']['pt']:.3f} dM={g1['suite2B']['delta_R_mask']['pt']:.3f} "
            f"S3={g1['suite3_outside']['median_R_comb']['pt']:.3f} div3={g1['suite3_outside']['divergence']['pt']:.3f} "
            f"G1={g1['gate1_pass']} G2={g2['launch_ok_public'] if g2 else 'skipped'}",
            flush=True,
        )

    selected = None
    if passing_epochs:
        passing_epochs.sort(key=lambda r: r["gate1"]["moving_held_b1"])
        selected = passing_epochs[0]
        src = args.out_dir / selected["ckpt_file"]
        dst = args.out_dir / "head_R40BEVKINREC.pt"
        dst.write_bytes(src.read_bytes())

    summary = {
        "architecture": "r40_BEV_KIN_REC_v1_BranchA",
        "constants": consts,
        "r39b_ref": r39b_ref,
        "prereg_sha256": CMP.PREREG_SHA256,
        "b2_head_sha256": sha256_file(args.b2_head),
        "r39b_head_sha256": sha256_file(args.r39b_head),
        "selected_epoch": selected["epoch"] if selected else None,
        "selected_ckpt_sha256": selected["ckpt_sha256"] if selected else None,
        "launch_ok_public": bool(selected is not None),
        "epochs": history,
    }
    (args.out_dir / "r40_train_summary.json").write_text(json.dumps(summary, indent=2))
    print("[r40] DONE launch_ok_public =", summary["launch_ok_public"], "selected_epoch =", summary["selected_epoch"], flush=True)


if __name__ == "__main__":
    main()
