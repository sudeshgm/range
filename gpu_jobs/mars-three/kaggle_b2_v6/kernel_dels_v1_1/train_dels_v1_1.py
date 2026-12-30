#!/usr/bin/env python3
"""DEL-S v1.1 (r25): frozen DINOv2 ViT-S/14 ego-lift with a spatial readout.

Spec: Idea Creator's range_iter/r25_dino_ego_lift_spatial_readout_20261231.md.
Built from ELR-TW v1 (r24, 36256a48). Kept: ELR ego-ground lift, curve-only outputs, bounded odd command bias,
mirror tie, r24 turn-weighted curve loss, dyaw-only augmentation, appearance aug, held-only selection.
Changed: end-to-end ResNet-34 -> frozen public timm vit_small_patch14_dinov2.lvd142m; global average pool ->
adaptive average pool 5 x 4, Linear 1280 -> 128, GELU.
DEL-S v1.1: turn-weighted clean-curve loss only on clean rows (cond 0); fp16 token cache cast to fp32 for compute.
Token cache: unaugmented DINOv2 patch tokens (view and mirror) are computed once per view after prep and reused
for held evaluation and for training samples whose appearance transform is the identity. Samples with a
non-identity appearance transform run the frozen backbone on the augmented pixels, so appearance aug stays as r24.
"""
from __future__ import annotations

import gc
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

_DEFAULT_OUT = "/kaggle/working" if Path("/kaggle").is_dir() else str(Path.cwd() / "dels_v1_1_out")
OUT = Path(os.environ.get("ELR_OUT", os.environ.get("V6_OUT", _DEFAULT_OUT)))
TMP = Path(os.environ.get("ELR_TMP", os.environ.get("V6_TMP", "/tmp/dels_v1_1_tmp")))

if "train_b1" not in sys.modules:
    _JOB = Path(__file__).resolve().parent.parent.parent
    for _p in (_JOB, _JOB / "kaggle_b1", _JOB / "kaggle_b2"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT
import train_b1 as B1
import train_b2_v5 as T5
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_dels_model as DELS

T5.OUT = OUT
T5.TMP = TMP
T5.FRAMES = TMP / "frames"

# Local OpenScene data overrides (no-HF-access runs on GCP / Modal / local)
LOCAL_META_TGZ = os.environ.get("ELR_META_TGZ")
LOCAL_META_DIR = os.environ.get("ELR_META_DIR")
LOCAL_SHARD_DIR = os.environ.get("ELR_SHARD_DIR")
LOCAL_TIMM_WEIGHTS = os.environ.get("ELR_TIMM_WEIGHTS", "").strip() or None
if LOCAL_META_TGZ:
    def _download_metadata_local(tgz: Path, attempts: int = 3) -> None:
        import shutil as _sh
        _sh.copyfile(LOCAL_META_TGZ, tgz)
    T5.download_metadata = _download_metadata_local

_T5_PREPARE_SHARD = T5.prepare_shard


def prepare_shard_local(i: int, logs, samples_by_log, store):
    """Prepare OpenScene camera shard i from ELR_SHARD_DIR (same contract as T5.prepare_shard)."""
    import shutil as _sh
    import subprocess as _sp

    src = Path(LOCAL_SHARD_DIR) / f"openscene_sensor_trainval_camera_{i}.tgz"
    if not src.is_file():
        raise FileNotFoundError(f"ELR_SHARD_DIR: {src} not found")
    _real_run = T5.subprocess.run

    def _run(cmd, *a, **kw):
        if isinstance(cmd, str) and cmd.startswith("curl ") and f"shard_{i}.tgz" in cmd:
            _sh.copyfile(src, T5.TMP / f"shard_{i}.tgz")
            return _sp.CompletedProcess(cmd, 0)
        return _real_run(cmd, *a, **kw)

    saved = T5.subprocess.run
    T5.subprocess.run = _run
    try:
        return _T5_PREPARE_SHARD(i, logs, samples_by_log, store)
    finally:
        T5.subprocess.run = saved


def stream_metadata_local_dir() -> dict:
    import pickle

    d = Path(LOCAL_META_DIR)
    kept = {}
    for lg in T5.LOGS:
        f = d / f"{lg}.pkl"
        if f.is_file():
            with f.open("rb") as fh:
                kept[lg] = pickle.load(fh)
    missing = sorted(set(T5.LOGS) - set(kept))
    if missing:
        raise RuntimeError(f"ELR_META_DIR {d}: {len(missing)} chosen logs missing, e.g. {missing[:3]}")
    return kept


WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
USE_PRETRAINED = os.environ.get("ELR_PRETRAINED", "1") != "0"
ZOOM = 1.00
DEPLOY_ZOOM = 1.00
T5.ZOOM = ZOOM

HEAD_FORMAT = "visual_dels11-v1"
ARM = "DELSv1_1"
ABLATION_NAME = "DELSv1_1"
KERNEL_NAME = "dels-v1-1"
HEAD_FILE = "head_DELSv1_1.pt"
EPOCH_HEAD_PREFIX = "head_DELSv1_1_ep"
HELD_PREDS_FILE = "held_preds.npz"
VERDICT_FILE = "verdict_DELSv1_1.json"
CKPT_LATEST = "ckpt_dels_v1_1_latest.pt"
CKPT_PREFIX = "ckpt_dels_v1_1_epoch"

EPOCHS = int(os.environ.get("ELR_EPOCHS", "6"))
FALLBACK_EPOCHS = int(os.environ.get("ELR_FALLBACK_EPOCHS", "4"))
TIMING_STEPS = int(os.environ.get("ELR_TIMING_STEPS", "50"))
TRAIN_SEED = int(os.environ.get("ELR_SEED", "623"))
MICRO = int(os.environ.get("V6_MICRO", "16"))
ACCUM = int(os.environ.get("V6_ACCUM", "1"))
LR_ENC = 1e-4
LR_PLANNER = 3e-4
WD = 0.05
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", "120"))

# Losses (fp32, no off loss because ELR is curve-only)
W_FINAL = 1.0
W_AUX = 0.5
W_PAIR = 1.0
W_CONSIST = 1.0
W_CURVE = 0.5

T_REC = 2.0
T_REC_DT = 0.5
PAIR_SCALE = 0.5
W_PAIR_H = 4.0
CONSIST_MARGIN_Y = 0.25

PERTURB = list(B2.PERTURB_V3)
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
HELD_PERTURB = list(PERTURB)
N_PERT = 2

VX_ZERO_P = 0.05
VX_JITTER_P = 0.35
VX_KEEP_P = 0.60
VX_JITTER_LO = -2.5
VX_JITTER_HI = 1.5
GAIN_MIN_ARC_M, GAIN_MIN_VX = 6.0, 1.5
KAPPA_GAIN_MIN = 0.10
KINK_KAPPA_MIN = 0.05

APPEARANCE_AUG = "B2 v5 sample_aug / apply_aug, one A per (seed, epoch, frame), shared by clean + perturbed views"
TRAIN_TARGET = "v6.11 recovery_target (T_REC 2.0 s, smoothstep, clean rows bit-identical; no teacher)"
STOP_AFTER_EPOCH = int(os.environ.get("ELR_STOP_AFTER_EPOCH", "0"))

T0 = time.time()


def log(*a):
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "log.txt").open("a") as f:
        f.write(msg + "\n")


def wall_min() -> float:
    return (time.time() - T0) / 60.0


class Abort(Exception):
    pass


def check_budget(where: str):
    if wall_min() > HARD_CAP_MIN:
        raise Abort(f"wall clock {wall_min():.1f} min > hard cap {HARD_CAP_MIN:.0f} min at {where}")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def make_model(device: str = "cpu", seed: int = TRAIN_SEED) -> tuple[DELS.VisualDels, dict]:
    torch.manual_seed(seed)
    model = DELS.VisualDels(
        pretrained=USE_PRETRAINED,
        pretrained_file=LOCAL_TIMM_WEIGHTS,
        mask_accel=True,
    ).to(device)
    DELS.disable_flash_attention()
    enc_params = sum(p.numel() for p in model.vit.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    info = {
        "encoder_model": DELS.ENCODER_MODEL,
        "encoder_licence": DELS.ENCODER_LICENCE,
        "pretrained": USE_PRETRAINED,
        "pretrained_file": LOCAL_TIMM_WEIGHTS,
        "total_params": total_params,
        "encoder_params": enc_params,
        "planner_params": total_params - enc_params,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "grid_visible_frac": round(ELR.GRID_VISIBLE_FRAC, 4),
    }
    return model, info


# ------------------------------------------------------------------------------------------------- view table & dlat drop
def drop_pure_dlat_rows(d: dict) -> tuple[dict, dict]:
    keep = d["dlat"] == 0
    n_before = int(len(d["dlat"]))
    n_dropped = int((~keep).sum())
    n_train_drop = int(((~keep) & (d["split"] == 0)).sum())
    n_held_drop = int(((~keep) & (d["split"] == 1)).sum())
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.shape[:1] == (n_before,):
            out[k] = v[keep].clone()
        else:
            out[k] = v
    assert int((out["dlat"] != 0).sum()) == 0
    info = {
        "rows_before": n_before,
        "rows_after": int(keep.sum()),
        "dropped_pure_dlat_total": n_dropped,
        "dropped_pure_dlat_train": n_train_drop,
        "dropped_pure_dlat_held": n_held_drop,
        "remaining_dlat_rows": int((out["dlat"] != 0).sum()),
    }
    return out, info


class ViewTable:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near")}

    def add(self, r, split, dyaw, dlat, cond):
        if self.n >= self.capacity:
            raise RuntimeError("ViewTable full")
        self.n += 1
        for k, v in (
            ("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split),
            ("dyaw", dyaw), ("dlat", dlat), ("cond", cond), ("moving", T5.is_moving(r)), ("near", r["near_straight"]),
        ):
            self.meta[k].append(v)

    def tensors(self) -> dict:
        m = self.meta
        d = {"u": torch.from_numpy(np.stack(m["u"])).float(), "y": torch.from_numpy(np.stack(m["y"])).float()}
        for k in ("frame", "split", "cond", "moving", "near"):
            d[k] = torch.tensor([int(v) for v in m[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor(m[k], dtype=torch.float32)
        return d


def frame_views(r: dict, rng) -> list[tuple[float, float, int]]:
    out = [(0.0, 0.0, 0)]
    if r["held"]:
        if r["near_straight"]:
            out += [(dy, dl, 1) for dy, dl in HELD_PERTURB]
    else:
        for idx in rng.choice(len(PERTURB), size=N_PERT, replace=False):
            dy, dl = PERTURB[int(idx)]
            out.append((dy, dl, 1))
    return out


def cache_capacity(rows: list[dict]) -> int:
    nt = sum(1 for r in rows if not r["held"])
    nh = sum(1 for r in rows if r["held"])
    nn_ = sum(1 for r in rows if r["held"] and r["near_straight"])
    return nt * (1 + N_PERT) + nh + nn_ * len(HELD_PERTURB)


def build_view_table(rows: list[dict], table: ViewTable, rng):
    for r in rows:
        for dy, dl, c in frame_views(r, rng):
            table.add(r, 1 if r["held"] else 0, dy, dl, c)


def render_rows(loader, d: dict, rows) -> list[np.ndarray]:
    if not len(rows):
        return []
    views = loader.batch(
        [int(d["frame"][r]) for r in rows],
        [[(float(d["dyaw"][r]), float(d["dlat"][r]))] for r in rows],
    )
    return [v[0] if v[0].dtype != np.uint8 else v[0].astype(np.float32) for v in views]


def frame_aug(fid: int, epoch: int, seed: int = 0) -> dict:
    return B2.sample_aug(np.random.default_rng([seed, int(epoch), int(fid)]))


def dels_inputs(stitches: list[np.ndarray], augs: list[dict] | None, device: str) -> torch.Tensor:
    """Stitches -> (B, 3, 256, 1024) in [0, 1]. The model resizes to 252 x 1008 and applies ImageNet normalisation."""
    x01 = T5.to_tensor01(stitches).to(device)
    if augs is not None:
        x01 = torch.stack([B2.apply_aug(x01[i:i + 1], augs[i])[0] for i in range(x01.shape[0])])
    return x01


def partner_of(d: dict, ids: torch.Tensor) -> torch.Tensor:
    clean = {int(d["frame"][r]): n for n, r in enumerate(ids.tolist()) if int(d["cond"][r]) == 0}
    out = []
    for n, r in enumerate(ids.tolist()):
        c = clean.get(int(d["frame"][r]))
        out.append(c if (int(d["cond"][r]) == 1 and c is not None) else n)
    return torch.tensor(out, dtype=torch.long)


def curve_targets(d: dict, ids: torch.Tensor, pair: torch.Tensor):
    """Curve targets (kap, ramp) from the frame's CLEAN human label (clean partner for dyaw rows)."""
    y_logged = d["y"][ids].float()
    dyaw = d["dyaw"][ids].float()
    cond = d["cond"][ids]
    src = y_logged.clone()
    no_partner = 0
    for n in range(len(ids)):
        if float(dyaw[n]) != 0.0:
            pn = int(pair[n])
            if pn != n and int(cond[pn]) == 0:
                src[n] = y_logged[pn]
            else:
                no_partner += 1
    kap_t, ramp_t = ELR.curve_target(src)
    info = {
        "train_rows": int(len(ids)),
        "dyaw_rows": int((dyaw != 0).sum()),
        "dyaw_rows_without_clean_partner_used_own_logged_label": int(no_partner),
        "curve_target_source": "clean human label (clean partner's stored label for dyaw rows); never recovery_target",
    }
    return kap_t, ramp_t, info


# ------------------------------------------------------------------------------------------------- vx jitter (exact v6.11)
def vx_draw_v6(fid: int, epoch: int, seed: int = 0) -> tuple[str, float]:
    """v6 vx draw for (seed, epoch, fid): ('zero', 0) p 0.05 | ('jitter', U(-2.5, +1.5)) p 0.35 | ('keep', 0) p 0.60.
    Exact copy of kernel_v611/train_v611.py."""
    rng = np.random.default_rng([seed, 7000 + int(epoch), int(fid)])
    q = float(rng.random())
    if q < VX_ZERO_P:
        return "zero", 0.0
    if q < VX_ZERO_P + VX_JITTER_P:
        return "jitter", float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
    return "keep", 0.0


def vx_jitter_v6(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """One draw per frame, shared by the clean view, its perturbations and the mirrored branch (mirror_status keeps vx).
    Exact copy of kernel_v611/train_v611.py."""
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


# ------------------------------------------------------------------------------------------------- losses & metrics
def _recovery_dpsi(psi: torch.Tensor) -> torch.Tensor:
    d = torch.diff(torch.cat([torch.zeros_like(psi[:, :1]), psi], 1), dim=1)
    return torch.atan2(torch.sin(d), torch.cos(d))


def recovery_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, dt: float = T_REC_DT,
                    t_rec: float = T_REC) -> torch.Tensor:
    """Exact copy of kernel_v611/train_v611.py recovery_target."""
    assert not bool((dlat != 0).any()), "SCR-CNCB v1: no dlat rows"
    y = y.float()
    n = y.shape[1]
    w = MT.smoothstep(dt * torch.arange(1, n + 1, dtype=y.dtype, device=y.device) / t_rec)[None]
    ds = B2.plan_step_lengths(y)
    d0 = _recovery_dpsi(y[..., 2])
    rec = -w * dyaw.float()[:, None]
    d1 = d0 + _recovery_dpsi(rec)
    base = B2.unicycle_integrate(ds, d0)
    new = B2.unicycle_integrate(ds, d1)
    out = y + (new - base)
    clean = (dyaw == 0)[:, None, None]
    return torch.where(clean, y, out)


def pair_profile_rows(p_pert: torch.Tensor, p_orig: torch.Tensor, y_pert: torch.Tensor, y_orig: torch.Tensor) -> torch.Tensor:
    """Exact copy of kernel_v611/train_v611.py pair_profile_rows."""
    dp = p_pert - p_orig
    dy = y_pert - y_orig
    return PAIR_SCALE * ((dp[..., 1] - dy[..., 1]).abs().mean(1) + W_PAIR_H * (dp[..., 2] - dy[..., 2]).abs().mean(1))


def consistency_straight_loss_y8(plans: dict, margin: float = CONSIST_MARGIN_Y) -> torch.Tensor:
    """Exact copy of kernel_v611/train_v611.py consistency_straight_loss_y8."""
    yl, ys, yr = plans[0][:, 7, 1], plans[1][:, 7, 1], plans[2][:, 7, 1]
    return 0.5 * (torch.relu((yl - ys).abs() - margin).mean() + torch.relu((yr - ys).abs() - margin).mean())


def kap4_deg_per_m(p: torch.Tensor) -> torch.Tensor:
    arc = B2.plan_step_lengths(p).sum(1)
    return torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)


def curvature_gain(p: torch.Tensor, y: torch.Tensor, thr: float = KAPPA_GAIN_MIN, vx: torch.Tensor | None = None,
                   min_arc: float = GAIN_MIN_ARC_M, min_vx: float = GAIN_MIN_VX) -> dict:
    kp = kap4_deg_per_m(p).cpu()
    ky = kap4_deg_per_m(y).cpu()
    arc_y = B2.plan_step_lengths(y).sum(1).cpu()
    m = (ky.abs() >= thr) & (arc_y >= min_arc)
    if vx is not None:
        m = m & (vx.float().cpu() >= min_vx)
    out = {"threshold_deg_per_m": thr, "min_arc_m": min_arc, "min_vx_mps": min_vx, "n": int(m.sum())}
    if int(m.sum()):
        ratio = kp[m].abs() / ky[m].abs()
        out["median_abs_kap4_pred_over_gt"] = float(ratio.median())
        out["mean_abs_kap4_err_deg_per_m"] = float((kp[m] - ky[m]).abs().mean())
        out["sign_match"] = float((kp[m].sign() == ky[m].sign()).float().mean())
    return out


def kink_metrics(p: torch.Tensor) -> dict:
    ds = B2.plan_step_lengths(p)
    d = _recovery_dpsi(p[..., 2].float())
    arc = ds.sum(1)
    k1 = torch.rad2deg(d[:, 0]) / ds[:, 0].clamp(min=1e-6)
    kap4 = torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)
    kink = (k1 / torch.where(kap4.abs() < 1e-12, torch.full_like(kap4, float("nan")), kap4)).abs()
    return {"kink": kink, "kap4": kap4}


@torch.no_grad()
def eval_bev_vecs(model: DELS.VisualDels, d: dict, ids: torch.Tensor, device: str = "cpu", bs: int = 32):
    """Compute pooled BEV vectors (b_a, b_b) for S and F(S) on CPU for the given row indices."""
    if not len(ids):
        return torch.empty((0, 64)), torch.empty((0, 64))
    loader = d["_loader"]
    aa, bb = [], []
    use_amp = device == "cuda"
    for k in range(0, len(ids), bs):
        rows = ids[k:k + bs]
        cache = d.get("_tok")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if cache is not None:
                b_a = model.bev_vec_from_tokens(cache[0][rows].to(device).float())
                b_b = model.bev_vec_from_tokens(cache[1][rows].to(device).float())
            else:
                st = render_rows(loader, d, rows)
                x = dels_inputs(st, None, device)
                b_a = model.bev_vec(x)
                b_b = model.bev_vec(torch.flip(x, dims=[-1]))
        aa.append(b_a.float().cpu())
        bb.append(b_b.float().cpu())
    return torch.cat(aa), torch.cat(bb)


@torch.no_grad()
def predict_from_bev(
    model: DELS.VisualDels,
    d: dict,
    ids: torch.Tensor,
    device: str = "cpu",
    bevs: tuple[torch.Tensor, torch.Tensor] | None = None,
    u_override: torch.Tensor | None = None,
    use_bias: bool = True,
    bs: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (plan, kap, ramp), all on CPU."""
    if not len(ids):
        z = torch.empty((0, 1))
        return torch.empty((0, 8, 3)), z, z.clone()
    aa, bb = bevs if bevs is not None else eval_bev_vecs(model, d, ids, device)
    P, K, R = [], [], []
    for k in range(0, len(ids), bs):
        j = ids[k:k + bs]
        u_b = u_override[k:k + bs].to(device) if u_override is not None else d["u"][j].to(device)
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            ds, kap, ramp = model.parts_from_bev(aa[k:k + bs].to(device), bb[k:k + bs].to(device), u_b, use_bias=use_bias)
            pl = ELR.plan(ds, kap, ramp)
        P.append(pl.float().cpu())
        K.append(kap.float().cpu())
        R.append(ramp.float().cpu())
    return torch.cat(P), torch.cat(K), torch.cat(R)


@torch.no_grad()
def command_bias_right(model: DELS.VisualDels, device: str = "cpu") -> dict:
    """Command curvature bias b (rad/m and mrad/m) for RIGHT at vx 2, 4, 6 m/s."""
    out = {}
    for v in (2.0, 4.0, 6.0):
        u = torch.tensor([[0.0, 0.0, 1.0, 0.0, v, 0.0, 0.0, 0.0]], device=device)
        b = float(model.bias(B2.mask_status_accel(u, model.mask_accel))[0, 0])
        out[f"vx{int(v)}"] = {"rad_per_m": b, "mrad_per_m": b * 1000.0, "deg_per_m": math.degrees(b)}
    return out


@torch.no_grad()
def held_recovery_report(
    model: DELS.VisualDels,
    d: dict,
    device: str,
    held_bev_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict:
    mv_held_ns = (d["split"] == 1) & (d["moving"] == 1) & (d["near"] == 1)
    dy_rows = torch.nonzero(mv_held_ns & (d["dyaw"] != 0)).flatten()
    if not len(dy_rows):
        return {"held_recovery_heading_per_deg_1s": None, "held_recovery_heading_per_deg_4s": None, "held_recovery_n": 0}
    clean_of = {
        int(d["frame"][r]): int(r)
        for r in torch.nonzero(mv_held_ns & (d["cond"] == 0)).flatten().tolist()
    }
    pert, base = [], []
    for r in dy_rows.tolist():
        c = clean_of.get(int(d["frame"][r]))
        if c is not None:
            pert.append(int(r))
            base.append(int(c))
    if not pert:
        return {"held_recovery_heading_per_deg_1s": None, "held_recovery_heading_per_deg_4s": None, "held_recovery_n": 0}
    ip = torch.tensor(pert, dtype=torch.long)
    ib = torch.tensor(base, dtype=torch.long)
    bp = (torch.stack([held_bev_cache[r][0] for r in pert]), torch.stack([held_bev_cache[r][1] for r in pert]))
    bb = (torch.stack([held_bev_cache[r][0] for r in base]), torch.stack([held_bev_cache[r][1] for r in base]))
    pp = predict_from_bev(model, d, ip, device, bevs=bp)[0]
    pb = predict_from_bev(model, d, ib, device, bevs=bb)[0]
    deg = torch.rad2deg(d["dyaw"][ip].float().cpu())
    h1 = torch.rad2deg(pp[:, 1, 2].float().cpu() - pb[:, 1, 2].float().cpu())
    h4 = torch.rad2deg(pp[:, 7, 2].float().cpu() - pb[:, 7, 2].float().cpu())
    return {
        "held_recovery_heading_per_deg_1s": float((-(h1 / deg)).mean()),
        "held_recovery_heading_per_deg_4s": float((-(h4 / deg)).mean()),
        "held_recovery_n": int(len(pert)),
    }


@torch.no_grad()
def held_epoch_report(model: DELS.VisualDels, d: dict, device: str) -> tuple[dict, dict]:
    """Per-epoch metrics on moving held rows only (recomputes BEV vectors because encoder is trained end-to-end)."""
    was = model.training
    model.eval()
    held_ids = torch.nonzero((d["split"] == 1) & (d["moving"] == 1)).flatten()
    held_bev_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if len(held_ids):
        ha, hb = eval_bev_vecs(model, d, held_ids, device)
        for idx_i, r in enumerate(held_ids.tolist()):
            held_bev_cache[int(r)] = (ha[idx_i], hb[idx_i])

    res: dict = {}
    base = (d["split"] == 1) & (d["cond"] == 0) & (d["moving"] == 1)
    all_rows = torch.nonzero(base).flatten()
    res["moving_held_clean_n"] = int(len(all_rows))
    if len(all_rows):
        bv_all = (
            torch.stack([held_bev_cache[int(r)][0] for r in all_rows.tolist()]),
            torch.stack([held_bev_cache[int(r)][1] for r in all_rows.tolist()]),
        )
        p_final, kap_all, ramp_all = predict_from_bev(model, d, all_rows, device, bevs=bv_all, use_bias=True)
        p_nobias = predict_from_bev(model, d, all_rows, device, bevs=bv_all, use_bias=False)[0]
        y_all = d["y"][all_rows].float()
        u_all = d["u"][all_rows].float()
        res["b1_loss_final"] = float(B1.loss_fn(p_final, y_all))
        res["ade_m_final"] = float((p_final[..., :2] - y_all[..., :2]).norm(dim=-1).mean())
        res["cmd_bias_right"] = command_bias_right(model, device)
        res["wrapped_jump"] = ELR.wrapped_jump_deg(p_final)
        res["label_wrapped_jump"] = ELR.wrapped_jump_deg(y_all)
        res["curvature_gain"] = curvature_gain(p_final, y_all, vx=u_all[:, 4])
        res["turn_frame_kap4"] = turn_frame_ratio(p_final, y_all)

        pos = {int(r): i for i, r in enumerate(all_rows.tolist())}
        for nm, c in (("LEFT", 0), ("STRAIGHT", 1), ("RIGHT", 2)):
            rows = torch.nonzero(base & (d["u"][:, c] == 1)).flatten()
            if not len(rows):
                continue
            sel = torch.tensor([pos[int(r)] for r in rows.tolist()], dtype=torch.long)
            p_c = p_final[sel]
            y_c = y_all[sel]
            res[f"ade_{nm}"] = float((p_c[..., :2] - y_c[..., :2]).norm(dim=-1).mean())
            res[f"n_{nm}"] = int(len(rows))
            km = kink_metrics(p_c)
            use = km["kap4"].abs() >= KINK_KAPPA_MIN
            res[f"kink_{nm}"] = float(km["kink"][use].median()) if int(use.sum()) else None
            sy = y_c[:, 7, 1].abs() > 0.5
            res[f"road_sign_{nm}"] = float((p_c[sy, 7, 1].sign() == y_c[sy, 7, 1].sign()).float().mean()) if int(sy.sum()) else None

        st_rows = torch.nonzero(base & (d["u"][:, 1] == 1)).flatten()
        if len(st_rows):
            sel_st = torch.tensor([pos[int(r)] for r in st_rows.tolist()], dtype=torch.long)
            bv_st = (bv_all[0][sel_st], bv_all[1][sel_st])
            u_s = d["u"][st_rows].float().clone()
            u_s[:, :4] = torch.tensor([0.0, 1.0, 0.0, 0.0])
            u_r = d["u"][st_rows].float().clone()
            u_r[:, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
            p_s = predict_from_bev(model, d, st_rows, device, bevs=bv_st, u_override=u_s)[0]
            p_r = predict_from_bev(model, d, st_rows, device, bevs=bv_st, u_override=u_r)[0]
            res["swapped_cmd_y4_R_minus_S_median"] = float((p_r[:, 7, 1] - p_s[:, 7, 1]).median())
            res["swapped_cmd_straight_n"] = int(len(st_rows))
        else:
            res["swapped_cmd_y4_R_minus_S_median"] = None
            res["swapped_cmd_straight_n"] = 0

        preds_payload = {
            "frame": d["frame"][all_rows].cpu().numpy(),
            "u": u_all.cpu().numpy(),
            "y": y_all.cpu().numpy(),
            "plan": p_final.cpu().numpy(),
            "plan_no_bias": p_nobias.cpu().numpy(),
            "kap": kap_all.reshape(-1).cpu().numpy(),
            "ramp": ramp_all.reshape(-1).cpu().numpy(),
        }
    else:
        res["cmd_bias_right"] = command_bias_right(model, device)
        res["b1_loss_final"] = None
        res["ade_m_final"] = None
        res["wrapped_jump"] = {"median_deg": None, "p95_deg": None}
        res["label_wrapped_jump"] = {"median_deg": None, "p95_deg": None}
        res["curvature_gain"] = {"threshold_deg_per_m": KAPPA_GAIN_MIN, "min_arc_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX, "n": 0}
        res["swapped_cmd_y4_R_minus_S_median"] = None
        res["swapped_cmd_straight_n"] = 0
        preds_payload = {
            "frame": np.zeros((0,), dtype=np.int64),
            "u": np.zeros((0, 8), dtype=np.float32),
            "y": np.zeros((0, 8, 3), dtype=np.float32),
            "plan": np.zeros((0, 8, 3), dtype=np.float32),
            "plan_no_bias": np.zeros((0, 8, 3), dtype=np.float32),
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
        }

    res.update(held_recovery_report(model, d, device, held_bev_cache=held_bev_cache))
    if was:
        model.train()
    return res, preds_payload


# ------------------------------------------------------------------------------------------------- r24 loss and selection
TURN_K0_DEG_PER_M = 0.5
SEL_KAP4_MIN = 0.30
SEL_REC1S_MIN = 0.35
TURN_FRAME_KAP4 = 0.5
CURVE_LOSS_INFO = {
    "weight": "1 + 3 * |kap_t| / (|kap_t| + 0.5 deg/m)",
    "k0_deg_per_m": 0.5,
    "normalisation": "sum_i w_i; per micro-batch",
    "source": "clean human label",
}
SELECTION_RULE = (
    "among epochs with held kap4 gain >= 0.30 and held rec1s >= 0.35, lowest moving-held B1.loss_fn on final plan; "
    "if none is eligible, lowest moving-held B1.loss_fn (selection_fallback=true)"
)


def turn_weight(kap_t: torch.Tensor) -> torch.Tensor:
    """Mirror-even weight from the clean human-label curvature (rad/m): w = 1 + 3 |kap_t| / (|kap_t| + 0.5 deg/m)."""
    kd = torch.rad2deg(kap_t.detach().float()).abs()
    return 1.0 + 3.0 * (kd / (kd + TURN_K0_DEG_PER_M))


def weighted_curve_loss(
    kap_p: torch.Tensor,
    ramp_p: torch.Tensor,
    kap_t: torch.Tensor,
    ramp_t: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Turn-weighted curve loss. DEL-S v1.1 applies it only on clean rows (cond == 0).
    Non-clean rows get weight 0. If a batch has no clean row, the loss is 0."""
    if kap_p.shape != kap_t.shape or ramp_p.shape != ramp_t.shape or kap_t.shape != ramp_t.shape:
        raise RuntimeError(f"curve loss shapes {tuple(kap_p.shape)} {tuple(ramp_p.shape)} {tuple(kap_t.shape)} {tuple(ramp_t.shape)}")
    w = turn_weight(kap_t)
    if clean_mask is not None:
        if clean_mask.shape != w.shape and clean_mask.reshape(-1).shape != w.reshape(-1).shape:
            raise RuntimeError(f"clean mask shape {tuple(clean_mask.shape)} != weights {tuple(w.shape)}")
        w = w * clean_mask.reshape(w.shape).to(dtype=w.dtype)
    denom = w.sum()
    if float(denom.detach()) == 0.0:
        return (kap_p * 0.0).sum() + (ramp_p * 0.0).sum()
    return (w * ((kap_p - kap_t).abs() + (ramp_p - ramp_t).abs())).sum() / (denom * ELR.K_SCALE)


def _finite(v) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def turn_frame_ratio(p: torch.Tensor, y: torch.Tensor) -> dict:
    """Diagnostic only: held moving clean frames with |label kap4| >= 0.5 deg/m."""
    out = {"threshold_deg_per_m": TURN_FRAME_KAP4, "n": 0, "median_abs_kap4_pred": None,
           "median_abs_kap4_label": None, "ratio_of_medians": None, "median_of_ratios": None, "diagnostic_only": True}
    if not len(p):
        return out
    kp = kap4_deg_per_m(p.float().cpu()).abs()
    ky = kap4_deg_per_m(y.float().cpu()).abs()
    m = ky >= TURN_FRAME_KAP4
    out["n"] = int(m.sum())
    if out["n"]:
        a, b = float(kp[m].median()), float(ky[m].median())
        out.update(median_abs_kap4_pred=a, median_abs_kap4_label=b, ratio_of_medians=a / b,
                   median_of_ratios=float((kp[m] / ky[m]).median()))
    return out


def epoch_metrics(epoch: int, rep: dict) -> dict:
    kap = _finite((rep.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"))
    rec = _finite(rep.get("held_recovery_heading_per_deg_1s"))
    turn = rep.get("turn_frame_kap4") or {}
    return {
        "epoch": int(epoch),
        "b1": _finite(rep.get("b1_loss_final")),
        "kap4_gain": kap,
        "rec1s": rec,
        "turn_frame_kap4_ratio": turn.get("ratio_of_medians"),
        "turn_frame_kap4_median_of_ratios": turn.get("median_of_ratios"),
        "turn_frame_n": int(turn.get("n", 0)),
        "eligible": bool(kap is not None and rec is not None and kap >= SEL_KAP4_MIN and rec >= SEL_REC1S_MIN),
        "held_lat_slope": None,
        "held_lat_slope_note": "held data has no lateral offsets, so a lateral slope cannot be computed from held data",
    }


def select_epoch(history: list[dict]) -> dict:
    """Held-only selection fixed before the run. Ties keep the earlier epoch."""
    table = [epoch_metrics(h["epoch"], h["held_report"]) for h in history]

    def lowest(rows):
        best = None
        for r in rows:
            if best is None:
                best = r
            elif r["b1"] is not None and (best["b1"] is None or r["b1"] < best["b1"]):
                best = r
        return best

    eligible = [r for r in table if r["eligible"]]
    chosen = lowest(eligible) if eligible else lowest(table)
    return {
        "selected_epoch": None if chosen is None else chosen["epoch"],
        "selection_fallback": not bool(eligible),
        "eligible_epochs": [r["epoch"] for r in eligible],
        "kap4_gain_min": SEL_KAP4_MIN,
        "rec1s_min": SEL_REC1S_MIN,
        "rule": SELECTION_RULE,
    }


# ------------------------------------------------------------------------------------------------- checkpoints & training
def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_epoch_ckpt(state: dict):
    ep = int(state["epoch"])
    atomic_save(state, WORK / f"{CKPT_PREFIX}{ep:02d}.pt")
    atomic_save(state, WORK / CKPT_LATEST)


def find_resume_ckpt() -> Path | None:
    p = os.environ.get("ELR_RESUME_CKPT")
    if p:
        return Path(p)
    if os.environ.get("ELR_RESUME") == "1":
        c = WORK / CKPT_LATEST
        if c.is_file():
            return c
    return None


def train(
    model: DELS.VisualDels,
    d: dict,
    loader,
    device: str,
    epochs: int = EPOCHS,
    seed: int = TRAIN_SEED,
    resume: dict | None = None,
    on_epoch_end=None,
    stop_after: int = 0,
):
    torch.manual_seed(seed)
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    y = recovery_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    consist_rows = ((cond == 0) & (u0[:, 1].cpu() == 1)).to(device)
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    kap_t, ramp_t, curve_info = curve_targets(d, ids, pair)
    kap_t, ramp_t = kap_t.to(device), ramp_t.to(device)
    log("curve targets", json.dumps(curve_info))
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    assert int((d["dlat"] != 0).sum()) == 0, "DEL-S v1.1: pure-dlat rows must be dropped before training"
    assert int((dlat_rows != 0).sum()) == 0

    onehot = {
        0: torch.tensor([1.0, 0.0, 0.0, 0.0], device=device),
        1: torch.tensor([0.0, 1.0, 0.0, 0.0], device=device),
        2: torch.tensor([0.0, 0.0, 1.0, 0.0], device=device),
    }

    row_counts = {
        "train_rows": int(n),
        "train_clean_rows": int((cond == 0).sum()),
        "train_dyaw_rows": int((d["dyaw"][ids] != 0).sum()),
        "train_consist_straight_rows": int(consist_rows.sum()),
        "train_pure_dlat_rows": 0,
        "held_rows": int((d["split"] == 1).sum()),
        "held_moving_rows": int(((d["split"] == 1) & (d["moving"] == 1)).sum()),
        "held_pure_dlat_rows": 0,
    }

    # Frozen DINOv2 is excluded. The 1x1 token projection keeps the encoder lr; the rest of the head uses the planner lr.
    enc_params = [p for nm, p in model.named_parameters() if nm.startswith("red.") and p.requires_grad]
    planner_params = [p for nm, p in model.named_parameters() if p.requires_grad and not nm.startswith("red.")]
    all_params = enc_params + planner_params
    assert len(all_params) == sum(1 for p in model.parameters() if p.requires_grad)
    assert all(not p.requires_grad for p in model.vit.parameters())
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": LR_ENC, "weight_decay": WD},
        {"params": planner_params, "lr": LR_PLANNER, "weight_decay": WD},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs * steps_per_epoch))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist: list[dict] = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    aug_counts = {"identity": 0, "augmented": 0}
    best_epoch: int | None = None
    best_b1: float | None = None
    best_state_dict: dict | None = None
    best_held_report: dict | None = None
    best_held_preds: dict | None = None
    start_ep = 0
    timing_info: dict = {}

    if resume is not None:
        model.load_state_dict(resume["state_dict"], strict=True)
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        if use_amp and resume.get("scaler"):
            scaler.load_state_dict(resume["scaler"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        if device == "cuda" and resume.get("cuda_rng"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng"]])
        start_ep = int(resume["epoch"])
        epochs = int(resume.get("epochs", epochs))
        hist = list(resume["history"])
        vx_modes_total = dict(resume["vx_modes_total"])
        aug_counts = dict(resume["aug_counts"])
        best_epoch = resume.get("best_epoch")
        best_b1 = resume.get("best_b1")
        best_state_dict = resume.get("best_state_dict")
        best_held_report = resume.get("best_held_report")
        best_held_preds = resume.get("best_held_preds")
        timing_info = dict(resume.get("timing_info") or {})
        log(f"resumed from epoch {start_ep}/{epochs} (best_epoch {best_epoch}, best_b1 {best_b1})")

    token_stats = {"cached": 0, "computed": 0}

    def render_tokens(j_local: torch.Tensor, ep_num: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen DINOv2 tokens (view, mirror) for training rows j_local.
        Identity appearance: reuse the unaugmented token cache. Otherwise run the frozen backbone on the augmented pixels."""
        r_ids = ids[j_local.cpu()]
        augs = [frame_aug(int(d["frame"][r]), ep_num, seed) for r in r_ids.tolist()]
        cache = d.get("_tok")
        ident = torch.tensor([bool(a.get("identity")) for a in augs], dtype=torch.bool)
        n_b = len(r_ids)
        ta = tb = None
        if cache is not None and bool(ident.any()):
            sel = r_ids[ident]
            ta = torch.empty((n_b, 384, 18, 72), dtype=torch.float32, device=device)
            tb = torch.empty_like(ta)
            ta[ident.to(device)] = cache[0][sel].to(device).float()
            tb[ident.to(device)] = cache[1][sel].to(device).float()
            token_stats["cached"] += int(ident.sum())
        need = torch.ones(n_b, dtype=torch.bool) if cache is None else ~ident
        if bool(need.any()):
            rows = r_ids[need]
            st = render_rows(loader, d, rows)
            sub_augs = [augs[i] for i in torch.nonzero(need).flatten().tolist()]
            x = dels_inputs(st, sub_augs, device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                ca = model.tokens(x).float()
                cb = model.tokens(torch.flip(x, dims=[-1])).float()
            if ta is None:
                ta, tb = ca, cb
            else:
                ta[need.to(device)] = ca
                tb[need.to(device)] = cb
            token_stats["computed"] += int(need.sum())
        return ta, tb

    stopped_after = None
    ep = start_ep
    while ep < epochs:
        check_budget(f"epoch {ep}")
        t_ep = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        u_ep, modes = vx_jitter_v6(u0, frames.tolist(), ep + 1, seed)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        for f in sorted(set(int(x) for x in frames.tolist())):
            aug_counts["identity" if frame_aug(f, ep + 1, seed).get("identity") else "augmented"] += 1
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "final", "aux", "pair", "cons", "curve")}
        n_pair_rows = 0
        n_cons_rows = 0
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)

        # First ~50 steps timing on epoch 0 (when not resumed)
        do_timing = (ep == 0 and not timing_info)
        timing_target = min(TIMING_STEPS, steps_per_epoch)
        t_timing_start = time.time()

        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            t_a, t_b = render_tokens(j, ep + 1)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                b_a = model.bev_vec_from_tokens(t_a)
                b_b = model.bev_vec_from_tokens(t_b)

            jp_mask = is_pair[j]
            jp = j[jp_mask]
            if len(jp):
                po = pair_d[jp]
                t_ao, t_bo = render_tokens(po, ep + 1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    b_ao = model.bev_vec_from_tokens(t_ao)
                    b_bo = model.bev_vec_from_tokens(t_bo)
            else:
                b_ao = b_bo = None

            # All losses and unicycle integration in FP32
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                ds_p, kap_vis, ramp_p = model.parts_from_bev(b_a.float(), b_b.float(), u_ep[j], use_bias=False)
                kap_p = kap_vis + model.bias(u_ep[j])
                p = ELR.plan(ds_p, kap_p, ramp_p)
                l_final = B1.loss_fn(p, y[j])
                l_aux = B2.kinematic_aux_loss(p, y[j])
                l_curve = weighted_curve_loss(kap_p, ramp_p, kap_t[j], ramp_t[j], clean_mask=(cond[j.cpu()] == 0).to(kap_p.device))

                if len(jp):
                    ds_o, kap_o, ramp_o = model.parts_from_bev(b_ao.float(), b_bo.float(), u_ep[po], use_bias=True)
                    p_o = ELR.plan(ds_o, kap_o, ramp_o)
                    l_pair = pair_profile_rows(p[jp_mask], p_o, y[jp], y[po]).mean()
                    n_pair_rows += int(len(jp))
                else:
                    l_pair = torch.zeros((), device=device)

                cmask = consist_rows[j]
                jcons = j[cmask]
                if len(jcons):
                    pp = {}
                    for c in (0, 1, 2):
                        uc = u_ep[jcons].clone()
                        uc[:, :4] = onehot[c]
                        pp[c] = ELR.plan(ds_p[cmask], kap_vis[cmask] + model.bias(uc), ramp_p[cmask])
                    l_cons = consistency_straight_loss_y8(pp, margin=CONSIST_MARGIN_Y)
                    n_cons_rows += int(len(jcons))
                else:
                    l_cons = torch.zeros((), device=device)

                loss = (
                    W_FINAL * l_final
                    + W_AUX * l_aux
                    + W_PAIR * l_pair
                    + W_CONSIST * l_cons
                    + W_CURVE * l_curve
                )

            if use_amp:
                scaler.scale(loss / ACCUM).backward()
            else:
                (loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                if use_amp:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP)
                if use_amp:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0

                if do_timing and n_opt == timing_target:
                    if device == "cuda":
                        torch.cuda.synchronize()
                    dt_steps = time.time() - t_timing_start
                    s_per_step = dt_steps / max(1, timing_target)
                    prep_now = (t_ep - T0) / 60.0
                    est_epoch_min = (steps_per_epoch * s_per_step) / 60.0 + 0.5
                    proj_min = prep_now + epochs * est_epoch_min
                    dropped = False
                    orig_epochs = epochs
                    if epochs > FALLBACK_EPOCHS and proj_min > HARD_CAP_MIN:
                        epochs = FALLBACK_EPOCHS
                        sched.T_max = max(1, epochs * steps_per_epoch)
                        dropped = True
                    timing_info = {
                        "timed_steps": int(timing_target),
                        "elapsed_s": round(dt_steps, 3),
                        "measured_s_per_step": round(s_per_step, 4),
                        "steps_per_epoch": int(steps_per_epoch),
                        "prep_minutes_at_timing": round(prep_now, 2),
                        "est_epoch_minutes": round(est_epoch_min, 2),
                        "projected_total_minutes_orig": round(proj_min, 2),
                        "hard_cap_min": HARD_CAP_MIN,
                        "orig_epochs": int(orig_epochs),
                        "effective_epochs": int(epochs),
                        "dropped_to_fallback_epochs": dropped,
                    }
                    log("step timing", json.dumps(timing_info))
                    if dropped:
                        log(f"AUTO-DROP: projected {proj_min:.1f} min > cap {HARD_CAP_MIN:.0f} min -> dropping epochs {orig_epochs} -> {epochs}")
                    do_timing = False

            for nm, v in (
                ("loss", loss), ("final", l_final), ("aux", l_aux),
                ("pair", l_pair), ("cons", l_cons), ("curve", l_curve),
            ):
                tot[nm] += float(v.detach()) * len(j)

        ep_train_s = time.time() - t_ep
        ep_s_per_step = ep_train_s / max(1, n_opt)
        rep, preds_payload = held_epoch_report(model, d, device)
        ep_b1 = rep.get("b1_loss_final")
        is_best = False
        candidates = [{"epoch": best_epoch, "held_report": best_held_report}] if best_state_dict is not None else []
        candidates.append({"epoch": ep + 1, "held_report": rep})
        if select_epoch(candidates)["selected_epoch"] == ep + 1:
            best_epoch = ep + 1
            best_b1 = float(ep_b1) if ep_b1 is not None else None
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_held_report = rep
            best_held_preds = preds_payload
            is_best = True

        h = {
            "epoch": ep + 1,
            **{f"train_{nm}": v / n for nm, v in tot.items()},
            "pair_rows_dyaw": n_pair_rows,
            "consist_rows_straight": n_cons_rows,
            "row_counts": row_counts,
            "held_report": rep,
            "is_best_selected_so_far": is_best,
            "held_metrics": epoch_metrics(ep + 1, rep),
            "optimiser_steps": n_opt,
            "s_per_step": round(ep_s_per_step, 4),
            "epoch_minutes": (time.time() - t_ep) / 60.0,
            "lr_enc": float(opt.param_groups[0]["lr"]),
            "lr_planner": float(opt.param_groups[1]["lr"]),
        }
        if device == "cuda":
            h["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        hist.append(h)
        kg = rep.get("curvature_gain") or {}
        rj = rep.get("wrapped_jump") or {}
        log(
            f"DEL-S v1.1 epoch {ep + 1}/{epochs}{'*' if is_best else ''}: "
            + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | mv_held b1 {rep.get('b1_loss_final')} ade {rep.get('ade_m_final')} "
            + f"kap4_gain {kg.get('median_abs_kap4_pred_over_gt')} "
            + f"rec1s {rep.get('held_recovery_heading_per_deg_1s')} rec4s {rep.get('held_recovery_heading_per_deg_4s')} "
            + f"wjump {rj.get('median_deg')}/{rj.get('p95_deg')} y4(R-S) {rep.get('swapped_cmd_y4_R_minus_S_median')} "
            + "bR(vx2/4/6) " + "/".join(
                "n/a" if not rep.get("cmd_bias_right") else f"{rep['cmd_bias_right'][f'vx{v}']['mrad_per_m']:.4f}" for v in (2, 4, 6)
            ) + " mrad/m "
            + f"({n} rows, {ep_s_per_step:.3f} s/step, {h['epoch_minutes']:.2f} min)"
        )
        if on_epoch_end is not None:
            on_epoch_end({
                "epoch": ep + 1,
                "epochs": epochs,
                "seed": seed,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "torch_rng": torch.get_rng_state().cpu(),
                "cuda_rng": [x.cpu() for x in torch.cuda.get_rng_state_all()] if device == "cuda" else None,
                "history": hist,
                "vx_modes_total": vx_modes_total,
                "aug_counts": aug_counts,
                "best_epoch": best_epoch,
                "best_b1": best_b1,
                "best_state_dict": best_state_dict,
                "best_held_report": best_held_report,
                "best_held_preds": best_held_preds,
                "timing_info": timing_info,
            })
        if stop_after and (ep + 1) >= stop_after and (ep + 1) < epochs:
            stopped_after = ep + 1
            break
        ep += 1

    info = {
        "rows_total": int(n),
        "row_counts": row_counts,
        "vx_modes_total": vx_modes_total,
        "appearance_aug_counts": aug_counts,
        "stopped_after_epoch": stopped_after,
        "curve_targets": curve_info,
        "epochs": int(epochs),
        "timing": timing_info,
        "selected_epoch": best_epoch,
        "selected_moving_held_b1_loss": best_b1,
        "selection": select_epoch(hist),
        "selection_rule": SELECTION_RULE,
    }
    return hist, info, {
        "best_epoch": best_epoch,
        "best_b1": best_b1,
        "best_state_dict": best_state_dict,
        "best_held_report": best_held_report,
        "best_held_preds": best_held_preds,
    }


def save_checkpoint(path, model: DELS.VisualDels, model_info: dict, data_meta: dict, train_meta: dict) -> str:
    ck = {
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "symmetric": True,
        "encoder_model": DELS.ENCODER_MODEL,
        "encoder_licence": DELS.ENCODER_LICENCE,
        "input_zoom": DEPLOY_ZOOM,
        "train_zoom": ZOOM,
        "mask_accel": True,
        "memory": "none",
        "k_scale": ELR.K_SCALE,
        "bias_max_rad_per_m": ELR.BIAS_MAX,
        "command_neutral_status": True,
        "param_count": sum(p.numel() for p in model.parameters()),
        "torch_version": str(torch.__version__),
        "state_dict": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        "model_info": model_info,
        "init": {"encoder": f"timm {DELS.ENCODER_MODEL} (pretrained={USE_PRETRAINED})", "planner": "fresh DEL-S v1.1", "train_seed": TRAIN_SEED},
        "perturbations": [[dy, dl] for dy, dl in DYAW_ONLY],
        "data": data_meta,
        "train": train_meta,
        "train_target": TRAIN_TARGET,
        "epochs": int(train_meta.get("epochs", EPOCHS)),
        "selected_epoch": train_meta.get("selected_epoch"),
        "pure_dlat_rows": "dropped (clean OpenScene rows + dyaw rows only)",
        "teacher": None,
        "distillation": False,
    }
    if "epoch" in train_meta:
        ck["epoch"] = int(train_meta["epoch"])
    atomic_save(ck, Path(path))
    _ = torch.load(path, map_location="cpu", weights_only=True)
    return sha256_file(path)



# ------------------------------------------------------------------------------------------------- DINOv2 token cache
# Unaugmented patch tokens for every view row and its mirror. Built once after prep. Optional reuse via DELS_TOKEN_CACHE.
TOKEN_CACHE = os.environ.get("DELS_TOKEN_CACHE", "").strip()
TOKEN_FORMAT = "visual_dels11-tokens-v1"


def _token_signature(d: dict) -> dict:
    h = hashlib.sha256()
    for k in ("frame", "split", "dyaw", "dlat", "cond"):
        h.update(d[k].cpu().numpy().tobytes())
    return {
        "format": TOKEN_FORMAT,
        "encoder_model": DELS.ENCODER_MODEL,
        "rows": int(len(d["frame"])),
        "views_sha256": h.hexdigest(),
        "dtype": "float16",
        "pretrained": bool(USE_PRETRAINED),
    }


@torch.no_grad()
def build_token_cache(model: DELS.VisualDels, d: dict, device: str, bs: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    loader = d["_loader"]
    n = int(len(d["frame"]))
    a = torch.empty((n, 384, 18, 72), dtype=torch.float16)
    b = torch.empty_like(a)
    ids = torch.arange(n)
    was = model.training
    model.eval()
    t0 = time.time()
    for k in range(0, n, bs):
        rows = ids[k:k + bs]
        st = render_rows(loader, d, rows)
        x = dels_inputs(st, None, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            ta = model.tokens(x)
            tb = model.tokens(torch.flip(x, dims=[-1]))
        a[k:k + len(rows)] = ta.half().cpu()
        b[k:k + len(rows)] = tb.half().cpu()
    model.train(was)
    log("token cache built", json.dumps({"rows": n, "seconds": round(time.time() - t0, 2),
                                        "gib": round(2 * a.numel() * a.element_size() / 2**30, 3)}))
    return a, b


def load_or_build_token_cache(model: DELS.VisualDels, d: dict, device: str):
    sig = _token_signature(d)
    path = Path(TOKEN_CACHE) if TOKEN_CACHE else None
    if path is not None and path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob.get("signature") != sig:
            raise RuntimeError(f"{path}: token cache signature mismatch")
        info = {"mode": "restored", "path": str(path), "rows": sig["rows"]}
        log("token cache", json.dumps(info))
        return (blob["tok_a"], blob["tok_b"]), info
    a, b = build_token_cache(model, d, device)
    info = {"mode": "built", "path": str(path) if path is not None else None, "rows": sig["rows"],
            "dtype": "float16", "views": "clean, dyaw +/-5/+/-10 and mirrors"}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        torch.save({"signature": sig, "tok_a": a, "tok_b": b}, tmp)
        tmp.replace(path)
        info["saved"] = True
    log("token cache", json.dumps(info))
    return (a, b), info

# ------------------------------------------------------------------------------------------------- prepared data cache
# ELR_PREP_CACHE: local .tar / .tar.gz path or gs://... path. An existing archive is restored; otherwise the kernel
# prepares the data and writes the archive before training starts. Keep the archive private (OpenScene data).
PREP_CACHE = os.environ.get("ELR_PREP_CACHE", "").strip()
PREP_CACHE_REQUIRED = os.environ.get("ELR_PREP_CACHE_REQUIRED") == "1"
PREP_ONLY = os.environ.get("ELR_PREP_ONLY") == "1"
PREP_FORMAT = "visual_elr-prep-v1"


def _prep_signature() -> dict:
    return {
        "format": PREP_FORMAT,
        "shards": list(T5.SHARDS),
        "logs": list(T5.LOGS),
        "zoom": ZOOM,
        "move_vx_min": float(T5.MOVE_VX_MIN),
        "move_x4_min": float(T5.MOVE_X4_MIN),
        "fake": bool(FAKE),
    }


def _gcloud_storage(action: str, *args: str):
    import shutil
    import subprocess

    for exe, prefix in (("gcloud", ["storage"]), ("gsutil", [])):
        if shutil.which(exe):
            return subprocess.run([exe, *prefix, action, *args], capture_output=True, text=True)
    raise RuntimeError("gs:// ELR_PREP_CACHE needs gcloud or gsutil")


def _prep_local_path() -> Path:
    if PREP_CACHE.startswith("gs://"):
        d = TMP / "prep_cache_transfer"
        d.mkdir(parents=True, exist_ok=True)
        return d / Path(PREP_CACHE).name
    return Path(PREP_CACHE)


def _prep_exists(local: Path) -> bool:
    if not PREP_CACHE.startswith("gs://"):
        return local.is_file()
    r = _gcloud_storage("ls", PREP_CACHE)
    if r.returncode == 0 and PREP_CACHE in [s.strip() for s in r.stdout.splitlines()]:
        dl = _gcloud_storage("cp", PREP_CACHE, str(local))
        if dl.returncode != 0:
            raise RuntimeError(f"ELR_PREP_CACHE download failed: {dl.stderr[-1000:]}")
        return True
    err = (r.stderr or "") + (r.stdout or "")
    low = err.lower()
    if "not found" in low or "no urls matched" in low or "matched no objects" in low or "404" in low:
        return False
    raise RuntimeError(f"ELR_PREP_CACHE lookup failed for {PREP_CACHE}: {err[-1000:]}")


def save_prep_cache(local: Path, table, store: dict, rows: list[dict], mf: dict) -> dict:
    import pickle
    import shutil
    import tarfile

    local.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    sources: dict[str, Path] = {}
    for r in rows:
        tok = r["token"]
        if tok not in files:
            name = f"frames/{len(files):06d}.png"
            files[tok] = name
            sources[name] = Path(store[tok])
    total = sum(p.stat().st_size for p in sources.values())
    free = shutil.disk_usage(local.parent).free
    if free < total + (64 << 20):
        raise RuntimeError(f"ELR_PREP_CACHE: need about {total / 2**30:.2f} GiB free at {local.parent}, have {free / 2**30:.2f} GiB")
    meta = {
        "signature": _prep_signature(),
        "rows": table.rows,
        "files": files,
        "moving_filter": mf,
        "licence": "OpenScene (cc-by-nc-sa-4.0); keep private",
    }
    meta_path = TMP / "elr_prep_meta.pkl"
    with meta_path.open("wb") as f:
        pickle.dump(meta, f, protocol=4)
    tmp = local.with_name(local.name + ".part")
    gz = local.name.endswith((".gz", ".tgz"))
    t0 = time.time()
    try:
        with (tarfile.open(tmp, "w:gz", compresslevel=1) if gz else tarfile.open(tmp, "w")) as tf:
            tf.add(meta_path, arcname="prep.pkl")
            for name, src in sources.items():
                tf.add(src, arcname=name)
        os.replace(tmp, local)
    finally:
        meta_path.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    if PREP_CACHE.startswith("gs://"):
        up = _gcloud_storage("cp", str(local), PREP_CACHE)
        if up.returncode != 0:
            raise RuntimeError(f"ELR_PREP_CACHE upload failed: {up.stderr[-1000:]}")
        local.unlink(missing_ok=True)
    info = {"mode": "saved", "path": PREP_CACHE, "images": len(files), "image_bytes": total,
            "seconds": round(time.time() - t0, 2)}
    log("prep cache", json.dumps(info))
    return info


def load_prep_cache(local: Path):
    import pickle
    import tarfile

    t0 = time.time()
    out_root = T5.FRAMES / "restored"
    out_root.mkdir(parents=True, exist_ok=True)
    meta = None
    with tarfile.open(local, "r:*") as tf:
        first = tf.next()
        if first is None or first.name != "prep.pkl" or not first.isfile():
            raise RuntimeError(f"{PREP_CACHE}: not an ELR prepared-data archive")
        fh = tf.extractfile(first)
        meta = pickle.load(fh)  # own training cache; load only trusted archives
        if meta.get("signature") != _prep_signature():
            raise RuntimeError(f"{PREP_CACHE}: incompatible prep cache signature {meta.get('signature')} != expected {_prep_signature()}")
        expected = set(meta["files"].values())
        seen = set()
        import shutil
        while True:
            m = tf.next()
            if m is None:
                break
            if not m.isfile() or m.name not in expected or m.name in seen:
                raise RuntimeError(f"{PREP_CACHE}: unexpected or duplicate entry {m.name!r}")
            # Names are generated by save_prep_cache; reject anything else before writing.
            parts = Path(m.name).parts
            if len(parts) != 2 or parts[0] != "frames" or not parts[1].endswith(".png") or ".." in parts:
                raise RuntimeError(f"{PREP_CACHE}: unsafe entry {m.name!r}")
            with tf.extractfile(m) as src, (out_root / parts[1]).open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            seen.add(m.name)
    if seen != expected:
        raise RuntimeError(f"{PREP_CACHE}: missing {len(expected - seen)} prepared images")
    store = {tok: str(out_root / Path(name).name) for tok, name in meta["files"].items()}
    table = T5.FrameTable()
    table.rows = meta["rows"]
    if PREP_CACHE.startswith("gs://"):
        local.unlink(missing_ok=True)
    info = {"mode": "restored", "path": PREP_CACHE, "images": len(store), "seconds": round(time.time() - t0, 2)}
    log("prep cache", json.dumps(info))
    return table, store, meta["moving_filter"], info


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    if not ((os.environ.get("ELR_RESUME") == "1" or os.environ.get("ELR_RESUME_CKPT")) and (WORK / "log.txt").is_file()):
        (WORK / "log.txt").write_text("")
    rc = 0
    results: dict = {
        "device": device,
        "torch": str(torch.__version__),
        "kernel": KERNEL_NAME,
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "encoder_model": DELS.ENCODER_MODEL,
        "encoder_licence": DELS.ENCODER_LICENCE,
        "head_file": HEAD_FILE,
        "held_preds_file": HELD_PREDS_FILE,
        "train_zoom": ZOOM,
        "input_zoom": DEPLOY_ZOOM,
        "mask_accel": True,
        "teacher": None,
        "distillation": False,
        "train_target": TRAIN_TARGET,
        "loss_weights": {
            "final": W_FINAL, "aux": W_AUX, "pair": W_PAIR, "consist": W_CONSIST,
            "curve": W_CURVE, "off": 0.0,
        },
        "consist_margin_y": CONSIST_MARGIN_Y,
        "curvature_gain_filter": {"min_abs_kap4_gt": KAPPA_GAIN_MIN, "min_arc_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX},
        "t_rec_s": T_REC,
        "epochs_requested": EPOCHS,
        "fallback_epochs": FALLBACK_EPOCHS,
        "seed": TRAIN_SEED,
        "lr_enc": LR_ENC,
        "lr_planner": LR_PLANNER,
        "wd": WD,
        "micro": MICRO,
        "accum": ACCUM,
        "hard_cap_min": HARD_CAP_MIN,
        "appearance_aug": APPEARANCE_AUG,
        "vx_jitter": {
            "zero_p": VX_ZERO_P, "jitter_p": VX_JITTER_P, "keep_p": VX_KEEP_P,
            "additive_uniform": [VX_JITTER_LO, VX_JITTER_HI], "source": "kernel_v611/train_v611.py",
        },
        "dyaw_rows": [[dy, dl] for dy, dl in DYAW_ONLY],
        "selection_rule": SELECTION_RULE,
        "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); human labels only; no Range / Mars data",
    }
    try:
        assert abs(T5.ZOOM - ZOOM) < 1e-12
        resume_path = find_resume_ckpt()
        resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path is not None else None
        results["resume"] = {"path": str(resume_path) if resume_path else None, "epoch": int(resume["epoch"]) if resume else 0}

        held_logs = [lg for lg in T5.LOGS if B1.is_held_out(lg)]
        train_logs = [lg for lg in T5.LOGS if not B1.is_held_out(lg)]
        results["split"] = {"train_logs": train_logs, "held_logs": held_logs}
        prep_cache_info = None
        prep_local = _prep_local_path() if PREP_CACHE else None
        if PREP_CACHE_REQUIRED and not PREP_CACHE:
            raise RuntimeError("ELR_PREP_CACHE_REQUIRED=1 needs ELR_PREP_CACHE")
        if PREP_ONLY and not PREP_CACHE:
            raise RuntimeError("ELR_PREP_ONLY=1 needs ELR_PREP_CACHE")
        restored = bool(PREP_CACHE and _prep_exists(prep_local))
        if restored:
            table, store, mf, prep_cache_info = load_prep_cache(prep_local)
        else:
            if PREP_CACHE_REQUIRED:
                raise FileNotFoundError(f"ELR_PREP_CACHE_REQUIRED=1 but {PREP_CACHE} does not exist")
            logs = T5.load_fake() if FAKE else (stream_metadata_local_dir() if LOCAL_META_DIR else T5.stream_metadata())
            samples_by_log, tmap = {}, {}
            for lg in T5.LOGS:
                if lg in logs:
                    samples_by_log[lg] = B1.build_samples(logs[lg], lg)
                    tmap.update(T5.onset_times(logs[lg]))
            del logs
            gc.collect()
            store: dict = {}
            for i in T5.SHARDS:
                info = T5.fake_shard(i, samples_by_log, store) if FAKE else (
                    prepare_shard_local(i, None, samples_by_log, store) if LOCAL_SHARD_DIR else T5.prepare_shard(i, None, samples_by_log, store))
                log(f"shard {i}: {info}")
            table = T5.FrameTable().build(samples_by_log, store, tmap, np.random.default_rng(0))
            train_fids, mf = T5.moving_filter(table)
        results["moving_filter"] = mf
        log("moving filter", json.dumps(mf))
        keep = {r["fid"] for r in table.rows if not r["held"] and T5.is_moving(r)}
        rows = [r for r in table.rows if r["held"] or r["fid"] in keep]
        if not rows:
            raise RuntimeError("no frames")
        cache = ViewTable(cache_capacity(rows))
        build_view_table(rows, cache, np.random.default_rng(0))
        d = cache.tensors()
        d, drop_info = drop_pure_dlat_rows(d)
        results["pure_dlat_drop"] = drop_info
        log("view table (pure-dlat dropped)", json.dumps(drop_info))
        if PREP_CACHE and not restored:
            prep_cache_info = save_prep_cache(prep_local, table, store, rows, mf)
        results["prep_cache"] = prep_cache_info
        results["prep_minutes"] = wall_min()
        results["data_sources"] = {
            "meta": "fake" if FAKE else (f"ELR_META_DIR={LOCAL_META_DIR}" if LOCAL_META_DIR else (
                f"ELR_META_TGZ={LOCAL_META_TGZ}" if LOCAL_META_TGZ else T5.META_URL)),
            "shards": "fake" if FAKE else (f"ELR_SHARD_DIR={LOCAL_SHARD_DIR}" if LOCAL_SHARD_DIR else T5.SHARD_URL),
            "timm_weights": LOCAL_TIMM_WEIGHTS or f"timm:{DELS.ENCODER_MODEL}",
            "out": str(WORK), "tmp": str(TMP),
        }
        check_budget("after prep")
        if PREP_ONLY:
            results["status"] = "prep_only"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text(str(0) + chr(10))
            return 0

        model, model_info = make_model(device, seed=TRAIN_SEED)
        results["model_info"] = model_info
        log("model ready", json.dumps(model_info))

        loader = T5.Loader(table, store)
        d["_loader"] = loader
        tok, tok_info = load_or_build_token_cache(model, d, device)
        d["_tok"] = tok
        results["token_cache"] = tok_info

        t = time.time()
        epoch_heads: dict = {}
        data_meta = {
            "shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
            "frames_total": len(table.rows), "cached_frames": len(rows),
        }

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep_i = int(state["epoch"])
            eff_epochs = int(state["epochs"])
            name = f"{EPOCH_HEAD_PREFIX}{ep_i:02d}.pt"
            epoch_heads[name] = save_checkpoint(
                WORK / name, model, model_info, data_meta,
                {
                    "epoch": ep_i, "epochs": eff_epochs,
                    "held_report": state["history"][-1]["held_report"],
                    "s_per_step": state["history"][-1].get("s_per_step"),
                    "pure_dlat_drop": drop_info,
                    "licence": "cc-by-nc-sa-4.0 (research only; keep private)",
                },
            )
            log(f"DEL-S v1.1 saved {name} sha256 {epoch_heads[name]}")
            results["held_metrics_by_epoch"] = [epoch_metrics(h["epoch"], h["held_report"]) for h in state["history"]]
            results["selection"] = select_epoch(state["history"])
            results["selection_fallback"] = results["selection"]["selection_fallback"]
            results["epoch_heads"] = dict(epoch_heads)

        hist, info, best = train(
            model, d, loader, device, EPOCHS, seed=TRAIN_SEED, resume=resume,
            on_epoch_end=_save_epoch, stop_after=STOP_AFTER_EPOCH,
        )
        eff_epochs = int(info["epochs"])
        results["epochs"] = eff_epochs
        results["timing"] = info["timing"]
        results["epoch_heads"] = epoch_heads
        results["history"] = hist
        results["train"] = info
        results["train_minutes"] = (time.time() - t) / 60.0
        results["held_b1_loss_by_epoch"] = [
            {"epoch": h["epoch"], "b1_loss_final": h["held_report"].get("b1_loss_final")}
            for h in hist
        ]
        results["held_curvature_gain_by_epoch"] = [
            {"epoch": h["epoch"], **(h["held_report"].get("curvature_gain") or {})} for h in hist
        ]
        results["held_recovery_by_epoch"] = [
            {
                "epoch": h["epoch"],
                "held_recovery_heading_per_deg_1s": h["held_report"].get("held_recovery_heading_per_deg_1s"),
                "held_recovery_heading_per_deg_4s": h["held_report"].get("held_recovery_heading_per_deg_4s"),
                "held_recovery_n": h["held_report"].get("held_recovery_n"),
            }
            for h in hist
        ]
        results["held_metrics_by_epoch"] = [epoch_metrics(h["epoch"], h["held_report"]) for h in hist]
        results["selection"] = select_epoch(hist)
        results["selection_fallback"] = results["selection"]["selection_fallback"]
        results["curve_loss"] = CURVE_LOSS_INFO
        if info.get("stopped_after_epoch"):
            results["status"] = f"STOPPED_AFTER_EPOCH_{info['stopped_after_epoch']}"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            return 0

        if best["best_state_dict"] is not None:
            model.load_state_dict(best["best_state_dict"], strict=True)
        selected_held = best["best_held_report"] or (hist[-1]["held_report"] if hist else {})
        selected_ep = best["best_epoch"] or (hist[-1]["epoch"] if hist else 0)
        preds_payload = best["best_held_preds"] or {
            "frame": np.zeros((0,), dtype=np.int64),
            "u": np.zeros((0, 8), dtype=np.float32),
            "y": np.zeros((0, 8, 3), dtype=np.float32),
            "plan": np.zeros((0, 8, 3), dtype=np.float32),
            "plan_no_bias": np.zeros((0, 8, 3), dtype=np.float32),
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
        }
        np.savez_compressed(
            WORK / HELD_PREDS_FILE,
            frame=preds_payload["frame"],
            u=preds_payload["u"],
            y=preds_payload["y"],
            plan=preds_payload["plan"],
            plan_no_bias=preds_payload["plan_no_bias"],
            kap=preds_payload["kap"],
            ramp=preds_payload["ramp"],
        )
        preds_sha = sha256_file(WORK / HELD_PREDS_FILE)
        results["held_preds_sha256"] = preds_sha
        results["held_preds_n"] = int(len(preds_payload["frame"]))
        results["selected_epoch"] = selected_ep
        results["selected_moving_held_b1_loss"] = best["best_b1"]

        train_meta = {
            **info,
            "selection_fallback": results["selection_fallback"],
            "curve_loss": CURVE_LOSS_INFO,
            "epochs": eff_epochs,
            "selected_epoch": selected_ep,
            "lr_enc": LR_ENC,
            "lr_planner": LR_PLANNER,
            "wd": WD,
            "seed": TRAIN_SEED,
            "loss_weights": results["loss_weights"],
            "consist_margin_y": CONSIST_MARGIN_Y,
            "curvature_gain_filter": results["curvature_gain_filter"],
            "t_rec_s": T_REC,
            "vx_jitter": results["vx_jitter"],
            "appearance_aug": APPEARANCE_AUG,
            "target": TRAIN_TARGET,
            "pure_dlat_drop": drop_info,
            "held_report_selected": selected_held,
            "held_b1_loss_by_epoch": results["held_b1_loss_by_epoch"],
            "held_curvature_gain_by_epoch": results["held_curvature_gain_by_epoch"],
            "held_recovery_by_epoch": results["held_recovery_by_epoch"],
            "held_preds_file": HELD_PREDS_FILE,
            "held_preds_sha256": preds_sha,
            "licence": "cc-by-nc-sa-4.0 (research only; keep private)",
        }
        head_sha = save_checkpoint(WORK / HEAD_FILE, model, model_info, data_meta, train_meta)
        results["head_sha256"] = head_sha
        verdict = {
            "verdict": "COMPLETE",
            "kernel": KERNEL_NAME,
            "format": HEAD_FORMAT,
            "arm": ARM,
            "encoder_model": DELS.ENCODER_MODEL,
            "head_file": HEAD_FILE,
            "head_sha256": head_sha,
            "held_preds_file": HELD_PREDS_FILE,
            "held_preds_sha256": preds_sha,
            "epochs": eff_epochs,
            "selected_epoch": selected_ep,
            "selection": select_epoch(hist),
            "selection_fallback": select_epoch(hist)["selection_fallback"],
            "selected_moving_held_b1_loss": best["best_b1"],
            "measured_s_per_step": (info.get("timing") or {}).get("measured_s_per_step"),
            "held_kap4_gain_selected": (selected_held.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"),
            "held_recovery_1s_selected": selected_held.get("held_recovery_heading_per_deg_1s"),
            "held_recovery_4s_selected": selected_held.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": selected_held.get("wrapped_jump"),
            "label_wrapped_jump": selected_held.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": selected_held.get("swapped_cmd_y4_R_minus_S_median"),
            "cmd_bias_right": selected_held.get("cmd_bias_right"),
            "note": "Selected epoch follows the fixed held-only r24 rule; see selection_fallback. Run cpu_precheck_dels_v1_1.py (Gate 1) before Stage 2.",
        }
        (WORK / VERDICT_FILE).write_text(json.dumps(verdict, indent=2) + "\n")
        results["verdict"] = verdict
        results["status"] = "complete"
    except Abort as e:
        rc = 2
        results["status"] = "abort"
        results["error"] = str(e)
        log("ABORT:", e)
    except Exception as e:
        rc = 1
        results["status"] = "error"
        results["error"] = str(e)
        results["traceback"] = traceback.format_exc()
        log("ERROR:", e)
    results["wall_minutes"] = wall_min()
    (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (WORK / "rc").write_text(f"{rc}\n")
    log(f"done rc {rc} wall {results['wall_minutes']:.1f} min")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
