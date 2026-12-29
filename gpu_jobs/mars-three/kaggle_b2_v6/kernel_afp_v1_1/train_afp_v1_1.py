"""Azimuth-Field Planner (AFP) v1.1 training kernel (Idea Creator range_iter/r19b_azimuth_field_planner_v1_1_20261229.md, 29 Dec 2026).

New architecture on the unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk, trained on public OpenScene v1.1 trainval
(8 smallest camera shards, human driving logs only, NO teacher / NO distillation, NO Range / Mars / sim data).

v1.1 changes over v1:
  - 140 uniform 1 deg azimuth bins (-69.5..+69.5 deg), full attention with relative bias clamped to +-70,
    zero-initialised ego-frame command prior Linear(d, 8*140)(s) added to logits before mirror tie,
    coupled weighted-quadratic readout in fp32/float64 (autocast off).
  - Run tied_outputs readout and all losses in fp32 (autocast off).
  - v6.11 curvature_gain thresholds (KAPPA_GAIN_MIN 0.10, GAIN_MIN_ARC_M 6.0, GAIN_MIN_VX 1.5).
  - Before epoch 1: compute and log oracle metrics on the actual held rows (oracle kap4 gain, oracle recovery 1 s / 4 s).
  - Per epoch: log held readout jump (median & p95 |diff(heading)| deg) vs labels, and held road_sign_LEFT as well.
  - Names: format visual_afp-v1.1, arm AFPv1.1, kernel afp-v1-1, head_AFPv1_1.pt. V6_HARD_CAP_MIN 180.
  - Stores str(torch.__version__) everywhere (never TorchVersion), verified loadable with weights_only=True.

Knobs (tests only): AFP_EPOCHS (6), AFP_STOP_AFTER_EPOCH, AFP_RESUME, AFP_RESUME_CKPT, AFP_TRUNK_HEAD,
AFP_OUT or V6_OUT, V6_TMP, V6_FAKE=1, V6_MICRO (16), V6_ACCUM (4), V6_HARD_CAP_MIN (180).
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

OUT = Path(os.environ.get("AFP_OUT", os.environ.get("V6_OUT", "/kaggle/working")))
TMP = Path(os.environ.get("V6_TMP", "/tmp/afp_v1_1_tmp"))
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():
    _here = Path(__file__).resolve().parent
    if _here.name == "kernel_afp_v1_1":
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_afp_model as AFP  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402

T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
ZOOM = 1.00
DEPLOY_ZOOM = 1.00
T5.ZOOM = ZOOM

HEAD_FORMAT = AFP.HEAD_FORMAT
ARM = AFP.ARM
KERNEL_NAME = "afp-v1-1"
ABLATION_NAME = "AFPv1.1"
HEAD_FILE = "head_AFPv1_1.pt"
EPOCH_HEAD_PREFIX = "head_AFPv1_1_ep"
VERDICT_FILE = "verdict_AFPv1_1.json"
CKPT_PREFIX = "ckpt_afp_v1_1"

TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
SOURCE_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"  # head_B2v6_3.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")

TRAIN_SEED = 619
EPOCHS = int(os.environ.get("AFP_EPOCHS", "6"))
STOP_AFTER_EPOCH = int(os.environ.get("AFP_STOP_AFTER_EPOCH", "0"))
MICRO = int(os.environ.get("V6_MICRO", "16"))
ACCUM = int(os.environ.get("V6_ACCUM", "4"))
LR_HEAD = 3e-4
WD_HEAD = 0.01
GRAD_CLIP = 1.0

W_AZ = 1.0
W_RANGE = 0.5
W_B1 = 0.5
W_PAIR = 1.0
W_CURV = 0.0
SIGMA_BINS = 1.0
T_REC = 2.0
T_REC_DT = 0.5
W_PAIR_H = 4.0
PAIR_SCALE = 0.5

PERTURB = list(B2.PERTURB_V3)
HELD_PERTURB = list(B2.PERTURB_V3)
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
N_PERT = 2

VX_ZERO_P, VX_JITTER_P = 0.15, 0.45
VX_KEEP_P = 1.0 - VX_ZERO_P - VX_JITTER_P
VX_JITTER_LO, VX_JITTER_HI = 0.25, 2.5

# v6.11 curvature_gain thresholds (comparable with B2)
KAPPA_GAIN_MIN = 0.10
GAIN_MIN_ARC_M = 6.0
GAIN_MIN_VX = 1.5
APPEARANCE_AUG = True
TRAIN_TARGET = "afp_v1_1_human_recovery_t2s"

HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", "180"))
T0 = time.time()
LOG_LINES: list[str] = []


def log(*a):
    line = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG_LINES.append(line)
    try:
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "log.txt").open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def wall_min() -> float:
    return (time.time() - T0) / 60


def rss_gib() -> float:
    return T5.rss_gib()


class Abort(Exception):
    pass


def check_budget(where: str):
    if wall_min() > HARD_CAP_MIN:
        raise Abort(f"wall {wall_min():.1f} min > hard cap {HARD_CAP_MIN:.0f} min at {where}")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def find_source_head() -> tuple[Path, list[str]]:
    tried: list[str] = []
    cands: list[Path] = []
    if os.environ.get("AFP_TRUNK_HEAD"):
        cands.append(Path(os.environ["AFP_TRUNK_HEAD"]))
    cands += [
        Path("/kaggle/input/b2v63-head-private/head_B2v6_3.pt"),
        Path("/kaggle/input/datasets/hiddenslave/b2v63-head-private/head_B2v6_3.pt"),
    ]
    if Path("/kaggle/input").is_dir():
        cands += [Path(q) for q in sorted(glob.glob("/kaggle/input/**/head_B2v6_3.pt", recursive=True))]
    cands.append(SOURCE_LOCAL)
    for c in cands:
        tried.append(str(c))
        if c.is_file():
            return c, tried
    raise FileNotFoundError(
        f"head_B2v6_3.pt not found; tried {tried}. Attach dataset hiddenslave/b2v63-head-private or set AFP_TRUNK_HEAD."
    )


def load_source_head(verify_sha: bool = True) -> tuple[dict, dict]:
    pth, tried = find_source_head()
    sha = sha256_file(pth)
    if verify_sha and not FAKE and sha != SOURCE_SHA256:
        raise RuntimeError(f"{pth}: sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(pth, map_location="cpu", weights_only=True)
    if "trunk_state_dict" not in ck:
        raise RuntimeError(f"{pth}: missing trunk_state_dict")
    assert len(ck["trunk_state_dict"]) == 174, len(ck["trunk_state_dict"])
    info = {
        "name": pth.name,
        "path": str(pth),
        "sha256": sha,
        "candidates_tried": tried,
        "trunk_tensors": len(ck["trunk_state_dict"]),
        "trunk": ck.get("trunk", {}),
    }
    return ck, info


def frozen_report(model: AFP.VisualAfp) -> dict:
    tp = list(model.trunk.parameters())
    trainable = [p for p in tp if p.requires_grad]
    return {
        "trunk_param_tensors": len(tp),
        "trainable_trunk_tensors": len(trainable),
        "trainable_trunk_params": int(sum(p.numel() for p in trainable)),
        "trunk_training_mode": bool(model.trunk.training),
        "trunk_k": int(getattr(model.trunk, "k", -1)),
        "head_trainable_tensors": sum(1 for p in model.head.parameters() if p.requires_grad),
        "head_tensors": len(list(model.head.parameters())),
        "head_params": int(sum(p.numel() for p in model.head.parameters())),
        "exact": (
            not trainable
            and not model.trunk.training
            and int(getattr(model.trunk, "k", -1)) == 0
            and all(p.requires_grad for p in model.head.parameters())
        ),
    }


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED) -> tuple[AFP.VisualAfp, dict]:
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    trunk.requires_grad_(False)
    trunk.eval()
    head = AFP.AzimuthFieldHead()
    model = AFP.VisualAfp(trunk, head, mask_accel=True).to(device)
    chk = frozen_report(model)
    assert chk["exact"], chk
    return model, chk


def trunk_diff_vs(model: AFP.VisualAfp, ref: dict) -> dict:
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
    return {
        "trunk_tensors": len(ref),
        "changed_tensors": len(changed),
        "changed": changed[:20],
        "max_abs_diff": mx,
        "bit_identical": not changed and mx == 0.0,
    }


def drop_pure_dlat_rows(d: dict) -> tuple[dict, dict]:
    n0 = len(d["dlat"])
    pure = d["dlat"] != 0
    assert not bool((pure & (d["dyaw"] != 0)).any()), "mixed dyaw+dlat rows are not expected"
    keep = ~pure
    out = {k: (v[keep] if torch.is_tensor(v) and k != "_loader" else v) for k, v in d.items()}
    info = {
        "rows_before": int(n0),
        "rows_after": int(keep.sum()),
        "dropped_pure_dlat_rows": int(pure.sum()),
        "dropped_train_pure_dlat": int((pure & (d["split"] == 0)).sum()),
        "dropped_held_pure_dlat": int((pure & (d["split"] == 1)).sum()),
        "kept_train_clean": int((keep & (d["split"] == 0) & (d["cond"] == 0)).sum()),
        "kept_train_dyaw": int((keep & (d["split"] == 0) & (d["dyaw"] != 0)).sum()),
        "kept_held_clean": int((keep & (d["split"] == 1) & (d["cond"] == 0)).sum()),
        "kept_held_dyaw": int((keep & (d["split"] == 1) & (d["dyaw"] != 0)).sum()),
        "remaining_dlat_rows": int((out["dlat"] != 0).sum()),
    }
    assert info["remaining_dlat_rows"] == 0
    return out, info


# ------------------------------------------------------------------------------------------------- view table & rendering
class ViewTable:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near")}

    def add(self, r, split, dyaw, dlat, cond):
        if self.n >= self.capacity:
            raise RuntimeError(f"view table capacity {self.capacity} exceeded")
        self.n += 1
        for k, v in (
            ("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split),
            ("dyaw", dyaw), ("dlat", dlat), ("cond", cond), ("moving", T5.is_moving(r)), ("near", r["near_straight"]),
        ):
            self.meta[k].append(v)

    def __len__(self):
        return self.n

    def tensors(self) -> dict:
        m = self.meta
        d = {"u": torch.from_numpy(np.stack(m["u"])).float(), "y": torch.from_numpy(np.stack(m["y"])).float()}
        for k in ("frame", "split", "cond", "moving", "near"):
            d[k] = torch.tensor([int(v) for v in m[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor([float(v) for v in m[k]])
        return d


def frame_views(r: dict, rng) -> list[tuple[float, float, int]]:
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
    for r in rows:
        for dy, dl, c in frame_views(r, rng):
            table.add(r, int(r["held"]), dy, dl, c)


def render_rows(loader, d: dict, rows) -> list[np.ndarray]:
    rows = [int(r) for r in rows]
    if not rows:
        return []
    views = loader.batch(
        [int(d["frame"][r]) for r in rows],
        [[(float(d["dyaw"][r]), float(d["dlat"][r]))] for r in rows],
    )
    return [v[0] if v[0].dtype != np.uint8 else v[0].astype(np.float32) for v in views]


def frame_aug(fid: int, epoch: int, seed: int = 0) -> dict:
    return B2.sample_aug(np.random.default_rng([seed, int(epoch), int(fid)]))


def trunk_inputs(stitches: list[np.ndarray], augs: list[dict] | None, device: str):
    x01 = T5.to_tensor01(stitches).to(device)
    if augs is None:
        xa = MT.stitch_to_trunk_input(x01)
        return xa, torch.flip(xa, dims=[-1])
    xs, xf = T5.augment_views([x01], augs)
    return xs[0], xf[0]


@torch.no_grad()
def row_tokens(model: AFP.VisualAfp, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0):
    stitches = render_rows(loader, d, rows)
    augs = [frame_aug(int(d["frame"][int(r)]), epoch, seed) for r in rows] if (epoch is not None and APPEARANCE_AUG) else None
    xa, xb = trunk_inputs(stitches, augs, device)
    with amp_ctx(device):
        return model.trunk(xa).detach(), model.trunk(xb).detach()


def partner_of(d: dict, ids: torch.Tensor) -> torch.Tensor:
    clean_of = {int(d["frame"][int(r)]): i for i, r in enumerate(ids.tolist()) if int(d["cond"][int(r)]) == 0}
    out = []
    for i, r in enumerate(ids.tolist()):
        out.append(i if int(d["cond"][int(r)]) == 0 else clean_of[int(d["frame"][int(r)])])
    return torch.tensor(out, dtype=torch.long)


def vx_draw_v6(fid: int, epoch: int, seed: int = 0) -> tuple[str, float]:
    rng = np.random.default_rng([seed + 17003, int(epoch), int(fid)])
    p = float(rng.random())
    if p < VX_ZERO_P:
        return "zero", 0.0
    if p < VX_ZERO_P + VX_JITTER_P:
        return "jitter", float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
    return "keep", 1.0


def vx_jitter_v6(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    out = u.clone()
    seen: dict[int, tuple[str, float]] = {}
    modes = {"zero": 0, "jitter": 0, "keep": 0}
    for i, fid in enumerate(fids):
        fid = int(fid)
        if fid not in seen:
            seen[fid] = vx_draw_v6(fid, epoch, seed)
            modes[seen[fid][0]] += 1
        mode, val = seen[fid]
        if mode == "zero":
            out[i, 4] = 0.0
        elif mode == "jitter":
            out[i, 4] = out[i, 4] * val
    return out, modes


# ------------------------------------------------------------------------------------------------- targets, losses & metrics
def _recovery_dpsi(psi: torch.Tensor) -> torch.Tensor:
    d = torch.diff(torch.cat([torch.zeros_like(psi[:, :1]), psi], 1), dim=1)
    return torch.atan2(torch.sin(d), torch.cos(d))


def recovery_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, dt: float = T_REC_DT,
                    t_rec: float = T_REC) -> torch.Tensor:
    """v6.11 analytic recovery target from logged human path only. Clean rows unchanged; no dlat rows."""
    assert not bool((dlat != 0).any()), "AFP v1.1: no dlat rows"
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
    dp = p_pert - p_orig
    dy = y_pert - y_orig
    return PAIR_SCALE * ((dp[..., 1] - dy[..., 1]).abs().mean(1) + W_PAIR_H * (dp[..., 2] - dy[..., 2]).abs().mean(1))


def amp_ctx(device: str):
    return torch.amp.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.amp.autocast("cpu", enabled=False)


def kap4_deg_per_m(p: torch.Tensor) -> torch.Tensor:
    arc = B2.plan_step_lengths(p).sum(1).clamp_min(1e-3)
    return torch.rad2deg(p[:, 7, 2].float()) / arc


def curvature_gain(p: torch.Tensor, y: torch.Tensor, thr: float = KAPPA_GAIN_MIN, vx: torch.Tensor | None = None,
                   min_arc: float = GAIN_MIN_ARC_M, min_vx: float = GAIN_MIN_VX) -> dict:
    arc_gt = B2.plan_step_lengths(y).sum(1)
    kp = kap4_deg_per_m(p).cpu().numpy()
    kg = kap4_deg_per_m(y).cpu().numpy()
    m = (np.abs(kg) >= thr) & (arc_gt.cpu().numpy() >= min_arc)
    if vx is not None:
        m = m & (vx.cpu().numpy() >= min_vx)
    if not int(m.sum()):
        return {"n": 0, "median_abs_kap4_pred_over_gt": None, "ratio_p25": None, "ratio_p75": None}
    rat = np.abs(kp[m]) / np.abs(kg[m])
    return {
        "n": int(m.sum()),
        "median_abs_kap4_pred_over_gt": float(np.median(rat)),
        "ratio_p25": float(np.percentile(rat, 25)),
        "ratio_p75": float(np.percentile(rat, 75)),
    }


def kink_metrics(p: torch.Tensor) -> dict:
    p = p.float()
    d = p[:, 0, :2].norm(dim=-1).clamp_min(1e-3)
    k1 = torch.rad2deg(p[:, 0, 2]) / d
    k4 = kap4_deg_per_m(p)
    rat = (k1.abs() / k4.abs().clamp_min(1e-3)).cpu().numpy()
    return {"median_abs_k1_over_kap4": float(np.median(rat)), "n": int(p.shape[0])}


@torch.no_grad()
def held_oracle_report(d: dict, az_bin_rad: torch.Tensor) -> dict:
    """Before epoch 1: pass ideal Gaussian logits of actual held labels + label range through the coupled readout,
    reporting oracle kap4 gain, oracle recovery 1 s / 4 s, oracle xy error, and jump vs labels."""
    az = az_bin_rad.detach().cpu().float()
    held = d["split"] == 1
    clean_rows = torch.nonzero(held & (d["cond"] == 0)).flatten()
    out: dict = {"clean_n": int(len(clean_rows))}
    if len(clean_rows):
        y_clean = d["y"][clean_rows].float().cpu()
        p_oracle = AFP.oracle_readout_plan(y_clean, az)
        out["oracle_xy_err_m"] = float((p_oracle[..., :2] - y_clean[..., :2]).norm(dim=-1).mean())
        out["oracle_jump"] = AFP.readout_jump_deg(p_oracle)
        out["label_jump"] = AFP.readout_jump_deg(y_clean)
        # Curvature gain on STRAIGHT + RIGHT clean held rows (same selection as held_epoch_report)
        sr_mask = (d["u"][clean_rows][:, 1] == 1) | (d["u"][clean_rows][:, 2] == 1)
        if sr_mask.any():
            out["oracle_curvature_gain"] = curvature_gain(
                p_oracle[sr_mask], y_clean[sr_mask], vx=d["u"][clean_rows][sr_mask][:, 4]
            )
        else:
            out["oracle_curvature_gain"] = {"n": 0, "median_abs_kap4_pred_over_gt": None}
        out["oracle_kap4_gain"] = out["oracle_curvature_gain"].get("median_abs_kap4_pred_over_gt")
    else:
        out["oracle_kap4_gain"] = None

    dy_rows = torch.nonzero(held & (d["dyaw"] != 0)).flatten()
    clean_of = {int(d["frame"][r]): int(r) for r in clean_rows.tolist()}
    pert, base = [], []
    for r in dy_rows.tolist():
        c = clean_of.get(int(d["frame"][r]))
        if c is not None:
            pert.append(int(r))
            base.append(int(c))
    if pert:
        ip = torch.tensor(pert, dtype=torch.long)
        ib = torch.tensor(base, dtype=torch.long)
        y_pert = recovery_target(d["y"][ip], d["dyaw"][ip], d["dlat"][ip]).cpu()
        y_base = d["y"][ib].float().cpu()
        pp = AFP.oracle_readout_plan(y_pert, az)
        pb = AFP.oracle_readout_plan(y_base, az)
        deg = torch.rad2deg(d["dyaw"][ip].float().cpu())
        h1 = torch.rad2deg(pp[:, 1, 2] - pb[:, 1, 2])
        h4 = torch.rad2deg(pp[:, 7, 2] - pb[:, 7, 2])
        out["oracle_recovery_1s"] = float((-(h1 / deg)).mean())
        out["oracle_recovery_4s"] = float((-(h4 / deg)).mean())
        out["oracle_recovery_n"] = int(len(pert))
    else:
        out["oracle_recovery_1s"] = None
        out["oracle_recovery_4s"] = None
        out["oracle_recovery_n"] = 0
    return out


@torch.no_grad()
def eval_tokens(model: AFP.VisualAfp, d: dict, ids: torch.Tensor, device: str = "cpu", bs: int = 16):
    loader = d["_loader"]
    aa, bb = [], []
    for k in range(0, len(ids), bs):
        a, b = row_tokens(model, loader, d, ids[k:k + bs], device, epoch=None)
        aa.append(a.cpu())
        bb.append(b.cpu())
    return torch.cat(aa), torch.cat(bb)


@torch.no_grad()
def predict_cached(model: AFP.VisualAfp, d: dict, ids: torch.Tensor, device: str = "cpu",
                   tokens: tuple[torch.Tensor, torch.Tensor] | None = None, bs: int = 64) -> torch.Tensor:
    aa, bb = tokens if tokens is not None else eval_tokens(model, d, ids, device)
    out = []
    for k in range(0, len(ids), bs):
        j = ids[k:k + bs]
        out.append(model.combine(aa[k:k + bs].to(device), bb[k:k + bs].to(device), d["u"][j].to(device)).cpu())
    return torch.cat(out)


@torch.no_grad()
def held_recovery_report(model: AFP.VisualAfp, d: dict, device: str,
                         held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> dict:
    held = d["split"] == 1
    dy_rows = torch.nonzero(held & (d["dyaw"] != 0)).flatten()
    if not len(dy_rows):
        return {"held_recovery_heading_per_deg_1s": None, "held_recovery_heading_per_deg_4s": None, "held_recovery_n": 0}
    clean_of = {int(d["frame"][r]): int(r) for r in torch.nonzero(held & (d["cond"] == 0)).flatten().tolist()}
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
    tp = tb = None
    if held_tok_cache is not None:
        tp = (torch.stack([held_tok_cache[r][0] for r in pert]), torch.stack([held_tok_cache[r][1] for r in pert]))
        tb = (torch.stack([held_tok_cache[r][0] for r in base]), torch.stack([held_tok_cache[r][1] for r in base]))
    pp = predict_cached(model, d, ip, device, tokens=tp)
    pb = predict_cached(model, d, ib, device, tokens=tb)
    deg = torch.rad2deg(d["dyaw"][ip].float().cpu())
    h1 = torch.rad2deg(pp[:, 1, 2].float().cpu() - pb[:, 1, 2].float().cpu())
    h4 = torch.rad2deg(pp[:, 7, 2].float().cpu() - pb[:, 7, 2].float().cpu())
    return {
        "held_recovery_heading_per_deg_1s": float((-(h1 / deg)).mean()),
        "held_recovery_heading_per_deg_4s": float((-(h4 / deg)).mean()),
        "held_recovery_n": int(len(pert)),
    }


@torch.no_grad()
def held_epoch_report(model: AFP.VisualAfp, d: dict, device: str,
                      held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> dict:
    was = model.head.training
    model.head.eval()
    model.trunk.eval()
    res: dict = {}
    base = (d["split"] == 1) & (d["cond"] == 0)
    all_rows = torch.nonzero(base).flatten()
    if held_tok_cache is not None:
        tk_all = (torch.stack([held_tok_cache[int(r)][0] for r in all_rows.tolist()]),
                  torch.stack([held_tok_cache[int(r)][1] for r in all_rows.tolist()]))
    else:
        tk_all = eval_tokens(model, d, all_rows, device)
    pos = {int(r): i for i, r in enumerate(all_rows.tolist())}
    # Full clean held predictions for readout jump vs labels
    if len(all_rows):
        p_all = predict_cached(model, d, all_rows, device, tokens=tk_all)
        res["readout_jump"] = AFP.readout_jump_deg(p_all)
        res["label_jump"] = AFP.readout_jump_deg(d["y"][all_rows])
    gains_p, gains_y, gains_vx = [], [], []
    for nm, c in (("LEFT", 0), ("STRAIGHT", 1), ("RIGHT", 2)):
        rows = torch.nonzero(base & (d["u"][:, c] == 1)).flatten()
        if not len(rows):
            continue
        sel = torch.tensor([pos[int(r)] for r in rows.tolist()], dtype=torch.long)
        p = predict_cached(model, d, rows, device, tokens=(tk_all[0][sel], tk_all[1][sel]))
        if nm in ("STRAIGHT", "RIGHT"):
            gains_p.append(p)
            gains_y.append(d["y"][rows])
            gains_vx.append(d["u"][rows][:, 4])
            res[f"kink_{nm}"] = kink_metrics(p)["median_abs_k1_over_kap4"]
        y = d["y"][rows]
        m = y[:, 7, 2].abs() >= math.radians(2.0)
        if m.any():
            res[f"road_sign_{nm}"] = float((torch.sign(p[m, 7, 2]) == torch.sign(y[m, 7, 2])).float().mean())
    res["curvature_gain"] = (
        curvature_gain(torch.cat(gains_p), torch.cat(gains_y), vx=torch.cat(gains_vx))
        if gains_p else {"median_abs_kap4_pred_over_gt": None, "n": 0}
    )
    res.update(held_recovery_report(model, d, device, held_tok_cache=held_tok_cache))
    if was:
        model.head.train()
    return res


def atomic_save(obj, path: Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_epoch_ckpt(state: dict):
    ep = int(state["epoch"])
    atomic_save(state, WORK / f"{CKPT_PREFIX}_epoch{ep:02d}.pt")
    atomic_save(state, WORK / f"{CKPT_PREFIX}_latest.pt")


def find_resume_ckpt() -> Path | None:
    p = os.environ.get("AFP_RESUME_CKPT")
    if p:
        return Path(p)
    if os.environ.get("AFP_RESUME") == "1":
        cand = WORK / f"{CKPT_PREFIX}_latest.pt"
        if cand.is_file():
            return cand
    return None


def train(model: AFP.VisualAfp, d: dict, loader, device: str, epochs: int = EPOCHS, seed: int = TRAIN_SEED,
          resume: dict | None = None, on_epoch_end=None, stop_after: int = 0):
    torch.manual_seed(seed)
    head = model.head
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    y = recovery_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)
    theta_gt = torch.atan2(y[..., 1], y[..., 0])
    r_gt = torch.hypot(y[..., 0], y[..., 1])
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    assert int((d["dlat"] != 0).sum()) == 0, "AFP v1.1: pure-dlat rows must be dropped before training"
    assert int((dlat_rows != 0).sum()) == 0

    row_counts = {
        "train_rows": int(n),
        "train_clean_rows": int((cond == 0).sum()),
        "train_dyaw_rows": int((d["dyaw"][ids] != 0).sum()),
        "train_pure_dlat_rows": 0,
        "held_rows": int((d["split"] == 1).sum()),
        "held_pure_dlat_rows": 0,
    }

    model.trunk.set_unfrozen(0)
    model.trunk.requires_grad_(False)
    model.trunk.eval()
    head_params = list(head.parameters())
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    opt = torch.optim.AdamW([{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs * steps_per_epoch))

    held_ids = torch.nonzero(d["split"] == 1).flatten()
    held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if len(held_ids):
        ha, hb = eval_tokens(model, d, held_ids, device)
        for idx_i, r in enumerate(held_ids.tolist()):
            held_tok_cache[int(r)] = (ha[idx_i], hb[idx_i])

    hist: list[dict] = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    aug_counts = {"identity": 0, "augmented": 0}
    start_ep = 0
    if resume is not None:
        model.head.load_state_dict(resume["head_state_dict"], strict=True)
        model.trunk.load_state_dict(resume["trunk_state_dict"], strict=True)
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        if device == "cuda" and resume.get("cuda_rng"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng"]])
        start_ep = int(resume["epoch"])
        hist = list(resume["history"])
        vx_modes_total = dict(resume["vx_modes_total"])
        aug_counts = dict(resume["aug_counts"])
        log(f"AFP v1.1 RESUME: continuing after epoch {start_ep}/{epochs}")

    def tok(j_local, ep):
        return row_tokens(model, loader, d, ids[j_local.cpu()], device, epoch=ep, seed=seed)

    stopped_after = None
    for ep in range(start_ep, epochs):
        check_budget(f"epoch {ep}")
        t_ep = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        head.train()
        model.trunk.eval()
        assert not model.trunk.training and not any(q.requires_grad for q in model.trunk.parameters())
        u_ep, modes = vx_jitter_v6(u0, frames.tolist(), ep + 1, seed)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        for f in sorted(set(int(x) for x in frames.tolist())):
            aug_counts["identity" if frame_aug(f, ep + 1, seed).get("identity") else "augmented"] += 1
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "az", "range", "b1", "pair")}
        n_pair_rows = 0
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            a, b = tok(j, ep + 1)
            # Spec: run tied_outputs readout and all losses in fp32 (autocast off)
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                logits, _ds, r_pred, _theta, p = model.tied_outputs(a, b, u_ep[j])
                l_az = AFP.azimuth_ce_loss(logits, theta_gt[j], head.az_bin_rad, sigma_bins=SIGMA_BINS)
                l_range = AFP.range_log_l1_loss(r_pred, r_gt[j])
                l_b1 = B1.loss_fn(p, y[j])
                jp_mask = is_pair[j]
                jp = j[jp_mask]
                if len(jp):
                    po = pair_d[jp]
                    a_o, b_o = tok(po, ep + 1)
                    p_o = model.combine(a_o, b_o, u_ep[po])
                    pr_rows = pair_profile_rows(p[jp_mask], p_o, y[jp], y[po])
                    l_pair = pr_rows.mean()
                    n_pair_rows += int(len(jp))
                else:
                    l_pair = torch.zeros((), device=device)
                loss = W_AZ * l_az + W_RANGE * l_range + W_B1 * l_b1 + W_PAIR * l_pair
            (loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                torch.nn.utils.clip_grad_norm_(head_params, GRAD_CLIP)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
            for nm, v in (("loss", loss), ("az", l_az), ("range", l_range), ("b1", l_b1), ("pair", l_pair)):
                tot[nm] += float(v.detach()) * len(j)
        rep = held_epoch_report(model, d, device, held_tok_cache=held_tok_cache)
        h = {
            "epoch": ep + 1,
            **{f"train_{nm}": v / n for nm, v in tot.items()},
            "pair_rows_dyaw": n_pair_rows,
            "row_counts": row_counts,
            "trunk_trainable_tensors": sum(1 for q in model.trunk.parameters() if q.requires_grad),
            "trunk_training_mode": bool(model.trunk.training),
            "held_report": rep,
            "optimiser_steps": n_opt,
            "epoch_minutes": (time.time() - t_ep) / 60,
            "lr_head": float(opt.param_groups[0]["lr"]),
        }
        if device == "cuda":
            h["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        hist.append(h)
        kg = rep.get("curvature_gain") or {}
        rj = rep.get("readout_jump") or {}
        lj = rep.get("label_jump") or {}
        log(
            f"AFP v1.1 epoch {ep + 1}/{epochs}: "
            + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | held kap4_gain {kg.get('median_abs_kap4_pred_over_gt')} rec1s {rep.get('held_recovery_heading_per_deg_1s')} "
            + f"jump {rj.get('median_deg')}/{rj.get('p95_deg')} (lbl {lj.get('median_deg')}/{lj.get('p95_deg')}) "
            + f"sign L/S/R {rep.get('road_sign_LEFT')}/{rep.get('road_sign_STRAIGHT')}/{rep.get('road_sign_RIGHT')} "
            + f"({n} rows, {h['epoch_minutes']:.2f} min)"
        )
        if on_epoch_end is not None:
            on_epoch_end({
                "epoch": ep + 1,
                "epochs": epochs,
                "seed": seed,
                "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                "trunk_state_dict": {k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "torch_rng": torch.get_rng_state().cpu(),
                "cuda_rng": [x.cpu() for x in torch.cuda.get_rng_state_all()] if device == "cuda" else None,
                "history": hist,
                "vx_modes_total": vx_modes_total,
                "aug_counts": aug_counts,
            })
        if stop_after and (ep + 1) >= stop_after and (ep + 1) < epochs:
            stopped_after = ep + 1
            break
    info = {
        "rows_total": int(n),
        "row_counts": row_counts,
        "vx_modes_total": vx_modes_total,
        "appearance_aug_counts": aug_counts,
        "stopped_after_epoch": stopped_after,
    }
    return hist, info


def save_checkpoint(path, model: AFP.VisualAfp, src_info: dict, data_meta: dict, train_meta: dict) -> str:
    ck = {
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "symmetric": True,
        "input_zoom": DEPLOY_ZOOM,
        "train_zoom": ZOOM,
        "mask_accel": True,
        "head_type": "azimuth_field_polar_v1_1",
        "memory": "none",
        "n_bins": AFP.N_BINS,
        "rel_bias_max": AFP.REL_BIAS_MAX,
        "readout": "coupled_quadratic_v1_1",
        "readout_half_win": AFP.READOUT_HALF_WIN,
        "torch_version": str(torch.__version__),
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "trunk_state_dict": {k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()},
        "trunk": {
            "model": MT.TRUNK_MODEL,
            "revision": TRUNK_REVISION,
            "sha256": TRUNK_SHA256,
            "frozen": True,
            "K": 0,
            "unfrozen": "none (trunk frozen 100 %)",
            "source": f"trunk_state_dict of {src_info['name']}; frozen for the whole run",
        },
        "source_head": {"name": src_info["name"], "sha256": src_info["sha256"]},
        "init": {"trunk": f"{src_info['name']} trunk_state_dict", "head": "fresh AzimuthFieldHead v1.1", "train_seed": TRAIN_SEED},
        "perturbations": [[dy, dl] for dy, dl in DYAW_ONLY],
        "data": data_meta,
        "train": train_meta,
        "train_target": TRAIN_TARGET,
        "epochs": int(train_meta.get("epochs", EPOCHS)),
        "pure_dlat_rows": "dropped (clean OpenScene rows + dyaw rows only)",
        "teacher": None,
        "distillation": False,
    }
    if "epoch" in train_meta:
        ck["epoch"] = int(train_meta["epoch"])
    atomic_save(ck, Path(path))
    _ = torch.load(path, map_location="cpu", weights_only=True)
    return sha256_file(path)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    if not ((os.environ.get("AFP_RESUME") == "1" or os.environ.get("AFP_RESUME_CKPT")) and (WORK / "log.txt").is_file()):
        (WORK / "log.txt").write_text("")
    rc = 0
    results: dict = {
        "device": device,
        "torch": str(torch.__version__),
        "kernel": KERNEL_NAME,
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "head_file": HEAD_FILE,
        "train_zoom": ZOOM,
        "input_zoom": DEPLOY_ZOOM,
        "mask_accel": True,
        "teacher": None,
        "distillation": False,
        "train_target": TRAIN_TARGET,
        "loss_weights": {"az": W_AZ, "range": W_RANGE, "b1": W_B1, "pair": W_PAIR, "curv": W_CURV},
        "curvature_gain_filter": {"min_abs_kap4_gt": KAPPA_GAIN_MIN, "min_arc_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX},
        "sigma_bins": SIGMA_BINS,
        "t_rec_s": T_REC,
        "epochs": EPOCHS,
        "seed": TRAIN_SEED,
        "lr_head": LR_HEAD,
        "wd_head": WD_HEAD,
        "micro": MICRO,
        "accum": ACCUM,
        "hard_cap_min": HARD_CAP_MIN,
        "appearance_aug": APPEARANCE_AUG,
        "vx_jitter": {"zero_p": VX_ZERO_P, "jitter_p": VX_JITTER_P, "keep_p": VX_KEEP_P,
                      "uniform": [VX_JITTER_LO, VX_JITTER_HI]},
        "dyaw_rows": [[dy, dl] for dy, dl in DYAW_ONLY],
        "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); human labels only; no Range / Mars data",
    }
    try:
        assert abs(T5.ZOOM - ZOOM) < 1e-12
        src, src_info = load_source_head()
        results["trunk_source"] = {k: v for k, v in src_info.items() if k != "trunk"}
        log("trunk source", json.dumps(results["trunk_source"]))
        resume_path = find_resume_ckpt()
        resume = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path is not None else None
        results["resume"] = {"path": str(resume_path) if resume_path else None, "epoch": int(resume["epoch"]) if resume else 0}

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

        model, fchk = make_model(src, device, seed=TRAIN_SEED)
        results["frozen_check"] = fchk
        log("model ready", json.dumps(fchk))

        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = ViewTable(cap)
        build_view_table(rows, cache, np.random.default_rng(0))
        d = cache.tensors()
        d, drop_info = drop_pure_dlat_rows(d)
        d["_loader"] = loader
        results["pure_dlat_drop"] = drop_info
        log("view table (pure-dlat dropped)", json.dumps(drop_info))

        # Before epoch 1: oracle metrics on actual held rows
        oracle = held_oracle_report(d, model.head.az_bin_rad)
        results["held_oracle"] = oracle
        log("held oracle (before epoch 1)", json.dumps(oracle))

        t = time.time()
        epoch_heads: dict = {}
        data_meta = {"shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
                     "frames_total": len(table.rows), "cached_frames": len(rows)}

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep = int(state["epoch"])
            name = f"{EPOCH_HEAD_PREFIX}{ep:02d}.pt"
            td_ep = trunk_diff_vs(model, src["trunk_state_dict"])
            if not td_ep["bit_identical"]:
                raise RuntimeError(f"AFP v1.1: trunk changed after epoch {ep}: {td_ep}")
            epoch_heads[name] = save_checkpoint(
                WORK / name, model, src_info, data_meta,
                {"epoch": ep, "epochs": EPOCHS, "trunk": "frozen 100 %", "trunk_change": td_ep,
                 "held_oracle": oracle, "held_report": state["history"][-1]["held_report"],
                 "licence": "cc-by-nc-sa-4.0 (research only; keep private)"},
            )
            log(f"AFP v1.1 saved {name} sha256 {epoch_heads[name]}")

        hist, info = train(model, d, loader, device, EPOCHS, seed=TRAIN_SEED, resume=resume,
                           on_epoch_end=_save_epoch, stop_after=STOP_AFTER_EPOCH)
        td = trunk_diff_vs(model, src["trunk_state_dict"])
        results["trunk_change"] = td
        if not td["bit_identical"]:
            raise RuntimeError(f"AFP v1.1: trunk changed: {td}")
        results["epoch_heads"] = epoch_heads
        results["history"] = hist
        results["train"] = info
        results["train_minutes"] = (time.time() - t) / 60
        results["held_curvature_gain_by_epoch"] = [
            {"epoch": h["epoch"], **(h["held_report"].get("curvature_gain") or {})} for h in hist
        ]
        results["held_recovery_by_epoch"] = [
            {"epoch": h["epoch"],
             "held_recovery_heading_per_deg_1s": h["held_report"].get("held_recovery_heading_per_deg_1s"),
             "held_recovery_heading_per_deg_4s": h["held_report"].get("held_recovery_heading_per_deg_4s"),
             "held_recovery_n": h["held_report"].get("held_recovery_n")} for h in hist
        ]
        if info.get("stopped_after_epoch"):
            results["status"] = f"STOPPED_AFTER_EPOCH_{info['stopped_after_epoch']}"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            return 0

        final_held = hist[-1]["held_report"] if hist else {}
        train_meta = {
            **info,
            "epochs": EPOCHS,
            "lr_head": LR_HEAD,
            "wd_head": WD_HEAD,
            "seed": TRAIN_SEED,
            "loss_weights": results["loss_weights"],
            "curvature_gain_filter": results["curvature_gain_filter"],
            "sigma_bins": SIGMA_BINS,
            "t_rec_s": T_REC,
            "vx_jitter": results["vx_jitter"],
            "appearance_aug": APPEARANCE_AUG,
            "target": TRAIN_TARGET,
            "trunk": "frozen 100 %",
            "pure_dlat_drop": drop_info,
            "trunk_change": td,
            "held_oracle": oracle,
            "held_report_final": final_held,
            "held_curvature_gain_by_epoch": results["held_curvature_gain_by_epoch"],
            "held_recovery_by_epoch": results["held_recovery_by_epoch"],
            "licence": "cc-by-nc-sa-4.0 (research only; keep private)",
        }
        head_sha = save_checkpoint(WORK / HEAD_FILE, model, src_info, data_meta, train_meta)
        results["head_sha256"] = head_sha
        verdict = {
            "verdict": "COMPLETE",
            "kernel": KERNEL_NAME,
            "format": HEAD_FORMAT,
            "arm": ARM,
            "head_file": HEAD_FILE,
            "head_sha256": head_sha,
            "trunk_bit_identical": td["bit_identical"],
            "oracle_kap4_gain": oracle.get("oracle_kap4_gain"),
            "oracle_recovery_1s": oracle.get("oracle_recovery_1s"),
            "oracle_recovery_4s": oracle.get("oracle_recovery_4s"),
            "held_kap4_gain_final": (final_held.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"),
            "held_recovery_1s_final": final_held.get("held_recovery_heading_per_deg_1s"),
            "held_recovery_4s_final": final_held.get("held_recovery_heading_per_deg_4s"),
            "readout_jump_final": final_held.get("readout_jump"),
            "label_jump": final_held.get("label_jump"),
            "note": "Final epoch is the only candidate. Run cpu_precheck_afp_v1_1.py (Gate 1) before Stage 2.",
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
