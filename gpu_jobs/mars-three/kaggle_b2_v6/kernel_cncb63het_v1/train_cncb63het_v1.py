"""CNCB63-HET v1 training kernel (Idea Creator range_iter/r28b_cncb63_speed_neutral_kap_20261231.md).

r27 CNCB63 v1 unchanged except ONE internal change: in the status that feeds the curve readout (kap, ramp, offset),
vx is replaced by one constant, the median vx of the public OpenScene training split (one label vx per train frame,
clean rows, before vx jitter), computed here from the public labels, logged with its source split and frozen before
epoch 1. The ds branch keeps the true vx. Never set from held gates, Mars or sim data.

Human OpenScene labels only, no teacher or distillation, no Range/sim data, no road-edge cues.
Frozen v6.3 DINOv2 ViT-S/14 trunk (full 9x36 token grid, 0/174 tensors changed) + mirror-tied split planner:
sustained curve (kap, ramp) plus a bounded heading correction off, one pass, no refinement.
Train zoom = deploy zoom = 1.00, mask_accel True, pure-dlat rows dropped.
Reuses v6.11 vx_draw_v6 / vx_jitter_v6, recovery_target, pair_profile_rows, consistency_straight_loss_y8,
and B2 v5 appearance augmentation unchanged.

Outputs: head_CNCB63HETv1.pt (chosen by lowest moving-held B1.loss_fn on final plan), head_CNCB63HETv1_epNN.pt,
held_preds.npz (moving-held final-plan predictions of chosen epoch), verdict_CNCB63HETv1.json, results.json, rc, log.txt.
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
import torch.nn as nn

# Precision rule: FP32 (and FP16 trunk autocast on CUDA) only. Flash attention off on every platform (Kaggle and GCP).
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

_DEFAULT_OUT = "/kaggle/working" if Path("/kaggle").is_dir() else str(Path.cwd() / "cncb63het_v1_out")
OUT = Path(os.environ.get("CNCB_OUT", os.environ.get("V6_OUT", _DEFAULT_OUT)))
TMP = Path(os.environ.get("CNCB_TMP", os.environ.get("V6_TMP", "/tmp/cncb63het_v1_tmp")))
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():
    _here = Path(__file__).resolve().parent
    if _here.name == "kernel_cncb63het_v1":
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_scr_cncb_model as SCR  # noqa: E402
import visual_cncb63sn_model as SN  # noqa: E402
import visual_cncb63het_model as HET  # noqa: E402
import statistics  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402

T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

# Optional non-Kaggle data sources (GCP). Defaults download from Hugging Face exactly as SCR v1.
#   CNCB_META_TGZ    local openscene_metadata_trainval.tgz (copied instead of downloaded)
#   CNCB_META_DIR    directory with the 49 chosen <log>.pkl files (no metadata archive needed)
#   CNCB_SHARD_DIR   directory with openscene_sensor_trainval_camera_{i}.tgz for the 8 shards (copied instead of downloaded)
#   CNCB_HF_BASE     alternative base URL for the OpenScene v1.1 files (mirror)
LOCAL_META_TGZ = os.environ.get("CNCB_META_TGZ")
LOCAL_META_DIR = os.environ.get("CNCB_META_DIR")
LOCAL_SHARD_DIR = os.environ.get("CNCB_SHARD_DIR")
if os.environ.get("CNCB_HF_BASE"):
    _hf = os.environ["CNCB_HF_BASE"].rstrip("/")
    T5.HF = _hf
    T5.META_URL = f"{_hf}/openscene_metadata_trainval.tgz"
    T5.SHARD_URL = _hf + "/openscene_sensor_trainval_camera/openscene_sensor_trainval_camera_{i}.tgz"
if LOCAL_META_TGZ:
    def _download_metadata_local(tgz: Path, attempts: int = 3) -> None:
        import shutil as _sh
        _sh.copyfile(LOCAL_META_TGZ, tgz)
    T5.download_metadata = _download_metadata_local
_T5_PREPARE_SHARD = T5.prepare_shard
if LOCAL_SHARD_DIR:
    import subprocess as _sp
    _real_run = _sp.run

    def prepare_shard_local(i: int, logs, samples_by_log: dict, store: dict) -> dict:
        """Same as T5.prepare_shard, but the shard archive is copied from CNCB_SHARD_DIR instead of downloaded."""
        import shutil as _sh
        src = Path(LOCAL_SHARD_DIR) / f"openscene_sensor_trainval_camera_{i}.tgz"
        if not src.is_file():
            raise FileNotFoundError(f"CNCB_SHARD_DIR: {src} not found")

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
        raise RuntimeError(f"CNCB_META_DIR {d}: {len(missing)} chosen logs missing, e.g. {missing[:3]}")
    return kept

WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
ZOOM = 1.00
DEPLOY_ZOOM = 1.00
T5.ZOOM = ZOOM

HEAD_FORMAT = "visual_cncb63het-v1"
ARM = "CNCB63HETv1"
ABLATION_NAME = "CNCB63HETv1"
KERNEL_NAME = "cncb63het-v1"
HEAD_FILE = "head_CNCB63HETv1.pt"
EPOCH_HEAD_PREFIX = "head_CNCB63HETv1_ep"
HELD_PREDS_FILE = "held_preds.npz"
VERDICT_FILE = "verdict_CNCB63HETv1.json"
CKPT_LATEST = "ckpt_cncb63het_v1_latest.pt"
CKPT_PREFIX = "ckpt_cncb63het_v1_epoch"

TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
SOURCE_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"  # head_B2v6_3.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")

EPOCHS = int(os.environ.get("CNCB_EPOCHS", "8"))
TRAIN_SEED = int(os.environ.get("CNCB_SEED", "622"))
MICRO = int(os.environ.get("V6_MICRO", "16"))
ACCUM = int(os.environ.get("V6_ACCUM", "4"))
LR_HEAD = 2e-4
WD_HEAD = 0.05
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", "120"))  # wall clock from process start (T0), so prep counts

# Spec r21 loss weights (all fp32, autocast off; no stage loss, no W_CURV, no W_SMOOTH)
W_FINAL = 1.0
W_AUX = 0.5
W_PAIR = 1.0
W_CONSIST = 1.0
W_CURVE = 0.5
W_NLL = 0.1  # r29b: weight of the clean-only shifted Gaussian NLL on each member's raw kap
W_OFF = 0.5
OFF_NORM = math.radians(10.0)

# Exact v6.11 constants
T_REC = 2.0
T_REC_DT = 0.5
PAIR_SCALE = 0.5
W_PAIR_H = 4.0
CONSIST_MARGIN_Y = 0.25

# Exact v6.3 / v6.11 perturbation pool -> pure-dlat dropped after view table build
PERTURB = list(B2.PERTURB_V3)
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
HELD_PERTURB = list(PERTURB)
N_PERT = 2

# Exact v6.11 vx jitter: zero 0.05, additive 0.35 + U(-2.5, +1.5) floored at 0, keep 0.60
VX_ZERO_P, VX_JITTER_P, VX_KEEP_P = 0.05, 0.35, 0.60
VX_JITTER_LO, VX_JITTER_HI = T5.VX_JITTER_LO, T5.VX_JITTER_HI

# Exact v6.11 curvature gain / kink thresholds
KAPPA_GAIN_MIN = 0.10
GAIN_MIN_ARC_M, GAIN_MIN_VX = 6.0, 1.5
KINK_KAPPA_MIN = 0.05

APPEARANCE_AUG = "B2 v5 sample_aug / apply_aug, one A per (seed, epoch, frame), shared by clean + perturbed views + both mirrors"
TRAIN_TARGET = "v6.11 recovery_target (T_REC 2.0 s, smoothstep, clean rows bit-identical; no teacher)"
STOP_AFTER_EPOCH = int(os.environ.get("CNCB_STOP_AFTER_EPOCH", "0"))

T0 = time.time()


def log(*a):
    s = f"[+{time.time() - T0:6.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "log.txt").open("a") as f:
            f.write(s + "\n")
    except Exception:
        pass


def wall_min() -> float:
    return (time.time() - T0) / 60.0


class Abort(Exception):
    pass


def check_budget(where: str):
    if wall_min() >= HARD_CAP_MIN:
        raise Abort(f"wall {wall_min():.1f}m >= {HARD_CAP_MIN:.0f}m at {where}")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def find_source_head() -> tuple[Path, list[str]]:
    tried: list[str] = []
    env = os.environ.get("CNCB_TRUNK_HEAD") or os.environ.get("V611_WARM_START_HEAD")
    cands = ([Path(env)] if env else []) + [
        Path("/kaggle/input/datasets/hiddenslave/b2v63-head-private/head_B2v6_3.pt"),
        Path("/kaggle/input/b2v63-head-private/head_B2v6_3.pt"),
        SOURCE_LOCAL,
    ]
    for p in cands:
        tried.append(str(p))
        if p.is_file():
            return p, tried
    if Path("/kaggle/input").is_dir():
        for p in sorted(Path("/kaggle/input").rglob("head_B2v6_3.pt")):
            tried.append(str(p))
            if p.is_file():
                return p, tried
    raise FileNotFoundError(f"CNCB63-HET v1 source trunk head_B2v6_3.pt not found; tried: {tried}")


def load_source_head(verify_sha: bool = True) -> tuple[dict, dict]:
    p, tried = find_source_head()
    sha = sha256_file(p)
    if verify_sha and not os.environ.get("CNCB_ALLOW_ANY_TRUNK_SHA") and sha != SOURCE_SHA256:
        raise RuntimeError(f"CNCB63-HET v1 source head sha256 {sha} != expected {SOURCE_SHA256} ({p})")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if "trunk_state_dict" not in ck:
        raise RuntimeError(f"CNCB63-HET v1 source {p} missing trunk_state_dict")
    tmeta = ck.get("trunk", {})
    if tmeta.get("sha256", TRUNK_SHA256) != TRUNK_SHA256:
        raise RuntimeError(f"CNCB63-HET v1 source trunk init sha {tmeta.get('sha256')} != {TRUNK_SHA256}")
    return ck, {
        "path": str(p),
        "name": p.name,
        "sha256": sha,
        "bytes": int(p.stat().st_size),
        "tried": tried,
        "trunk": tmeta,
    }


def frozen_report(model: SCR.VisualScrCncb) -> dict:
    tr_all = list(model.trunk.parameters())
    tr_req = [q for q in tr_all if q.requires_grad]
    hd_all = list(model.head.parameters())
    hd_req = [q for q in hd_all if q.requires_grad]
    rep = {
        "trunk_tensors": len(tr_all),
        "trunk_trainable_tensors": len(tr_req),
        "trunk_trainable_params": sum(q.numel() for q in tr_req),
        "trunk_training_mode": bool(model.trunk.training),
        "head_tensors": len(hd_all),
        "head_trainable_tensors": len(hd_req),
        "head_trainable_params": sum(q.numel() for q in hd_req),
    }
    assert rep["trunk_trainable_tensors"] == 0 and not rep["trunk_training_mode"], rep
    assert rep["head_trainable_tensors"] == rep["head_tensors"] and rep["head_trainable_params"] > 0, rep
    return rep


CURVE_VX_SOURCE_SPLIT = (
    "public OpenScene v1.1 trainval, 8 smallest camera shards, training split (logs not held out): "
    "clean rows (cond == 0, one per train frame) of the view table after the moving filter and the pure-dlat drop, "
    "label vx (status slot 4) before vx jitter"
)


def train_split_vx_median(d: dict) -> dict:
    """Median label vx of the public training split, one value per train frame (its clean row).

    statistics.median: for an even count the mean of the two middle values. Uses only public labels."""
    m = (d["split"] == 0) & (d["cond"] == 0)
    frames = d["frame"][m].tolist()
    assert len(frames) == len(set(frames)), "clean train rows must be one per train frame"
    vx = [float(v) for v in d["u"][m, 4].double().tolist()]
    assert vx, "no clean training rows"
    held = (d["split"] == 1) & (d["moving"] == 1)
    return {
        "curve_vx_constant": float(statistics.median(vx)),
        "n_train_frames": len(vx),
        "n_train_rows": int((d["split"] == 0).sum()),
        "source_split": CURVE_VX_SOURCE_SPLIT,
        "median_rule": "statistics.median (even count: mean of the two middle values)",
        "held_moving_median_vx_not_used": (float(statistics.median(list({int(f): float(v) for f, v in zip(d["frame"][held].tolist(), d["u"][held, 4].double().tolist())}.values()))) if int(held.sum()) else None),
        "set_from_mars_or_sim": False,
    }


S2_PRIOR_SOURCE_SPLIT = (
    "public OpenScene v1.1 trainval, 8 smallest camera shards, training split (logs not held out): "
    "moving clean rows (cond == 0, one per train frame, vx >= 1.5 m/s and label x4 >= 6 m) of the view table after the "
    "moving filter and the pure-dlat drop; kap_t = SCR curve_target of the clean human label; command-neutral (all commands)"
)


def train_split_s2_prior(d: dict) -> dict:
    """Command-neutral population variance of kap_t over all moving clean public training rows. Public labels only."""
    m = (d["split"] == 0) & (d["cond"] == 0) & (d["moving"] == 1)
    assert int(m.sum()) > 1, "no moving clean training rows"
    kap_t, _ = SCR.curve_target(d["y"][m].float())
    k = kap_t[:, 0].double()
    return {
        "s2_prior": float(k.var(unbiased=False)),
        "s2_prior_unbiased_not_used": float(k.var(unbiased=True)),
        "kap_t_mean": float(k.mean()),
        "n_rows": int(m.sum()),
        "variance_rule": "population variance (divide by n)",
        "source_split": S2_PRIOR_SOURCE_SPLIT,
        "command_neutral": True,
        "set_from_mars_or_sim": False,
    }


@torch.no_grad()
def held_shrinkage_w(model, d: dict, device: str, held_tok_cache=None) -> dict:
    """Diagnostic only: shrinkage weight w and variances on moving held rows (never used for selection)."""
    ids = torch.nonzero((d["split"] == 1) & (d["moving"] == 1)).flatten()
    if not len(ids):
        return {"n": 0}
    was = model.head.training
    model.head.eval()
    W, A, E = [], [], []
    for k in range(0, len(ids), 64):
        j = ids[k:k + 64]
        if held_tok_cache is not None and all(int(i) in held_tok_cache for i in j.tolist()):
            aa = torch.stack([held_tok_cache[int(i)][0] for i in j.tolist()])
            bb = torch.stack([held_tok_cache[int(i)][1] for i in j.tolist()])
        else:
            aa, bb = eval_tokens(model, d, j, device)
        _, _, _, _, s2_ale, s2_epi, w = model.head.parts_full(aa.to(device), bb.to(device), d["u"][j].to(device),
                                                             mask_accel=model.mask_accel)
        W.append(w.float().cpu().flatten()); A.append(s2_ale.float().cpu().flatten()); E.append(s2_epi.float().cpu().flatten())
    if was:
        model.head.train()
    W, A, E = torch.cat(W), torch.cat(A), torch.cat(E)
    q = lambda t, x: float(torch.quantile(t, x))
    return {"n": int(len(W)), "w_median": q(W, 0.5), "w_p05": q(W, 0.05), "w_p95": q(W, 0.95), "w_mean": float(W.mean()),
            "s2_ale_median": q(A, 0.5), "s2_epi_median": q(E, 0.5), "s2_prior": model.head.s2_prior,
            "note": "diagnostic only; selection uses the deployed ensemble plan"}


def clean_ramp_loss(ramp_p, ramp_t, clean_mask) -> torch.Tensor:
    """r28b clean-only ramp term: mean |ramp - ramp_t| / K_SCALE over clean rows (0 if none)."""
    m = clean_mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return (ramp_p * 0.0).sum()
    rp = ramp_p.reshape(m.shape[0], -1)[m]
    rt = ramp_t.reshape(m.shape[0], -1)[m]
    return (rp - rt).abs().mean() / SCR.K_SCALE


def member_raw_combine(member, a, b, u, mask_accel=True):
    return SCR.plan(*member.raw_parts(a, b, u, mask_accel=mask_accel)[:4])


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED) -> tuple[SCR.VisualScrCncb, dict]:
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    trunk.requires_grad_(False)
    trunk.eval()
    head = HET.CNCB63HetEnsemble(seed=seed)
    model = HET.VisualCncb63het(trunk, head, mask_accel=True).to(device)
    model.trunk.eval()
    return model, frozen_report(model)


def trunk_diff_vs(model: SCR.VisualScrCncb, ref: dict) -> dict:
    cur = model.trunk.state_dict()
    assert set(cur) == set(ref), (len(cur), len(ref))
    changed = sorted(k for k in ref if not torch.equal(cur[k].detach().cpu().float(), ref[k].detach().cpu().float()))
    mx = 0.0
    for k in ref:
        a, b = cur[k].detach().cpu(), ref[k].detach().cpu()
        if a.is_floating_point():
            mx = max(mx, float((a.double() - b.double()).abs().max()) if a.numel() else 0.0)
        elif not torch.equal(a, b):
            mx = float("inf")
    return {
        "tensors": len(ref),
        "changed": len(changed),
        "changed_names": changed[:10],
        "max_abs_diff": mx,
        "bit_identical": not changed and mx == 0.0,
    }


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


# ------------------------------------------------------------------------------------------------- view table & rendering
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


def trunk_inputs(stitches: list[np.ndarray], augs: list[dict] | None, device: str):
    x01 = T5.to_tensor01(stitches).to(device)
    if augs is None:
        xa = MT.stitch_to_trunk_input(x01)
        return xa, torch.flip(xa, dims=[-1])
    xs, xf = T5.augment_views([x01], augs)
    return xs[0], xf[0]


@torch.no_grad()
def row_tokens(model: SCR.VisualScrCncb, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0):
    st = render_rows(loader, d, rows)
    augs = [frame_aug(int(d["frame"][r]), epoch, seed) for r in rows] if epoch is not None else None
    xa, xb = trunk_inputs(st, augs, device)
    with amp_ctx(device):
        return model.tokens(xa), model.tokens(xb)


def partner_of(d: dict, ids: torch.Tensor) -> torch.Tensor:
    clean = {int(d["frame"][r]): n for n, r in enumerate(ids.tolist()) if int(d["cond"][r]) == 0}
    out = []
    for n, r in enumerate(ids.tolist()):
        c = clean.get(int(d["frame"][r]))
        out.append(c if (int(d["cond"][r]) == 1 and c is not None) else n)
    return torch.tensor(out, dtype=torch.long)


def split_targets(d: dict, ids: torch.Tensor, pair: torch.Tensor):
    """r21 split targets for the training rows ids (local index space of partner_of).
    kap, ramp = curve_target of the frame's CLEAN human label: a dyaw row uses its clean partner's stored label.
    The view table stores the frame's logged human plan r["y"] for every view, so a dyaw row without a clean partner
    uses its own stored label (the same clean human label); such rows are counted, never fitted on recovery_target.
    off = 0 on clean rows, -dyaw (rad) on dyaw rows (same sign as recovery_target's -dyaw ramp)."""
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
                no_partner += 1  # own stored label is the frame's clean human label
    kap_t, ramp_t = SCR.curve_target(src)
    off_t = torch.where(dyaw != 0, -dyaw, torch.zeros_like(dyaw))[:, None]
    info = {
        "train_rows": int(len(ids)),
        "dyaw_rows": int((dyaw != 0).sum()),
        "dyaw_rows_without_clean_partner_used_own_logged_label": int(no_partner),
        "curve_target_source": "clean human label (clean partner's stored label for dyaw rows); never recovery_target",
    }
    return kap_t, ramp_t, off_t, info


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


# ------------------------------------------------------------------------------------------------- targets, losses & metrics
def _recovery_dpsi(psi: torch.Tensor) -> torch.Tensor:
    d = torch.diff(torch.cat([torch.zeros_like(psi[:, :1]), psi], 1), dim=1)
    return torch.atan2(torch.sin(d), torch.cos(d))


def recovery_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, dt: float = T_REC_DT,
                    t_rec: float = T_REC) -> torch.Tensor:
    """Exact copy of kernel_v611/train_v611.py recovery_target."""
    assert not bool((dlat != 0).any()), "CNCB63-HET v1: no dlat rows"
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


def amp_ctx(device: str):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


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
def eval_tokens(model: SCR.VisualScrCncb, d: dict, ids: torch.Tensor, device: str = "cpu", bs: int = 16):
    if not len(ids):
        return torch.empty((0, 324, 384)), torch.empty((0, 324, 384))
    loader = d["_loader"]
    aa, bb = [], []
    for k in range(0, len(ids), bs):
        a, b = row_tokens(model, loader, d, ids[k:k + bs], device, epoch=None)
        aa.append(a.cpu())
        bb.append(b.cpu())
    return torch.cat(aa), torch.cat(bb)


@torch.no_grad()
def predict_cached(
    model: SCR.VisualScrCncb,
    d: dict,
    ids: torch.Tensor,
    device: str = "cpu",
    tokens: tuple[torch.Tensor, torch.Tensor] | None = None,
    u_override: torch.Tensor | None = None,
    bs: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (plan, kap, ramp, off), all on CPU."""
    if not len(ids):
        z = torch.empty((0, 1))
        return torch.empty((0, 8, 3)), z, z.clone(), z.clone()
    aa, bb = tokens if tokens is not None else eval_tokens(model, d, ids, device)
    P, K, R, O = [], [], [], []
    for k in range(0, len(ids), bs):
        j = ids[k:k + bs]
        u_b = u_override[k:k + bs].to(device) if u_override is not None else d["u"][j].to(device)
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            ds, kap, ramp, off = model.parts(aa[k:k + bs].to(device), bb[k:k + bs].to(device), u_b)
            pl = SCR.plan(ds, kap, ramp, off)
        P.append(pl.float().cpu()); K.append(kap.float().cpu()); R.append(ramp.float().cpu()); O.append(off.float().cpu())
    return torch.cat(P), torch.cat(K), torch.cat(R), torch.cat(O)


@torch.no_grad()
def command_bias_right(model, device: str = "cpu") -> dict:
    """Command curvature bias b (rad/m and mrad/m) for RIGHT at vx 2, 4, 6 m/s. b depends only on command and vx."""
    out = {}
    for v in (2.0, 4.0, 6.0):
        u = torch.tensor([[0.0, 0.0, 1.0, 0.0, v, 0.0, 0.0, 0.0]], device=device)
        b = float(model.head.bias(B2.mask_status_accel(u, model.mask_accel))[0, 0])
        out[f"vx{int(v)}"] = {"rad_per_m": b, "mrad_per_m": b * 1000.0, "deg_per_m": math.degrees(b)}
    return out


@torch.no_grad()
def held_recovery_report(
    model: SCR.VisualScrCncb,
    d: dict,
    device: str,
    held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict:
    """Moving near_straight held dyaw rows: recovery heading per degree of dyaw at 1 s and 4 s."""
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
    tp = tb = None
    if held_tok_cache is not None:
        tp = (torch.stack([held_tok_cache[r][0] for r in pert]), torch.stack([held_tok_cache[r][1] for r in pert]))
        tb = (torch.stack([held_tok_cache[r][0] for r in base]), torch.stack([held_tok_cache[r][1] for r in base]))
    pp = predict_cached(model, d, ip, device, tokens=tp)[0]
    pb = predict_cached(model, d, ib, device, tokens=tb)[0]
    deg = torch.rad2deg(d["dyaw"][ip].float().cpu())
    h1 = torch.rad2deg(pp[:, 1, 2].float().cpu() - pb[:, 1, 2].float().cpu())
    h4 = torch.rad2deg(pp[:, 7, 2].float().cpu() - pb[:, 7, 2].float().cpu())
    return {
        "held_recovery_heading_per_deg_1s": float((-(h1 / deg)).mean()),
        "held_recovery_heading_per_deg_4s": float((-(h4 / deg)).mean()),
        "held_recovery_n": int(len(pert)),
    }


@torch.no_grad()
def held_epoch_report(
    model: SCR.VisualScrCncb,
    d: dict,
    device: str,
    held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[dict, dict]:
    """Per-epoch metrics on moving held rows only (d['moving'] == 1). Returns (report, preds_payload)."""
    was = model.head.training
    model.head.eval()
    model.trunk.eval()
    res: dict = {}
    base = (d["split"] == 1) & (d["cond"] == 0) & (d["moving"] == 1)
    all_rows = torch.nonzero(base).flatten()
    res["moving_held_clean_n"] = int(len(all_rows))
    if len(all_rows):
        if held_tok_cache is not None:
            tk_all = (
                torch.stack([held_tok_cache[int(r)][0] for r in all_rows.tolist()]),
                torch.stack([held_tok_cache[int(r)][1] for r in all_rows.tolist()]),
            )
        else:
            tk_all = eval_tokens(model, d, all_rows, device)
        p_final, kap_all, ramp_all, off_all = predict_cached(model, d, all_rows, device, tokens=tk_all)
        y_all = d["y"][all_rows].float()
        u_all = d["u"][all_rows].float()
        res["b1_loss_final"] = float(B1.loss_fn(p_final, y_all))
        res["ade_m_final"] = float((p_final[..., :2] - y_all[..., :2]).norm(dim=-1).mean())
        # diagnostic: median |off| on clean moving-held rows (all_rows are clean by construction)
        res["clean_median_abs_off_deg"] = float(torch.rad2deg(off_all.abs()).median())
        res["clean_median_abs_off_rad"] = float(off_all.abs().median())
        res["cmd_bias_right"] = command_bias_right(model, device)
        res["wrapped_jump"] = SCR.wrapped_jump_deg(p_final)
        res["label_wrapped_jump"] = SCR.wrapped_jump_deg(y_all)
        res["curvature_gain"] = curvature_gain(p_final, y_all, vx=u_all[:, 4])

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

        # Swapped commands on moving held logged-STRAIGHT rows: median(y4_R - y4_S)
        st_rows = torch.nonzero(base & (d["u"][:, 1] == 1)).flatten()
        if len(st_rows):
            sel_st = torch.tensor([pos[int(r)] for r in st_rows.tolist()], dtype=torch.long)
            tk_st = (tk_all[0][sel_st], tk_all[1][sel_st])
            u_s = d["u"][st_rows].float().clone()
            u_s[:, :4] = torch.tensor([0.0, 1.0, 0.0, 0.0])
            u_r = d["u"][st_rows].float().clone()
            u_r[:, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
            p_s = predict_cached(model, d, st_rows, device, tokens=tk_st, u_override=u_s)[0]
            p_r = predict_cached(model, d, st_rows, device, tokens=tk_st, u_override=u_r)[0]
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
            "kap": kap_all.reshape(-1).cpu().numpy(),
            "ramp": ramp_all.reshape(-1).cpu().numpy(),
            "off": off_all.reshape(-1).cpu().numpy(),
        }
    else:
        res["clean_median_abs_off_deg"] = None
        res["clean_median_abs_off_rad"] = None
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
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
            "off": np.zeros((0,), dtype=np.float32),
        }

    res.update(held_recovery_report(model, d, device, held_tok_cache=held_tok_cache))
    if was:
        model.head.train()
    return res, preds_payload


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_epoch_ckpt(state: dict):
    ep = int(state["epoch"])
    atomic_save(state, WORK / f"{CKPT_PREFIX}{ep:02d}.pt")
    atomic_save(state, WORK / CKPT_LATEST)


def find_resume_ckpt() -> Path | None:
    p = os.environ.get("CNCB_RESUME_CKPT")
    if p:
        return Path(p)
    if os.environ.get("CNCB_RESUME") == "1":
        c = WORK / CKPT_LATEST
        if c.is_file():
            return c
    return None



# ------------------------------------------------------------------------------------------------- r27 clean-only curve loss and held-only selection
SEL_KAP4_MIN = 0.30
SEL_REC1S_MIN = 0.35
SELECTION_RULE = (
    "among epochs with held kap4 gain >= 0.30 and held rec1s >= 0.35, lowest moving-held B1.loss_fn on final plan; "
    "if none is eligible, lowest moving-held B1.loss_fn (selection_fallback=true)"
)


def clean_curve_loss(
    kap_p: torch.Tensor,
    ramp_p: torch.Tensor,
    kap_t: torch.Tensor,
    ramp_t: torch.Tensor,
    clean_mask: torch.Tensor,
) -> torch.Tensor:
    """CNCB curve loss, applied only on clean rows (cond == 0). Non-clean rows contribute nothing.
    If the batch has no clean row, the loss is 0."""
    m = clean_mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return (kap_p * 0.0).sum() + (ramp_p * 0.0).sum()
    kp = kap_p.reshape(m.shape[0], -1)[m]
    rp = ramp_p.reshape(m.shape[0], -1)[m]
    kt = kap_t.reshape(m.shape[0], -1)[m]
    rt = ramp_t.reshape(m.shape[0], -1)[m]
    return ((kp - kt).abs() + (rp - rt).abs()).mean() / SCR.K_SCALE


def _finite(v):
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def epoch_metrics(epoch: int, rep: dict) -> dict:
    kap = _finite((rep.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"))
    rec = _finite(rep.get("held_recovery_heading_per_deg_1s"))
    return {
        "epoch": int(epoch),
        "b1": _finite(rep.get("b1_loss_final")),
        "kap4_gain": kap,
        "rec1s": rec,
        "eligible": bool(kap is not None and rec is not None and kap >= SEL_KAP4_MIN and rec >= SEL_REC1S_MIN),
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


def train(
    model: SCR.VisualScrCncb,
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
    head = model.head
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    y = recovery_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    consist_rows = ((cond == 0) & (u0[:, 1].cpu() == 1)).to(device)
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    kap_t, ramp_t, off_t, split_info = split_targets(d, ids, pair)
    kap_t, ramp_t, off_t = kap_t.to(device), ramp_t.to(device), off_t.to(device)
    log("split targets", json.dumps(split_info))
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    assert int((d["dlat"] != 0).sum()) == 0, "CNCB63-HET v1: pure-dlat rows must be dropped before training"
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

    model.trunk.set_unfrozen(0)
    model.trunk.requires_grad_(False)
    model.trunk.eval()
    head_params = list(head.parameters())
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    opt = torch.optim.AdamW([{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs * steps_per_epoch))

    # Evaluation only uses moving held rows (clean moving held, and moving near-straight held dyaw rows + their
    # clean partners, which are moving too), so only those tokens are cached.
    held_ids = torch.nonzero((d["split"] == 1) & (d["moving"] == 1)).flatten()
    held_tok_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if len(held_ids):
        ha, hb = eval_tokens(model, d, held_ids, device)
        for idx_i, r in enumerate(held_ids.tolist()):
            held_tok_cache[int(r)] = (ha[idx_i], hb[idx_i])

    hist: list[dict] = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    aug_counts = {"identity": 0, "augmented": 0}
    best_epoch: int | None = None
    best_b1: float | None = None
    best_head_sd: dict | None = None
    best_held_report: dict | None = None
    best_held_preds: dict | None = None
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
        best_epoch = resume.get("best_epoch")
        best_b1 = resume.get("best_b1")
        best_head_sd = resume.get("best_head_sd")
        best_held_report = resume.get("best_held_report")
        best_held_preds = resume.get("best_held_preds")
        log(f"CNCB63-HET v1 RESUME: continuing after epoch {start_ep}/{epochs} (best_epoch={best_epoch}, best_b1={best_b1})")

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
        tot = {k: 0.0 for k in ("loss", "final", "aux", "pair", "cons", "curve", "off", "nll")}
        n_pair_rows = 0
        n_cons_rows = 0
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            a, b = tok(j, ep + 1)
            # Spec: all losses in fp32, autocast off
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                member_losses = []
                member_logs = {nm: 0.0 for nm in ("final", "aux", "pair", "cons", "curve", "off", "nll")}
                clean_j = (cond[j.cpu()] == 0)
                for member in head.members:
                    ds_p, kap_p, ramp_p, off_p, lv_p = member.raw_parts(a, b, u_ep[j], mask_accel=model.mask_accel)
                    p = SCR.plan(ds_p, kap_p, ramp_p, off_p)
                    l_final = B1.loss_fn(p, y[j])
                    l_aux = B2.kinematic_aux_loss(p, y[j])
                    l_nll = HET.shifted_gaussian_nll(kap_p, lv_p, kap_t[j], clean_j)
                    l_ramp = clean_ramp_loss(ramp_p, ramp_t[j], clean_j)
                    l_curve = W_NLL * l_nll + W_CURVE * l_ramp
                    l_off = (off_p - off_t[j]).abs().mean() / OFF_NORM
                    jp_mask = is_pair[j]
                    jp = j[jp_mask]
                    if len(jp):
                        po = pair_d[jp]
                        a_o, b_o = tok(po, ep + 1)
                        p_o = member_raw_combine(member, a_o, b_o, u_ep[po], model.mask_accel)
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
                            pp[c] = member_raw_combine(member, a[cmask], b[cmask], uc, model.mask_accel)
                        l_cons = consistency_straight_loss_y8(pp, margin=CONSIST_MARGIN_Y)
                        n_cons_rows += int(len(jcons))
                    else:
                        l_cons = torch.zeros((), device=device)
                    member_losses.append(W_FINAL * l_final + W_AUX * l_aux + W_PAIR * l_pair + W_CONSIST * l_cons
                                         + l_curve + W_OFF * l_off)
                    for nm, v in (("final", l_final), ("aux", l_aux), ("pair", l_pair), ("cons", l_cons),
                                  ("curve", l_curve), ("off", l_off), ("nll", l_nll)):
                        member_logs[nm] += float(v.detach()) / len(head.members)
                loss = torch.stack(member_losses).mean()
            (loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                torch.nn.utils.clip_grad_norm_(head_params, GRAD_CLIP)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
            tot["loss"] += float(loss.detach()) * len(j)
            for nm, v in member_logs.items():
                tot[nm] = tot.get(nm, 0.0) + v * len(j)

        rep, preds_payload = held_epoch_report(model, d, device, held_tok_cache=held_tok_cache)
        rep["held_shrinkage_w"] = held_shrinkage_w(model, d, device, held_tok_cache)
        ep_b1 = rep.get("b1_loss_final")
        is_best = False
        candidates = [{"epoch": h0["epoch"], "held_report": h0["held_report"]} for h0 in hist]
        candidates.append({"epoch": ep + 1, "held_report": rep})
        if select_epoch(candidates)["selected_epoch"] == ep + 1:
            best_epoch = ep + 1
            best_b1 = float(ep_b1) if ep_b1 is not None else None
            best_head_sd = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
            best_held_report = rep
            best_held_preds = preds_payload
            is_best = True

        h = {
            "epoch": ep + 1,
            **{f"train_{nm}": v / n for nm, v in tot.items()},
            "pair_rows_dyaw": n_pair_rows,
            "consist_rows_straight": n_cons_rows,
            "row_counts": row_counts,
            "trunk_trainable_tensors": sum(1 for q in model.trunk.parameters() if q.requires_grad),
            "trunk_training_mode": bool(model.trunk.training),
            "held_report": rep,
            "is_best_moving_held_b1": is_best,
            "optimiser_steps": n_opt,
            "epoch_minutes": (time.time() - t_ep) / 60,
            "lr_head": float(opt.param_groups[0]["lr"]),
        }
        if device == "cuda":
            h["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        hist.append(h)
        kg = rep.get("curvature_gain") or {}
        rj = rep.get("wrapped_jump") or {}
        log(
            f"CNCB63-HET v1 epoch {ep + 1}/{epochs}{'*' if is_best else ''}: "
            + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | mv_held b1 {rep.get('b1_loss_final')} kap4_gain {kg.get('median_abs_kap4_pred_over_gt')} "
            + f"rec1s {rep.get('held_recovery_heading_per_deg_1s')} rec4s {rep.get('held_recovery_heading_per_deg_4s')} "
            + f"wjump {rj.get('median_deg')}/{rj.get('p95_deg')} y4(R-S) {rep.get('swapped_cmd_y4_R_minus_S_median')} "
            + f"|off|clean {rep.get('clean_median_abs_off_deg')} deg "
            + "bR(vx2/4/6) " + "/".join(
                "n/a" if not rep.get("cmd_bias_right") else f"{rep['cmd_bias_right'][f'vx{v}']['mrad_per_m']:.4f}" for v in (2, 4, 6)
            ) + " mrad/m "
            + f"({n} rows, {h['epoch_minutes']:.2f} min)"
        )
        if on_epoch_end is not None:
            on_epoch_end({
                "epoch": ep + 1,
                "epochs": epochs,
                "seed": seed,
                "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                "curve_vx_constant": model.head.curve_vx_constant,
                "s2_prior": model.head.s2_prior,
                "trunk_state_dict": {k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "torch_rng": torch.get_rng_state().cpu(),
                "cuda_rng": [x.cpu() for x in torch.cuda.get_rng_state_all()] if device == "cuda" else None,
                "history": hist,
                "vx_modes_total": vx_modes_total,
                "aug_counts": aug_counts,
                "best_epoch": best_epoch,
                "best_b1": best_b1,
                "best_head_sd": best_head_sd,
                "best_held_report": best_held_report,
                "best_held_preds": best_held_preds,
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
        "split_targets": split_info,
        "selected_epoch": best_epoch,
        "selected_moving_held_b1_loss": best_b1,
        "selection_rule": SELECTION_RULE,
    }
    return hist, info, {
        "best_epoch": best_epoch,
        "best_b1": best_b1,
        "best_head_sd": best_head_sd,
        "best_held_report": best_held_report,
        "best_held_preds": best_held_preds,
    }


CURVE_VX_INFO: dict = {}
S2_INFO: dict = {}


def save_checkpoint(path, model: SCR.VisualScrCncb, src_info: dict, data_meta: dict, train_meta: dict) -> str:
    ck = {
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "symmetric": True,
        "input_zoom": DEPLOY_ZOOM,
        "train_zoom": ZOOM,
        "mask_accel": True,
        "head_type": "projected_curve_refiner_v1",
        "memory": "none",
        "d_model": SCR.D_MODEL,
        "k_scale": SCR.K_SCALE,
        "off_max_rad": SCR.OFF_MAX,
        "bias_max_rad_per_m": SCR.BIAS_MAX,
        "command_neutral_status": True,
        "speed_neutral_curve": True,
        "curve_vx_constant": model.head.curve_vx_constant,
        "curve_vx_frozen_before_epoch_1": bool(model.head.curve_vx_frozen),
        "curve_vx_source": CURVE_VX_INFO.get("source_split"),
        "curve_vx_info": dict(CURVE_VX_INFO),
        "ds_branch_vx": "true vx",
        "het_ensemble": True,
        "k_members": int(model.head.k_members),
        "s2_prior": model.head.s2_prior,
        "s2_prior_frozen_before_epoch_1": bool(model.head.s2_prior_frozen),
        "s2_prior_source": S2_INFO.get("source_split"),
        "s2_prior_info": dict(S2_INFO),
        "log_var_clamp": [HET.LOG_VAR_MIN, HET.LOG_VAR_MAX],
        "w_nll": W_NLL,
        "member_seeds": [TRAIN_SEED + HET.MEMBER_SEED_STRIDE * k for k in range(int(model.head.k_members))],
        "torch_version": str(torch.__version__),
        "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "member_state_dicts": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in model.head.members],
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
        "init": {"trunk": f"{src_info['name']} trunk_state_dict", "head": "fresh CNCBHead v1", "train_seed": TRAIN_SEED},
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
    if not ((os.environ.get("CNCB_RESUME") == "1" or os.environ.get("CNCB_RESUME_CKPT")) and (WORK / "log.txt").is_file()):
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
        "held_preds_file": HELD_PREDS_FILE,
        "train_zoom": ZOOM,
        "input_zoom": DEPLOY_ZOOM,
        "mask_accel": True,
        "teacher": None,
        "distillation": False,
        "speed_neutral_curve": True,
        "train_target": TRAIN_TARGET,
        "loss_weights": {
            "final": W_FINAL, "aux": W_AUX, "pair": W_PAIR, "consist": W_CONSIST,
            "curve": W_CURVE, "off": W_OFF, "stage": 0.0, "curv": 0.0, "smooth": 0.0,
        },
        "consist_margin_y": CONSIST_MARGIN_Y,
        "curvature_gain_filter": {"min_abs_kap4_gt": KAPPA_GAIN_MIN, "min_arc_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX},
        "t_rec_s": T_REC,
        "epochs": EPOCHS,
        "seed": TRAIN_SEED,
        "lr_head": LR_HEAD,
        "wd_head": WD_HEAD,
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
        src, src_info = load_source_head()
        results["trunk_source"] = {k: v for k, v in src_info.items() if k != "trunk"}
        log("trunk source", json.dumps(results["trunk_source"]))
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
            store = {}
            for i in T5.SHARDS:
                info = T5.fake_shard(i, samples_by_log, store) if FAKE else (
                    prepare_shard_local(i, None, samples_by_log, store) if LOCAL_SHARD_DIR else T5.prepare_shard(i, None, samples_by_log, store))
                log(f"shard {i}: {info}")
            table = T5.FrameTable().build(samples_by_log, store, tmap, np.random.default_rng(0))
            train_fids, mf = T5.moving_filter(table)
        results["moving_filter"] = mf
        results["prep_cache"] = prep_cache_info
        log("moving filter", json.dumps(mf))
        keep = {r["fid"] for r in table.rows if not r["held"] and T5.is_moving(r)}
        rows = [r for r in table.rows if r["held"] or r["fid"] in keep]
        if not rows:
            raise RuntimeError("no frames")
        results["prep_minutes"] = wall_min()
        results["data_sources"] = {
            "meta": "fake" if FAKE else (f"CNCB_META_DIR={LOCAL_META_DIR}" if LOCAL_META_DIR else (
                f"CNCB_META_TGZ={LOCAL_META_TGZ}" if LOCAL_META_TGZ else T5.META_URL)),
            "shards": "fake" if FAKE else (f"CNCB_SHARD_DIR={LOCAL_SHARD_DIR}" if LOCAL_SHARD_DIR else T5.SHARD_URL),
            "out": str(WORK), "tmp": str(TMP),
        }
        check_budget("after prep")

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

        # r28b: compute the curve-branch vx constant from the public training split and freeze it before epoch 1.
        curve_vx_info = train_split_vx_median(d)
        if resume is not None and resume.get("curve_vx_constant") is not None:
            if float(resume["curve_vx_constant"]) != curve_vx_info["curve_vx_constant"]:
                raise RuntimeError("resume checkpoint curve vx constant differs from the recomputed public train median")
        model.head.freeze_curve_vx(curve_vx_info["curve_vx_constant"])
        curve_vx_info["frozen_before_epoch_1"] = bool(model.head.curve_vx_frozen) and (resume is None or int(resume.get("epoch", 0)) == 0)
        curve_vx_info["frozen_before_training_loop"] = True
        results["curve_vx"] = curve_vx_info
        CURVE_VX_INFO.clear()
        CURVE_VX_INFO.update(curve_vx_info)
        log("curve vx constant (speed-neutral curve readout)", json.dumps(curve_vx_info))

        # r29b: command-neutral prior variance from the public training split, frozen before epoch 1.
        s2_info = train_split_s2_prior(d)
        if resume is not None and resume.get("s2_prior") is not None:
            if float(resume["s2_prior"]) != s2_info["s2_prior"]:
                raise RuntimeError("resume checkpoint s2_prior differs from the recomputed public train variance")
        model.head.freeze_s2_prior(s2_info["s2_prior"])
        s2_info["frozen_before_epoch_1"] = bool(model.head.s2_prior_frozen) and (resume is None or int(resume.get("epoch", 0)) == 0)
        s2_info["frozen_before_training_loop"] = True
        results["s2_prior"] = s2_info
        S2_INFO.clear()
        S2_INFO.update(s2_info)
        log("s2_prior (public-prior shrinkage)", json.dumps(s2_info))
        log("view table (pure-dlat dropped)", json.dumps(drop_info))

        t = time.time()
        epoch_heads: dict = {}
        epoch_member_heads: dict = {}
        data_meta = {
            "shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
            "frames_total": len(table.rows), "cached_frames": len(rows),
        }

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep = int(state["epoch"])
            name = f"{EPOCH_HEAD_PREFIX}{ep:02d}.pt"
            td_ep = trunk_diff_vs(model, src["trunk_state_dict"])
            if not td_ep["bit_identical"]:
                raise RuntimeError(f"CNCB63-HET v1: trunk changed after epoch {ep}: {td_ep}")
            epoch_heads[name] = save_checkpoint(
                WORK / name, model, src_info, data_meta,
                {
                    "epoch": ep, "epochs": EPOCHS, "trunk": "frozen 100 %", "trunk_change": td_ep,
                    "held_report": state["history"][-1]["held_report"],
                    "licence": "cc-by-nc-sa-4.0 (research only; keep private)",
                },
            )
            log(f"CNCB63-HET v1 saved {name} sha256 {epoch_heads[name]}")
            for k, m in enumerate(model.head.members):
                mname = f"{EPOCH_HEAD_PREFIX}{ep:02d}_m{k}.pt"
                atomic_save({"format": HEAD_FORMAT, "arm": ARM, "epoch": ep, "member": k,
                             "state_dict": {kk: v.detach().cpu() for kk, v in m.state_dict().items()},
                             "curve_vx_constant": model.head.curve_vx_constant, "s2_prior": model.head.s2_prior,
                             "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}, WORK / mname)
                epoch_member_heads[mname] = sha256_file(WORK / mname)

        hist, info, best = train(
            model, d, loader, device, EPOCHS, seed=TRAIN_SEED, resume=resume,
            on_epoch_end=_save_epoch, stop_after=STOP_AFTER_EPOCH,
        )
        td = trunk_diff_vs(model, src["trunk_state_dict"])
        results["trunk_change"] = td
        if not td["bit_identical"]:
            raise RuntimeError(f"CNCB63-HET v1: trunk changed: {td}")
        results["epoch_heads"] = epoch_heads
        results["epoch_member_heads"] = epoch_member_heads
        results["history"] = hist
        results["train"] = info
        results["train_minutes"] = (time.time() - t) / 60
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
        if info.get("stopped_after_epoch"):
            results["status"] = f"STOPPED_AFTER_EPOCH_{info['stopped_after_epoch']}"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            return 0

        # Load the best epoch (lowest moving-held B1.loss_fn on final plan) for final head_CNCB63HETv1.pt & held_preds.npz
        if best["best_head_sd"] is not None:
            model.head.load_state_dict(best["best_head_sd"], strict=True)
        selected_held = best["best_held_report"] or (hist[-1]["held_report"] if hist else {})
        selected_ep = best["best_epoch"] or (hist[-1]["epoch"] if hist else 0)
        preds_payload = best["best_held_preds"] or {
            "frame": np.zeros((0,), dtype=np.int64),
            "u": np.zeros((0, 8), dtype=np.float32),
            "y": np.zeros((0, 8, 3), dtype=np.float32),
            "plan": np.zeros((0, 8, 3), dtype=np.float32),
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
            "off": np.zeros((0,), dtype=np.float32),
        }
        np.savez_compressed(
            WORK / HELD_PREDS_FILE,
            frame=preds_payload["frame"],
            u=preds_payload["u"],
            y=preds_payload["y"],
            plan=preds_payload["plan"],
            kap=preds_payload["kap"],
            ramp=preds_payload["ramp"],
            off=preds_payload["off"],
        )
        preds_sha = sha256_file(WORK / HELD_PREDS_FILE)
        results["held_preds_sha256"] = preds_sha
        results["held_preds_n"] = int(len(preds_payload["frame"]))
        results["selected_epoch"] = selected_ep
        results["selected_moving_held_b1_loss"] = best["best_b1"]
        results["selection"] = select_epoch(hist)
        results["selection_fallback"] = results["selection"]["selection_fallback"]
        results["held_metrics_by_epoch"] = [epoch_metrics(h["epoch"], h["held_report"]) for h in hist]

        train_meta = {
            **info,
            "epochs": EPOCHS,
            "selected_epoch": selected_ep,
            "lr_head": LR_HEAD,
            "wd_head": WD_HEAD,
            "seed": TRAIN_SEED,
            "loss_weights": results["loss_weights"],
            "consist_margin_y": CONSIST_MARGIN_Y,
            "curvature_gain_filter": results["curvature_gain_filter"],
            "t_rec_s": T_REC,
            "vx_jitter": results["vx_jitter"],
            "appearance_aug": APPEARANCE_AUG,
            "target": TRAIN_TARGET,
            "trunk": "frozen 100 %",
            "pure_dlat_drop": drop_info,
            "trunk_change": td,
            "held_report_selected": selected_held,
            "held_b1_loss_by_epoch": results["held_b1_loss_by_epoch"],
            "held_curvature_gain_by_epoch": results["held_curvature_gain_by_epoch"],
            "held_recovery_by_epoch": results["held_recovery_by_epoch"],
            "held_preds_file": HELD_PREDS_FILE,
            "held_preds_sha256": preds_sha,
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
            "held_preds_file": HELD_PREDS_FILE,
            "held_preds_sha256": preds_sha,
            "selected_epoch": selected_ep,
            "selected_moving_held_b1_loss": best["best_b1"],
            "trunk_bit_identical": td["bit_identical"],
            "held_kap4_gain_selected": (selected_held.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"),
            "held_recovery_1s_selected": selected_held.get("held_recovery_heading_per_deg_1s"),
            "held_recovery_4s_selected": selected_held.get("held_recovery_heading_per_deg_4s"),
            "wrapped_jump_selected": selected_held.get("wrapped_jump"),
            "label_wrapped_jump": selected_held.get("label_wrapped_jump"),
            "swapped_cmd_y4_R_minus_S_median": selected_held.get("swapped_cmd_y4_R_minus_S_median"),
            "clean_median_abs_off_deg": selected_held.get("clean_median_abs_off_deg"),
            "cmd_bias_right": selected_held.get("cmd_bias_right"),
            "note": "Selected epoch has lowest moving-held B1.loss_fn on final plan. Run cpu_precheck_cncb63het_v1.py (Gate 1) before Stage 2.",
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
