"""V63-BEV-KIN v1.1 training kernel (Idea Creator range_iter/r33b_v63_bev_kin_v1_1_20270101.md,
amended 31 Dec 2026 19:05 IST: train_zoom = input_zoom = 1.00).

Command-neutral time-step kinematic head (CNCB63KinHead, 2,359,498 params) trained from scratch on the frozen
B2 v6.3 DINOv2 ViT-S/14 trunk (174 tensors, bit-identical).
- 8-query visual kinematic decoder (2,359,042 params) fed neutral_status(u) (cmd=[0,1,0]) -> mirror-even ds_t,
  mirror-odd dpsi_vis_t.
- 456-param image-independent odd command bias dpsi_bias(cmd, vx): 0 on STRAIGHT, exact odd LEFT<->RIGHT.
- No shrinkage (w = 1): dpsi = dpsi_vis + dpsi_bias; plan = B2.unicycle_integrate(ds, dpsi).
- Human OpenScene labels only (elr_v1_prep.tar, 0 pure-dlat rows), no teacher / no distillation, no warm start
  from v6.7 or v6.3 head, no Range/sim data, no road-edge cues.
- train_zoom = input_zoom = 1.00, mask_accel = True, v6.3 vx jitter (0.05/0.35/0.60), B2 v5 appearance aug.
- Losses: L_imit 1.0, L_pair 1.0 (dyaw), L_aux 0.5, clean-only L_curv 0.5, L_consist 1.0 (y8 margin 0.25 m),
  L_smooth 0.05 (on dpsi), W_HINGE 0.0.
- AdamW lr 3e-4, wd 0.01, cosine over 8 epochs, seed 31, grad_clip 1.0, MICRO 16 x ACCUM 4. Save every epoch.
- Held-only selection unchanged: kap4_gain >= 0.30 and rec1s >= 0.35, lowest moving-held B1 (fallback lowest B1).
- FP32 only (FlashAttention disabled, no bf16/fp16).

Outputs: head_V63BEVKINLATv1.pt, head_V63BEVKINLATv1_ep01..ep06.pt, held_preds.npz, verdict_V63BEVKINLATv1.json,
results.json, rc, log.txt.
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
import torch.nn.functional as F

# Precision rule: FP32 only. Flash attention off on every platform (Kaggle and GCP).
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

TRAIN_SEED = int(os.environ.get("SEED", os.environ.get("CNCB_SEED", "39")))
if TRAIN_SEED not in (39, 40):
    raise ValueError(f"SEED must be 39 or 40, got {TRAIN_SEED}")
_SEED_SUFFIX = "" if TRAIN_SEED == 39 else f"_s{TRAIN_SEED}"
_DEFAULT_OUT = "/kaggle/working" if Path("/kaggle").is_dir() else str(Path.cwd() / f"v63bevkin_lat_v1_out{_SEED_SUFFIX}")
OUT = Path(os.environ.get("CNCB_OUT", os.environ.get("V6_OUT", _DEFAULT_OUT)))
TMP = Path(os.environ.get("CNCB_TMP", os.environ.get("V6_TMP", f"/tmp/v63bevkin_lat_v1{_SEED_SUFFIX}_tmp")))
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():
    _here = Path(__file__).resolve().parent
    if _here.name == "kernel_v63bevkin_lat_v1":
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_scr_cncb_model as SCR  # noqa: E402
import visual_elr_model as ELR  # noqa: E402
import visual_v63bevkin11_model as BEVKIN  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402

T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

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
            kept[lg] = pickle.loads(f.read_bytes())
    missing = [lg for lg in T5.LOGS if lg not in kept]
    if missing:
        raise RuntimeError(f"CNCB_META_DIR {d}: {len(missing)} chosen logs missing, e.g. {missing[:3]}")
    return kept


WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
ZOOM = 1.00
DEPLOY_ZOOM = 1.00
T5.ZOOM = ZOOM

HEAD_FORMAT = BEVKIN.HEAD_FORMAT
ARM = BEVKIN.ARM
ABLATION_NAME = "V63BEVKINLATv1"
KERNEL_NAME = "v63bevkin-lat-v1"
HEAD_FILE = f"head_V63BEVKINLATv1{_SEED_SUFFIX}.pt"
EPOCH_HEAD_PREFIX = f"head_V63BEVKINLATv1{_SEED_SUFFIX}_ep"
HELD_PREDS_FILE = f"held_preds{_SEED_SUFFIX}.npz"
VERDICT_FILE = f"verdict_V63BEVKINLATv1{_SEED_SUFFIX}.json"
CKPT_LATEST = f"ckpt_v63bevkin_lat_v1{_SEED_SUFFIX}_latest.pt"
CKPT_PREFIX = f"ckpt_v63bevkin_lat_v1{_SEED_SUFFIX}_epoch"

TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
SOURCE_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"  # head_B2v6_3.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")

EPOCHS = int(os.environ.get("CNCB_EPOCHS", "6"))
MICRO = int(os.environ.get("V6_MICRO", "16"))
ACCUM = int(os.environ.get("V6_ACCUM", "4"))
LR_HEAD = 3e-4
WD_HEAD = 0.01
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", "120"))

# Spec r31 loss weights (all fp32, autocast off; no shrinkage, no distillation)
W_IMIT = 1.0
W_PAIR = 1.0
W_AUX = 0.5
W_CURV = 0.5   # clean-only L_curv (cond == 0)
W_CONSIST = 1.0
W_SMOOTH = 0.05
W_HINGE = 0.0
W_OFF = 5.0
W_KAP_INV = 1.0
OFF_BETA = 0.1
KAP_BETA = 0.002

# Exact v6.11 constants
T_REC = 3.0  # r39 MT.perturb_target t_rec
T_REC_DT = 0.5
PAIR_SCALE = 0.5
W_PAIR_H = 4.0
CONSIST_MARGIN_Y = 0.25

# Exact v6.3 / v6.11 perturbation pool -> pure-dlat dropped after view table build
PERTURB_R39 = (
    [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)]
    + [(0.0, m) for m in (-2.0, -1.0, 1.0, 2.0)]
    + [
        (math.radians(5), 1.0),
        (math.radians(-5), -1.0),
        (math.radians(5), -1.0),
        (math.radians(-5), 1.0),
    ]
)
PERTURB = list(PERTURB_R39)
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
HELD_PERTURB = list(PERTURB)
HELD_DLAT_PM2 = [(0.0, 2.0), (0.0, -2.0)]
N_PERT = 2

# Exact v6.3 / v6.11 vx jitter: zero 0.05, additive 0.35 + U(-2.5, +1.5) floored at 0, keep 0.60
VX_ZERO_P, VX_JITTER_P, VX_KEEP_P = 0.05, 0.35, 0.60
VX_JITTER_LO, VX_JITTER_HI = T5.VX_JITTER_LO, T5.VX_JITTER_HI

# Exact v6.11 curvature gain / kink thresholds
KAPPA_GAIN_MIN = 0.10
GAIN_MIN_ARC_M, GAIN_MIN_VX = 6.0, 1.5
KINK_KAPPA_MIN = 0.05

# Held-only selection thresholds (unchanged from r27-r30)
SEL_KAP4_MIN = 0.30
SEL_REC1S_MIN = 0.35
SELECTION_RULE = "held_only: eligible if kap4_gain >= 0.30 and rec1s >= 0.35 and off_share <= 0.15 and lat_rec_y4 >= 0.05 and lat_rec_kap >= 0.015 on held dlat +/-2 m; lowest moving-held B1 among eligible; no fallback"

APPEARANCE_AUG = "B2 v5 sample_aug / apply_aug, one A per (seed, epoch, frame), shared by clean + perturbed views + both mirrors"
TRAIN_TARGET = "MT.perturb_target (t_rec 3.0 s, dyaw and dlat; clean rows bit-identical; no teacher)"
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
    if wall_min() > HARD_CAP_MIN:
        raise Abort(f"wall clock {wall_min():.1f} min > hard cap {HARD_CAP_MIN} min at {where}")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def find_source_head() -> tuple[Path, list[str]]:
    tried = []
    for cand in (
        os.environ.get("CNCB_TRUNK_HEAD"),
        os.environ.get("V66_WARM_START_HEAD"),
        "/kaggle/input/b2v63-head-private/head_B2v6_3.pt",
        "/kaggle/input/datasets/hiddenslave/b2v63-head-private/head_B2v6_3.pt",
        str(SOURCE_LOCAL),
    ):
        if not cand:
            continue
        p = Path(cand)
        tried.append(str(p))
        if p.is_file():
            return p, tried
    raise FileNotFoundError(f"head_B2v6_3.pt not found; tried {tried}")


def load_source_head(verify_sha: bool = True) -> tuple[dict, dict]:
    p, tried = find_source_head()
    sha = sha256_file(p)
    if verify_sha and sha != SOURCE_SHA256:
        raise RuntimeError(f"source head {p} sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if "trunk_state_dict" not in ck:
        raise RuntimeError(f"source head {p} has no trunk_state_dict")
    return ck, {"path": str(p), "name": p.name, "sha256": sha, "tried": tried}


def frozen_report(model: BEVKIN.VisualV63BevKin11) -> dict:
    t_total = sum(p.numel() for p in model.trunk.parameters())
    t_train = sum(p.numel() for p in model.trunk.parameters() if p.requires_grad)
    h_total = sum(p.numel() for p in model.head.parameters())
    h_train = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    lift_params = sum(p.numel() for n, p in model.head.named_parameters() if any(k in n for k in ("sample_grid", "vis_mask", "bev_coords")))
    return {
        "trunk_tensors": len(list(model.trunk.parameters())),
        "trunk_params": int(t_total),
        "trunk_trainable_params": int(t_train),
        "trunk_training_mode": bool(model.trunk.training),
        "head_tensors": len(list(model.head.parameters())),
        "head_params": int(h_total),
        "head_trainable_params": int(h_train),
        "lift_params": int(lift_params),
    }


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED) -> tuple[BEVKIN.VisualV63BevKin11, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    head = BEVKIN.V63BevKin11Head()
    model = BEVKIN.VisualV63BevKin11(trunk, head, mask_accel=True).float().to(device)
    model.trunk.eval()
    return model, frozen_report(model)


def trunk_diff_vs(model: BEVKIN.VisualV63BevKin11, ref: dict) -> dict:
    cur = model.trunk.state_dict()
    if set(cur.keys()) != set(ref.keys()):
        return {"bit_identical": False, "n_tensors": len(cur), "n_changed": -1, "max_abs_diff": float("inf")}
    n_changed = 0
    max_diff = 0.0
    for k, rv in ref.items():
        cv = cur[k].detach().cpu().float()
        rvf = rv.detach().cpu().float()
        d = float((cv - rvf).abs().max())
        if d > max_diff:
            max_diff = d
        if not torch.equal(cv, rvf):
            n_changed += 1
    return {"bit_identical": n_changed == 0, "n_tensors": len(cur), "n_changed": n_changed, "max_abs_diff": max_diff}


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
        # Held dlat = +/-2 m on every held frame, for the preregistered lateral restoring metrics.
        seen = {(0.0, 0.0)}
        for dy, dl in HELD_DLAT_PM2:
            out.append((dy, dl, 1))
            seen.add((dy, dl))
        if r["near_straight"]:
            for dy, dl in HELD_PERTURB:
                if (dy, dl) not in seen:
                    out.append((dy, dl, 1))
                    seen.add((dy, dl))
    else:
        for idx in rng.choice(len(PERTURB), size=N_PERT, replace=False):
            dy, dl = PERTURB[int(idx)]
            out.append((dy, dl, 1))
    return out


def cache_capacity(rows: list[dict]) -> int:
    nt = sum(1 for r in rows if not r["held"])
    nh = sum(1 for r in rows if r["held"])
    nn_ = sum(1 for r in rows if r["held"] and r["near_straight"])
    return nt * (1 + N_PERT) + nh * (1 + len(HELD_DLAT_PM2)) + nn_ * len(HELD_PERTURB)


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
def row_tokens(model: BEVKIN.VisualV63BevKin11, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0):
    st = render_rows(loader, d, rows)
    augs = [frame_aug(int(d["frame"][r]), epoch, seed) for r in rows] if epoch is not None else None
    xa, xb = trunk_inputs(st, augs, device)
    with amp_ctx(device):
        return model.tokens(xa), model.tokens(xb)



def off_sup_loss(off: torch.Tensor, dyaw_rad: torch.Tensor) -> torch.Tensor:
    """SmoothL1(off/OFF_MAX, clamp(-dyaw)/OFF_MAX, beta=0.1). Clean rows have dyaw 0, so target 0."""
    target = (-dyaw_rad).clamp(-BEVKIN.OFF_MAX, BEVKIN.OFF_MAX)
    return F.smooth_l1_loss(off / BEVKIN.OFF_MAX, target / BEVKIN.OFF_MAX, beta=OFF_BETA)


def kap_inv_loss(kap_pert: torch.Tensor, kap_clean: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(kap_pert, kap_clean.detach(), beta=KAP_BETA)


@torch.no_grad()

@torch.no_grad()
def held_lat_recovery(model, d, device) -> dict:
    """Held moving clean frames, dlat = +/-2 m, dyaw = 0.
    lat_rec_y4 = median(-(y4(+2) - y4(-2)) / 4)
    lat_rec_kap = median(-(kap2(+2) - kap2(-2)) / 4), kap2 in deg/m.
    """
    base = (d["split"] == 1) & (d["cond"] == 0) & (d["moving"] == 1) & (d["u"][:, 4] >= 1.5)
    clean_rows = torch.nonzero(base).flatten().tolist()
    plus, minus = {}, {}
    for i in range(len(d["frame"])):
        if int(d["split"][i]) != 1:
            continue
        if float(d["dyaw"][i]) != 0.0:
            continue
        dl = float(d["dlat"][i])
        fr = int(d["frame"][i])
        if abs(dl - 2.0) < 1e-6:
            plus[fr] = i
        elif abs(dl + 2.0) < 1e-6:
            minus[fr] = i
    ip, im = [], []
    for r in clean_rows:
        fr = int(d["frame"][r])
        if fr in plus and fr in minus:
            ip.append(plus[fr])
            im.append(minus[fr])
    if not ip:
        return {"lat_rec_y4": None, "lat_rec_kap": None, "n": 0, "note": "no held dlat +/-2 pairs"}
    ip_t = torch.tensor(ip, dtype=torch.long)
    im_t = torch.tensor(im, dtype=torch.long)
    pp, dsp, _, _ = predict_cached(model, d, ip_t, device)
    pm, dsm, _, _ = predict_cached(model, d, im_t, device)
    kap2_p = torch.rad2deg(pp[:, 3, 2]) / dsp[:, :4].sum(1).clamp_min(1e-3)
    kap2_m = torch.rad2deg(pm[:, 3, 2]) / dsm[:, :4].sum(1).clamp_min(1e-3)
    lat_rec_y4 = float((-(pp[:, 7, 1] - pm[:, 7, 1]) / 4.0).median())
    lat_rec_kap = float((-(kap2_p - kap2_m) / 4.0).median())
    return {"lat_rec_y4": lat_rec_y4, "lat_rec_kap": lat_rec_kap, "n": len(ip)}


def held_clean_curve_off_share(model, d, device, held_tok_cache=None) -> dict:
    """Diagnostic: median share of the clean-curve 2 s heading carried by off. Not used for selection."""
    base = (d["split"] == 1) & (d["cond"] == 0) & (d["moving"] == 1)
    rows = torch.nonzero(base).flatten()
    if not len(rows):
        return {"off_share": None, "n": 0, "note": "diagnostic only"}
    if held_tok_cache is not None:
        a = torch.stack([held_tok_cache[int(r)][0] for r in rows.tolist()]).to(device)
        b = torch.stack([held_tok_cache[int(r)][1] for r in rows.tolist()]).to(device)
    else:
        a, b = eval_tokens(model, d, rows, device)
    u = d["u"][rows].float().to(device)
    ds, kap, ramp, off, _bias = model.head.parts(a, b, u, mask_accel=model.mask_accel)
    s2 = ds[:, :4].sum(1)
    h2_kap = torch.rad2deg(kap[:, 0] * s2 + 0.5 * ramp[:, 0] * s2 ** 2)
    h2_off = torch.rad2deg(off[:, 0])
    y = d["y"][rows].float()
    y_pts = torch.cat([torch.zeros(y.shape[0], 1, 2), y[:, :4, :2]], dim=1)
    y_arc2 = (y_pts[:, 1:] - y_pts[:, :-1]).norm(dim=-1).sum(1)
    gt_k2 = torch.rad2deg(y[:, 3, 2]) / y_arc2.clamp_min(1e-3)
    curve = gt_k2.abs() >= 0.25
    n = int(curve.sum())
    if n == 0:
        share = None
        hk = ho = None
    else:
        share = float((h2_off[curve].abs() / (h2_kap[curve].abs() + h2_off[curve].abs() + 1e-6)).median())
        hk = float(h2_kap[curve].abs().median())
        ho = float(h2_off[curve].abs().median())
    return {
        "off_share": share,
        "h2_kap_med_deg": hk,
        "h2_off_med_deg": ho,
        "n_curve": n,
        "n": int(len(rows)),
        "note": "diagnostic only; not used by held-only selection",
    }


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
    """MT.perturb_target with t_rec 3.0. Clean rows (dyaw == 0 and dlat == 0) stay bit-identical to y."""
    y = y.float()
    dyaw = dyaw.float()
    dlat = dlat.float()
    out = []
    for i in range(y.shape[0]):
        dy, dl = float(dyaw[i]), float(dlat[i])
        if dy == 0.0 and dl == 0.0:
            out.append(y[i])
        else:
            out.append(MT.perturb_target(y[i].cpu(), dt, dy, dl, t_rec=3.0).to(device=y.device, dtype=y.dtype))
    return torch.stack(out, dim=0)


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
    return torch.amp.autocast("cuda", enabled=False)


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
def eval_tokens(model: BEVKIN.VisualV63BevKin11, d: dict, ids: torch.Tensor, device: str = "cpu", bs: int = 16):
    if not len(ids):
        return torch.empty((0, 384, 18, 72)), torch.empty((0, 384, 18, 72))
    loader = d["_loader"]
    aa, bb = [], []
    for k in range(0, len(ids), bs):
        a, b = row_tokens(model, loader, d, ids[k:k + bs], device, epoch=None)
        aa.append(a.cpu())
        bb.append(b.cpu())
    return torch.cat(aa), torch.cat(bb)




@torch.no_grad()
def predict_cached(
    model: BEVKIN.VisualV63BevKin11,
    d: dict,
    ids: torch.Tensor,
    device: str = "cpu",
    tokens: tuple[torch.Tensor, torch.Tensor] | None = None,
    u_override: torch.Tensor | None = None,
    bs: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (plan, ds, kap, ramp), all on CPU."""
    if not len(ids):
        return torch.empty((0, 8, 3)), torch.empty((0, 8)), torch.empty((0, 1)), torch.empty((0, 1))
    aa, bb = tokens if tokens is not None else eval_tokens(model, d, ids, device)
    P, DS, KP, RP = [], [], [], []
    for k in range(0, len(ids), bs):
        j = ids[k:k + bs]
        u_b = u_override[k:k + bs].to(device) if u_override is not None else d["u"][j].to(device)
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            ds, kap, ramp, off, dpsi_bias = model.head.parts(
                aa[k:k + bs].to(device), bb[k:k + bs].to(device), u_b, mask_accel=model.mask_accel
            )
            pl = BEVKIN.unicycle_plan(ds, kap, ramp, off, dpsi_bias)
        P.append(pl.float().cpu()); DS.append(ds.float().cpu()); KP.append(kap.float().cpu()); RP.append(ramp.float().cpu())
    return torch.cat(P), torch.cat(DS), torch.cat(KP), torch.cat(RP)


@torch.no_grad()
def command_bias_right(model: BEVKIN.VisualV63BevKin11, device: str = "cpu") -> dict:
    """r31-style report: command per-step heading bias for RIGHT at vx 2, 4, 6 m/s (deg per step and 4 s total)."""
    out = {}
    for v in (2.0, 4.0, 6.0):
        u = torch.tensor([[0.0, 0.0, 1.0, 0.0, v, 0.0, 0.0, 0.0]], device=device)
        b = model.head.bias(B2.mask_status_accel(u, model.mask_accel))[0].float().cpu()
        out[f"vx{int(v)}"] = {
            "dpsi_bias_deg": [round(float(math.degrees(x)), 4) for x in b.tolist()],
            "sum_deg_4s": round(float(math.degrees(b.sum().item())), 4),
            "mean_deg_per_step": round(float(math.degrees(b.mean().item())), 4),
        }
    return out


@torch.no_grad()
def held_recovery_report(
    model: BEVKIN.VisualV63BevKin11,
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
    model: BEVKIN.VisualV63BevKin11,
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
        p_final, ds_all, kap_all, ramp_all = predict_cached(model, d, all_rows, device, tokens=tk_all)
        y_all = d["y"][all_rows].float()
        u_all = d["u"][all_rows].float()
        res["b1_loss_final"] = float(B1.loss_fn(p_final, y_all))
        res["ade_m_final"] = float((p_final[..., :2] - y_all[..., :2]).norm(dim=-1).mean())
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
            "ds": ds_all.cpu().numpy(),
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
            "ds": np.zeros((0, 8), dtype=np.float32),
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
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
    if os.environ.get("CNCB_RESUME") != "1" and not os.environ.get("CNCB_RESUME_CKPT"):
        return None
    cand = os.environ.get("CNCB_RESUME_CKPT")
    if cand and Path(cand).is_file():
        return Path(cand)
    latest = WORK / CKPT_LATEST
    if latest.is_file():
        return latest
    eps = sorted(WORK.glob(f"{CKPT_PREFIX}*.pt"))
    return eps[-1] if eps else None


def _finite(v):
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def epoch_metrics(epoch: int, rep: dict) -> dict:
    kap = _finite((rep.get("curvature_gain") or {}).get("median_abs_kap4_pred_over_gt"))
    rec = _finite(rep.get("held_recovery_heading_per_deg_1s"))
    off_share = _finite((rep.get("clean_curve_off_share") or {}).get("off_share"))
    lat = rep.get("held_lat_recovery") or {}
    lat_y4 = _finite(lat.get("lat_rec_y4"))
    lat_kap = _finite(lat.get("lat_rec_kap"))
    eligible = bool(
        kap is not None and rec is not None and off_share is not None and lat_y4 is not None and lat_kap is not None
        and kap >= SEL_KAP4_MIN and rec >= SEL_REC1S_MIN
        and off_share <= 0.15 and lat_y4 >= 0.05 and lat_kap >= 0.015
    )
    return {
        "epoch": int(epoch),
        "b1": _finite(rep.get("b1_loss_final")),
        "kap4_gain": kap,
        "rec1s": rec,
        "off_share": off_share,
        "lat_rec_y4": lat_y4,
        "lat_rec_kap": lat_kap,
        "eligible": eligible,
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
    chosen = lowest(eligible) if eligible else None
    return {
        "selected_epoch": None if chosen is None else chosen["epoch"],
        "selection_fallback": False,
        "no_eligible_epoch": not bool(eligible),
        "eligible_epochs": [r["epoch"] for r in eligible],
        "kap4_gain_min": SEL_KAP4_MIN,
        "rec1s_min": SEL_REC1S_MIN,
        "rule": SELECTION_RULE,
    }


def train(
    model: BEVKIN.VisualV63BevKin11,
    d: dict,
    loader,
    device: str = "cpu",
    epochs: int = EPOCHS,
    seed: int = TRAIN_SEED,
    resume: dict | None = None,
    on_epoch_end=None,
    stop_after: int = 0,
):
    torch.manual_seed(seed)
    model.trunk.set_unfrozen(0)
    for p in model.trunk.parameters():
        p.requires_grad_(False)
    model.trunk.eval()

    d["_loader"] = loader
    ids = torch.nonzero(d["split"] == 0).flatten()
    pair = partner_of(d, ids)
    y_train = recovery_target(d["y"][ids], d["dyaw"][ids], d["dlat"][ids])

    u0 = d["u"][ids].float().to(device)
    y = y_train.float().to(device)
    cond = d["cond"][ids].cpu()
    frames = d["frame"][ids].cpu()
    pair_d = pair.to(device)
    is_pair = pair_d >= 0
    consist_rows = ((d["cond"][ids] == 0) & (d["u"][ids, 1] == 1)).to(device)
    onehot = torch.eye(4, device=device)

    n = len(ids)
    row_counts = {
        "total": int(n),
        "clean": int((d["cond"][ids] == 0).sum()),
        "dyaw": int(((d["dyaw"][ids] != 0) & (d["dlat"][ids] == 0)).sum()),
        "dlat": int((d["dlat"][ids] != 0).sum()),
        "pair": int(is_pair.sum()),
        "consist": int(consist_rows.sum()),
    }

    head = model.head
    head_params = list(head.parameters())
    assert len(head_params) == len(list(model.head.parameters()))
    assert all(p.requires_grad for p in head_params)
    assert not any(p.requires_grad for p in model.trunk.parameters())

    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    opt = torch.optim.AdamW([{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs * steps_per_epoch))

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
        log(f"V63-BEV-KIN v1.1 RESUME: continuing after epoch {start_ep}/{epochs} (best_epoch={best_epoch}, best_b1={best_b1})")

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
        tot = {k: 0.0 for k in ("loss", "imit", "aux", "pair", "cons", "curv", "smooth", "off", "kap_inv")}
        n_pair_rows = 0
        n_cons_rows = 0
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            a, b = tok(j, ep + 1)
            # Strictly FP32
            with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
                clean_j = (cond[j.cpu()] == 0).to(device)
                ds, kap, ramp, off, dpsi_bias = head.parts(a, b, u_ep[j], mask_accel=model.mask_accel)
                p = BEVKIN.unicycle_plan(ds, kap, ramp, off, dpsi_bias)
                plan_geom = BEVKIN.unicycle_plan(ds, kap, ramp, None, dpsi_bias)
                dpsi = BEVKIN.plan_dpsi(p)
                l_imit = B1.loss_fn(p, y[j])
                l_aux = B2.kinematic_aux_loss(p, y[j])
                l_curv = BEVKIN.clean_curv_loss(plan_geom, y[j], clean_j)
                dyaw_j = d["dyaw"][ids[j.cpu()]].float().to(device)[:, None]
                l_off = off_sup_loss(off, dyaw_j)
                l_smooth = BEVKIN.smoothness_loss(dpsi)
                pert_j = ((d["dyaw"][ids[j.cpu()]] != 0) | (d["dlat"][ids[j.cpu()]] != 0))
                jp_mask = is_pair[j] & pert_j.to(device)
                jp = j[jp_mask]
                l_kap_inv = torch.zeros((), device=device)
                if len(jp):
                    po = pair_d[jp]
                    a_o, b_o = tok(po, ep + 1)
                    p_o = head.combine(a_o, b_o, u_ep[po], mask_accel=model.mask_accel)
                    l_pair = pair_profile_rows(p[jp_mask], p_o, y[jp], y[po]).mean()
                    n_pair_rows += int(len(jp))
                    # Curvature invariance on matched (dyaw, clean) pairs only.
                    dyaw_rows = (
                        (d["dyaw"][ids[jp.cpu()]] != 0)
                        & (d["dlat"][ids[jp.cpu()]] == 0)
                        & (po.cpu() != jp.cpu())
                    )
                    if bool(dyaw_rows.any()):
                        sel = dyaw_rows.to(device)
                        kap_pert = kap[jp_mask][sel]
                        po_sel = po[sel]
                        a_c, b_c = tok(po_sel, ep + 1)
                        _ds_c, kap_clean, _r_c, _o_c, _b_c = head.parts(
                            a_c, b_c, u_ep[po_sel], mask_accel=model.mask_accel
                        )
                        l_kap_inv = kap_inv_loss(kap_pert, kap_clean)
                else:
                    l_pair = torch.zeros((), device=device)
                cmask = consist_rows[j]
                jcons = j[cmask]
                if len(jcons):
                    pp = {}
                    for c in (0, 1, 2):
                        uc = u_ep[jcons].clone()
                        uc[:, :4] = onehot[c]
                        pp[c] = head.combine(a[cmask], b[cmask], uc, mask_accel=model.mask_accel)
                    l_cons = consistency_straight_loss_y8(pp, margin=CONSIST_MARGIN_Y)
                    n_cons_rows += int(len(jcons))
                else:
                    l_cons = torch.zeros((), device=device)
                loss = (
                    W_IMIT * l_imit
                    + W_PAIR * l_pair
                    + W_AUX * l_aux
                    + W_CURV * l_curv
                    + W_CONSIST * l_cons
                    + W_SMOOTH * l_smooth
                    + W_OFF * l_off
                    + W_KAP_INV * l_kap_inv
                )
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
            for nm, v in (("imit", l_imit), ("aux", l_aux), ("pair", l_pair), ("cons", l_cons),
                          ("curv", l_curv), ("smooth", l_smooth), ("off", l_off), ("kap_inv", l_kap_inv)):
                tot[nm] += float(v.detach()) * len(j)

        rep, preds_payload = held_epoch_report(model, d, device, held_tok_cache=held_tok_cache)
        rep["clean_curve_off_share"] = held_clean_curve_off_share(model, d, device, held_tok_cache=held_tok_cache)
        rep["held_lat_recovery"] = held_lat_recovery(model, d, device)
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
        log(
            f"V63-BEV-KIN v1.1 ep {ep + 1}/{epochs} loss {h['train_loss']:.4f} "
            f"(imit {h['train_imit']:.3f} aux {h['train_aux']:.3f} pair {h['train_pair']:.3f} "
            f"cons {h['train_cons']:.3f} curv {h['train_curv']:.3f} sm {h['train_smooth']:.3f}) "
            f"held_b1 {ep_b1} kap4_gain {kg.get('median_abs_kap4_pred_over_gt')} "
            f"rec1s {rep.get('held_recovery_heading_per_deg_1s')} "
            f"off_share {(rep.get('clean_curve_off_share') or {}).get('off_share')} "
            f"best {is_best} {h['epoch_minutes']:.1f} min"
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


def save_checkpoint(path, model: BEVKIN.VisualV63BevKin11, src_info: dict, data_meta: dict, train_meta: dict) -> str:
    ck = {
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "symmetric": True,
        "input_zoom": DEPLOY_ZOOM,
        "train_zoom": ZOOM,
        "mask_accel": True,
        "head_type": "v63_bev_kinematic_unicycle_v1_1",
        "memory": "none",
        "d_model": BEVKIN.D_MODEL,
        "n_head": BEVKIN.N_HEAD,
        "n_layers": BEVKIN.N_LAYERS,
        "command_neutral_status": True,
        "offset": "scr_smoothstep_t_over_2s",
        "off_max_rad": BEVKIN.OFF_MAX,
        "command_bias": "r31_cncb63kin_additive_dpsi_bias",
        "bias_step_max_rad": BEVKIN.BIAS_STEP_MAX,
        "n_bias_params": sum(p.numel() for p in model.head.cmd_bias.parameters()),
        "n_off_params": sum(p.numel() for p in model.head.off_head.parameters()),
        "shrinkage": False,
        "lift_params": 0,
        "calibration_source": BEVKIN.CALIBRATION_SOURCE,
        "calibration_constants": dict(BEVKIN.CALIBRATION_CONSTANTS),
        "grid_visible_frac": float(ELR.GRID_VISIBLE_FRAC),
        "n_head_params": sum(p.numel() for p in model.head.parameters()),
        "torch_version": str(torch.__version__),
        "state_dict": {k: v.detach().cpu().float() for k, v in model.head.state_dict().items()},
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
        "init": {"trunk": f"{src_info['name']} trunk_state_dict", "head": "fresh V63BevKin11Head v1", "train_seed": TRAIN_SEED},
        "perturbations": [[dy, dl] for dy, dl in DYAW_ONLY],
        "data": data_meta,
        "train": train_meta,
        "train_target": TRAIN_TARGET,
        "epochs": int(train_meta.get("epochs", EPOCHS)),
        "selected_epoch": train_meta.get("selected_epoch"),
        "pure_dlat_rows": "kept (PERTURB_R39 pure lateral and combined rows)",
        "teacher": None,
        "distillation": False,
    }
    if "epoch" in train_meta:
        ck["epoch"] = int(train_meta["epoch"])
    atomic_save(ck, Path(path))
    _ = torch.load(path, map_location="cpu", weights_only=True)
    return sha256_file(path)


# ELR_PREP_CACHE: local .tar / .tar.gz path or gs://... path. An existing archive is restored; otherwise the kernel
# prepares the data. The GCP wrapper requires the public OpenScene prep cache (ELR_PREP_CACHE_REQUIRED=1).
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
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict = {
        "kernel": KERNEL_NAME,
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "train_zoom": ZOOM,
        "input_zoom": DEPLOY_ZOOM,
        "mask_accel": True,
        "shrinkage": False,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "fake": FAKE,
        "epochs": EPOCHS,
        "seed": TRAIN_SEED,
        "lr_head": LR_HEAD,
        "wd_head": WD_HEAD,
        "micro": MICRO,
        "accum": ACCUM,
        "loss_weights": {
            "W_IMIT": W_IMIT, "W_PAIR": W_PAIR, "W_AUX": W_AUX, "W_CURV": W_CURV,
            "W_OFF": W_OFF, "W_KAP_INV": W_KAP_INV, "OFF_BETA": OFF_BETA, "KAP_BETA": KAP_BETA,
            "W_CONSIST": W_CONSIST, "W_SMOOTH": W_SMOOTH, "W_HINGE": W_HINGE,
        },
        "curvature_gain_filter": {"thr": KAPPA_GAIN_MIN, "min_arc_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX},
        "vx_jitter": {
            "zero": VX_ZERO_P, "jitter": VX_JITTER_P, "keep": VX_KEEP_P,
            "lo": VX_JITTER_LO, "hi": VX_JITTER_HI,
        },
        "appearance_aug": APPEARANCE_AUG,
        "train_target": TRAIN_TARGET,
        "teacher": None,
        "distillation": False,
    }
    rc = 0
    try:
        log(f"start {KERNEL_NAME} device={device} gpu={results['gpu']} torch={results['torch']} fake={FAKE} zoom={ZOOM}/{DEPLOY_ZOOM}")
        src, src_info = load_source_head(verify_sha=(not FAKE))
        results["source_head"] = src_info
        log(f"source trunk loaded from {src_info['path']} sha256 {src_info['sha256']}")

        assert abs(T5.ZOOM - ZOOM) < 1e-12
        t_prep = time.time()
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
        keep = {r["fid"] for r in table.rows if not r["held"] and T5.is_moving(r)}
        rows = [r for r in table.rows if r["held"] or r["fid"] in keep]
        if not rows:
            raise RuntimeError("no frames")
        if not restored and PREP_CACHE and not FAKE:
            save_prep_cache(prep_local, table, store, rows, mf)
            results["prep_cache"] = {"mode": "saved", "path": PREP_CACHE}
        results["data_sources"] = {
            "meta": "fake" if FAKE else (f"CNCB_META_DIR={LOCAL_META_DIR}" if LOCAL_META_DIR else (
                f"CNCB_META_TGZ={LOCAL_META_TGZ}" if LOCAL_META_TGZ else T5.META_URL)),
            "shards": "fake" if FAKE else (f"CNCB_SHARD_DIR={LOCAL_SHARD_DIR}" if LOCAL_SHARD_DIR else T5.SHARD_URL),
            "out": str(WORK), "tmp": str(TMP),
        }
        check_budget("after prep")
        model, frep = make_model(src, device=device, seed=TRAIN_SEED)
        results["frozen_report"] = frep
        log(f"model ready: {frep}")

        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = ViewTable(cap)
        build_view_table(rows, cache, np.random.default_rng(0))
        d = cache.tensors()
        drop_info = {
            "rows_before": int(len(d["dlat"])),
            "rows_after": int(len(d["dlat"])),
            "dropped_pure_dlat_total": 0,
            "dropped_pure_dlat_train": 0,
            "dropped_pure_dlat_held": 0,
            "remaining_dlat_rows": int((d["dlat"] != 0).sum()),
            "pure_dlat_rows": "kept (PERTURB_R39)",
        }
        d["_loader"] = loader
        results["pure_dlat_drop"] = drop_info
        results["prep_minutes"] = (time.time() - t_prep) / 60
        log(f"view table ready: {drop_info}")

        if PREP_ONLY:
            results["status"] = "prep_only_complete"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            return 0

        data_meta = {
            "dataset": "OpenScene v1.1 trainval (8 smallest camera shards, human labels only)",
            "shards": list(T5.SHARDS),
            "logs": list(T5.LOGS),
            "pure_dlat_drop": drop_info,
            "train_zoom": ZOOM,
            "input_zoom": DEPLOY_ZOOM,
        }

        resume = None
        rpath = find_resume_ckpt()
        if rpath is not None:
            resume = torch.load(rpath, map_location="cpu", weights_only=False)
            log(f"loaded resume ckpt {rpath} epoch {resume.get('epoch')}")

        t = time.time()
        epoch_heads: dict[str, str] = {}

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep = int(state["epoch"])
            td_ep = trunk_diff_vs(model, src["trunk_state_dict"])
            if not td_ep["bit_identical"]:
                raise RuntimeError(f"V63-BEV-KIN v1.1 ep {ep}: trunk changed: {td_ep}")
            name = f"{EPOCH_HEAD_PREFIX}{ep:02d}.pt"
            epoch_heads[name] = save_checkpoint(
                WORK / name, model, src_info, data_meta,
                {
                    "epoch": ep, "epochs": EPOCHS, "trunk": "frozen 100 %", "trunk_change": td_ep,
                    "held_report": state["history"][-1]["held_report"],
                    "licence": "cc-by-nc-sa-4.0 (research only; keep private)",
                },
            )
            log(f"V63-BEV-KIN v1.1 saved {name} sha256 {epoch_heads[name]}")

        hist, info, best = train(
            model, d, loader, device, EPOCHS, seed=TRAIN_SEED, resume=resume,
            on_epoch_end=_save_epoch, stop_after=STOP_AFTER_EPOCH,
        )
        td = trunk_diff_vs(model, src["trunk_state_dict"])
        results["trunk_change"] = td
        if not td["bit_identical"]:
            raise RuntimeError(f"V63-BEV-KIN v1: trunk changed: {td}")
        results["epoch_heads"] = epoch_heads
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

        selected_ep_for_copy = best["best_epoch"] or (hist[-1]["epoch"] if hist else 0)
        src_epoch = WORK / f"{EPOCH_HEAD_PREFIX}{int(selected_ep_for_copy):02d}.pt"
        if not src_epoch.is_file():
            raise RuntimeError(f"selected epoch file missing: {src_epoch}")
        ep_ck = torch.load(src_epoch, map_location="cpu", weights_only=True)
        model.head.load_state_dict(ep_ck["state_dict"], strict=True)
        model.trunk.load_state_dict(ep_ck["trunk_state_dict"], strict=True)
        selected_held = best["best_held_report"] or (hist[-1]["held_report"] if hist else {})
        selected_ep = best["best_epoch"]
        preds_payload = best["best_held_preds"] or {
            "frame": np.zeros((0,), dtype=np.int64),
            "u": np.zeros((0, 8), dtype=np.float32),
            "y": np.zeros((0, 8, 3), dtype=np.float32),
            "plan": np.zeros((0, 8, 3), dtype=np.float32),
            "ds": np.zeros((0, 8), dtype=np.float32),
            "dpsi_vis": np.zeros((0, 8), dtype=np.float32),
            "dpsi_bias": np.zeros((0, 8), dtype=np.float32),
            "kap": np.zeros((0,), dtype=np.float32),
            "ramp": np.zeros((0,), dtype=np.float32),
        }
        np.savez_compressed(
            WORK / HELD_PREDS_FILE,
            frame=preds_payload["frame"],
            u=preds_payload["u"],
            y=preds_payload["y"],
            plan=preds_payload["plan"],
            ds=preds_payload["ds"],
            kap=preds_payload["kap"],
            ramp=preds_payload["ramp"],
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
        final_ck = torch.load(WORK / HEAD_FILE, map_location="cpu", weights_only=True)
        ep_ck = torch.load(src_epoch, map_location="cpu", weights_only=True)
        head_match = set(final_ck["state_dict"]) == set(ep_ck["state_dict"]) and all(
            torch.equal(final_ck["state_dict"][k], ep_ck["state_dict"][k]) for k in ep_ck["state_dict"]
        )
        trunk_match = set(final_ck["trunk_state_dict"]) == set(ep_ck["trunk_state_dict"]) and all(
            torch.equal(final_ck["trunk_state_dict"][k], ep_ck["trunk_state_dict"][k]) for k in ep_ck["trunk_state_dict"]
        )
        src_sha = src_info["sha256"]
        if not head_match or not trunk_match or src_sha != SOURCE_SHA256:
            raise RuntimeError(
                f"selection artefact mismatch: head_match={head_match} trunk_match={trunk_match} source_sha={src_sha}"
            )
        results["selection_artefact"] = {
            "selected_epoch": int(selected_ep_for_copy),
            "copied_from": src_epoch.name,
            "head_matches_selected_epoch": bool(head_match),
            "trunk_matches_selected_epoch": bool(trunk_match),
            "source_trunk_sha256": src_sha,
            "source_trunk_sha_ok": src_sha == SOURCE_SHA256,
        }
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
            "cmd_bias_right": selected_held.get("cmd_bias_right"),
            "note": "Selected epoch has lowest moving-held B1.loss_fn among eligible epochs. Run cpu_precheck_v63bevkin_v1_1.py (Gate 1) before Stage 2.",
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
