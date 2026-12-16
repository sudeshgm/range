#!/usr/bin/env python3
"""D1 v2 go/no-go training kernel (Idea Creator's range_iter/r5_designs_20261216.md, D1 + REVISION v2). Kaggle T4, about 1.6 T4-h.

PUBLIC DATA ONLY: OpenScene v1.1 mini (HF OpenDriveLab/OpenScene, cc-by-nc-sa-4.0), downloaded INSIDE the kernel exactly as B1 does
(kaggle_b1/train_b1.py helpers are reused: metadata, camera shards, stitch, homography warps, split by log). Nothing from Range, Mars,
Hellas, the forest or our scenes is read. Trunk: frozen public DINOv2 ViT-S/14 (timm, pinned revision 4610ca14).
Do not run it on this box: Kaggle through GPU Bot (single file kaggle_d1/kernel/train_d1_kernel.py, built by kaggle_d1/build_kernel.py).

  step 1  cache trunk tokens ({plain, flipped}) of, per train frame: the original view + D1_N_PERT ground-plane warps drawn from
          lateral +-1/2/4 m and yaw +-5/10 deg (each perturbed condition also PAIRED with the same frame's original); per held-out
          near-straight STRAIGHT frame: the 8 fixed D1 perturbations. Every cached condition is also cached with road-cue dropout
          (ground region degraded: lower mask / blur / colour flatten / regolith noise), for the masked evaluation and dropout training.
          Heading memory per frame: replayed over the log from the logged poses (yaw change / 0.5 s) and speeds, reset at command changes.
  step 2  arms:  D1   = D1 v2 full: mirror-tied HM head, heading memory, pairwise restoring-gain loss, command-order hinge (1.5 m),
                        road-cue dropout on 50 % of training rows, perturbations applied to view AND memory
                 ND   = control: D1 v2 without road-cue dropout
                 B    = control: B1 arm B equivalent (B1 head, no memory, B1's S1 perturbations +-3 deg / +-1 m, per-sample labels)
  step 3  held-out checks -> results.json, printed GO / NO-GO / KILL verdict against the spec thresholds.
Outputs in /kaggle/working: head_D1.pt head_ND.pt (format heading_mem_d1-v1), head_B.pt (mirror_tied-v1), results.json, log.txt, rc.
Knobs: D1_MAX_TRAIN (2500), D1_MAX_HELD (1000), D1_EPOCHS (30), D1_N_PERT (2), D1_SHARDS, D1_HARD_CAP_MIN (115 wall minutes),
D1_RSS_LIMIT_GB (24: clean abort with rc 4 and a partial log above this resident size; Kaggle T4 hosts have ~29 GB).
RAM: one cached row = tokens of S and of F S, 2 x 324 x 384 fp16 = 497,664 B. v1 (MAX_TRAIN 3000, 31,700 rows = 15.8 GB of tokens) was
OOM-killed on Kaggle: the per-batch token tensors were freed into the malloc heap and then copied into new tensors, so RSS doubled. Now
the token store is ONE preallocated (capacity, 324, 384) fp16 tensor pair, sized from the metadata before any shard is read and filled
in place batch by batch; untouched capacity is never committed. With MAX_TRAIN 2500 the cache is about 27,700 rows = 13.8 GB of tokens.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

D1_OUT = os.environ.get("D1_OUT", "/kaggle/working")
D1_TMP = os.environ.get("D1_TMP", "/kaggle/temp" if Path("/kaggle/temp").exists() else "/tmp/d1_tmp")
os.environ.setdefault("B1_OUT", D1_OUT)
os.environ.setdefault("B1_TMP", D1_TMP)

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_b1"))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import train_b1 as B1  # noqa: E402

# In the single-file kernel train_b1 is executed BEFORE this module, so its WORK / TMP were fixed from the B1_* defaults
# (/tmp/b1_tmp). Point both modules at the D1 paths explicitly: B1's download helpers read the module globals.
WORK, TMP = Path(D1_OUT), Path(D1_TMP)
B1.WORK, B1.TMP = WORK, TMP
DT = B1.DT
D1_PERTURB = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, m) for m in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)]
HINGE_MARGIN, W_PAIR, W_HINGE = 1.5, 1.0, 1.0
DROPOUT_P = 0.5
LONG_CMD_P, LONG_CMD_EXTRA_S = 0.5, 120.0
B_HELDOUT_ADE_REFERENCE = 1.0749127864837646  # B1 arm B, kaggle run hiddenslave/b1-mirror-tied-gonogo v1 (results.json)
HARD_CAP_MIN = float(os.environ.get("D1_HARD_CAP_MIN", 115))  # < 2.0 T4-h
RSS_LIMIT_GB = float(os.environ.get("D1_RSS_LIMIT_GB", 24))
TOKEN_ROW_BYTES = 2 * 324 * 384 * 2  # a and b, fp16
_b1_log = B1.log


def log(*a):
    """B1's log line + an append to WORK/log.txt right away, so a hard kill still leaves the log. B1's own helpers log through it too."""
    _b1_log(*a)
    try:
        with open(WORK / "log.txt", "a") as fh:
            fh.write(B1.LOG_LINES[-1] + chr(10))
    except OSError:
        pass


B1.log = log


def mem_gb() -> dict:
    """Resident and peak-resident size of this process and the host's available memory, in GB (from /proc; no psutil needed)."""
    out = {}
    try:
        for line in open("/proc/self/status"):
            if line.startswith(("VmRSS:", "VmHWM:")):
                out["rss_gb" if line.startswith("VmRSS") else "peak_rss_gb"] = int(line.split()[1]) / 1e6
        for line in open("/proc/meminfo"):
            if line.startswith(("MemAvailable:", "MemTotal:")):
                out["host_avail_gb" if line.startswith("MemAvailable") else "host_total_gb"] = int(line.split()[1]) / 1e6
    except OSError:
        pass
    return {k: round(v, 2) for k, v in out.items()}


class MemoryGuard(Exception):
    pass


def check_mem(where: str):
    m = mem_gb()
    if m.get("rss_gb", 0) > RSS_LIMIT_GB:
        raise MemoryGuard(f"{where}: RSS {m['rss_gb']} GB > limit {RSS_LIMIT_GB} GB ({m})")


def log_mem(where: str):
    log(f"RAM {where}: {mem_gb()}")


class BudgetExceeded(Exception):
    pass


def check_budget(where: str):
    if (time.time() - B1.T0) / 60 > HARD_CAP_MIN:
        raise BudgetExceeded(where)


# ---------------------------------------------------------------------------------------------------------- heading memory per log
def log_memory(frames: list[dict]) -> dict[str, tuple[list[float], float, float]]:
    """token -> (raw state (5), t since onset, speed) for every frame of one OpenScene log, from logged poses, speeds and commands."""
    cmds, rates, speeds, toks = [], [], [], []
    prev_h = None
    for f in frames:
        h = B1.quat_yaw(f["ego2global_rotation"])
        rates.append(0.0 if prev_h is None else B1.wrap(h - prev_h) / DT)
        prev_h = h
        cmds.append(tuple(float(v) for v in np.asarray(f["driving_command"], dtype=np.float32)))
        speeds.append(float(np.asarray(f["ego_dynamic_state"], dtype=np.float32)[0]))
        toks.append(f["token"])
    mem, out = HM.HeadingMemory(), {}
    for k in range(len(frames)):
        # frame k: integrate the motion measured between frames k-1 and k (yaw change over the interval ending at k)
        mem.update(cmds[k], rates[k], speeds[k], DT)
        out[toks[k]] = (mem.raw(), mem.t, speeds[k])
    return out


# ------------------------------------------------------------------------------------------------------------------------ cache
class D1Cache:
    """Feature cache. Tokens live in ONE preallocated fp16 pair (capacity, 324, 384) filled in place (no lists of per-row tensors, no
    stack copy at the end); per-row metadata are small python lists. tensors() returns views of the filled prefix: no copy."""

    def __init__(self, capacity: int, tok_shape: tuple = (324, 384), dtype=torch.float16):
        self.capacity = int(capacity)
        # torch.empty does not touch the pages: only the rows actually written become resident
        self.A = torch.empty((self.capacity, *tok_shape), dtype=dtype)
        self.B = torch.empty((self.capacity, *tok_shape), dtype=dtype)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "masked", "cond", "raw", "t", "speed")}
        self.stitches: list[np.ndarray] = []

    def add(self, a, b, s, split, dyaw, dlat, masked, cond, mem):
        if self.n >= self.capacity:
            raise RuntimeError(f"feature cache capacity {self.capacity} exceeded")
        self.A[self.n].copy_(a)
        self.B[self.n].copy_(b)
        self.n += 1
        raw, t, spd = mem
        for k, v in (("u", s["u"]), ("y", s["plan"]), ("frame", s["fid"]), ("split", split), ("dyaw", dyaw), ("dlat", dlat),
                     ("masked", masked), ("cond", cond), ("raw", raw), ("t", t), ("speed", spd)):
            self.meta[k].append(v)

    def __len__(self) -> int:
        return self.n

    def tensors(self) -> dict:
        M, n = self.meta, self.n
        d = {"a": self.A[:n], "b": self.B[:n],
             "u": torch.from_numpy(np.stack(M["u"])).float(), "y": torch.from_numpy(np.stack(M["y"])).float(),
             "raw": torch.tensor(M["raw"], dtype=torch.float32), "t": torch.tensor(M["t"]).float(),
             "speed": torch.tensor(M["speed"]).float()}
        for k in ("frame", "split", "masked", "cond"):
            d[k] = torch.tensor([int(v) for v in M[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor([float(v) for v in M[k]])
        # memory after the perturbation of the view (view AND memory perturbed consistently)
        d["raw_p"] = HM.perturb_raw(d["raw"], d["dyaw"], d["dlat"])
        return d


def rows_per_frame(held: bool, near_straight: bool, n_pert: int) -> int:
    """Cached rows one frame produces (build_jobs + the degraded twins of cache_jobs)."""
    if held:
        return 2 * (1 + (len(D1_PERTURB) if near_straight else 0))
    return 2 * (1 + n_pert) + 2


def cache_capacity(samples_by_log: dict, max_train: int, max_held: int, n_pert: int) -> int:
    """Upper bound on cached rows, from the metadata alone (before any image is read)."""
    held_ns = sum(1 for lg, ss in samples_by_log.items() if B1.is_held_out(lg) for s in ss if B1.near_straight(s))
    n_held_logs = sum(len(ss) for lg, ss in samples_by_log.items() if B1.is_held_out(lg))
    n_train_all = sum(len(ss) for lg, ss in samples_by_log.items() if not B1.is_held_out(lg))
    held_rows = 2 * min(max_held, n_held_logs) + 2 * len(D1_PERTURB) * min(max_held, held_ns)
    return min(max_train, n_train_all) * rows_per_frame(False, False, n_pert) + held_rows


def gather_to(t: torch.Tensor, ids: torch.Tensor, device: str, chunk: int = 1024) -> torch.Tensor:
    """t[ids] on device without a full-size CPU copy (fancy indexing would materialise all rows on the host first)."""
    out = torch.empty((len(ids), *t.shape[1:]), dtype=t.dtype, device=device)
    for k in range(0, len(ids), chunk):
        out[k:k + chunk] = t[ids[k:k + chunk]].to(device)
    return out


def build_jobs(samples, rng, n_pert):
    """-> list of (sample, split, dyaw, dlat, cond) ; cond: 0 original, 1 D1 perturbation, 2 B1 S1 perturbation (train only, for arm B)."""
    jobs = []
    for s in samples:
        held = B1.is_held_out(s["log"])
        jobs.append((s, int(held), 0.0, 0.0, 0))
        if held:
            if B1.near_straight(s):
                jobs += [(s, 1, dy, dl, 1) for dy, dl in D1_PERTURB]
        else:
            for _ in range(n_pert):
                dy, dl = D1_PERTURB[int(rng.integers(len(D1_PERTURB)))]
                jobs.append((s, 0, dy, dl, 1))
            for _ in range(2):
                jobs.append((s, 0, float(rng.uniform(-3, 3)) * math.pi / 180, float(rng.uniform(-1, 1)), 2))
    return jobs


def cache_jobs(feat, idx, jobs, cache: D1Cache, rng_mask: np.random.Generator, bs: int = 24):
    for k in range(0, len(jobs), bs):
        check_budget("feature cache")
        chunk = jobs[k:k + bs]
        st = list(feat.pool.map(lambda j: B1.stitch_from_files({c: idx[j[0]["keys"][c]] for c in B1.CAMS}, j[2], j[3]), chunk))
        a, b = feat.tokens(st)
        kinds = [HM.DROPOUTS[int(rng_mask.integers(len(HM.DROPOUTS)))] for _ in chunk]
        # degraded twins for every condition except B1's S1 rows (cond 2: only arm B trains on them, never degraded)
        mi = [n for n, j in enumerate(chunk) if j[4] != 2]
        am = bm = None
        if mi:
            am, bm = feat.tokens([HM.ground_degrade(st[n], rng_mask, kinds[n]) for n in mi])
        mpos = {n: k for k, n in enumerate(mi)}
        for n, (s, split, dy, dl, cond) in enumerate(chunk):
            variants = [(0, (a[n], b[n]))] + ([(1, (am[mpos[n]], bm[mpos[n]]))] if n in mpos else [])
            for masked, (aa, bb) in variants:
                cache.add(aa, bb, s, split, dy, dl, masked, cond, s["mem"])
            if split == 1 and cond == 0 and len(cache.stitches) < 100:
                cache.stitches.append(st[n])
        del a, b, am, bm, st
        if (k // bs) % 50 == 0:
            check_mem(f"feature cache row {len(cache)}")


# -------------------------------------------------------------------------------------------------------------------- training
def labels(d, ids):
    return B1.perturbed_label(d["y"][ids], d["dyaw"][ids], d["dlat"][ids])


def train_d1_arm(arm, d, dropout: bool, epochs: int, device: str, seed: int = 0):
    torch.manual_seed(seed)
    head = HM.HMHead().to(device)
    model = HM.HeadingMemTied(None, head, symmetric=True)
    train = (d["split"] == 0) & (d["cond"] != 2)
    clean_ids = torch.nonzero(train & (d["masked"] == 0)).flatten()
    # fixed 50 % of training rows use their degraded twin (same label); the rest stay road-visible
    g = torch.Generator().manual_seed(123)
    if dropout:  # chosen per FRAME, so a perturbed row and its paired original are degraded together or not at all
        n_frames = int(d["frame"].max()) + 1
        frame_masked = torch.rand(n_frames, generator=g) < DROPOUT_P
        pick_masked = frame_masked[d["frame"][clean_ids]]
    else:
        pick_masked = torch.zeros(len(clean_ids), dtype=torch.bool)
    masked_twin = {}
    if dropout:
        for i in torch.nonzero(train & (d["masked"] == 1)).flatten().tolist():
            masked_twin[(int(d["frame"][i]), float(d["dyaw"][i]), float(d["dlat"][i]), int(d["cond"][i]))] = i
        ids = torch.tensor([masked_twin[(int(d["frame"][c]), float(d["dyaw"][c]), float(d["dlat"][c]), int(d["cond"][c]))] if m else int(c)
                            for c, m in zip(clean_ids.tolist(), pick_masked.tolist())])
    else:
        ids = clean_ids
    orig_of = {int(d["frame"][i]): int(i) for i in ids.tolist() if int(d["cond"][i]) == 0}
    a, b, u = gather_to(d["a"], ids, device), gather_to(d["b"], ids, device), d["u"][ids].to(device)
    check_mem(f"arm {arm} tensors on {device}")
    raw, t, spd = d["raw_p"][ids].to(device), d["t"][ids].to(device), d["speed"][ids].to(device)
    # long-command augmentation: the Hellas route sends RIGHT for minutes, OpenScene mini logs last ~40 s. For half of the rows whose
    # open-loop prior is already saturated (t >= PRIOR_CAP / PRIOR_RATE = 4.5 s) the time since onset is pushed out by U(0, 120) s.
    # The memory's heading reference and offsets do not depend on t once saturated, so the label stays exact; only the time feature
    # (capped at T_CAP) moves, so the head sees long-persisting commands and cannot key a turn on "time since onset".
    gl = torch.Generator().manual_seed(7)
    sat = (t.cpu() >= HM.PRIOR_CAP / HM.PRIOR_RATE - 1e-6) & (torch.rand(len(ids), generator=gl) < LONG_CMD_P)
    t = t + (sat.float() * torch.rand(len(ids), generator=gl) * LONG_CMD_EXTRA_S).to(device)
    long_rows = int(((t >= 10.0)).sum())
    y = labels(d, ids).to(device)
    frame, cond = d["frame"][ids], d["cond"][ids]
    # position (within the batch arrays) of the ORIGINAL row of the same frame and same mask state, for the pairwise term
    pos_of_row = {int(r): n for n, r in enumerate(ids.tolist())}
    twin_orig = []
    for n, r in enumerate(ids.tolist()):
        o = orig_of.get(int(frame[n]))
        twin_orig.append(pos_of_row.get(o, n) if o is not None else n)
    twin_orig = torch.tensor(twin_orig, device=device)
    is_pert = (cond == 1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, math.ceil(len(ids) / bs)))
    hist = []
    onehot = torch.eye(4, device=device)
    for ep in range(epochs):
        check_budget(f"arm {arm} epoch {ep}")
        head.train()
        perm = torch.randperm(len(ids), device=device)
        tot = {"loss": 0.0, "imit": 0.0, "pair": 0.0, "hinge": 0.0}
        for k in range(0, len(ids), bs):
            j = perm[k:k + bs]
            p = model.combine(a[j], b[j], u[j], raw[j], t[j], spd[j])
            l_imit = B1.loss_fn(p, y[j])
            # pairwise: original view of the same frame (same mask state) -> plan difference at 1 s equals the recovery difference
            jp = j[is_pert[j]]
            if len(jp):
                jo = twin_orig[jp]
                p_o = model.combine(a[jo], b[jo], u[jo], raw[jo], t[jo], spd[jo])
                l_pair = HM.pairwise_gain_loss(p[is_pert[j]], p_o, y[jp], y[jo])
            else:
                l_pair = torch.zeros((), device=device)
            # command-order hinge on every row: the memory token is recomputed for the forced command (the prior depends on it)
            ys = []
            for c in (0, 1, 2):
                uc = u[j].clone()
                uc[:, :4] = onehot[c]
                ys.append(model.combine(a[j], b[j], uc, raw[j], t[j], spd[j])[:, 7, 1])
            l_hinge = HM.command_order_hinge(*ys, HINGE_MARGIN)
            loss = l_imit + W_PAIR * l_pair + W_HINGE * l_hinge
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("hinge", l_hinge)):
                tot[nm] += float(v) * len(j)
        head.eval()
        hist.append({"epoch": ep + 1, **{f"train_{nm}": v / len(ids) for nm, v in tot.items()}})
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"arm {arm} epoch {ep + 1}/{epochs}: " + " ".join(f"{nm} {v / len(ids):.4f}" for nm, v in tot.items()) + f" ({len(ids)} rows, "
                f"{int(pick_masked.sum())} degraded)")
    return head, hist, {"train_rows": int(len(ids)), "degraded_rows": int(pick_masked.sum()), "long_command_rows_t_ge_10s": long_rows,
                        "long_command_augmented_rows": int(sat.sum())}


def train_b_arm(d, epochs, device, seed: int = 0):
    """B1 arm B equivalent on the same frames: B1 head, symmetric, S1 recovery labels (B1 perturbations), no memory. Same recipe as
    kaggle_b1/train_b1.py train_arm (AdamW 3e-4 wd 1e-2, cosine, batch 128, L1 x, y + 0.5 L1 heading, last epoch kept), but the token
    rows go to the device in chunks (gather_to) instead of a full host-side fancy-index copy."""
    torch.manual_seed(seed)
    head = MT.Head().to(device)
    model = MT.MirrorTied(None, head, symmetric=True)
    ids = torch.nonzero((d["split"] == 0) & (d["masked"] == 0) & ((d["cond"] == 0) | (d["cond"] == 2))).flatten()
    a, b, u = gather_to(d["a"], ids, device), gather_to(d["b"], ids, device), d["u"][ids].to(device)
    check_mem(f"arm B tensors on {device}")
    y = B1.perturbed_label(d["y"][ids], d["dyaw"][ids], d["dlat"][ids]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, math.ceil(len(ids) / bs)))
    held = torch.nonzero((d["split"] == 1) & (d["masked"] == 0) & (d["cond"] == 0)).flatten()
    hist = []
    for ep in range(epochs):
        check_budget(f"arm B epoch {ep}")
        head.train()
        perm = torch.randperm(len(ids), device=device)
        tot = 0.0
        for k in range(0, len(ids), bs):
            j = perm[k:k + bs]
            loss = B1.loss_fn(model.combine(a[j], b[j], u[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(j)
        head.eval()
        ev = float(B1.loss_fn(predict(model, d, held, device), d["y"][held])) if len(held) else float("nan")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(ids), "held_l1": ev})
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"arm B epoch {ep + 1}/{epochs}: train {tot / len(ids):.4f} held {ev:.4f} ({len(ids)} train rows)")
    del a, b
    return head, hist


# -------------------------------------------------------------------------------------------------------------------- checks
@torch.no_grad()
def predict(model, d, ids, device, u=None, flip=False):
    out = []
    for k in range(0, len(ids), 256):
        j = ids[k:k + 256]
        uu = (d["u"][j] if u is None else u[k:k + 256]).to(device)
        a, b = d["a"][j].to(device), d["b"][j].to(device)
        if flip:
            a, b, uu = b, a, MT.mirror_status(uu)
        if isinstance(model, HM.HeadingMemTied):
            raw = d["raw_p"][j].to(device)
            if flip:
                raw = HM.mirror_raw(raw)
            out.append(model.combine(a, b, uu, raw, d["t"][j].to(device), d["speed"][j].to(device)).cpu())
        else:
            out.append(model.combine(a, b, uu).cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def restoring(model, d, device, masked: int) -> dict:
    plain = (d["cond"] == 0)
    held0 = torch.nonzero((d["split"] == 1) & plain & (d["masked"] == masked)).flatten()
    base = {int(d["frame"][i]): i for i in held0.tolist()}
    res = {}
    for nm, m in (("yaw+", d["dyaw"] > 0), ("yaw-", d["dyaw"] < 0), ("lat+", d["dlat"] > 0), ("lat-", d["dlat"] < 0)):
        rows = [r for r in torch.nonzero((d["split"] == 1) & (d["cond"] == 1) & (d["masked"] == masked) & m).flatten().tolist()
                if int(d["frame"][r]) in base]
        if not rows:
            continue
        rt = torch.tensor(rows)
        p0 = predict(model, d, torch.tensor([base[int(d["frame"][r])] for r in rows]), device)
        pp = predict(model, d, rt, device)
        if nm.startswith("lat"):
            r = (pp[:, 5, 1] - p0[:, 5, 1]) / (-d["dlat"][rt])
        else:
            r = (pp[:, 5, 2] - p0[:, 5, 2]) / (-d["dyaw"][rt])
        res[nm] = {"n": len(rows), "sign_correct_frac": float((r > 0).float().mean()), "median_R": float(r.median())}
    return res


def command_metrics(model, d, device, masked: int = 0) -> dict:
    held0 = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == masked)).flatten()
    ys = {}
    for nm, c in (("L", 0), ("S", 1), ("R", 2)):
        u = d["u"][held0].clone()
        u[:, :4] = 0
        u[:, c] = 1
        ys[nm] = predict(model, d, held0, device, u)[:, 7, 1]
    ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"])
    ns = held0[d["y"][held0, 7, 1].abs() > 1.0]
    out = {"frames": int(len(held0)), "spread_abs_mean_left_minus_right_m": float((ys["L"] - ys["R"]).mean().abs()),
           "mean_left_minus_straight_m": float((ys["L"] - ys["S"]).mean()), "mean_straight_minus_right_m": float((ys["S"] - ys["R"]).mean()),
           "order_pass_frac": float(ok.float().mean()), "order_pass_frac_margin_1p5": float((ok & ((ys["L"] - ys["R"]) > 3.0)).float().mean())}
    if len(ns):  # B1's own check-2 definition (frames with |human y 4 s| > 1 m, gap > 2 m), for comparison with B's 0.497
        idx = [i for i, f in enumerate(held0.tolist()) if f in set(ns.tolist())]
        ii = torch.tensor(idx)
        okb = ok[ii] & ((ys["L"][ii] - ys["R"][ii]) > 2.0)
        out["b1_check2_order_pass_frac"] = float(okb.float().mean())
        out["b1_check2_frames"] = int(len(ii))
    return out


def held_ade(model, d, device) -> float:
    held0 = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0)).flatten()
    return float((predict(model, d, held0, device)[..., :2] - d["y"][held0][..., :2]).norm(dim=-1).mean())


def oddness(model, d, device) -> float:
    h = torch.nonzero((d["split"] == 1) & (d["cond"] == 0)).flatten()[:400]
    return float((predict(model, d, h, device, flip=True) - MT.mirror_plan(predict(model, d, h, device))).abs().max())


def checks(model, d, device) -> dict:
    vis, msk = restoring(model, d, device, 0), restoring(model, d, device, 1)
    c = {"road_visible": vis, "road_masked": msk, "command": command_metrics(model, d, device),
         "command_road_masked": command_metrics(model, d, device, 1), "held_ade_xy_m": held_ade(model, d, device),
         "oddness_cached": oddness(model, d, device)}
    held0 = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0)).flatten()
    st = held0[(d["u"][held0, 1] == 1)]
    if len(st):
        c["straight_cmd_mean_y4s"] = float(predict(model, d, st, device)[:, 7, 1].mean())
    sw = held0[d["t"][held0] < 1.0]  # the first second after a command change (run 21, mirror_tied, left the road at a RIGHT -> STRAIGHT switch)
    if len(sw):
        c["held_ade_xy_m_first_1s_after_command_change"] = float((predict(model, d, sw, device)[..., :2] - d["y"][sw][..., :2]).norm(dim=-1).mean())
        c["first_1s_after_command_change_frames"] = int(len(sw))
    lng = held0[d["t"][held0] >= 10.0]
    c["long_command_frames_t_ge_10s"] = int(len(lng))
    if len(lng) and isinstance(model, HM.HeadingMemTied):  # constant-command stretches: does the plan still follow LEFT > RIGHT?
        cm = command_metrics(model, {**d, "split": torch.where(d["t"] >= 10.0, d["split"], torch.full_like(d["split"], 9))}, device)
        c["command_long_t_ge_10s"] = cm
    return c


def verdict(c: dict, ade_b: float) -> dict:
    def sg(block, keys):
        return [block[k]["sign_correct_frac"] for k in keys if k in block]
    vis = sg(c["road_visible"], ("yaw+", "yaw-", "lat+", "lat-"))
    my = sg(c["road_masked"], ("yaw+", "yaw-"))
    ml = sg(c["road_masked"], ("lat+", "lat-"))
    mg = [c["road_masked"][k]["median_R"] for k in ("yaw+", "yaw-", "lat+", "lat-") if k in c["road_masked"]]
    cm = c["command"]
    crit = {
        "road_visible_sign_all4_ge_0.9": bool(vis) and min(vis) >= 0.9,
        "masked_yaw_sign_ge_0.85": bool(my) and min(my) >= 0.85,
        "masked_lat_sign_ge_0.7": bool(ml) and min(ml) >= 0.7,
        "masked_median_gain_ge_0.15": bool(mg) and float(np.median(mg)) >= 0.15,
        "command_spread_ge_2.0m": cm["spread_abs_mean_left_minus_right_m"] >= 2.0,
        "command_order_pass_ge_0.9": cm["order_pass_frac"] >= 0.9,
        "held_ade_le_B_plus_0.15": c["held_ade_xy_m"] <= ade_b + 0.15,
    }
    kill = {
        "masked_yaw_sign_lt_0.7": (not my) or min(my) < 0.7,
        "command_order_lt_0.75": cm["order_pass_frac"] < 0.75,
    }
    v = "GO" if all(crit.values()) else ("KILL" if any(kill.values()) else "NO-GO")
    return {"verdict": v, "criteria": crit, "kill": kill, "ade_B_same_frames": ade_b,
            "note": "offline held-out OpenScene mini only; the Range probe_grid / lap criteria of the spec are separate runs"}


# ------------------------------------------------------------------------------------------------------------------------ main
def save(path, head, fmt, arm, meta, symmetric=True):
    torch.save({"format": fmt, "state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "symmetric": symmetric, "arm": arm,
                "trunk": {"model": MT.TRUNK_MODEL, "revision": B1.TRUNK_REVISION, "sha256": B1.TRUNK_SHA256}, "train": meta,
                "memory": {"prior_rate_rad_s": HM.PRIOR_RATE, "prior_cap_rad": HM.PRIOR_CAP, "prior_follow": HM.PRIOR_FOLLOW,
                           "t_cap_s": HM.T_CAP, "dt_call_s": HM.DT_CALL}}, path)


def write_rc(code: int):
    (WORK / "rc").write_text(f"{code}\n")


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    max_train, max_held = int(os.environ.get("D1_MAX_TRAIN", 2500)), int(os.environ.get("D1_MAX_HELD", 1000))
    epochs, n_pert = int(os.environ.get("D1_EPOCHS", 30)), int(os.environ.get("D1_N_PERT", 2))
    shards = [int(s) for s in os.environ.get("D1_SHARDS", ",".join(str(i) for i in range(32))).split(",")]
    results: dict = {"device": device, "torch": torch.__version__, "kernel": "d1-heading-mem-gonogo",
                     "data": "OpenScene v1.1 mini (public, cc-by-nc-sa-4.0); no Range / Mars / Hellas / forest data",
                     "env": {"max_train": max_train, "max_held": max_held, "epochs": epochs, "n_pert": n_pert, "hard_cap_min": HARD_CAP_MIN,
                             "rss_limit_gb": RSS_LIMIT_GB, "tmp": str(TMP), "work": str(WORK)},
                     "memory": {"prior_rate_deg_s": math.degrees(HM.PRIOR_RATE), "prior_cap_deg": math.degrees(HM.PRIOR_CAP),
                                "prior_follow": HM.PRIOR_FOLLOW}}
    rc = 0
    (WORK / "log.txt").write_text("")
    log_mem("start")
    try:
        trunk_file = B1.download_trunk(TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors")
        logs = B1.fetch_metadata()
        samples_by_log, mem_all = {}, {}
        for k, v in logs.items():
            samples_by_log[k] = B1.build_samples(v, k)
            mem_all.update(log_memory(v))
        held_logs = sorted(k for k in logs if B1.is_held_out(k))
        del logs  # the full metadata pickles are no longer needed
        gc.collect()
        feat = B1.Featurizer(trunk_file, device)
        rng, rng_mask = np.random.default_rng(0), np.random.default_rng(1)
        cap = cache_capacity(samples_by_log, max_train, max_held, n_pert)
        cache, fid = D1Cache(cap), 0
        results["cache_capacity_rows"] = cap
        log(f"feature cache: capacity {cap} rows = {cap * TOKEN_ROW_BYTES / 1e9:.1f} GB reserved (only written rows become resident)")
        log_mem("after metadata, trunk and cache reservation")
        n_train = n_held = 0
        done: set[str] = set()
        t_feat = time.time()
        for i in shards:
            if n_train >= max_train and n_held >= max_held:
                break
            check_budget("shard loop")
            idx = B1.fetch_shard(i)
            todo = []
            for lg, ss in samples_by_log.items():
                held = B1.is_held_out(lg)
                for s in ss:
                    if s["token"] in done or s["token"] not in mem_all or not all(s["keys"][c] in idx for c in B1.CAMS):
                        continue
                    if (held and n_held >= max_held) or (not held and n_train >= max_train):
                        continue
                    s = dict(s)
                    s["mem"] = mem_all[s["token"]]
                    s["fid"] = fid
                    fid += 1
                    todo.append(s)
                    done.add(s["token"])
                    n_held += held
                    n_train += not held
            if "step0" not in results and todo:
                t = time.time()
                feat.tokens([B1.stitch_from_files({c: idx[s["keys"][c]] for c in B1.CAMS}) for s in todo[:min(64, len(todo))]])
                n = min(64, len(todo))
                results["step0"] = {"stitches": n, "s_per_stitch_two_passes": (time.time() - t) / n}
                log("step0", results["step0"])
            cache_jobs(feat, idx, build_jobs(todo, rng, n_pert), cache, rng_mask)
            shutil.rmtree(TMP / f"blobs_{i}", ignore_errors=True)
            del idx, todo
            gc.collect()
            log(f"after shard {i}: train frames {n_train}, held-out frames {n_held}, cached rows {len(cache)} "
                f"({len(cache) * TOKEN_ROW_BYTES / 1e9:.1f} GB tokens)")
            log_mem(f"after shard {i}")
            check_mem(f"after shard {i}")
        log_mem("before tensors()")
        d = cache.tensors()
        gc.collect()
        log_mem("after tensors()")
        check_mem("after tensors()")
        results["feature_minutes"] = (time.time() - t_feat) / 60
        tsel = d["t"][(d["cond"] == 0) & (d["masked"] == 0)]
        results["cache"] = {"rows": len(cache), "train_frames": n_train, "held_frames": n_held,
                            "gib_fp16": (d["a"].numel() + d["b"].numel()) * 2 / 2**30,
                            "frames_t_since_onset_ge_10s_frac": float((tsel >= 10).float().mean()) if len(tsel) else None,
                            "held_logs": held_logs}
        meta = {"data": "OpenScene v1.1 mini (OpenDriveLab/OpenScene, cc-by-nc-sa-4.0), public, no Range or Mars data", "train_frames": n_train,
                "epochs": epochs, "research_only": True, "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}
        results["arms"] = {}
        hb, histb = train_b_arm(d, epochs, device)
        log_mem("after arm B")
        save(WORK / "head_B.pt", hb, "mirror_tied-v1", "B", {**meta, "recipe": "B1 arm B equivalent"})
        mb = MT.MirrorTied(None, hb, symmetric=True).eval()
        cb = checks(mb, d, device)
        results["arms"]["B"] = {"history": histb, "checks": cb}
        (WORK / "results.json").write_text(json.dumps(results, indent=1))
        for arm, drop in (("D1", True), ("ND", False)):
            t = time.time()
            head, hist, info = train_d1_arm(arm, d, drop, epochs, device)
            save(WORK / f"head_{arm}.pt", head, "heading_mem_d1-v1", arm, {**meta, "road_cue_dropout": drop, **info})
            log_mem(f"after arm {arm}")
            m = HM.HeadingMemTied(None, head, symmetric=True).eval()
            c = checks(m, d, device)
            results["arms"][arm] = {"road_cue_dropout": drop, "history": hist, "train": info, "checks": c,
                                    "train_minutes": (time.time() - t) / 60, "verdict": verdict(c, cb["held_ade_xy_m"])}
            log(f"arm {arm} checks: {json.dumps(c)[:2500]}")
            log(f"arm {arm} VERDICT: {results['arms'][arm]['verdict']['verdict']} {json.dumps(results['arms'][arm]['verdict']['criteria'])}")
            (WORK / "results.json").write_text(json.dumps(results, indent=1))
        results["status"] = "complete"
    except MemoryGuard as e:
        rc = 4
        results["status"] = f"ABORTED: memory guard {e}"
        log(results["status"])
    except BudgetExceeded as e:
        rc = 3
        results["status"] = f"INCOMPLETE: time budget {HARD_CAP_MIN} min hit at {e}"
        log(results["status"])
    except Exception as e:  # noqa: BLE001
        rc = 1
        results["status"] = f"ERROR: {type(e).__name__}: {e}"
        results["traceback"] = traceback.format_exc()
        log(results["status"])
    results["wall_minutes"] = (time.time() - B1.T0) / 60
    results["ram_end"] = mem_gb()
    (WORK / "results.json").write_text(json.dumps(results, indent=1))
    write_rc(rc)
    log("done rc", rc, mem_gb())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
