#!/usr/bin/env python3
"""D1 v3.3 go/no-go training kernel (Idea Creator's range_iter/r6_d1_v3_3_20261217.md), arm D1v33. Kaggle T4, about 1.0 T4-h.

PUBLIC DATA ONLY: OpenScene v1.1 mini (HF OpenDriveLab/OpenScene, cc-by-nc-sa-4.0), downloaded INSIDE the kernel exactly as B1 / D1 v2
do (kaggle_b1/train_b1.py helpers). Nothing from Range, Mars, Hellas, the forest or our scenes is read. Trunk: frozen public DINOv2
ViT-S/14 (timm, pinned revision 4610ca14).
Single file kaggle_d1v33/kernel/train_d1v33_kernel.py, built by kaggle_d1v33/build_kernel.py. Launch only by GPU Bot.

Base D1 v3.2 (v3.1 memory dynamics, v3.2 training lateral = deviation from the human path, rollout loss on frozen cached tokens with
cached decoder K/V). v3.3 changes:
  1. joint step: every 4th imitation minibatch adds W * L_roll (one rollout batch of 64 = 32 mirror pairs, K = 12) to that minibatch's
     loss: one backward, one AdamW step; no rollout-only optimiser steps.
  2. W_ROLL = 0.1, from epoch 10, ramped linearly over epochs 10..14 (0.02, 0.04, 0.06, 0.08, 0.10) and 0.1 afterwards.
  3. clip_grad_norm_(head.parameters(), 1.0) on every step.
  4. train_roll = mean over the rollout batches of the epoch; |g_roll| / |g_imit| logged once per epoch.
  5. diagnostic (not a gate): held_ade, straight_cmd_mean_y4s, first_1s ADE and curve_guard with (A) replayed lat and (B) lat = 0.
  6. diagnostic (not a gate): per V-mask frame, common-mode (y+ + y-)/2 and differential (y+ - y-)/2 at 10 s for the STRAIGHT +-starts.
  step 1  feature cache as v3.1 / v3.2 (OOM-safe preallocated fp16 token store, RAM logs, RSS guard rc 4, incremental log.txt).
  step 2  training as above.
  step 3  offline checks + closed loop (V-blank, V-mask, gates 1-9) -> verdict_D1v33.json, results.json, head_D1v33.pt
          (format heading_mem_d1v31-v1, arm D1v33).
Knobs: D1V33_MAX_TRAIN (2500), D1V33_MAX_HELD (1000), D1V33_EPOCHS (30), D1V33_N_PERT (2), D1V33_SHARDS, D1V33_HARD_CAP_MIN (55 wall
minutes), D1V33_RSS_LIMIT_GB (24), D1V33_OUT, D1V33_TMP, D1V33_VMASK (20).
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
import torch.nn as nn  # noqa: E402  (decoder layer types for the cached rollout)

D1_OUT = os.environ.get("D1V33_OUT", "/kaggle/working")
D1_TMP = os.environ.get("D1V33_TMP", "/kaggle/temp" if Path("/kaggle/temp").exists() else "/tmp/d1v33_tmp")
os.environ.setdefault("B1_OUT", D1_OUT)
os.environ.setdefault("B1_TMP", D1_TMP)

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_b1"))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402  (road-cue dropout degradations only)
import heading_mem_v31_model as V3  # noqa: E402  (v3.1 model; alias V3 keeps the v3 trainer structure)
import closed_loop_d1 as CL  # noqa: E402
import train_b1 as B1  # noqa: E402

# In the single-file kernel train_b1 is executed BEFORE this module, so its WORK / TMP were fixed from the B1_* defaults
# (/tmp/b1_tmp). Point both modules at the D1 paths explicitly: B1's download helpers read the module globals.
WORK, TMP = Path(D1_OUT), Path(D1_TMP)
B1.WORK, B1.TMP = WORK, TMP
DT = B1.DT
D1_PERTURB = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, m) for m in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)]
HINGE_MARGIN, W_PAIR, W_HINGE = 1.5, 1.0, 1.0
DROPOUT_P = 0.5
MEM_ONLY_FRAC = 0.30               # V2: memory-only rows = 30 % of the final training rows
FLATTEN_FRAC = 1.0 / 3.0           # v3.1: 1/3 of the memory-only rows use the full_flatten view
RELABEL_P = 0.25                   # V4: long-command relabel
RELABEL_Y4_MAX = 1.0               # m
ONSET_S = 6.0                      # s, onset window of the command losses
RELABEL_T = (6.0, 150.0)
CONSIST_MARGIN = 0.5               # m
W_CONSIST = 1.0
B_HELDOUT_ADE_REFERENCE = 1.0749127864837646  # B1 arm B, kaggle run hiddenslave/b1-mirror-tied-gonogo v1 (results.json); B not retrained
HARD_CAP_MIN = float(os.environ.get("D1V33_HARD_CAP_MIN", 55))  # v3.3 spec: abort at 55 min wall (protects the 1.25 h quota)
RSS_LIMIT_GB = float(os.environ.get("D1V33_RSS_LIMIT_GB", 24))
N_VMASK = int(os.environ.get("D1V33_VMASK", 20))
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
    mem, out = V3.HeadingMemoryV31(), {}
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
        self.vmask: list[np.ndarray] = []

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
        d["raw_p"] = V3.perturb_raw(d["raw"], d["dyaw"], d["dlat"])
        return d


def rows_per_frame(held: bool, near_straight: bool, n_pert: int) -> int:
    """Cached rows one frame produces (build_jobs + the degraded twins of cache_jobs)."""
    if held:
        return 2 * (1 + (len(D1_PERTURB) if near_straight else 0))
    return 2 * (1 + n_pert)


def cache_capacity(samples_by_log: dict, max_train: int, max_held: int, n_pert: int) -> int:
    """Upper bound on cached rows, from the metadata alone (before any image is read)."""
    held_ns = sum(1 for lg, ss in samples_by_log.items() if B1.is_held_out(lg) for s in ss if B1.near_straight(s))
    n_held_logs = sum(len(ss) for lg, ss in samples_by_log.items() if B1.is_held_out(lg))
    n_train_all = sum(len(ss) for lg, ss in samples_by_log.items() if not B1.is_held_out(lg))
    held_rows = 2 * min(max_held, n_held_logs) + 2 * len(D1_PERTURB) * min(max_held, held_ns)
    return min(max_train, n_train_all) * (rows_per_frame(False, False, n_pert) + 1) + held_rows  # +1: v3.1 full_flatten row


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
            # v2 also cached B1's S1 rows (cond 2) for arm B; arm B is not retrained in v3, so they are not cached
    return jobs


def full_flatten(stitch: np.ndarray) -> np.ndarray:
    """v3.1 'full_flatten': the WHOLE stitch set to its mean colour (synthetic, from public frames, no road cue)."""
    img = np.array(stitch, copy=True)
    img[:] = np.asarray(stitch).reshape(-1, 3).mean(0).astype(np.uint8)
    return img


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
        # v3.1: full_flatten tokens of every TRAIN original (unperturbed) frame; masked = 2 marks these rows
        fi = [n for n, j in enumerate(chunk) if j[1] == 0 and j[4] == 0]
        af = bf = None
        if fi:
            af, bf = feat.tokens([full_flatten(st[n]) for n in fi])
        fpos = {n: k for k, n in enumerate(fi)}
        for n, (s, split, dy, dl, cond) in enumerate(chunk):
            variants = [(0, (a[n], b[n]))] + ([(1, (am[mpos[n]], bm[mpos[n]]))] if n in mpos else [])
            if n in fpos:
                variants.append((2, (af[fpos[n]], bf[fpos[n]])))
            for masked, (aa, bb) in variants:
                cache.add(aa, bb, s, split, dy, dl, masked, cond, s["mem"])
            if split == 1 and cond == 0 and len(cache.stitches) < 100:
                cache.stitches.append(st[n])
            if split == 1 and cond == 0 and len(cache.vmask) < N_VMASK and B1.near_straight(s):
                cache.vmask.append(np.array(st[n], copy=True))
        del a, b, am, bm, st
        if (k // bs) % 50 == 0:
            check_mem(f"feature cache row {len(cache)}")


# -------------------------------------------------------------------------------------------------------------------- training
def labels(d, ids):
    return B1.perturbed_label(d["y"][ids], d["dyaw"][ids], d["dlat"][ids])


def build_training_rows(d, rng_seed: int = 123) -> dict:
    """Training rows of D1v33 (CPU tensors of indices into the cache d).
    base: train rows with cond != 2; 50 % of FRAMES use their degraded twin (as v2).
    memory-only: MEM_ONLY_FRAC of the final rows: the degraded twin of an ORIGINAL row (unperturbed view, ground degraded) with the
    memory perturbed by one D1 perturbation (dyaw +-5/10 deg, dlat +-1/2/4 m); label = the recovery target of that (dyaw, dlat).
    Returns dict of per-row tensors: src (cache row of the view), dyaw, dlat, mem_only, pair (row position of the pair partner)."""
    train = (d["split"] == 0) & (d["cond"] != 2)
    clean_ids = torch.nonzero(train & (d["masked"] == 0)).flatten()
    g = torch.Generator().manual_seed(rng_seed)
    n_frames = int(d["frame"].max()) + 1
    frame_masked = torch.rand(n_frames, generator=g) < DROPOUT_P
    pick_masked = frame_masked[d["frame"][clean_ids]]
    twin = {}
    for i in torch.nonzero(train & (d["masked"] == 1)).flatten().tolist():
        twin[(int(d["frame"][i]), float(d["dyaw"][i]), float(d["dlat"][i]), int(d["cond"][i]))] = i
    ids = torch.tensor([twin[(int(d["frame"][c]), float(d["dyaw"][c]), float(d["dlat"][c]), int(d["cond"][c]))] if m else int(c)
                        for c, m in zip(clean_ids.tolist(), pick_masked.tolist())], dtype=torch.long)
    n_base = len(ids)
    n_mem = int(round(MEM_ONLY_FRAC / (1 - MEM_ONLY_FRAC) * n_base))
    orig_masked = torch.nonzero((d["split"] == 0) & (d["cond"] == 0) & (d["masked"] == 1)).flatten()
    gm = torch.Generator().manual_seed(rng_seed + 1)
    pick = orig_masked[torch.randint(len(orig_masked), (n_mem,), generator=gm)] if len(orig_masked) else orig_masked
    pert = torch.randint(len(D1_PERTURB), (len(pick),), generator=gm)
    src = torch.cat([ids, pick])
    dyaw = torch.cat([d["dyaw"][ids], torch.tensor([D1_PERTURB[int(k)][0] for k in pert], dtype=d["dyaw"].dtype)])
    dlat = torch.cat([d["dlat"][ids], torch.tensor([D1_PERTURB[int(k)][1] for k in pert], dtype=d["dlat"].dtype)])
    mem_only = torch.cat([torch.zeros(n_base, dtype=torch.bool), torch.ones(len(pick), dtype=torch.bool)])
    # pair partner: base perturbed rows (cond 1) -> the original row of the same frame with the same mask state;
    # memory-only rows -> the degraded original row they were built from (same view, onset memory)
    pos_of = {}
    for n, r in enumerate(ids.tolist()):
        if int(d["cond"][r]) == 0:
            pos_of[int(d["frame"][r])] = n
    masked_orig_pos = {int(d["frame"][r]): n for n, r in enumerate(orig_masked.tolist())}
    pair = []
    for n in range(n_base):
        r = int(ids[n])
        o = pos_of.get(int(d["frame"][r]))
        pair.append(o if (int(d["cond"][r]) == 1 and o is not None) else n)
    for k in range(len(pick)):
        # partner: same view with onset memory. Use the degraded original; it is evaluated directly (not necessarily a base row).
        pair.append(-1 - int(pick[k]))  # negative: -(cache row) - 1 marks "cache row directly"
    # v3.1: 1/3 of the memory-only rows see the full_flatten view (masked 2) of the same frame instead of the ground-degraded twin;
    # their pair partner is the same full_flatten view with the onset memory.
    flat_of = {int(d["frame"][i]): i for i in torch.nonzero((d["split"] == 0) & (d["cond"] == 0) & (d["masked"] == 2)).flatten().tolist()}
    n_flat = int(round(FLATTEN_FRAC * len(pick)))
    gf = torch.Generator().manual_seed(rng_seed + 2)
    flat_rows = torch.randperm(len(pick), generator=gf)[:n_flat] if flat_of else torch.zeros(0, dtype=torch.long)
    src, pair = src.clone(), list(pair)
    flattened = torch.zeros(len(src), dtype=torch.bool)
    for k in flat_rows.tolist():
        fr = flat_of.get(int(d["frame"][int(pick[k])]))
        if fr is None:
            continue
        src[n_base + k] = fr
        pair[n_base + k] = -1 - fr
        flattened[n_base + k] = True
    return {"src": src, "dyaw": dyaw, "dlat": dlat, "mem_only": mem_only, "pair": torch.tensor(pair, dtype=torch.long),
            "n_base": n_base, "n_mem": len(pick), "degraded_base": int(pick_masked.sum()),
            "flattened_mem_only": int(flattened.sum()), "flattened": flattened}


def train_v3(d, epochs: int, device: str, seed: int = 0):
    torch.manual_seed(seed)
    head = V3.HMHeadV3().to(device)
    model = V3.HeadingMemV31Tied(None, head, symmetric=True)
    R = build_training_rows(d)
    src = R["src"]
    n = len(src)
    a, b = gather_to(d["a"], src, device), gather_to(d["b"], src, device)
    check_mem("arm D1v33 tensors on device")
    raw = V3.perturb_raw(d["raw"][src], R["dyaw"], R["dlat"]).to(device)
    raw = training_lateral_v32(raw, R["dlat"].to(device))  # v3.2: lat = 0 unperturbed, lat = dlat perturbed / memory-only
    t, spd = d["t"][src].to(device), d["speed"][src].to(device)
    y = B1.perturbed_label(d["y"][src], R["dyaw"], R["dlat"]).to(device)
    u = d["u"][src].to(device)
    logged = u[:, :4].clone()
    cond = d["cond"][src]
    # onset-intent hinge rows: logged LEFT / RIGHT and t < 6 s
    onset_rows = ((logged[:, 0] == 1) | (logged[:, 2] == 1)) & (t < ONSET_S)
    # long-command relabel: 25 % of STRAIGHT rows with |expert y4| < 1 m -> forced L or R (50/50), t ~ U(6, 150); label unchanged
    gr = torch.Generator().manual_seed(11)
    cand = (logged[:, 1].cpu() == 1) & (d["y"][src][:, 7, 1].abs() < RELABEL_Y4_MAX) & ~R["mem_only"]
    relabel = cand & (torch.rand(n, generator=gr) < RELABEL_P)
    side = torch.rand(n, generator=gr) < 0.5
    u_cmd = logged.clone()
    idx_rel = torch.nonzero(relabel).flatten()
    u_cmd[idx_rel] = 0
    u_cmd[idx_rel, torch.where(side[idx_rel], 0, 2)] = 1
    t = t.clone()
    t[idx_rel.to(device)] = (RELABEL_T[0] + (RELABEL_T[1] - RELABEL_T[0]) * torch.rand(len(idx_rel), generator=gr)).to(device)
    u = u.clone()
    u[:, :4] = u_cmd
    consist_rows = t >= ONSET_S
    # pair partners
    pair = R["pair"]
    partner_rows = torch.nonzero(pair != torch.arange(n)).flatten()
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, math.ceil(n / bs)))
    hist = []
    onehot = torch.eye(4, device=device)

    def fwd_partner(p_idx):
        """plans of pair partners: non-negative = training row position; negative = cache row directly (onset memory)."""
        out = torch.empty(len(p_idx), 8, 3, device=device)
        pos = p_idx >= 0
        if pos.any():
            j = p_idx[pos]
            out[pos] = model.combine(a[j], b[j], u[j], raw[j], t[j], spd[j])
        if (~pos).any():
            c = (-p_idx[~pos] - 1).cpu()
            out[~pos] = model.combine(d["a"][c].to(device), d["b"][c].to(device), d["u"][c].to(device), d["raw"][c].to(device),
                                      d["t"][c].to(device), d["speed"][c].to(device))
        return out

    def partner_label(p_idx):
        out = torch.empty(len(p_idx), 8, 3)
        pos = p_idx >= 0
        out[pos] = y[p_idx[pos]].cpu()
        if (~pos).any():
            c = (-p_idx[~pos] - 1).cpu()
            out[~pos] = d["y"][c]
        return out.to(device)

    is_pair = torch.zeros(n, dtype=torch.bool)
    is_pair[partner_rows] = True
    g_roll = torch.Generator().manual_seed(seed + 32)
    sampler = RolloutSampler(d, R, device, g_roll)
    steps = {"joint": 0, "imit_only": 0, "rollout_only": 0}
    for ep in range(epochs):
        check_budget(f"arm D1v33 epoch {ep}")
        head.train()
        perm = torch.randperm(n, device=device)
        tot = {"loss": 0.0, "imit": 0.0, "pair": 0.0, "hinge": 0.0, "consist": 0.0}
        mb, roll_vals, n_roll_batches = 0, [], 0
        grad_ratio, ratio_done = None, False
        for k in range(0, n, bs):
            j = perm[k:k + bs]
            p = model.combine(a[j], b[j], u[j], raw[j], t[j], spd[j])
            l_imit = B1.loss_fn(p, y[j])
            jp = j[is_pair[j.cpu()].to(device)]
            if len(jp):
                pidx = pair[jp.cpu()].to(device)
                p_o = fwd_partner(pidx)
                l_pair = HM.pairwise_gain_loss(p[is_pair[j.cpu()].to(device)], p_o, y[jp], partner_label(pidx))
            else:
                l_pair = torch.zeros((), device=device)
            # command-order hinge only on logged L/R rows with t < 6 s, under the LOGGED command's memory (v3 token ignores command)
            jo = j[onset_rows[j.cpu()].to(device)]
            if len(jo):
                ys = []
                for c in (0, 1, 2):
                    uc = u[jo].clone()
                    uc[:, :4] = onehot[c]
                    ys.append(model.combine(a[jo], b[jo], uc, raw[jo], t[jo], spd[jo])[:, 7, 1])
                l_hinge = HM.command_order_hinge(*ys, HINGE_MARGIN)
            else:
                l_hinge = torch.zeros((), device=device)
            # consistency hinge on rows with t >= 6 s (incl. relabelled rows): |y4(L or R) - y4(S)| <= 0.5 m
            jc = j[consist_rows[j.cpu()].to(device)]
            if len(jc):
                yy = {}
                for c in (0, 1, 2):
                    uc = u[jc].clone()
                    uc[:, :4] = onehot[c]
                    yy[c] = model.combine(a[jc], b[jc], uc, raw[jc], t[jc], spd[jc])[:, 7, 1]
                l_cons = 0.5 * (V3.consistency_hinge(yy[0], yy[1], CONSIST_MARGIN) + V3.consistency_hinge(yy[2], yy[1], CONSIST_MARGIN))
            else:
                l_cons = torch.zeros((), device=device)
            loss = l_imit + W_PAIR * l_pair + W_HINGE * l_hinge + W_CONSIST * l_cons
            opt.zero_grad()
            # v3.3 joint step: every 4th imitation minibatch adds w * L_roll, one backward, one AdamW step
            w_roll = roll_weight(ep + 1)
            l_roll = None
            if w_roll > 0 and (mb + 1) % ROLL_EVERY == 0:
                rb_in = sampler.batch()
                if rb_in is not None:
                    l_roll = rollout_loss(model, *rb_in)
                    if not ratio_done:
                        g_i = _grad_norm_of(loss, head)
                        g_r = _grad_norm_of(w_roll * l_roll, head)
                        grad_ratio = g_r / g_i if g_i > 0 else float("nan")
                        ratio_done = True
                    loss = loss + w_roll * l_roll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            mb += 1
            if l_roll is not None:
                roll_vals.append(float(l_roll.detach()))
                n_roll_batches += 1
                steps["joint"] += 1
            else:
                steps["imit_only"] += 1
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("hinge", l_hinge), ("consist", l_cons)):
                tot[nm] += float(v.detach()) * len(j)
        head.eval()
        h = {"epoch": ep + 1, **{f"train_{nm}": v / n for nm, v in tot.items()}, "roll_weight": roll_weight(ep + 1)}
        if roll_vals:  # train_roll = mean over the rollout batches (not divided by the number of training rows)
            h["train_roll"] = float(np.mean(roll_vals))
            h["roll_batches"] = len(roll_vals)
        if grad_ratio is not None:
            h["grad_ratio_roll_over_imit"] = grad_ratio
        hist.append(h)
        if ep % 5 == 4 or ep == epochs - 1 or roll_vals:
            log(f"arm D1v33 epoch {ep + 1}/{epochs}: " + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
                + (f" roll {h['train_roll']:.4f} (w {h['roll_weight']:.3f}, {len(roll_vals)} batches)" if roll_vals else "")
                + (f" |g_roll|/|g_imit| {grad_ratio:.3f}" if grad_ratio is not None else "") + f" ({n} rows)")
    info = {"train_rows": int(n), "base_rows": int(R["n_base"]), "memory_only_rows": int(R["n_mem"]),
            "memory_only_frac": float(R["n_mem"] / max(n, 1)), "degraded_base_rows": R["degraded_base"],
            "onset_hinge_rows": int(onset_rows.sum()), "relabelled_rows": int(relabel.sum()),
            "consistency_rows_t_ge_6s": int(consist_rows.sum()), "flattened_memory_only_rows": R["flattened_mem_only"],
            "flattened_frac_of_memory_only": R["flattened_mem_only"] / max(int(R["n_mem"]), 1)}
    info["optimiser_steps"] = dict(steps)
    log(f"arm D1v33 rows: {info}")
    return head, hist, info


def _grad_norm_of(loss: torch.Tensor, head) -> float:
    ps = [p for p in head.parameters() if p.requires_grad]
    gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
    return math.sqrt(sum(float((g.detach() ** 2).sum()) for g in gs if g is not None))




# ------------------------------------------------------------------------------------------------ D1 v3.2 additions
W_ROLL = 0.1              # v3.3: weight of the closed-loop rollout loss (v3.2: 0.5)
ROLL_START_EPOCH = 10     # 1-based: rollout loss from epoch 10
ROLL_RAMP_END_EPOCH = 14  # linear ramp over epochs 10..14
ROLL_EVERY = 4            # joint rollout on every 4th imitation minibatch
ROLL_K = 12               # replans = 6 s
ROLL_BS = 64              # v3.3: rollout batch 64 = 32 mirror pairs (v3.2: 128)
GRAD_CLIP = 1.0
ROLL_Y_SCALE = 1.0        # m
ROLL_PSI_SCALE = math.radians(5.0)
ROLL_RATE_SCALE = math.radians(2.5)
ROLL_DYAW = math.radians(20.0)
ROLL_DLAT = 4.0
ROLL_V = (2.5, 7.0)
ROLL_T0 = (0.0, 30.0)
ROLL_P_STRAIGHT = 0.6     # command S 60 %, L 20 %, R 20 %
KAPPA_MAX = 0.3


def training_lateral_v32(raw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """v3.2 training memory: the lateral entry is the deviation from the human path: lat = 0 on unperturbed rows and lat = dlat on
    perturbed and memory-only rows (dlat = 0 on unperturbed rows, so lat <- dlat everywhere). dpsi, ref, ref_lat unchanged."""
    return torch.stack([raw[..., 0], raw[..., 1], dlat.to(raw.dtype), raw[..., 3], raw[..., 4]], -1)


def _cross_attn_kv(mha: nn.MultiheadAttention, mem: torch.Tensor):
    d = mha.embed_dim
    w, b = mha.in_proj_weight, mha.in_proj_bias
    k = torch.nn.functional.linear(mem, w[d:2 * d], None if b is None else b[d:2 * d])
    v = torch.nn.functional.linear(mem, w[2 * d:], None if b is None else b[2 * d:])
    return k, v


def _attend(mha: nn.MultiheadAttention, q_in: torch.Tensor, k: torch.Tensor, v: torch.Tensor, training: bool,
            kv_projected: bool = True) -> torch.Tensor:
    """Multi-head attention of queries q_in against keys/values k, v: (B, S, d). kv_projected: k, v already projected
    (cached cross-attention); otherwise k, v are projected here (self-attention)."""
    d, h = mha.embed_dim, mha.num_heads
    w, b = mha.in_proj_weight, mha.in_proj_bias
    q = torch.nn.functional.linear(q_in, w[:d], None if b is None else b[:d])
    if not kv_projected:
        k = torch.nn.functional.linear(k, w[d:2 * d], None if b is None else b[d:2 * d])
        v = torch.nn.functional.linear(v, w[2 * d:], None if b is None else b[2 * d:])
    B, T, _ = q.shape
    S = k.shape[1]
    q = q.view(B, T, h, d // h).transpose(1, 2)
    k = k.view(B, S, h, d // h).transpose(1, 2)
    v = v.view(B, S, h, d // h).transpose(1, 2)
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=mha.dropout if training else 0.0)
    o = o.transpose(1, 2).reshape(B, T, d)
    return mha.out_proj(o)


def cached_decoder(dec: nn.TransformerDecoder, tgt: torch.Tensor, mem: torch.Tensor, training: bool, cache=None):
    """Decoder with the cross-attention keys/values (which depend only on the fixed status + image memory) computed once.
    Returns (output, cache). Same maths as dec(tgt, mem) in eval mode."""
    if cache is None:
        cache = [_cross_attn_kv(l.multihead_attn, mem) for l in dec.layers]
    x = tgt
    for layer, (k, v) in zip(dec.layers, cache):
        assert layer.norm_first
        q = layer.norm1(x)
        x = x + layer.dropout1(_attend(layer.self_attn, q, q, q, training, kv_projected=False))
        x = x + layer.dropout2(_attend(layer.multihead_attn, layer.norm2(x), k, v, training))
        x = x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x))))))
    if dec.norm is not None:
        x = dec.norm(x)
    return x, cache


def head_cached(head, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor, training: bool, cache=None):
    mem = torch.cat([head.stat(u)[:, None], head.proj(tok) + head.pos], 1)
    h, cache = cached_decoder(head.dec, head.queries(m), mem, training, cache)
    return torch.cumsum(head.out(h), 1), cache


def combine_cached(model, a, b, u, raw, t, speed, training: bool, cache=None):
    """Tied combine with cached decoder K/V for both mirror branches. cache None -> compute it."""
    m = V3.memory_token(raw, t, speed)
    um = MT.mirror_status(u)
    mm = V3.memory_token(V3.mirror_raw(raw), t, speed)
    if cache is None:
        pa, ca = head_cached(model.head, a.float(), u, m, training)
        pb, cb = head_cached(model.head, b.float(), um, mm, training)
        cache = (ca, cb)
    else:
        pa, _ = head_cached(model.head, a.float(), u, m, training, cache[0])
        pb, _ = head_cached(model.head, b.float(), um, mm, training, cache[1])
    return 0.5 * (pa + MT.mirror_plan(pb)), cache


def mem_step_v31(st, yaw_rate, v, s, dt: float = 0.5):
    """Deployed v3.1 memory update (HeadingMemoryV31.update after onset), differentiable; clamps pass subgradients."""
    dpsi, ref, lat, ref_lat, t = st
    tb = t
    dpsi = dpsi + yaw_rate * dt
    t = t + dt
    on = (tb < V3.T_ON - 1e-9).to(dpsi.dtype)
    pulse = s * V3.REF_RATE * dt * on
    ref = ref + (dt / V3.TAU) * (dpsi - ref) + pulse
    ref = dpsi + torch.clamp(ref - dpsi, -V3.REF_CLAMP, V3.REF_CLAMP)
    lat = torch.clamp(lat + v * dt * torch.sin(dpsi - ref_lat), -V3.LAT_CLIP, V3.LAT_CLIP)
    ref_lat = ref_lat + pulse
    return (dpsi, ref, lat, ref_lat, t)


def sample_rollout_batch(B: int, g: torch.Generator, device) -> dict:
    """Mirror-balanced starts / commands: the second half of the batch is the mirror of the first half."""
    H = B // 2
    dyaw = (torch.rand(H, generator=g) * 2 - 1) * ROLL_DYAW
    dlat = (torch.rand(H, generator=g) * 2 - 1) * ROLL_DLAT
    v = ROLL_V[0] + (ROLL_V[1] - ROLL_V[0]) * torch.rand(H, generator=g)
    t0 = ROLL_T0[0] + (ROLL_T0[1] - ROLL_T0[0]) * torch.rand(H, generator=g)
    r = torch.rand(H, generator=g)
    s = torch.where(r < ROLL_P_STRAIGHT, 0.0, torch.where(r < ROLL_P_STRAIGHT + (1 - ROLL_P_STRAIGHT) / 2, 1.0, -1.0))
    flip = torch.rand(H, generator=g) < 0.5  # which half of each pair sees the view unmirrored
    out = {"dyaw": torch.cat([dyaw, -dyaw]), "dlat": torch.cat([dlat, -dlat]), "v": torch.cat([v, v]),
           "t0": torch.cat([t0, t0]), "s": torch.cat([s, -s]), "mirror_view": torch.cat([flip, ~flip])}
    return {k: x.to(device) for k, x in out.items()}


def rollout_loss(model, a: torch.Tensor, b: torch.Tensor, rb: dict, K: int = ROLL_K, training: bool = True,
                 use_cache: bool = True) -> torch.Tensor:
    """Differentiable closed-loop unroll on frozen cached tokens a, b (B, 324, 384) of memory-only views.
    head -> differentiable pure pursuit -> 5 unicycle substeps of 0.1 s -> v3.1 memory update -> head."""
    B = a.shape[0]
    dev = a.device
    dyaw, dlat, v, t0, s = rb["dyaw"], rb["dlat"], rb["v"], rb["t0"], rb["s"]
    mv = rb["mirror_view"]
    # mirrored views: swap a and b (b is the trunk of the flipped stitch)
    av = torch.where(mv[:, None, None], b, a)
    bv = torch.where(mv[:, None, None], a, b)
    z = torch.zeros(B, device=dev)
    st = (dyaw.clone(), z.clone(), dlat.clone(), z.clone(), t0.clone())  # onset memory = the perturbation
    x, y, psi = z.clone(), dlat.clone(), dyaw.clone()
    u = torch.zeros(B, 8, device=dev)
    u[:, 0] = (s > 0).to(u.dtype)
    u[:, 1] = (s == 0).to(u.dtype)
    u[:, 2] = (s < 0).to(u.dtype)
    u[:, 4] = v
    psi_hist = []
    total = 0.0
    cache = None
    ar = torch.arange(B, device=dev)
    for k in range(K):
        if k > 0:
            st = mem_step_v31(st, (psi - psi_prev) / 0.5, v, s)
        psi_prev = psi
        raw = torch.stack([st[0], st[1], st[2], st[3], z], -1)
        if use_cache:
            p, cache = combine_cached(model, av, bv, u, raw, st[4], v, training, cache)
        else:
            p = model.combine(av, bv, u, raw, st[4], v)
        L = torch.clamp(v * 1.0, min=4.0)
        ti = (L / v / 0.5).clamp(1.0, 8.0) - 1.0  # fractional pose index of the lookahead point
        i0 = ti.floor().long().clamp(0, 6)
        w = (ti - i0.float())[:, None]
        tgt = p[ar, i0, :2] * (1 - w) + p[ar, i0 + 1, :2] * w
        kap = torch.clamp(2 * tgt[:, 1] / (tgt.pow(2).sum(-1) + 1e-6), -KAPPA_MAX, KAPPA_MAX)
        for _ in range(5):
            psi = psi + kap * v * 0.1
            x = x + v * torch.cos(psi) * 0.1
            y = y + v * torch.sin(psi) * 0.1
        # relative to the intended line: the anchored ref_lat heading (0 for S, the onset pulse for L/R)
        rl = st[3]
        y_rel = -x * torch.sin(rl) + y * torch.cos(rl)
        psi_rel = psi - rl
        wk = (k + 1) / K
        total = total + wk * ((y_rel / ROLL_Y_SCALE) ** 2 + (psi_rel / ROLL_PSI_SCALE) ** 2).mean()
        psi_hist.append(psi_rel)
    rate = torch.stack(psi_hist, 0).diff(dim=0)
    return total / K + (rate / ROLL_RATE_SCALE).pow(2).mean()


def roll_weight(epoch_1based: int) -> float:
    """0 before epoch 10; linear ramp 0.02, 0.04, ..., 0.10 over epochs 10..14; W_ROLL afterwards."""
    if epoch_1based < ROLL_START_EPOCH:
        return 0.0
    if epoch_1based >= ROLL_RAMP_END_EPOCH:
        return W_ROLL
    n_ramp = ROLL_RAMP_END_EPOCH - ROLL_START_EPOCH + 1
    return W_ROLL * (epoch_1based - ROLL_START_EPOCH + 1) / n_ramp


def _grad_norm(head) -> float:
    return math.sqrt(sum(float((p.grad.detach() ** 2).sum()) for p in head.parameters() if p.grad is not None))


class RolloutSampler:
    """Draws rollout batches of ROLL_BS memory-only rows (degraded or flattened views), reshuffling when exhausted."""

    def __init__(self, d, R, device, g):
        self.d, self.device, self.g = d, device, g
        self.src = R["src"][torch.nonzero(R["mem_only"]).flatten()]
        self.order, self.pos = torch.randperm(len(self.src), generator=g), 0

    def batch(self):
        if len(self.src) < 2:
            return None
        idx = []
        while len(idx) < ROLL_BS:
            if self.pos >= len(self.order):
                self.order, self.pos = torch.randperm(len(self.src), generator=self.g), 0
            take = min(ROLL_BS - len(idx), len(self.order) - self.pos)
            idx += self.order[self.pos:self.pos + take].tolist()
            self.pos += take
        rows = self.src[torch.tensor(idx)]
        B = len(rows) - len(rows) % 2
        rows = rows[:B]
        return (self.d["a"][rows].to(self.device), self.d["b"][rows].to(self.device),
                sample_rollout_batch(B, self.g, self.device))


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
        if isinstance(model, V3.HeadingMemV31Tied):
            raw = d["raw_p"][j].to(device)
            if flip:
                raw = V3.mirror_raw(raw)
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


def command_metrics(model, d, device, masked: int = 0, t_max: float | None = None) -> dict:
    held0 = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == masked)).flatten()
    if t_max is not None:  # onset window (v3 gate 7: command spread in the onset window)
        held0 = held0[d["t"][held0] < t_max]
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
    if len(lng) and isinstance(model, V3.HeadingMemV31Tied):  # constant-command stretches: does the plan still follow LEFT > RIGHT?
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
CURVE_DEG = 10.0          # gate 8: held-out STRAIGHT frames with |human heading change over 4 s| >= 10 deg
CURVE_ADE_TOL = 0.15      # m
CURVE_H4_TOL_DEG = 3.0    # deg


def curve_guard_from_preds(p_mem: torch.Tensor, p_onset: torch.Tensor, y: torch.Tensor) -> dict:
    """Gate 8 logic on predictions (n, 8, 3): pass iff ADE(memory) <= ADE(onset) + 0.15 m AND
    median |h4 error|(memory) <= median |h4 error|(onset) + 3 deg. No curve frames -> not passed (cannot verify)."""
    n = int(len(y))
    if n == 0:
        return {"n": 0, "pass": False, "note": "no held-out STRAIGHT curve frames"}
    ade_m = float((p_mem[..., :2] - y[..., :2]).norm(dim=-1).mean())
    ade_0 = float((p_onset[..., :2] - y[..., :2]).norm(dim=-1).mean())
    def h4(p):
        e = p[:, 7, 2] - y[:, 7, 2]
        e = torch.atan2(torch.sin(e), torch.cos(e))
        return float(torch.rad2deg(e.abs()).median())
    h_m, h_0 = h4(p_mem), h4(p_onset)
    return {"n": n, "ade_memory_m": ade_m, "ade_onset_m": ade_0, "median_abs_h4_err_memory_deg": h_m,
            "median_abs_h4_err_onset_deg": h_0, "ade_tol_m": CURVE_ADE_TOL, "h4_tol_deg": CURVE_H4_TOL_DEG,
            "ade_ok": ade_m <= ade_0 + CURVE_ADE_TOL, "h4_ok": h_m <= h_0 + CURVE_H4_TOL_DEG,
            "pass": bool(ade_m <= ade_0 + CURVE_ADE_TOL and h_m <= h_0 + CURVE_H4_TOL_DEG)}


@torch.no_grad()
def curve_guard(model, d, device) -> dict:
    """Held-out, unperturbed, undegraded frames with logged STRAIGHT and |human heading change over 4 s| >= 10 deg.
    memory = the v3.1 memory replayed from the logs (the cached raw state); onset = zero memory at t = 0."""
    rows = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0) & (d["u"][:, 1] == 1)
                         & (d["y"][:, 7, 2].abs() >= math.radians(CURVE_DEG))).flatten()
    if len(rows) == 0:
        return curve_guard_from_preds(torch.zeros(0, 8, 3), torch.zeros(0, 8, 3), torch.zeros(0, 8, 3))
    p_mem = predict(model, d, rows, device)
    outs = []
    for k in range(0, len(rows), 256):
        j = rows[k:k + 256]
        outs.append(model.combine(d["a"][j].to(device), d["b"][j].to(device), d["u"][j].to(device),
                                  torch.zeros(len(j), 5, device=device), torch.zeros(len(j), device=device),
                                  d["speed"][j].to(device)).cpu())
    return curve_guard_from_preds(p_mem, torch.cat(outs), d["y"][rows])


def apply_curve_guard(gates: dict, guard: dict) -> dict:
    """Add 8_curve_nonregression to the unchanged v3 gates: a GO also needs the guard; otherwise the v3 verdict stands."""
    g = json.loads(json.dumps(gates))
    g["criteria"]["8_curve_nonregression"] = bool(guard.get("pass"))
    if g["verdict"] == "GO" and not guard.get("pass"):
        g["verdict"] = "NO-GO"
    g["curve_guard"] = guard
    return g


def lat_zero(d: dict) -> dict:
    """Copy of d whose evaluated memory raw_p has the lateral entry set to 0 (dpsi, ref, ref_lat, t unchanged)."""
    rp = d["raw_p"].clone()
    rp[:, 2] = 0.0
    return {**d, "raw_p": rp}


@torch.no_grad()
def lat_diagnostics(model, d, device) -> dict:
    """Gates 7 & 8 metrics twice: (A) replayed raw_p (as the gates use), (B) lat = 0. Diagnostic only."""
    def one(dd):
        c = checks(model, dd, device)
        return {"held_ade_xy_m": c["held_ade_xy_m"], "straight_cmd_mean_y4s": c.get("straight_cmd_mean_y4s"),
                "first_1s_ade_m": c.get("held_ade_xy_m_first_1s_after_command_change"), "curve_guard": curve_guard(model, dd, device)}
    A, B = one(d), one(lat_zero(d))
    gap = {}
    for k in ("held_ade_xy_m", "straight_cmd_mean_y4s", "first_1s_ade_m"):
        if A[k] is not None and B[k] is not None:
            gap[k] = A[k] - B[k]
    if A["curve_guard"].get("n"):
        gap["curve_ade_memory_m"] = A["curve_guard"]["ade_memory_m"] - B["curve_guard"]["ade_memory_m"]
    kill_signal = (abs(gap.get("held_ade_xy_m", 0.0)) > 0.2) or (
        bool(A["curve_guard"].get("n")) and A["curve_guard"]["ade_memory_m"] - A["curve_guard"]["ade_onset_m"] > 0.15)
    return {"A_replayed_lat": A, "B_lat_zero": B, "A_minus_B": gap, "kill_signal_lat_semantics": bool(kill_signal),
            "note": "diagnostic only; gates 7/8 use (A)"}


def vmask_settling_diagnostic(cl: dict) -> dict:
    """Per V-mask frame: STRAIGHT +-start pairs at 10 s: common-mode (y+ + y-)/2 (frame offset) and differential (y+ - y-)/2."""
    out = []
    for i, w in enumerate(cl.get("mask", [])):
        rec = {(r["dyaw_deg"], r["dlat_m"]): r["lat_10s_m"] for r in w["straight_recovery"]}
        fr = {"frame": i, "pairs": {}}
        for (dy, dl), yp in rec.items():
            if (dy > 0 or dl > 0) and (-dy, -dl) in rec:
                ym = rec[(-dy, -dl)]
                key = f"dyaw{dy:+g}deg" if dy else f"dlat{dl:+g}m"
                fr["pairs"][key] = {"y_plus_10s_m": yp, "y_minus_10s_m": ym, "common_mode_m": (yp + ym) / 2,
                                    "differential_m": (yp - ym) / 2}
        out.append(fr)
    summ = {}
    for fr in out:
        for k, v in fr["pairs"].items():
            summ.setdefault(k, {"common_mode_m": [], "differential_m": []})
            summ[k]["common_mode_m"].append(v["common_mode_m"])
            summ[k]["differential_m"].append(v["differential_m"])
    summ = {k: {m: float(np.median(v[m])) for m in v} for k, v in summ.items()}
    return {"per_frame": out, "median_over_frames": summ, "note": "diagnostic only; gate 2 unchanged"}


def save(path, head, fmt, arm, meta, symmetric=True):
    torch.save({"format": fmt, "state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "symmetric": symmetric, "arm": arm,
                "trunk": {"model": MT.TRUNK_MODEL, "revision": B1.TRUNK_REVISION, "sha256": B1.TRUNK_SHA256}, "train": meta,
                "memory": V3.memory_params()}, path)


def write_rc(code: int):
    (WORK / "rc").write_text(f"{code}\n")


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    max_train, max_held = int(os.environ.get("D1V33_MAX_TRAIN", 2500)), int(os.environ.get("D1V33_MAX_HELD", 1000))
    epochs, n_pert = int(os.environ.get("D1V33_EPOCHS", 30)), int(os.environ.get("D1V33_N_PERT", 2))
    shards = [int(s) for s in os.environ.get("D1V33_SHARDS", ",".join(str(i) for i in range(32))).split(",")]
    results: dict = {"device": device, "torch": torch.__version__, "kernel": "d1v33-heading-mem-gonogo",
                     "data": "OpenScene v1.1 mini (public, cc-by-nc-sa-4.0); no Range / Mars / Hellas / forest data",
                     "env": {"max_train": max_train, "max_held": max_held, "epochs": epochs, "n_pert": n_pert, "hard_cap_min": HARD_CAP_MIN,
                             "rss_limit_gb": RSS_LIMIT_GB, "tmp": str(TMP), "work": str(WORK)},
                     "memory": {"prior_rate_deg_s": math.degrees(HM.PRIOR_RATE), "prior_cap_deg": math.degrees(HM.PRIOR_CAP),
                                "v31": V3.memory_params()}}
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
        t = time.time()
        head, hist, info = train_v3(d, epochs, device)
        save(WORK / "head_D1v33.pt", head, V3.HEAD_FORMAT, "D1v33", {**meta, "road_cue_dropout": DROPOUT_P, **info})
        log_mem("after arm D1v33")
        m = V3.HeadingMemV31Tied(None, head, symmetric=True).eval()
        c = checks(m, d, device)
        ade_b = B_HELDOUT_ADE_REFERENCE
        results["arms"]["D1v33"] = {"history": hist, "train": info, "checks": c, "train_minutes": (time.time() - t) / 60,
                                   "v2_style_verdict": verdict(c, ade_b)}
        log(f"arm D1v33 checks: {json.dumps(c)[:3000]}")
        (WORK / "results.json").write_text(json.dumps(results, indent=1))
        # gate 7: v2 offline GO gates that v3 must not regress
        vis = [c["road_visible"][k]["sign_correct_frac"] for k in ("yaw+", "yaw-", "lat+", "lat-") if k in c["road_visible"]]
        onset = command_metrics(m, d, device, 0, t_max=ONSET_S)
        results["command_onset_window_t_lt_6s"] = onset
        offline = {"road_visible_sign_ge_0.9": bool(vis) and min(vis) >= 0.9,
                   "command_spread_onset_ge_2.0m": onset["spread_abs_mean_left_minus_right_m"] >= 2.0,
                   "held_ade_le_B_plus_0.15": c["held_ade_xy_m"] <= ade_b + 0.15,
                   "road_visible_sign_min": min(vis) if vis else None,
                   "command_spread_onset_m": onset["spread_abs_mean_left_minus_right_m"], "held_ade_xy_m": c["held_ade_xy_m"],
                   "ade_B_reference": ade_b}
        check_budget("closed-loop check")
        t = time.time()
        trunk = MT.Dinov2Trunk(str(trunk_file))
        cl = CL.run_check(m.cpu(), trunk, "v31", cache.vmask, None, offline, log)  # 1-thread run_check speed fix kept
        guard = curve_guard(m.to(device), d, device)
        cl["gates"] = apply_curve_guard(cl["gates"], guard)
        with CL._single_thread():
            post = CL.post_onset_lateral_check(m.cpu(), {"blank": CL.blank_view(trunk)},
                                               CL.mask_views(trunk, cache.vmask) if cache.vmask else None)
        cl["gates"] = CL.apply_post_onset_gate(cl["gates"], post)
        lat_diag = lat_diagnostics(m.to(device), d, device)
        vmask_diag = vmask_settling_diagnostic(cl)
        results["lat_diagnostics"] = lat_diag
        results["vmask_settling_diagnostic"] = vmask_diag
        log(f"D1v33 lat diagnostic (A replayed - B lat=0): {json.dumps(lat_diag['A_minus_B'])} kill_signal {lat_diag['kill_signal_lat_semantics']}")
        log(f"D1v33 V-mask settling diagnostic (median over frames): {json.dumps(vmask_diag['median_over_frames'])}")
        cl["closed_loop_minutes"] = (time.time() - t) / 60
        cl["offline_gate7"] = offline
        cl["vmask_note"] = ("V-mask: held-out OpenScene near-straight STRAIGHT frames, lower_mask" if cache.vmask
                            else "no V-mask frames cached: V-blank is the gate")
        results["closed_loop"] = cl
        (WORK / "verdict_D1v33.json").write_text(json.dumps({"verdict": cl["gates"]["verdict"], "gates": cl["gates"],
                                                             "offline_gate7": offline, "curve_guard": guard,
                                                             "post_onset_lateral": post,
                                                             "lat_diagnostics": lat_diag,
                                                             "vmask_settling_diagnostic": vmask_diag,
                                                             "vmask_frames": len(cache.vmask),
                                                             "head": "head_D1v33.pt", "format": V3.HEAD_FORMAT, "arm": "D1v33",
                                                             "deployed_as": "ROVER heading_mem_d1v31 (v3.1 dynamics, token, head)"},
                                                            indent=1))
        log(f"D1v33 VERDICT: {cl['gates']['verdict']} {json.dumps(cl['gates'])}")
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
