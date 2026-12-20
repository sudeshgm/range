#!/usr/bin/env python3
"""Stage 3 training kernel (Idea Creator's range_iter/r8_b2v5_film_stage3_20261220.md, 20 Dec 2026). Kaggle free T4.

Visual-First B2 v5 seeing trunk (frozen, from head_B2v5.pt) + B2 v5 kinematic unicycle head initialised from head_B2v5.pt +
D1 v4 FiLM heading + lateral memory (heading_mem_v31_model.HeadingMemoryV31, unchanged v3.1 parameters).

PUBLIC DATA ONLY: OpenScene v1.1 trainval, the 8 smallest camera shards (146, 144, 143, 126, 58, 139, 128, 163: 49 logs), the same
42 / 7 log split as B2 v5 (data prep reused from kaggle_b2/train_b2_v5.py). Nothing from Range, Mars, Hellas or our scenes is read.

  step 0  data prep as B2 v5 (metadata of the 49 logs, PNG frames); memory replay HeadingMemoryV31 per full log (yaw rate =
          wrapped yaw change / 0.5 s, train_d1v4.log_memory); moving-only TRAIN filter vx >= 1.5 and x4_gt >= 6.0 (held-out unfiltered)
  step 1  locate head_B2v5.pt (S3_B2V5_HEAD, /kaggle/input/b2v5-head-private/, /kaggle/input/datasets/hiddenslave/b2v5-head-private/,
          any /kaggle/input/**/head_B2v5.pt, the box copy), verify sha256 8d5d47cf...; frozen trunk; head init from its head
  step 2  feature cache of the frozen trunk at centred zoom 1.30: tokens (a = T(S), b = T(F S)) fp16 for clean, perturbed,
          degraded twins and full_flatten views, as kaggle_d1v4/train_d1v4.py (TOKEN_ROW_BYTES = 2*324*384*2)
  step 3  train the head + FiLM only (30 epochs, LR 3e-4, wd 0.01, fp16 AMP, micro 16 x accum 4, seed 0): imitation +
          W_PAIR 1.0 pairwise restoring + W_AUX 0.5 kinematic aux + W_CONSIST 0.5 on logged-STRAIGHT (B2 v4/v5 form), W_HINGE 0,
          no long-command relabel; vx jitter / zero-speed dropout (B2 v5); D1 v4 rows (30 % memory-only, 1/3 full_flatten,
          replayed lat on real-view rows, lat = dlat on memory-only rows); 12-step rollout loss W 0.1 from epoch 10 ramped to 14
  step 4  save head_B2v5_mem.pt (format visual_b2_mem-v1, arm B2v5mem) BEFORE Stage 1
  step 5  Stage 1 (spec 5.1) -> verdict_B2v5_mem.json, results.json; report-only onset rollout (spec 5.3) -> onset_rollout.json
Knobs (tests only): S3_OUT, S3_TMP, S3_FAKE=1 (B2 fake shards under S3_TMP/fake), S3_TRUNK, S3_B2V5_HEAD, S3_EPOCHS (30),
S3_MICRO (16), S3_ACCUM (4), S3_HARD_CAP_MIN (330), S3_EVAL_CAP_S (1800), S3_WORKERS, S3_SKIP_STAGE1.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(os.environ.get("S3_OUT", "/kaggle/working"))
TMP = Path(os.environ.get("S3_TMP", "/tmp/b2_tmp"))
# B2 v5 data prep reads B2_OUT / B2_TMP / B2_FAKE at import: point it at the Stage 3 paths
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import heading_mem_v31_model as V31  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_b2_mem_model as BM  # noqa: E402
import closed_loop_d1 as CL  # noqa: E402
import train_b1 as B1  # noqa: E402
import train_b2_v5 as T5  # noqa: E402  (B2 v5 data prep, frame table, loader, vx jitter, moving filter)

# In the single-file kernel train_b2_v5 is executed BEFORE this file, so its TMP / FRAMES came from the B2_* defaults.
# Point them at the Stage 3 paths explicitly (its fake-shard and PNG helpers read the module globals).
T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

WORK = OUT
FAKE = os.environ.get("S3_FAKE") == "1"
ZOOM = 1.30
SOURCE_SHA256 = BM.SOURCE_HEAD_SHA256
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-first-v5/kout/head_B2v5.pt")
PERTURB = list(B2.PERTURB_V3) + [(0.0, -4.0), (0.0, 4.0)]  # B2 v5 pool + D1's dlat +-4 m
HELD_PERTURB = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, m) for m in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)]
N_PERT = 2
W_PAIR, W_AUX, W_CONSIST, W_HINGE = 1.0, 0.5, 0.5, 0.0
CONSIST_MARGIN = 0.5
DROPOUT_P, MEM_ONLY_FRAC, FLATTEN_FRAC = 0.5, 0.30, 1.0 / 3.0
EPOCHS = int(os.environ.get("S3_EPOCHS", 30))
MICRO, ACCUM = int(os.environ.get("S3_MICRO", 16)), int(os.environ.get("S3_ACCUM", 4))
LR_HEAD, WD_HEAD = 3e-4, 0.01
GRAD_CLIP = 1.0
W_ROLL, ROLL_START, ROLL_END, ROLL_EVERY, ROLL_K, ROLL_BS = 0.1, 10, 14, 4, 12, 64
HARD_CAP_MIN = float(os.environ.get("S3_HARD_CAP_MIN", 330))
EVAL_CAP_S = float(os.environ.get("S3_EVAL_CAP_S", 1800))
TOKEN_ROW_BYTES = 2 * 324 * 384 * 2
MOVE_VX_MIN, MOVE_X4_MIN = T5.MOVE_VX_MIN, T5.MOVE_X4_MIN
RESTORE_FRAMES = 25
STAGE1_FRAMES, STAGE1_NEAR = 400, 200
HEAD_NAME = "head_B2v5_mem.pt"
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
    """Locate head_B2v5.pt. Returns (path, candidates tried). The sha256 is verified by load_source_head."""
    tried: list[str] = []
    cands: list[Path] = []
    if os.environ.get("S3_B2V5_HEAD"):
        cands.append(Path(os.environ["S3_B2V5_HEAD"]))
    cands += [Path("/kaggle/input/b2v5-head-private/head_B2v5.pt"),
              Path("/kaggle/input/datasets/hiddenslave/b2v5-head-private/head_B2v5.pt")]
    if Path("/kaggle/input").is_dir():
        cands += [Path(p) for p in sorted(glob.glob("/kaggle/input/**/head_B2v5.pt", recursive=True))]
    cands.append(SOURCE_LOCAL)
    for c in cands:
        tried.append(str(c))
        if c.is_file():
            return c, tried
    raise FileNotFoundError(f"head_B2v5.pt not found; tried {tried}. Attach dataset hiddenslave/b2v5-head-private.")


def load_source_head() -> tuple[dict, dict]:
    p, tried = find_source_head()
    sha = sha256_file(p)
    if sha != SOURCE_SHA256:
        raise RuntimeError(f"{p}: sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if ck.get("format") != "visual_b2-v5" or ck.get("arm") != "B2v5":
        raise RuntimeError(f"{p}: format {ck.get('format')} arm {ck.get('arm')}, expected visual_b2-v5 / B2v5")
    if abs(float(ck.get("input_zoom", -1)) - ZOOM) > 1e-9 or ck.get("mask_accel") is not True:
        raise RuntimeError(f"{p}: input_zoom {ck.get('input_zoom')} mask_accel {ck.get('mask_accel')}, expected 1.30 / True")
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    info = {"name": "head_B2v5.pt", "path": str(p), "sha256": sha, "candidates_tried": tried,
            "trunk_tensors": len(ck["trunk_state_dict"]), "head_tensors": len(ck["state_dict"]), "trunk": ck.get("trunk", {})}
    return ck, info


def make_model(src: dict, device: str, seed: int = 0):
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    BM.freeze_trunk(trunk)
    head = BM.KinematicFilmHead()
    loaded = head.load_b2_head(src["state_dict"])
    model = BM.VisualB2Mem(trunk, head, mask_accel=True).to(device)
    assert not any(p.requires_grad for p in model.trunk.parameters())
    return model, loaded


# ------------------------------------------------------------------------------------------------------ memory replay
def log_memory(frames: list[dict]) -> dict[str, tuple[list[float], float, float]]:
    """token -> (raw state (5), t since onset, speed) for every frame of one OpenScene log (train_d1v4.log_memory)."""
    cmds, rates, speeds, toks = [], [], [], []
    prev_h = None
    for f in frames:
        h = B1.quat_yaw(f["ego2global_rotation"])
        rates.append(0.0 if prev_h is None else B1.wrap(h - prev_h) / T5.DT)
        prev_h = h
        cmds.append(tuple(float(v) for v in np.asarray(f["driving_command"], dtype=np.float32)))
        speeds.append(float(np.asarray(f["ego_dynamic_state"], dtype=np.float32)[0]))
        toks.append(f["token"])
    mem, out = V31.HeadingMemoryV31(), {}
    for k in range(len(frames)):
        mem.update(cmds[k], rates[k], speeds[k], T5.DT)
        out[toks[k]] = (mem.raw(), mem.t, speeds[k])
    return out


# ------------------------------------------------------------------------------------------------------ feature cache
def zoom01(st_u8: np.ndarray) -> np.ndarray:
    """uint8 stitch -> centred zoom 1.30 -> float32 stitch in [0, 255] (B2 v5 zoom_np, no uint8 re-quantisation)."""
    t = torch.from_numpy(np.ascontiguousarray(st_u8)).permute(2, 0, 1)[None].float() / 255.0
    z = B2.centered_zoom_stitch(t, ZOOM)[0].permute(1, 2, 0)
    return np.ascontiguousarray(z.numpy() * 255.0)


def u8_of(z: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(z), 0, 255).astype(np.uint8)


def full_flatten(stitch: np.ndarray) -> np.ndarray:
    img = np.array(stitch, copy=True)
    img[:] = np.asarray(stitch).reshape(-1, 3).mean(0).astype(stitch.dtype)
    return img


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
    """Feature cache as train_d1v4.D1Cache (one preallocated fp16 pair), plus the logged vx per row and the moving flag."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.A = torch.empty((self.capacity, 324, 384), dtype=torch.float16)
        self.B = torch.empty((self.capacity, 324, 384), dtype=torch.float16)
        self.n = 0
        self.vmask: list[np.ndarray] = []
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "masked", "cond", "raw", "t",
                                                     "speed", "moving", "near")}

    def add(self, a, b, r, split, dyaw, dlat, masked, cond, mem):
        if self.n >= self.capacity:
            raise RuntimeError(f"feature cache capacity {self.capacity} exceeded")
        self.A[self.n].copy_(a)
        self.B[self.n].copy_(b)
        self.n += 1
        raw, t, spd = mem
        for k, v in (("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split), ("dyaw", dyaw), ("dlat", dlat),
                     ("masked", masked), ("cond", cond), ("raw", raw), ("t", t), ("speed", spd), ("moving", T5.is_moving(r)),
                     ("near", r["near_straight"])):
            self.meta[k].append(v)

    def __len__(self):
        return self.n

    def tensors(self) -> dict:
        M, n = self.meta, self.n
        d = {"a": self.A[:n], "b": self.B[:n], "u": torch.from_numpy(np.stack(M["u"])).float(),
             "y": torch.from_numpy(np.stack(M["y"])).float(), "raw": torch.tensor(M["raw"], dtype=torch.float32),
             "t": torch.tensor(M["t"]).float(), "speed": torch.tensor(M["speed"]).float()}
        for k in ("frame", "split", "masked", "cond", "moving", "near"):
            d[k] = torch.tensor([int(v) for v in M[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor([float(v) for v in M[k]])
        d["raw_p"] = V31.perturb_raw(d["raw"], d["dyaw"], d["dlat"])
        return d


def frame_views(r: dict, rng) -> list[tuple[float, float, int]]:
    """(dyaw, dlat, cond) views of a frame: original + perturbations (train: N_PERT random from PERTURB; held near-straight: all
    HELD_PERTURB, as D1's restoring check; other held: none)."""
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
        nv = 1 + (len(HELD_PERTURB) if (r["held"] and r["near_straight"]) else (0 if r["held"] else N_PERT))
        n += 2 * nv + (0 if r["held"] else 1)
    return n


def cache_frames(feat: FrozenFeaturizer, loader, rows: list[dict], mem_of: dict, cache: Cache, rng, rng_mask, bs_views: int = 24):
    jobs = []  # (row, dyaw, dlat, cond)
    for r in rows:
        jobs += [(r, dy, dl, c) for dy, dl, c in frame_views(r, rng)]
    for k in range(0, len(jobs), bs_views):
        check_budget("feature cache")
        chunk = jobs[k:k + bs_views]
        views = loader.batch([j[0]["fid"] for j in chunk], [[(j[1], j[2])] for j in chunk])
        st = [zoom01(v[0]) if v[0].dtype == np.uint8 else v[0] for v in views]  # loader already zooms (B2 v5 perturb_stack)
        a, b = feat.tokens_np(st)
        kinds = [HM.DROPOUTS[int(rng_mask.integers(len(HM.DROPOUTS)))] for _ in chunk]
        am, bm = feat.tokens_np([HM.ground_degrade(u8_of(st[n]), rng_mask, kinds[n]) for n in range(len(chunk))])
        fi = [n for n, j in enumerate(chunk) if (not j[0]["held"]) and j[3] == 0]
        flat = {}
        if fi:
            af, bf = feat.tokens_np([full_flatten(st[n]) for n in fi])
            flat = {n: (af[i], bf[i]) for i, n in enumerate(fi)}
        for n, (r, dy, dl, cond) in enumerate(chunk):
            mem = mem_of[r["token"]]
            split = int(r["held"])
            cache.add(a[n], b[n], r, split, dy, dl, 0, cond, mem)
            cache.add(am[n], bm[n], r, split, dy, dl, 1, cond, mem)
            if n in flat:
                cache.add(flat[n][0], flat[n][1], r, split, dy, dl, 2, cond, mem)
            if split == 1 and cond == 0 and r["near_straight"] and len(cache.vmask) < 20:
                cache.vmask.append(u8_of(st[n]))
        del a, b, am, bm, st


# ------------------------------------------------------------------------------------------------------ training rows
def gather_to(t, ids, device, chunk: int = 1024):
    out = torch.empty((len(ids), *t.shape[1:]), dtype=t.dtype, device=device)
    for k in range(0, len(ids), chunk):
        out[k:k + chunk] = t[ids[k:k + chunk]].to(device)
    return out


def build_training_rows(d, rng_seed: int = 123) -> dict:
    """D1 v4 build_training_rows on the cached rows of the MOVING train frames (the cache holds only those train frames).
    base: 50 % of frames use their degraded twin; memory-only: 30 % of final rows (degraded original, memory perturbed by one pool
    perturbation), 1/3 of them on the full_flatten view."""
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
    pert = torch.randint(len(PERTURB), (len(pick),), generator=gm)
    src = torch.cat([ids, pick])
    dyaw = torch.cat([d["dyaw"][ids], torch.tensor([PERTURB[int(k)][0] for k in pert], dtype=d["dyaw"].dtype)])
    dlat = torch.cat([d["dlat"][ids], torch.tensor([PERTURB[int(k)][1] for k in pert], dtype=d["dlat"].dtype)])
    mem_only = torch.cat([torch.zeros(n_base, dtype=torch.bool), torch.ones(len(pick), dtype=torch.bool)])
    pos_of = {}
    for n, r in enumerate(ids.tolist()):
        if int(d["cond"][r]) == 0:
            pos_of[int(d["frame"][r])] = n
    pair = []
    for n in range(n_base):
        r = int(ids[n])
        o = pos_of.get(int(d["frame"][r]))
        pair.append(o if (int(d["cond"][r]) == 1 and o is not None) else n)
    for k in range(len(pick)):
        pair.append(-1 - int(pick[k]))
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


def training_lateral_v32(raw, dlat):
    return torch.stack([raw[..., 0], raw[..., 1], dlat.to(raw.dtype), raw[..., 3], raw[..., 4]], -1)


def vx_draw(fid: int, epoch: int, seed: int = 0) -> tuple[str, float]:
    """B2 v5 vx jitter / dropout draw for (seed, epoch, fid): ('zero', 0) | ('jitter', delta) | ('keep', 0)."""
    rng = np.random.default_rng([seed, 7000 + int(epoch), int(fid)])
    q = float(rng.random())
    if q < T5.VX_DROP_P:
        return "zero", 0.0
    if q < T5.VX_DROP_P + T5.VX_JITTER_P:
        return "jitter", float(rng.uniform(T5.VX_JITTER_LO, T5.VX_JITTER_HI))
    return "keep", 0.0


def apply_vx(u: torch.Tensor, speed: torch.Tensor, fids, epoch: int, seed: int = 0):
    """Same jittered vx in the status (column 4) and in the memory speed entry, one draw per frame shared by all its views."""
    u, speed = u.clone(), speed.clone()
    modes = {"zero": 0, "jitter": 0, "keep": 0}
    for i, f in enumerate(fids):
        m, dlt = vx_draw(int(f), epoch, seed)
        modes[m] += 1
        if m == "zero":
            u[i, 4] = 0.0
        elif m == "jitter":
            u[i, 4] = max(0.0, float(u[i, 4]) + dlt)
        speed[i] = u[i, 4]
    return u, speed, modes


def amp_ctx(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


def fwd(model, a, b, u, raw, t, speed, device):
    with amp_ctx(device):
        return model.combine(a, b, u, raw, t, speed)


def roll_weight(ep1: int) -> float:
    if ep1 < ROLL_START:
        return 0.0
    if ep1 >= ROLL_END:
        return W_ROLL
    return W_ROLL * (ep1 - ROLL_START + 1) / (ROLL_END - ROLL_START + 1)


def sample_rollout_batch(B: int, g: torch.Generator, device) -> dict:
    H = B // 2
    dyaw = (torch.rand(H, generator=g) * 2 - 1) * math.radians(20.0)
    dlat = (torch.rand(H, generator=g) * 2 - 1) * 4.0
    v = 2.5 + 4.5 * torch.rand(H, generator=g)
    t0 = 30.0 * torch.rand(H, generator=g)
    r = torch.rand(H, generator=g)
    s = torch.where(r < 0.6, 0.0, torch.where(r < 0.8, 1.0, -1.0))
    flip = torch.rand(H, generator=g) < 0.5
    out = {"dyaw": torch.cat([dyaw, -dyaw]), "dlat": torch.cat([dlat, -dlat]), "v": torch.cat([v, v]),
           "t0": torch.cat([t0, t0]), "s": torch.cat([s, -s]), "mirror_view": torch.cat([flip, ~flip])}
    return {k: x.to(device) for k, x in out.items()}


def mem_step_v31(st, yaw_rate, v, s, dt: float = 0.5):
    dpsi, ref, lat, ref_lat, t = st
    tb = t
    dpsi = dpsi + yaw_rate * dt
    t = t + dt
    on = (tb < V31.T_ON - 1e-9).to(dpsi.dtype)
    pulse = s * V31.REF_RATE * dt * on
    ref = ref + (dt / V31.TAU) * (dpsi - ref) + pulse
    ref = dpsi + torch.clamp(ref - dpsi, -V31.REF_CLAMP, V31.REF_CLAMP)
    lat = torch.clamp(lat + v * dt * torch.sin(dpsi - ref_lat), -V31.LAT_CLIP, V31.LAT_CLIP)
    ref_lat = ref_lat + pulse
    return (dpsi, ref, lat, ref_lat, t)


def rollout_loss(model, a, b, rb, device, K: int = ROLL_K) -> torch.Tensor:
    """D1 v3.2/v4 differentiable 12-step closed-loop unroll on cached memory-only tokens (direct head forwards; the kinematic
    FiLM head is small)."""
    B = a.shape[0]
    dyaw, dlat, v, t0, s = rb["dyaw"], rb["dlat"], rb["v"], rb["t0"], rb["s"]
    mv = rb["mirror_view"]
    av = torch.where(mv[:, None, None], b, a)
    bv = torch.where(mv[:, None, None], a, b)
    z = torch.zeros(B, device=device)
    st = (dyaw.clone(), z.clone(), dlat.clone(), z.clone(), t0.clone())
    x, y, psi = z.clone(), dlat.clone(), dyaw.clone()
    u = torch.zeros(B, 8, device=device)
    u[:, 0] = (s > 0).to(u.dtype)
    u[:, 1] = (s == 0).to(u.dtype)
    u[:, 2] = (s < 0).to(u.dtype)
    u[:, 4] = v
    psi_hist = []
    total = 0.0
    ar = torch.arange(B, device=device)
    psi_prev = psi
    for k in range(K):
        if k > 0:
            st = mem_step_v31(st, (psi - psi_prev) / 0.5, v, s)
        psi_prev = psi
        raw = torch.stack([st[0], st[1], st[2], st[3], z], -1)
        p = fwd(model, av, bv, u, raw, st[4], v, device)
        L = torch.clamp(v * 1.0, min=4.0)
        ti = (L / v / 0.5).clamp(1.0, 8.0) - 1.0
        i0 = ti.floor().long().clamp(0, 6)
        w = (ti - i0.float())[:, None]
        tgt = p[ar, i0, :2] * (1 - w) + p[ar, i0 + 1, :2] * w
        kap = torch.clamp(2 * tgt[:, 1] / (tgt.pow(2).sum(-1) + 1e-6), -0.3, 0.3)
        for _ in range(5):
            psi = psi + kap * v * 0.1
            x = x + v * torch.cos(psi) * 0.1
            y = y + v * torch.sin(psi) * 0.1
        rl = st[3]
        y_rel = -x * torch.sin(rl) + y * torch.cos(rl)
        psi_rel = psi - rl
        total = total + (k + 1) / K * ((y_rel / 1.0) ** 2 + (psi_rel / math.radians(5.0)) ** 2).mean()
        psi_hist.append(psi_rel)
    rate = torch.stack(psi_hist, 0).diff(dim=0)
    return total / K + (rate / math.radians(2.5)).pow(2).mean()


class RolloutSampler:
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
        return self.d["a"][rows].to(self.device), self.d["b"][rows].to(self.device), sample_rollout_batch(B, self.g, self.device)


def train(model, d, device, epochs: int = EPOCHS, seed: int = 0):
    torch.manual_seed(seed)
    head = model.head
    R = build_training_rows(d)
    src = R["src"]
    n = len(src)
    a, b = gather_to(d["a"], src, device), gather_to(d["b"], src, device)
    raw = V31.perturb_raw(d["raw"][src], R["dyaw"], R["dlat"]).to(device)
    mo = R["mem_only"].to(device)
    raw[mo] = training_lateral_v32(raw[mo], R["dlat"].to(device)[mo])  # memory-only rows only: lat = dlat (D1 v4)
    t = d["t"][src].to(device)
    spd0 = d["u"][src][:, 4].clone().to(device)  # logged vx (the memory speed entry; jittered together with the status vx)
    y = B1.perturbed_label(d["y"][src], R["dyaw"], R["dlat"]).to(device)
    u0 = d["u"][src].to(device)
    frames = d["frame"][src]
    cond = d["cond"][src]
    masked = d["masked"][src]
    logged_straight = u0[:, 1] == 1
    # B2 v4/v5 consistency: clean view (unperturbed, undegraded) of logged-STRAIGHT frames
    consist_rows = (cond == 0).to(device) & (masked == 0).to(device) & ~mo & logged_straight
    pair = R["pair"]
    is_pair = pair != torch.arange(n)
    partner_rows = torch.nonzero(is_pair).flatten()
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD_HEAD)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    onehot = torch.eye(4, device=device)
    g_roll = torch.Generator().manual_seed(seed + 32)
    sampler = RolloutSampler(d, R, device, g_roll)

    def fwd_partner(p_idx, u_ep, spd_ep):
        out = torch.empty(len(p_idx), 8, 3, device=device)
        pos = p_idx >= 0
        if pos.any():
            j = p_idx[pos]
            out[pos] = fwd(model, a[j], b[j], u_ep[j], raw[j], t[j], spd_ep[j], device)
        if (~pos).any():
            c = (-p_idx[~pos] - 1).cpu()
            # direct cache rows (memory-only partner: same view, onset memory); status vx from the partner frame's own jitter
            uu, ss, _ = apply_vx(d["u"][c].to(device), d["u"][c][:, 4].to(device), d["frame"][c].tolist(), cur_ep[0], seed)
            out[~pos] = fwd(model, d["a"][c].to(device), d["b"][c].to(device), uu, d["raw"][c].to(device),
                            d["t"][c].to(device), ss, device)
        return out

    def partner_label(p_idx):
        out = torch.empty(len(p_idx), 8, 3)
        pos = p_idx >= 0
        out[pos] = y[p_idx[pos]].cpu()
        if (~pos).any():
            c = (-p_idx[~pos] - 1).cpu()
            out[~pos] = d["y"][c]
        return out.to(device)

    hist = []
    cur_ep = [0]
    steps = {"joint": 0, "imit_only": 0}
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    mb_global = 0
    for ep in range(epochs):
        check_budget(f"epoch {ep}")
        t_ep = time.time()
        cur_ep[0] = ep
        head.train()
        model.trunk.eval()
        # vx jitter per frame for this epoch (same for every view of the frame and both mirror branches)
        uniq = torch.unique(frames)
        u_ep, spd_ep, modes = apply_vx(u0, spd0, frames.tolist(), ep, seed)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        del uniq
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "imit", "pair", "aux", "consist")}
        roll_vals, n_opt, accum_count = [], 0, 0
        opt.zero_grad(set_to_none=True)
        micro_in_step = 0
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            p = fwd(model, a[j], b[j], u_ep[j], raw[j], t[j], spd_ep[j], device)
            l_imit = B1.loss_fn(p, y[j])
            jc_cpu = j.cpu()
            jp_mask = is_pair[jc_cpu].to(device)
            jp = j[jp_mask]
            if len(jp):
                pidx = pair[jp.cpu()].to(device)
                p_o = fwd_partner(pidx, u_ep, spd_ep)
                l_pair = HM.pairwise_gain_loss(p[jp_mask], p_o, y[jp], partner_label(pidx))
            else:
                l_pair = torch.zeros((), device=device)
            l_aux = B2.kinematic_aux_loss(p, y[j])
            jcons = j[consist_rows[j]]
            if len(jcons):
                yy = {}
                for c in (0, 1, 2):
                    uc = u_ep[jcons].clone()
                    uc[:, :4] = onehot[c]
                    yy[c] = fwd(model, a[jcons], b[jcons], uc, raw[jcons], t[jcons], spd_ep[jcons], device)[:, 7, 1]
                l_cons = 0.5 * (V3.consistency_hinge(yy[0], yy[1], CONSIST_MARGIN) + V3.consistency_hinge(yy[2], yy[1], CONSIST_MARGIN))
            else:
                l_cons = torch.zeros((), device=device)
            loss = l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons  # W_HINGE = 0
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            last = (k + MICRO >= n)
            if micro_in_step == ACCUM or last:
                w_roll = roll_weight(ep + 1)
                l_roll = None
                if w_roll > 0 and (n_opt + 1) % ROLL_EVERY == 0:
                    rb = sampler.batch()
                    if rb is not None:
                        l_roll = rollout_loss(model, *rb, device)
                        scaler.scale(w_roll * l_roll).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
                steps["joint" if l_roll is not None else "imit_only"] += 1
                if l_roll is not None:
                    roll_vals.append(float(l_roll.detach()))
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("aux", l_aux), ("consist", l_cons)):
                tot[nm] += float(v.detach()) * len(j)
            mb_global += 1
        head.eval()
        h = {"epoch": ep + 1, **{f"train_{nm}": v / n for nm, v in tot.items()}, "roll_weight": roll_weight(ep + 1),
             "optimiser_steps": n_opt, "epoch_minutes": (time.time() - t_ep) / 60}
        if roll_vals:
            h["train_roll"] = float(np.mean(roll_vals))
            h["roll_batches"] = len(roll_vals)
        hist.append(h)
        log(f"Stage 3 epoch {ep + 1}/{epochs}: " + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + (f" roll {h['train_roll']:.4f} (w {h['roll_weight']:.3f})" if roll_vals else "")
            + f" ({n} rows, {h['epoch_minutes']:.2f} min)")
    info = {"train_rows": int(n), "base_rows": int(R["n_base"]), "memory_only_rows": int(R["n_mem"]),
            "memory_only_frac": float(R["n_mem"] / max(n, 1)), "degraded_base_rows": R["degraded_base"],
            "flattened_memory_only_rows": R["flattened_mem_only"], "consistency_rows_clean_logged_straight": int(consist_rows.sum()),
            "pair_rows": int(len(partner_rows)), "vx_modes_rows_summed_over_epochs": vx_modes_total,
            "optimiser_steps": dict(steps), "micro": MICRO, "accum": ACCUM}
    log(f"Stage 3 rows: {info}")
    return hist, info


# ------------------------------------------------------------------------------------------------------ Stage 1
def onset_raw(n: int, device):
    return torch.zeros(n, 5, device=device), 


@torch.no_grad()
def predict_cached(model, d, ids, device, memory: str = "onset", u_override: int | None = None, u_set: dict | None = None,
                  flip: bool = False, tokens: tuple | None = None):
    """Plans for cached rows ids. memory 'onset' = zero raw at t = 0 (command onset); 'replayed' = replayed memory + perturbation.
    tokens: optional (a, b) replacing the cached tokens (OOD views)."""
    out = []
    for k in range(0, len(ids), 128):
        j = ids[k:k + 128]
        if tokens is None:
            a, b = d["a"][j].to(device), d["b"][j].to(device)
        else:
            a, b = tokens[0][k:k + 128].to(device), tokens[1][k:k + 128].to(device)
        u = d["u"][j].clone()
        if u_override is not None:
            u[:, :4] = 0
            u[:, u_override] = 1
        if u_set:
            for col, val in u_set.items():
                u[:, col] = float(val)
        if memory == "onset":
            raw, t = torch.zeros(len(j), 5), torch.zeros(len(j))
        else:
            raw, t = d["raw_p"][j].clone(), d["t"][j].clone()
        spd = u[:, 4].clone()
        if flip:
            a, b = b, a
            u = MT.mirror_status(u)
            raw = V31.mirror_raw(raw)
        out.append(model.combine(a, b, u.to(device), raw.to(device), t.to(device), spd.to(device)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def _sgn(pp, p0, mags, lat: bool):
    r = (pp[:, 5, 1] - p0[:, 5, 1]) / (-mags) if lat else (pp[:, 5, 2] - p0[:, 5, 2]) / (-mags)
    return {"n": int(len(r)), "sign_correct_frac": float((r > 0).float().mean()), "median_R": float(r.median())}


def restoring_cached(model, d, device, frames: set, memory: str = "onset", tokens_of: dict | None = None) -> dict:
    """Held-out near-straight frames (set of fids): perturbed held rows vs the original row of the same frame."""
    base_rows = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0)).flatten()
    base = {int(d["frame"][i]): int(i) for i in base_rows.tolist() if int(d["frame"][i]) in frames}
    res = {}
    for nm in B2.SIDES:
        rows = []
        for r in torch.nonzero((d["split"] == 1) & (d["cond"] == 1) & (d["masked"] == 0)).flatten().tolist():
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
        p0 = predict_cached(model, d, b0, device, memory, tokens=tk_0)
        pp = predict_cached(model, d, rt, device, memory, tokens=tk_p)
        mags = d["dlat"][rt] if nm.startswith("lat") else d["dyaw"][rt]
        res[nm] = _sgn(pp, p0, mags, nm.startswith("lat"))
    return res


@torch.no_grad()
def ood_tokens(feat: FrozenFeaturizer, loader, table, d, rows: list[int], name: str) -> dict:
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


class ZoomTrunk(nn.Module):
    """Trunk wrapper for closed_loop_d1: applies the centred zoom 1.30 to the stitch before the trunk input resize."""

    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk

    def forward(self, x):
        return self.trunk(x)


def zoomed_stitch_tokens(trunk, stitch01: torch.Tensor, device):
    x = MT.stitch_to_trunk_input(B2.centered_zoom_stitch(stitch01, ZOOM))
    half = next(trunk.parameters()).dtype == torch.float16
    x = x.to(device)
    if half:
        x = x.half()
    with torch.no_grad():
        return trunk(x).float().cpu(), trunk(torch.flip(x, dims=[-1])).float().cpu()


def blank_view_zoom(trunk, device):
    return zoomed_stitch_tokens(trunk, torch.full((1, 3, 256, 1024), 0.5), device)


def mask_views_zoom(trunk, stitches: list, device) -> list:
    out = []
    for i, st in enumerate(stitches):
        deg = HM.ground_degrade(st, np.random.default_rng(1000 + i), "lower_mask")
        x = torch.from_numpy(np.asarray(deg).copy()).float().permute(2, 0, 1)[None] / 255.0
        out.append(zoomed_stitch_tokens(trunk, x, device))
    return out


def stage1_verdict(c: dict) -> dict:
    crit, kill = {}, {}
    crit["1_oddness_fp32_eq_0"] = c.get("oddness_fp32") == 0.0
    if "oddness_fp16_trunk" in c:
        crit["1_oddness_fp16_trunk_eq_0"] = c["oddness_fp16_trunk"] == 0.0
    crit["2_braking_immunity_eq_0"] = c.get("braking_immunity") == 0.0
    z = (c.get("zero_speed_escape") or {}).get("median_x4_m")
    crit["3_zero_speed_escape_median_x4_ge_4.0m"] = z is not None and z >= 4.0
    hm = c.get("held_ade_moving_m")
    crit["4_held_ade_moving_le_2.8m"] = hm is not None and hm <= 2.8
    rr = c.get("restoring") or {}
    blocks = [rr.get("clean")] + [rr.get("ood", {}).get(nm) for nm in B2.OOD_NAMES]
    ok5 = True
    for blk in blocks:
        if not blk or len(blk) < 4 or min(blk[s]["sign_correct_frac"] for s in B2.SIDES) < 0.8:
            ok5 = False
    crit["5_clean_and_ood_restoring_all4_ge_0.8"] = ok5
    cl = c.get("closed_loop_blank") or {}
    rec = cl.get("straight_recovery") or []
    crit["6_vblank_straight_recovery_8of8"] = len(rec) == 8 and all(r["pass"] for r in rec)
    turns = cl.get("turns_30s") or {}
    crit["7_turns_30s"] = len(turns) == 4 and all(CL.turn_ok(k[0], m) for k, m in turns.items())
    r120 = cl.get("right_120s") or {}
    crit["7_right_120s"] = bool(r120) and abs(r120["heading_change_deg"]) <= 135.0 and not r120["wrap_sign_flip"]
    mem = cl.get("memory") or {}
    crit["8_gate1_memory_alive"] = all(k in mem and 0.3 <= mem[k] <= 2.0 for k in ("heading_ratio", "lat_ratio"))
    pt = cl.get("perturbed_turns") or []
    crit["8_gate5_perturbed_turns_within_5deg"] = bool(pt) and all(abs(p["diff_deg"]) <= 5.0 for p in pt)
    post = c.get("post_onset_lateral_blank") or {}
    crit["9_post_onset_lateral_response_ge_0.2"] = bool(post.get("pass"))
    kill["post_onset_lateral_response_negative"] = bool(post.get("kill_negative"))
    kill["straight_perturbed_worse_at_10s"] = any(r.get("worse_than_start") for r in rec)
    verdict = "KILL" if any(kill.values()) else ("GO" if all(crit.values()) else "NO-GO")
    return {"verdict": verdict, "criteria": {k: bool(v) for k, v in crit.items()}, "kill": kill,
            "report_only": {"post_onset_min_response_vs_0.60": post.get("min_response"),
                             "held_ade_xy_m_all_held": c.get("held_ade_xy_m"),
                             "vmask": c.get("closed_loop_vmask_report_only")}}


def stage1(model, feat, loader, table, d, device, results: dict) -> dict:
    c: dict = {}
    secs: dict = {}
    model.eval()
    held_rows = [r for r in table.rows if r["held"]]
    subset = B2.stratified_stage1_subset(held_rows, STAGE1_FRAMES, STAGE1_NEAR, seed=0)
    subset_set = set(subset)
    orig = torch.nonzero((d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0)).flatten()
    sub_rows = torch.tensor([int(i) for i in orig.tolist() if int(d["frame"][i]) in subset_set], dtype=torch.long)
    c["stage1_subset_frames"] = len(subset)
    c["stage1_subset_rows_found"] = int(len(sub_rows))
    t = time.time()
    p = predict_cached(model, d, sub_rows, device, "onset")
    y = d["y"][sub_rows]
    c["held_ade_xy_m"] = float((p[..., :2] - y[..., :2]).norm(dim=-1).mean())
    mv = d["moving"][sub_rows].bool()
    c["held_moving_frames"] = int(mv.sum())
    c["held_ade_moving_m"] = float((p[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean()) if mv.any() else None
    pr = predict_cached(model, d, sub_rows, device, "replayed")
    c["held_ade_xy_m_replayed_memory_report_only"] = float((pr[..., :2] - y[..., :2]).norm(dim=-1).mean())
    c["held_ade_moving_m_replayed_memory_report_only"] = (float((pr[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean())
                                                        if mv.any() else None)
    secs["held_ade"] = time.time() - t
    t = time.time()
    h = sub_rows[:200]
    c["oddness_fp32"] = float((predict_cached(model, d, h, device, "replayed", flip=True)
                               - MT.mirror_plan(predict_cached(model, d, h, device, "replayed"))).abs().max())
    allr = torch.arange(len(d["frame"]))[:400]
    c["oddness_fp32_all_rows_incl_memory"] = float((predict_cached(model, d, allr, device, "replayed", flip=True)
                                                    - MT.mirror_plan(predict_cached(model, d, allr, device, "replayed"))).abs().max())
    if device == "cuda":
        was = next(model.trunk.parameters()).dtype
        model.trunk.half()
        c["oddness_fp16_trunk"] = float((predict_cached(model, d, allr, device, "replayed", flip=True)
                                         - MT.mirror_plan(predict_cached(model, d, allr, device, "replayed"))).abs().max())
        model.trunk.to(was)
    else:
        c["oddness_fp16_trunk_note"] = "CPU run: trunk fp32; the fp16-trunk oddness is checked on the T4"
    secs["oddness"] = time.time() - t
    t = time.time()
    mvr = sub_rows[mv]
    if len(mvr):
        p_nat = predict_cached(model, d, mvr, device, "onset")
        p_zero = predict_cached(model, d, mvr, device, "onset", u_set={4: 0.0, 6: 0.0, 7: 0.0})
        p_brake = predict_cached(model, d, mvr, device, "onset", u_set={6: -2.0})
        p_ax0 = predict_cached(model, d, mvr, device, "onset", u_set={6: 0.0})
        z = float(p_zero[:, 7, 0].median())
        c["zero_speed_escape"] = {"median_x4_m": z, "limit_m": 4.0, "pass": z >= 4.0, "frames": int(len(mvr))}
        c["braking_immunity"] = max(float((p_brake - p_nat).abs().max()), float((p_brake - p_ax0).abs().max()))
    else:
        c["zero_speed_escape"], c["braking_immunity"] = {"median_x4_m": None}, None
    secs["speed_checks"] = time.time() - t
    # restoring on the 25-frame subset, onset memory
    rsub = T5.restoring_subset(table, subset, RESTORE_FRAMES, seed=0)
    rset = set(rsub)
    c["restoring_subset_frames"] = len(rsub)
    rest = {"clean": restoring_cached(model, d, device, rset, "onset"), "ood": {}}
    need = [int(i) for i in torch.nonzero((d["split"] == 1) & (d["masked"] == 0) & ((d["cond"] == 0) | (d["cond"] == 1))).flatten().tolist()
            if int(d["frame"][i]) in rset]
    for nm in B2.OOD_NAMES:
        t = time.time()
        tk = ood_tokens(feat, loader, table, d, need, nm)
        rest["ood"][nm] = restoring_cached(model, d, device, rset, "onset", tokens_of=tk)
        secs[f"ood_{nm}"] = time.time() - t
    rest["replayed_memory_report_only"] = restoring_cached(model, d, device, rset, "replayed")
    c["restoring"] = rest
    # closed loop (v31 memory) on V-blank; V-mask report-only
    t = time.time()
    trunk = model.trunk
    dev_t = next(trunk.parameters()).device
    mcpu = BM.VisualB2Mem(None, model.head, mask_accel=model.mask_accel).eval()
    blank = blank_view_zoom(trunk, dev_t)
    with CL._single_thread():
        c["closed_loop_blank"] = CL.view_gates(mcpu, blank, "v31")
        post = CL.post_onset_lateral_check(mcpu, {"blank": blank}, None, "v31")
        c["post_onset_lateral_blank"] = post
        mv_views = mask_views_zoom(trunk, cache_vmask[0], dev_t) if cache_vmask[0] else []
        if mv_views:
            vg = [CL.view_gates(mcpu, v, "v31") for v in mv_views]
            c["closed_loop_vmask_report_only"] = {
                "frames": len(vg),
                "straight_recovery_pass_median": float(np.median([sum(r["pass"] for r in g["straight_recovery"]) for g in vg])),
                "post_onset": CL.post_onset_lateral_check(mcpu, {"blank": blank}, mv_views, "v31")["mask_median"]}
    secs["closed_loop"] = time.time() - t
    c["eval_seconds"] = secs
    return c


cache_vmask: list = [[]]


# ------------------------------------------------------------------------------------------------------ onset rollout (5.3)
def onset_rollout_report(model, d, device, max_segments: int = 40) -> dict:
    """Report-only (spec 5.3): held-out logged RIGHT / LEFT segments from onset (t < 6 s), real views, replayed memory vs onset
    memory: plan curvature and y4 at t = 2..6 s; RIGHT - STRAIGHT y4 offset."""
    held = (d["split"] == 1) & (d["cond"] == 0) & (d["masked"] == 0)
    rows = torch.nonzero(held & (d["t"] >= 2.0) & (d["t"] <= 6.0)).flatten()
    out: dict = {"report_only": True}
    for nm, col in (("RIGHT", 2), ("LEFT", 0)):
        rr = rows[d["u"][rows, col] == 1][: max_segments * 8]
        if not len(rr):
            continue
        pm = predict_cached(model, d, rr, device, "replayed")
        p0 = predict_cached(model, d, rr, device, "onset")

        def kap(p):
            x4, y4 = p[:, 7, 0], p[:, 7, 1]
            return torch.rad2deg(2 * y4 / (x4 ** 2 + y4 ** 2 + 1e-6).sqrt() ** 2)  # deg/m approx 2 y / L^2
        yk = d["y"][rr]
        out[nm] = {"rows": int(len(rr)),
                   "replayed": {"median_kappa_deg_per_m": float(kap(pm).median()), "median_y4_m": float(pm[:, 7, 1].median())},
                   "onset": {"median_kappa_deg_per_m": float(kap(p0).median()), "median_y4_m": float(p0[:, 7, 1].median())},
                   "logged": {"median_kappa_deg_per_m": float(kap(yk).median()), "median_y4_m": float(yk[:, 7, 1].median())}}
    st = torch.nonzero(held & (d["u"][:, 1] == 1)).flatten()
    rt = torch.nonzero(held & (d["u"][:, 2] == 1)).flatten()
    if len(st) and len(rt):
        ps = predict_cached(model, d, st, device, "replayed")
        prr = predict_cached(model, d, rt, device, "replayed")
        out["right_minus_straight_median_y4_m_replayed"] = float(prr[:, 7, 1].median() - ps[:, 7, 1].median())
    return out


def save_checkpoint(path, model, src_info, data_meta, train_meta):
    ck = {"format": BM.HEAD_FORMAT, "arm": BM.ARM, "symmetric": True, "input_zoom": ZOOM, "mask_accel": True,
          "head_type": BM.HEAD_TYPE,
          "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
          "trunk_state_dict": {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()},
          "trunk": {**{k: v for k, v in (src_info.get("trunk") or {}).items()}, "frozen": True,
                    "source": "trunk_state_dict of head_B2v5.pt"},
          "memory": V31.memory_params(), "source_head": {"name": "head_B2v5.pt", "sha256": src_info["sha256"]},
          "yaw_rate_source": "ego history: -(history[-2][2]) / 0.5 (left +)",
          "perturbations": [[dy, dl] for dy, dl in PERTURB], "data": data_meta, "train": train_meta}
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
    results: dict = {"device": device, "torch": torch.__version__, "kernel": "b2v5-film-stage3", "format": BM.HEAD_FORMAT,
                     "arm": BM.ARM, "input_zoom": ZOOM, "mask_accel": True,
                     "loss_weights": {"pair": W_PAIR, "aux": W_AUX, "consist": W_CONSIST, "hinge": W_HINGE, "roll": W_ROLL},
                     "perturbation_pool": [[dy, dl] for dy, dl in PERTURB], "epochs": EPOCHS,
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
        samples_by_log, tmap, mem_of = {}, {}, {}
        for lg in T5.LOGS:
            if lg in logs:
                samples_by_log[lg] = B1.build_samples(logs[lg], lg)
                tmap.update(T5.onset_times(logs[lg]))
                mem_of.update(log_memory(logs[lg]))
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
        missing_mem = [r["token"] for r in rows if r["token"] not in mem_of]
        if missing_mem:
            raise RuntimeError(f"{len(missing_mem)} frames without replayed memory")
        results["prep_minutes"] = wall_min()
        model, loaded = make_model(src, device)
        results["head_init_from_b2v5_tensors"] = len(loaded)
        feat = FrozenFeaturizer(model.trunk, device)
        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = Cache(cap)
        log(f"feature cache: capacity {cap} rows = {cap * TOKEN_ROW_BYTES / 1e9:.2f} GB fp16 tokens; frames {len(rows)}")
        t_feat = time.time()
        cache_frames(feat, loader, rows, mem_of, cache, np.random.default_rng(0), np.random.default_rng(1))
        results["feature_cache_minutes"] = (time.time() - t_feat) / 60
        d = cache.tensors()
        cache_vmask[0] = list(cache.vmask)
        results["cache"] = {"rows": len(cache), "frames": len(rows), "gib_fp16": (d["a"].numel() + d["b"].numel()) * 2 / 2**30,
                            "minutes": results["feature_cache_minutes"], "peak_rss_gib": rss_gib()}
        log("feature cache done", json.dumps(results["cache"]))
        del cache
        gc.collect()
        t = time.time()
        hist, info = train(model, d, device, EPOCHS)
        results["history"], results["train"] = hist, info
        results["train_minutes"] = (time.time() - t) / 60
        train_meta = {**info, "epochs": EPOCHS, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "moving_filter": mf, "vx_jitter": {"zero_p": T5.VX_DROP_P, "jitter_p": T5.VX_JITTER_P,
                                                         "uniform": [T5.VX_JITTER_LO, T5.VX_JITTER_HI]},
                      "loss_weights": results["loss_weights"], "relabel": "none (D1 long-command relabel not imported)",
                      "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}
        data_meta = {"shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
                     "frames_total": len(table.rows), "cached_frames": len(rows)}
        sha = save_checkpoint(WORK / HEAD_NAME, model, src_info, data_meta, train_meta)
        results["head_sha256"] = sha
        log(HEAD_NAME, "sha256", sha)
        (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
        if os.environ.get("S3_SKIP_STAGE1") != "1":
            t = time.time()
            c = T5.run_stage1_guarded(lambda: stage1(model, feat, loader, table, d, device, results), EVAL_CAP_S)
            v = stage1_verdict(c)
            results["stage1"], results["stage1_verdict"] = c, v["verdict"]
            results["stage1_minutes"] = (time.time() - t) / 60
            (WORK / "verdict_B2v5_mem.json").write_text(json.dumps({"verdict": v["verdict"], **v, "checks": c, "head": HEAD_NAME,
                                                                    "head_sha256": sha, "format": BM.HEAD_FORMAT, "arm": BM.ARM,
                                                                    "deployed_as": "ROVER visual_b2_mem; Stage 2 = probe_grid "
                                                                                    "PROBE_MEM_MODE=zero AND injected"},
                                                                   indent=1, default=float))
            log("STAGE 1", v["verdict"], json.dumps(v["criteria"]))
            try:
                rep = onset_rollout_report(model, d, device)
                (WORK / "onset_rollout.json").write_text(json.dumps(rep, indent=1))
                results["onset_rollout_report_only"] = rep
            except Exception as e:  # noqa: BLE001
                results["onset_rollout_error"] = f"{type(e).__name__}: {e}"
        results["status"] = "complete"
    except (Abort, T5.Stage1Timeout) as e:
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
