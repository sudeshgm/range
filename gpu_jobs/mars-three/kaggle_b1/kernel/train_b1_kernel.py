from __future__ import annotations

# AUTO-BUILT by kaggle_b1/build_kernel.py: do not edit; edit mirror_tied_model.py / train_b1.py and rebuild.
# mirror_tied_model.py sha256 c2cce4d085f9a2408aace787c20c8db7d66717567d08a480f7b61f35aff2d89d
import sys as _sys
import types as _types
_MT_SRC = r'''"""B1 mirror-tied planner: the model classes, shared by adapters/mirror_tied.py (Range lap) and kaggle_b1/train_b1.py (training).

Spec: Idea Creator's range_iter/r4_b1_mirror_spec_20261216.md (reference head and property tests: r4_b1/mt_head.py, copied here
without changes to the maths). Sudesh, 16 Dec 2026 00:31 IST: "A mirror-symmetric architecture counts as in the model".

    a = T(S)                       T = frozen public trunk (DINOv2 ViT-S/14), no grad
    b = T(F S)                     the same T on the horizontally flipped input
    P(S, u) = 1/2 [ g(a, u) + M g(b, M u) ]      g = the one trainable head, weights shared by both terms

F flips the whole stitched image [l0 | f0 | r0] (= flip each camera and swap l0 / r0 because the crops are symmetric).
M on status u = [cmd(L, S, R, U), vx, vy, ax, ay]: cmd -> (R, S, L, U), vy -> -vy, ay -> -ay. M on a plan (x, y, h) -> (x, -y, -h).
Because M is an involution, P(F S, M u) = M P(S, u) for ANY weights of g and ANY trunk T (the property tests prove it with a trunk
that has a built-in side bias). symmetric=False is the CONTROL arm (a single branch, no symmetrisation); a checkpoint says which one
it is, the Range loop never chooses.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STITCH_H, STITCH_W = 256, 1024      # LTF stitch [l0 272 | f0 480 | r0 272] x 256
TRUNK_H, TRUNK_W = 252, 1008        # 18 x 72 patches of 14 px; plain bilinear resize commutes with the flip
GRID_H, GRID_W = 9, 36              # after 2 x 2 pooling
TRUNK_DIM = 384
TRUNK_MODEL = "vit_small_patch14_dinov2.lvd142m"


def mirror_status(u: torch.Tensor) -> torch.Tensor:
    cmd, vx, vy, ax, ay = u[..., :4], u[..., 4:5], u[..., 5:6], u[..., 6:7], u[..., 7:8]
    cmd_m = torch.stack([cmd[..., 2], cmd[..., 1], cmd[..., 0], cmd[..., 3]], -1)
    return torch.cat([cmd_m, vx, -vy, ax, -ay], -1)


def mirror_plan(p: torch.Tensor) -> torch.Tensor:  # (B, N, 3)
    return torch.stack([p[..., 0], -p[..., 1], -p[..., 2]], -1)


class Head(nn.Module):
    """g(tokens, status) -> (B, 8, 3) plan (per-pose deltas cumulated, like LTFv7's delta head). About 4 M parameters."""

    def __init__(self, c_in: int = TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, GRID_H * GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 3)

    def forward(self, tok: torch.Tensor, u: torch.Tensor) -> torch.Tensor:  # tok (B, 324, C), u (B, 8)
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
        return torch.cumsum(self.out(h), 1)


class MirrorTied(nn.Module):
    def __init__(self, trunk: nn.Module | None, head: Head, symmetric: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, symmetric

    def combine(self, a: torch.Tensor, b: torch.Tensor | None, u: torch.Tensor) -> torch.Tensor:
        """From trunk tokens of S (a) and of F S (b): the symmetrised plan (or the single branch g(a, u) when not symmetric)."""
        if not self.symmetric:
            return self.head(a.float(), u)
        return 0.5 * (self.head(a.float(), u) + mirror_plan(self.head(b.float(), mirror_status(u))))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """stitch (B, 3, 252, 1008) normalised; u (B, 8)."""
        with torch.no_grad():
            a = self.trunk(stitch)
            b = self.trunk(torch.flip(stitch, dims=[-1])) if self.symmetric else None
        return self.combine(a, b, u)


def stitch_to_trunk_input(stitch01: torch.Tensor) -> torch.Tensor:
    """(B, 3, 256, 1024) in [0, 1] -> bilinear (252, 1008) + ImageNet mean / std. Every step commutes with the horizontal flip."""
    x = F.interpolate(stitch01, size=(TRUNK_H, TRUNK_W), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class Dinov2Trunk(nn.Module):
    """Frozen DINOv2 ViT-S/14 (timm, Apache-2.0): patch tokens of a 252 x 1008 image, 2 x 2 average-pooled to 9 x 36 = 324 tokens."""

    def __init__(self, weights_file: str | None):
        super().__init__()
        import timm

        overlay = {"file": str(weights_file)} if weights_file else {}
        self.vit = timm.create_model(TRUNK_MODEL, pretrained=bool(weights_file), pretrained_cfg_overlay=overlay,
                                     img_size=(TRUNK_H, TRUNK_W), num_classes=0)
        self.eval().requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]  # (B, 18 * 72, 384)
        t = t.transpose(1, 2).reshape(x.shape[0], TRUNK_DIM, TRUNK_H // 14, TRUNK_W // 14)
        return F.avg_pool2d(t, 2).flatten(2).transpose(1, 2)               # (B, 324, 384)


# --------------------------------------------------------------------------------------------------- recovery labels (S1)
def smoothstep(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0, 1)
    return t * t * (3 - 2 * t)


def perturb_target(plan: torch.Tensor, dt: float, dyaw_rad: float, dlat_m: float, t_rec: float = 3.0) -> torch.Tensor:
    """plan (N, 3) x, y, h in the ORIGINAL ego frame at dt, 2 dt, ...; the rover is moved dlat_m to the LEFT and yawed dyaw_rad to the
    LEFT. Returns the recovery target in the NEW ego frame: q = R(-dyaw)(p - (0, dlat)); target = q - (1 - w) q0, w = smoothstep(t / t_rec)."""
    n = plan.shape[0]
    t = dt * torch.arange(1, n + 1, dtype=plan.dtype)
    c, s = math.cos(-dyaw_rad), math.sin(-dyaw_rad)
    xy = plan[:, :2] - torch.tensor([0.0, dlat_m], dtype=plan.dtype)
    q = torch.stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]], -1)
    h = plan[:, 2] - dyaw_rad
    q0 = torch.tensor([c * 0 - s * (-dlat_m), s * 0 + c * (-dlat_m)], dtype=plan.dtype)  # the original ego origin in the new frame
    w = smoothstep(t / t_rec)[:, None]
    return torch.cat([q - (1 - w) * q0, (h - (1 - w[:, 0]) * (-dyaw_rad))[:, None]], -1)
'''
_mt = _types.ModuleType('mirror_tied_model')
exec(compile(_MT_SRC, 'mirror_tied_model.py', 'exec'), _mt.__dict__)
_sys.modules['mirror_tied_model'] = _mt

#!/usr/bin/env python3
"""B1 go/no-go training kernel (Idea Creator's range_iter/r4_b1_mirror_spec_20261216.md, sections 5 and 8.1). Kaggle T4, about 2 T4-hours.

PUBLIC DATA ONLY: OpenScene v1.1 mini (HF OpenDriveLab/OpenScene, cc-by-nc-sa-4.0, not gated), downloaded INSIDE the kernel, camera shard by
camera shard (only CAM_F0 / CAM_L0 / CAM_R0 are extracted, the shard is deleted after its frames are cached). Nothing from Range, Mars or
our scenes is read, used for training, tuning or checkpoint choice. The trunk is frozen public DINOv2 ViT-S/14 (timm, pinned revision).
Do not run it on this box: Kaggle through GPU Bot (the built single file is kaggle_b1/kernel/train_b1_kernel.py, see README.md).

  step 0  download mini metadata, time 200 stitches through the trunk, VRAM          -> results.json["step0"]
  step 1  per camera shard: download, extract, cache trunk tokens of {orig, 2 perturbed} x {plain, flipped} for train frames, and
          {orig} (+ 8 fixed perturbations on near-straight STRAIGHT frames) x {plain, flipped} for held-out frames
  step 2  train 3 arms on the cache:  A = symmetric + S0 (plain labels), B = symmetric + S1 (recovery labels), C = control: the same head,
          single branch (no symmetrisation) + S1.  AdamW 3e-4, cosine, 30 epochs, batch 128, L1 x, y + 0.5 L1 heading.  No checkpoint
          selection: the last epoch is kept.
  step 3  offline checks 1-5 of the spec on the held-out logs                          -> results.json["arms"][arm]["checks"]
Outputs in /kaggle/working: head_A.pt head_B.pt head_C.pt (format mirror_tied-v1, strict-loadable by adapters/mirror_tied.py), results.json, log.txt.
Split by LOG, never by frame: a log is held out when sha1(log name) % 4 == 0 (about 16 of 64).

Environment knobs: B1_MAX_TRAIN (4000), B1_MAX_HELD (1000), B1_BUDGET_MIN (75, wall minutes for steps 0-1), B1_EPOCHS (30), B1_SHARDS (comma list, default 0..31).
"""


import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT

HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1"
META_URL = f"{HF}/openscene_metadata_mini.tgz"
SHARD_URL = HF + "/openscene_sensor_mini_camera/openscene_sensor_mini_camera_{i}.tgz"
TRUNK_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
TRUNK_URL = f"https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/{TRUNK_REVISION}/model.safetensors"
TRUNK_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
CAMS = ("CAM_L0", "CAM_F0", "CAM_R0")
N_POSE, DT = 8, 0.5
# NAVSIM rig medians (registry.py NAVSIM_RIG; official OpenScene metadata): forward, left, up(ego), yaw_deg(left+), pitch_deg(down+)
RIG = {"CAM_F0": (1.656, -0.012, 1.523, -0.02, 1.45), "CAM_L0": (1.641, 0.146, 1.521, 54.90, 0.84), "CAM_R0": (1.626, -0.162, 1.525, -55.46, 0.41)}
K_FULL = np.array([[1545.0, 0, 960], [0, 1545.0, 560], [0, 0, 1]])
EGO_ORIGIN_HEIGHT = 0.35  # rear-axle centre above ground (registry.py NAVSIM_EGO_ORIGIN_HEIGHT)
# quarter scale (decode with IMREAD_REDUCED_COLOR_4: 480 x 270) then crop to the ltfv7 stitch layout: l0 / r0 272 x 256, f0 480 x 256
CROP = {"CAM_L0": (7, 263, 104, 376), "CAM_F0": (7, 263, 0, 480), "CAM_R0": (7, 263, 104, 376)}
WORK = Path(os.environ.get("B1_OUT", "/kaggle/working"))
TMP = Path(os.environ.get("B1_TMP", "/kaggle/temp" if Path("/kaggle/temp").exists() else "/tmp/b1_tmp"))
T0 = time.time()
LOG_LINES: list[str] = []


def log(*a):
    line = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG_LINES.append(line)


# ------------------------------------------------------------------------------------------------- geometry: S1 perturbation
def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def cam_to_ego(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (columns: camera right, down, forward in the ego frame) and position of a rig camera. Roll ignored (rig note)."""
    fwd, left, up, yaw, pitch = RIG[name]
    y, p = math.radians(yaw), math.radians(pitch)
    z = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)])
    x = np.array([math.sin(y), -math.cos(y), 0.0])
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1), np.array([fwd, left, up])


def perturb_homography(name: str, dyaw: float, dlat: float, scale: float = 0.25) -> np.ndarray:
    """Pixel map (source image -> image after the rover moved dlat m LEFT and yawed dyaw rad LEFT) at the given image scale.
    Yaw: rotation about the ego vertical (a pure camera rotation, exact for any scene). Lateral: ground-plane homography (plane z = -0.35 m in
    ego, valid on road surface only; upright objects are distorted: an approximation, spec section 5)."""
    r, c = cam_to_ego(name)
    t = np.array([0.0, dlat, 0.0])
    rr = r.T @ rz(-dyaw) @ r
    tau = -(r.T @ rz(-dyaw) @ t)
    n_c = r.T @ np.array([0.0, 0.0, 1.0])           # ground normal (up) in camera coordinates
    h_cam = c[2] + EGO_ORIGIN_HEIGHT                # camera height above the ground
    n = n_c / (-h_cam)                               # n . p = 1 for ground points
    k = K_FULL.copy() * np.array([[scale], [scale], [1.0]])
    return k @ (rr + np.outer(tau, n)) @ np.linalg.inv(k)


def stitch_from_files(paths: dict[str, str], dyaw: float = 0.0, dlat: float = 0.0) -> np.ndarray:
    """(256, 1024, 3) uint8 RGB l0 | f0 | r0 at the ltfv7 layout (decoded 4x reduced, close to INTER_AREA), optionally perturbed."""
    import cv2

    outs = []
    for cam in CAMS:
        img = cv2.imread(paths[cam], cv2.IMREAD_REDUCED_COLOR_4)
        if img is None or img.shape[:2] != (270, 480):
            raise ValueError(f"{paths[cam]}: unexpected image {None if img is None else img.shape}")
        if dyaw or dlat:
            img = cv2.warpPerspective(img, perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = CROP[cam]
        outs.append(img[r0:r1, c0:c1, ::-1])
    st = np.concatenate(outs, 1)
    assert st.shape == (256, 1024, 3)
    return np.ascontiguousarray(st)


# ------------------------------------------------------------------------------------------------------ data: OpenScene pickles
def quat_yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_samples(frames: list[dict], log_name: str) -> list[dict]:
    """One sample per frame that has N_POSE later frames: status u (8), future plan (8, 3) in the ego frame of that frame (x, y, heading),
    the three image keys. Frames are 0.5 s apart in the OpenScene metadata (NAVSIM's interval_length)."""
    out = []
    pose = [(float(f["ego2global_translation"][0]), float(f["ego2global_translation"][1]), quat_yaw(f["ego2global_rotation"])) for f in frames]
    for i, f in enumerate(frames):
        if i + N_POSE >= len(frames):
            break
        x0, y0, h0 = pose[i]
        c, s = math.cos(-h0), math.sin(-h0)
        plan = []
        for j in range(1, N_POSE + 1):
            xj, yj, hj = pose[i + j]
            dx, dy = xj - x0, yj - y0
            plan.append((c * dx - s * dy, s * dx + c * dy, wrap(hj - h0)))
        cmd = np.asarray(f["driving_command"], dtype=np.float32)
        dyn = np.asarray(f["ego_dynamic_state"], dtype=np.float32)  # vx, vy, ax, ay
        if cmd.shape != (4,) or dyn.shape[0] < 4:
            continue
        keys = {cam: (log_name, cam, Path(str(f["cams"][cam]["data_path"])).name) for cam in CAMS}
        out.append({"token": f["token"], "log": log_name, "u": np.concatenate([cmd, dyn[:4]]), "plan": np.asarray(plan, dtype=np.float32), "keys": keys})
    return out


def is_held_out(log_name: str) -> bool:
    return int(hashlib.sha1(log_name.encode()).hexdigest(), 16) % 4 == 0


# ----------------------------------------------------------------------------------------------------------------- downloads
def run(cmd: str):
    log("$", cmd[:160])
    subprocess.run(cmd, shell=True, check=True)


def download_trunk(dst: Path) -> Path:
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        run(f"curl -sfL --retry 3 -o {dst} {TRUNK_URL}")
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    assert h == TRUNK_SHA256, f"trunk sha256 {h}"
    return dst


def fetch_metadata() -> dict[str, list[dict]]:
    d = TMP / "meta"
    d.mkdir(parents=True, exist_ok=True)
    if not list(d.rglob("*.pkl")):
        run(f"curl -sfL --retry 3 -o {TMP}/meta.tgz {META_URL} && tar -xzf {TMP}/meta.tgz -C {d} --wildcards '*meta_datas/mini/*.pkl' && rm {TMP}/meta.tgz")
    logs = {}
    for p in sorted(d.rglob("*.pkl")):
        with open(p, "rb") as fh:
            logs[p.stem] = pickle.load(fh)
    log(f"metadata: {len(logs)} logs, {sum(len(v) for v in logs.values())} frames, {sum(is_held_out(k) for k in logs)} held-out logs")
    return logs


def fetch_shard(i: int) -> dict[tuple[str, str, str], str]:
    """Download camera shard i, extract only the three cameras, delete the archive, return {(log, cam, file): path}."""
    blobs = TMP / f"blobs_{i}"
    shutil.rmtree(blobs, ignore_errors=True)
    blobs.mkdir(parents=True)
    arc = TMP / f"shard_{i}.tgz"
    run(f"curl -sfL --retry 3 -o {arc} {SHARD_URL.format(i=i)}")
    run(f"tar -xzf {arc} -C {blobs} --wildcards '*CAM_F0*' '*CAM_L0*' '*CAM_R0*'")
    arc.unlink()
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    log(f"shard {i}: {len(idx)} images kept")
    return idx


# ---------------------------------------------------------------------------------------------------------------- features
class Featurizer:
    def __init__(self, trunk_file: Path, device: str):
        self.dev = device
        self.half = device == "cuda"
        self.trunk = MT.Dinov2Trunk(str(trunk_file)).to(device).eval()
        if self.half:
            self.trunk.half()
        self.pool = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 2)))

    @torch.no_grad()
    def tokens(self, stitches: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 stitches -> fp16 CPU tokens (n, 324, 384) of S and of the flipped S (the flip is applied after the resize, as in the model)."""
        x = torch.from_numpy(np.stack(stitches)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = MT.stitch_to_trunk_input(x)
        x = x.half() if self.half else x
        return self.trunk(x).cpu(), self.trunk(torch.flip(x, dims=[-1])).cpu()


class Cache:
    """Feature cache, one row per (frame, condition). Perturbed rows carry their (dyaw rad, dlat m); original rows carry 0, 0."""

    def __init__(self):
        self.a, self.b, self.u, self.y, self.frame, self.dyaw, self.dlat, self.split = [], [], [], [], [], [], [], []
        self.stitches: list[np.ndarray] = []  # the first 100 held-out original stitches, for the full-trunk oddness check

    def add(self, a, b, u, y, frame, split, dyaw, dlat):
        self.a.append(a); self.b.append(b); self.u.append(u); self.y.append(y); self.frame.append(frame)
        self.split.append(split); self.dyaw.append(dyaw); self.dlat.append(dlat)

    def tensors(self) -> dict:
        return {"a": torch.stack(self.a), "b": torch.stack(self.b), "u": torch.from_numpy(np.stack(self.u)).float(),
                "y": torch.from_numpy(np.stack(self.y)).float(), "frame": torch.tensor(self.frame), "split": torch.tensor(self.split),
                "dyaw": torch.tensor(self.dyaw).float(), "dlat": torch.tensor(self.dlat).float()}


FIXED_PERTURB = [(math.radians(d), 0.0) for d in (-3, -2, 2, 3)] + [(0.0, m) for m in (-1.0, -0.5, 0.5, 1.0)]


def near_straight(s: dict) -> bool:
    p = s["plan"]
    return bool(s["u"][1] == 1.0 and abs(p[7, 1]) < 0.5 and abs(p[7, 2]) < 0.05 and p[7, 0] > 2.0)


def cache_frames(feat: Featurizer, idx, samples: list[dict], cache: Cache, rng: np.random.Generator, frame_counter: list[int], bs: int = 32):
    """Compute and cache every condition of the given samples (their images are all present)."""
    jobs = []  # (sample, split, dyaw, dlat, frame id)
    for s in samples:
        held = is_held_out(s["log"])
        fid = frame_counter[0]
        frame_counter[0] += 1
        jobs.append((s, 1 if held else 0, 0.0, 0.0, fid))
        if held:
            if near_straight(s):
                jobs += [(s, 1, dy, dl, fid) for dy, dl in FIXED_PERTURB]
        else:
            for _ in range(2):  # S1: two perturbations per frame; uniform on symmetric intervals, so both signs are equally likely
                jobs.append((s, 0, float(rng.uniform(-3, 3)) * math.pi / 180, float(rng.uniform(-1, 1)), fid))
    for k in range(0, len(jobs), bs):
        chunk = jobs[k:k + bs]
        stitches = list(feat.pool.map(lambda j: stitch_from_files({c: idx[j[0]["keys"][c]] for c in CAMS}, j[2], j[3]), chunk))
        a, b = feat.tokens(stitches)
        for n, (s, split, dy, dl, fid) in enumerate(chunk):
            cache.add(a[n], b[n], s["u"], s["plan"], fid, split, dy, dl)
            if split == 1 and dy == 0 and dl == 0 and len(cache.stitches) < 100:
                cache.stitches.append(stitches[n])


# ---------------------------------------------------------------------------------------------------------------------- training
def perturbed_label(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    return torch.stack([MT.perturb_target(y[i], DT, float(dyaw[i]), float(dlat[i])) if (dyaw[i] != 0 or dlat[i] != 0) else y[i] for i in range(y.shape[0])])


def loss_fn(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (p[..., :2] - y[..., :2]).abs().mean() + 0.5 * (p[..., 2] - y[..., 2]).abs().mean()


@torch.no_grad()
def predict(model: MT.MirrorTied, data: dict, ids: torch.Tensor, u: torch.Tensor | None, device: str, flip: bool = False) -> torch.Tensor:
    out = []
    for k in range(0, len(ids), 256):
        j = ids[k:k + 256]
        uu = (data["u"][j] if u is None else u[k:k + 256]).to(device)
        a, b = data["a"][j].to(device), data["b"][j].to(device)
        if flip:  # the mirrored scene: the tokens of F S are b (and of S are a), the status is mirrored
            a, b, uu = b, a, MT.mirror_status(uu)
        out.append(model.combine(a, b, uu).cpu())
    return torch.cat(out)


def train_arm(arm: str, data: dict, symmetric: bool, use_s1: bool, epochs: int, device: str, seed: int = 0) -> tuple[MT.Head, list[dict]]:
    torch.manual_seed(seed)
    head = MT.Head().to(device)
    model = MT.MirrorTied(None, head, symmetric=symmetric)
    plain = (data["dyaw"] == 0) & (data["dlat"] == 0)
    ids = torch.nonzero((data["split"] == 0) & (torch.ones_like(plain) if use_s1 else plain)).flatten()
    a, b, u = data["a"][ids].to(device), data["b"][ids].to(device), data["u"][ids].to(device)
    y = perturbed_label(data["y"][ids], data["dyaw"][ids], data["dlat"][ids]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    bs = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, math.ceil(len(ids) / bs)))
    held = torch.nonzero((data["split"] == 1) & plain).flatten()
    hist = []
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(ids), device=device)
        tot = 0.0
        for k in range(0, len(ids), bs):
            j = perm[k:k + bs]
            loss = loss_fn(model.combine(a[j], b[j], u[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(j)
        head.eval()
        ev = float(loss_fn(predict(model, data, held, None, device), data["y"][held])) if len(held) else float("nan")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(ids), "held_l1": ev})
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"arm {arm} epoch {ep + 1}/{epochs}: train {tot / len(ids):.4f} held {ev:.4f} ({len(ids)} train rows)")
    return head, hist


# ----------------------------------------------------------------------------------------------------------------- offline checks
def offline_checks(head: MT.Head, symmetric: bool, data: dict, device: str, trunk: torch.nn.Module | None, stitches: list[np.ndarray]) -> dict:
    model = MT.MirrorTied(trunk, head, symmetric=symmetric).eval()
    res: dict = {}
    plain = (data["dyaw"] == 0) & (data["dlat"] == 0)
    held0 = torch.nonzero((data["split"] == 1) & plain).flatten()
    if len(held0) == 0:
        return {"error": "no held-out frames cached"}
    # 1 oddness: on cached tokens (the head arithmetic) and, with the real trunk, through full forward passes (fp32 trunk, fp16 trunk)
    h200 = held0[:200]
    res["1_oddness_cached"] = float((predict(model, data, h200, None, device, flip=True) - MT.mirror_plan(predict(model, data, h200, None, device))).abs().max())
    if trunk is not None and stitches:
        x = MT.stitch_to_trunk_input(torch.from_numpy(np.stack(stitches)).to(device).permute(0, 3, 1, 2).float() / 255.0)
        u = data["u"][held0[:len(x)]].to(device)
        with torch.no_grad():
            for name in ("fp32", "fp16") if device == "cuda" else ("fp32",):
                tr, xx = (trunk.float(), x) if name == "fp32" else (trunk.half(), x.half())
                m = MT.MirrorTied(tr, head, symmetric=symmetric).eval()
                res[f"1_oddness_full_trunk_{name}"] = float((m(torch.flip(xx, dims=[-1]), MT.mirror_status(u)).float() - MT.mirror_plan(m(xx, u).float())).abs().max())
    # 2 command order: y at 4 s (pose index 7), frames whose human path is clearly not straight (|y 4 s| > 1 m)
    ns = held0[data["y"][held0, 7, 1].abs() > 1.0]
    if len(ns):
        ys = {}
        for nm, c in (("L", 0), ("S", 1), ("R", 2)):
            u = data["u"][ns].clone()
            u[:, :4] = 0
            u[:, c] = 1
            ys[nm] = predict(model, data, ns, u, device)[:, 7, 1]
        ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"]) & ((ys["L"] - ys["R"]) > 2.0)
        res["2_command_order_pass_frac"] = float(ok.float().mean())
        res["2_frames"] = int(len(ns))
    # 3 straight bias on STRAIGHT frames with a near-straight human path
    st = held0[(data["u"][held0, 1] == 1) & (data["y"][held0, 7, 1].abs() < 0.5) & (data["y"][held0, 7, 2].abs() < 0.05) & (data["y"][held0, 7, 0] > 2.0)]
    if len(st):
        res["3_straight_mean_y4s"] = float(predict(model, data, st, None, device)[:, 7, 1].mean())
        res["3_straight_mean_y4s_of_mirrored_frames_mapped_back"] = float(MT.mirror_plan(predict(model, data, st, None, device, flip=True))[:, 7, 1].mean())
        res["3_frames"] = int(len(st))
    # 4 restoring: the fixed perturbations of those frames. R = response / label response (about 1 for a perfect restoring plan).
    base = {int(data["frame"][i]): i for i in held0.tolist()}
    pert = {}
    for nm, mask in (("yaw+", data["dyaw"] > 0), ("yaw-", data["dyaw"] < 0), ("lat+", data["dlat"] > 0), ("lat-", data["dlat"] < 0)):
        rows = [r for r in torch.nonzero((data["split"] == 1) & mask).flatten().tolist() if int(data["frame"][r]) in base]
        if not rows:
            continue
        rt = torch.tensor(rows)
        p0 = predict(model, data, torch.tensor([base[int(data["frame"][r])] for r in rows]), None, device)
        pp = predict(model, data, rt, None, device)
        if nm.startswith("lat"):
            r = (pp[:, 5, 1] - p0[:, 5, 1]) / (-data["dlat"][rt])      # y at 3 s (pose index 5)
        else:
            r = (pp[:, 5, 2] - p0[:, 5, 2]) / (-data["dyaw"][rt])      # heading at 3 s
        pert[nm] = {"n": len(rows), "sign_correct_frac": float((r > 0).float().mean()), "median_R": float(r.median())}
    res["4_restoring"] = pert
    # 5 over-turn: curvature over the first 2 s (pose index 3) of the plan over the human one, RIGHT-command frames with |human curvature| > 0.02 /m
    rt = held0[data["u"][held0, 2] == 1]
    if len(rt):
        def kappa(pl):
            seg = torch.cat([pl[:, :1, :2], pl[:, 1:4, :2] - pl[:, :3, :2]], 1).norm(dim=-1).sum(-1).clamp_min(0.5)
            return pl[:, 3, 2] / seg
        kh, kp = kappa(data["y"][rt]), kappa(predict(model, data, rt, None, device))
        m = kh.abs() > 0.02
        if m.any():
            res["5_overturn_ratio_q25_q50_q75"] = [float(v) for v in torch.quantile(kp[m] / kh[m], torch.tensor([0.25, 0.5, 0.75]))]
            res["5_frames"] = int(m.sum())
    res["held_ade_xy_m"] = float((predict(model, data, held0, None, device)[..., :2] - data["y"][held0][..., :2]).norm(dim=-1).mean())
    return res


def save_head(path: Path, head: MT.Head, symmetric: bool, arm: str, meta: dict):
    torch.save({"format": "mirror_tied-v1", "state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "symmetric": symmetric, "arm": arm,
                "trunk": {"model": MT.TRUNK_MODEL, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256}, "train": meta}, path)


def train_and_check(data: dict, feat_trunk, stitches, device: str, epochs: int, n_train: int, results: dict):
    meta = {"data": "OpenScene v1.1 mini (OpenDriveLab/OpenScene, cc-by-nc-sa-4.0), public, no Range or Mars data", "train_frames": n_train, "epochs": epochs,
            "recipe": "spec section 5; L1 x,y + 0.5 L1 heading; AdamW 3e-4 cosine; batch 128; last epoch kept", "research_only": True}
    results["arms"] = {}
    for arm, (sym, s1) in {"A": (True, False), "B": (True, True), "C": (False, True)}.items():
        head, hist = train_arm(arm, data, sym, s1, epochs, device)
        save_head(WORK / f"head_{arm}.pt", head, sym, arm, {**meta, "s1_recovery_labels": s1})
        chk = offline_checks(head, sym, data, device, feat_trunk, stitches)
        results["arms"][arm] = {"symmetric": sym, "s1": s1, "history": hist, "checks": chk}
        log(f"arm {arm} checks: {json.dumps(chk)[:1200]}")
        (WORK / "results.json").write_text(json.dumps(results, indent=1))


# ------------------------------------------------------------------------------------------------------------------------ main
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    max_train, max_held = int(os.environ.get("B1_MAX_TRAIN", 4000)), int(os.environ.get("B1_MAX_HELD", 1000))
    budget, epochs = float(os.environ.get("B1_BUDGET_MIN", 75)), int(os.environ.get("B1_EPOCHS", 30))
    shards = [int(s) for s in os.environ.get("B1_SHARDS", ",".join(str(i) for i in range(32))).split(",")]
    results: dict = {"device": device, "torch": torch.__version__, "env": {"max_train": max_train, "max_held": max_held, "epochs": epochs}}
    trunk_file = download_trunk(TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors")
    logs = fetch_metadata()
    samples_by_log = {k: build_samples(v, k) for k, v in logs.items()}
    feat = Featurizer(trunk_file, device)
    rng = np.random.default_rng(0)
    cache, counter = Cache(), [0]
    n_train = n_held = 0
    done: set[str] = set()
    for i in shards:
        if (time.time() - T0) / 60 > budget or (n_train >= max_train and n_held >= max_held):
            break
        idx = fetch_shard(i)
        todo = []
        for lg, ss in samples_by_log.items():
            held = is_held_out(lg)
            for s in ss:
                if s["token"] in done or not all(s["keys"][c] in idx for c in CAMS):
                    continue
                if (held and n_held >= max_held) or (not held and n_train >= max_train):
                    continue
                todo.append(s)
                done.add(s["token"])
                n_held += held
                n_train += not held
        if "step0" not in results and todo:  # step 0: time 200 stitches through the trunk (two passes each, image decode included) and the VRAM
            t = time.time()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for k in range(0, min(200, len(todo)), 32):
                feat.tokens([stitch_from_files({c: idx[s["keys"][c]] for c in CAMS}) for s in todo[k:min(k + 32, 200)]])
            n = min(200, len(todo))
            results["step0"] = {"stitches": n, "seconds": time.time() - t, "s_per_stitch": (time.time() - t) / n,
                                "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None}
            log("step0", results["step0"])
        cache_frames(feat, idx, todo, cache, rng, counter)
        shutil.rmtree(TMP / f"blobs_{i}", ignore_errors=True)
        log(f"after shard {i}: train frames {n_train}, held-out frames {n_held}, cached rows {len(cache.a)}")
    data = cache.tensors()
    results["cache"] = {"rows": len(cache.a), "train_frames": n_train, "held_frames": n_held, "gib_fp16": (data["a"].numel() + data["b"].numel()) * 2 / 2**30,
                        "held_logs": sorted(k for k in logs if is_held_out(k))}
    train_and_check(data, feat.trunk, cache.stitches, device, epochs, n_train, results)
    results["wall_minutes"] = (time.time() - T0) / 60
    (WORK / "results.json").write_text(json.dumps(results, indent=1))
    (WORK / "log.txt").write_text("\n".join(LOG_LINES))
    log("done")


if __name__ == "__main__":
    main()
