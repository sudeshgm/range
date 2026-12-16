from __future__ import annotations

# AUTO-BUILT by kaggle_d1/build_kernel.py: do not edit; edit the sources and rebuild.
import sys as _sys
import types as _types

# mirror_tied_model.py sha256 c2cce4d085f9a2408aace787c20c8db7d66717567d08a480f7b61f35aff2d89d
_SRC = r'''"""B1 mirror-tied planner: the model classes, shared by adapters/mirror_tied.py (Range lap) and kaggle_b1/train_b1.py (training).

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
_m = _types.ModuleType('mirror_tied_model')
_m.__file__ = 'mirror_tied_model.py'
exec(compile(_SRC, 'mirror_tied_model.py', 'exec'), _m.__dict__)
_sys.modules['mirror_tied_model'] = _m

# heading_mem_model.py sha256 45a8f24a2e7c497f531e51f31f5371b4b5731b2631d87a76b6607047e332fab1
_SRC = r'''"""D1 v2 "heading-memory" planner: B1's mirror-tied model + a heading-reference memory inside the model.

Spec: Idea Creator's range_iter/r5_designs_20261216.md, D1 + "REVISION v2" (D3 dropped by Sudesh, 16 Dec 2026 20:26 IST: no road
edges / markings). Sudesh 16 Dec 20:35 IST (relayed): "If the model knows the general direction it should try to steer back".
Shared with B1 (mirror_tied_model.py, imported, not copied): frozen DINOv2 ViT-S/14 trunk, the ltfv7 stitch, mirror helpers.

    a = T(S),  b = T(F S)
    P(S, u, m) = 1/2 [ g(a, u, m) + M g(b, M u, M m) ]

m = the heading-memory token, computed ONLY from allowed inputs (turn command, ego yaw rate, ego speed) since the last command change:
    dpsi   measured heading change since the command onset (integral of yaw rate), left +
    (xa, ya) dead-reckoned position since the onset, in the ONSET ego frame
    (xi, yi) position of the INTENDED line: the onset pose driven with the same speed along the intended heading
    t      time since the onset
The intended heading (relative to the onset heading) is
    STRAIGHT / unknown: 0
    LEFT  (+1) / RIGHT (-1):  s * min(PRIOR_RATE * t, PRIOR_CAP)  +  PRIOR_FOLLOW * (dpsi - s * min(PRIOR_RATE * t, PRIOR_CAP))
BOUNDED TURN PRIOR (the Hellas route sends RIGHT for long stretches, sometimes for the whole lap): the open-loop part of the prior,
s * PRIOR_RATE * t, SATURATES at PRIOR_CAP = 45 deg after PRIOR_CAP / PRIOR_RATE = 4.5 s, so it can never ask for an unbounded turn.
After saturation the intended heading slowly follows the MEASURED heading with weight PRIOR_FOLLOW = 0.5 (a bounded blend, it cannot
run away either): on a long curve the reference turns along with the rover instead of pulling it back to a fixed 45 deg, while half of
any heading deviation from the reference is still seen as an error to steer back from. Both parts are odd in s, so the mirror
(LEFT <-> RIGHT, yaw rate -> -yaw rate) maps the memory to its mirror exactly.
Token (7): [heading error (intended - measured, current ego frame), lateral offset from the intended line (left +), sin / cos of the
measured heading change, time since onset (capped at 30 s), speed, |prior|]. Odd entries (0, 1, 2) change sign under the mirror.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

import mirror_tied_model as MT

PRIOR_RATE = math.radians(10.0)   # rad/s, open-loop turn-rate prior for LEFT / RIGHT
PRIOR_CAP = math.radians(45.0)    # rad, the open-loop prior saturates here (after 4.5 s)
PRIOR_FOLLOW = 0.5                # after saturation the intended heading follows the measured heading with this weight
T_CAP = 30.0                      # s, time-since-onset feature cap
MEM_DIM = 7
RAW_DIM = 5                       # recurrent state: dpsi, xa, ya, xi, yi (t carried separately)
DT_CALL = 0.5                     # s between model calls / OpenScene frames (NAVSIM interval)


def command_sign(cmd: torch.Tensor) -> torch.Tensor:
    """cmd (..., 4) one-hot (left, straight, right, unknown) -> +1 LEFT, -1 RIGHT, 0 otherwise."""
    return cmd[..., 0] - cmd[..., 2]


def intended_heading(sign: torch.Tensor, t: torch.Tensor, dpsi: torch.Tensor) -> torch.Tensor:
    ramp = torch.clamp(PRIOR_RATE * t, max=PRIOR_CAP)
    base = sign * ramp
    return base + PRIOR_FOLLOW * (dpsi - base) * (sign != 0).to(dpsi.dtype)


def memory_token(raw: torch.Tensor, t: torch.Tensor, speed: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """raw (..., 5) = dpsi, xa, ya, xi, yi; t (...), speed (...), cmd (..., 4) -> token (..., MEM_DIM)."""
    dpsi, xa, ya, xi, yi = (raw[..., i] for i in range(5))
    phi = intended_heading(command_sign(cmd), t, dpsi)
    dx, dy = xa - xi, ya - yi
    head_err = torch.atan2(torch.sin(phi - dpsi), torch.cos(phi - dpsi))
    # signed distance from the intended line: offset along the LEFT normal of the intended heading (onset frame), left +
    lat = -torch.sin(phi) * dx + torch.cos(phi) * dy
    return torch.stack([head_err, lat, torch.sin(dpsi), torch.cos(dpsi), torch.clamp(t, max=T_CAP) / T_CAP, speed / 10.0,
                        phi.abs()], -1)


def mirror_raw(raw: torch.Tensor) -> torch.Tensor:
    """Mirror of the recurrent state: heading change and both lateral positions change sign."""
    return torch.stack([raw[..., 0] * -1, raw[..., 1], raw[..., 2] * -1, raw[..., 3], raw[..., 4] * -1], -1)


def mirror_token(tok: torch.Tensor) -> torch.Tensor:
    sgn = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=tok.dtype, device=tok.device)
    return tok * sgn


def perturb_raw(raw: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """The rover is moved dlat m LEFT and yawed dyaw rad LEFT (B1 convention). Its dead-reckoned pose changes, the intended line does
    not: dpsi += dyaw; (xa, ya) += dlat * left axis of the NEW heading in the onset frame = dlat * (-sin dpsi', cos dpsi')."""
    dpsi = raw[..., 0] + dyaw
    xa = raw[..., 1] - dlat * torch.sin(dpsi)
    ya = raw[..., 2] + dlat * torch.cos(dpsi)
    return torch.stack([dpsi, xa, ya, raw[..., 3], raw[..., 4]], -1)


class HeadingMemory:
    """Recurrent heading memory for ONE driving sequence (the Range adapter, or one OpenScene log in training). Numpy-free, python floats.

    update(cmd, yaw_rate, speed, dt): call once per model call with the CURRENT command and the ego motion measured over the interval
    since the previous call. Resets (state = 0, t = 0) on the first call and whenever the command changes; otherwise integrates."""

    def __init__(self):
        self.reset()
        self.cmd: tuple | None = None
        self.calls = 0

    def reset(self):
        self.dpsi = self.xa = self.ya = self.xi = self.yi = 0.0
        self.t = 0.0
        self.phi_prev = 0.0

    def update(self, cmd, yaw_rate: float, speed: float, dt: float = DT_CALL) -> bool:
        cmd = tuple(float(v) for v in cmd)
        self.calls += 1
        if self.cmd is None or cmd != self.cmd:
            self.reset()
            self.cmd = cmd
            return True
        s = cmd[0] - cmd[2]
        d0 = self.dpsi
        self.dpsi = d0 + yaw_rate * dt
        hm = 0.5 * (d0 + self.dpsi)
        self.xa += speed * dt * math.cos(hm)
        self.ya += speed * dt * math.sin(hm)
        t0 = self.t
        self.t = t0 + dt
        p0 = self._intended(s, t0, d0)
        p1 = self._intended(s, self.t, self.dpsi)
        pm = 0.5 * (p0 + p1)
        self.xi += speed * dt * math.cos(pm)
        self.yi += speed * dt * math.sin(pm)
        return False

    @staticmethod
    def _intended(s: float, t: float, dpsi: float) -> float:
        base = s * min(PRIOR_RATE * t, PRIOR_CAP)
        return base + (PRIOR_FOLLOW * (dpsi - base) if s != 0 else 0.0)

    def raw(self) -> list[float]:
        return [self.dpsi, self.xa, self.ya, self.xi, self.yi]

    def token(self, speed: float) -> list[float]:
        r = torch.tensor(self.raw())
        return memory_token(r, torch.tensor(self.t), torch.tensor(float(speed)), torch.tensor(self.cmd or (0, 1, 0, 0))).tolist()

    def state(self, speed: float) -> dict:
        tok = self.token(speed)
        s = (self.cmd[0] - self.cmd[2]) if self.cmd else 0.0
        return {"t_since_onset_s": round(self.t, 3), "heading_change_deg": round(math.degrees(self.dpsi), 3),
                "intended_heading_deg": round(math.degrees(self._intended(s, self.t, self.dpsi)), 3),
                "open_loop_prior_deg": round(math.degrees(s * min(PRIOR_RATE * self.t, PRIOR_CAP)), 3),
                "heading_error_deg": round(math.degrees(tok[0]), 3), "lateral_offset_m": round(tok[1], 4),
                "pos_onset_frame": [round(self.xa, 3), round(self.ya, 3)], "intended_pos_onset_frame": [round(self.xi, 3), round(self.yi, 3)],
                "token": [round(v, 5) for v in tok]}


def rollout_log(cmds: list, yaw_rates: list[float], speeds: list[float], dt: float = DT_CALL) -> tuple[torch.Tensor, torch.Tensor]:
    """Training: run HeadingMemory over one log (frame k gets the motion measured between frames k-1 and k) -> raw (N, 5), t (N,)."""
    mem, raws, ts = HeadingMemory(), [], []
    for k in range(len(cmds)):
        mem.update(cmds[k], float(yaw_rates[k]), float(speeds[k]), dt)
        raws.append(mem.raw())
        ts.append(mem.t)
    return torch.tensor(raws, dtype=torch.float32), torch.tensor(ts, dtype=torch.float32)


class HMHead(nn.Module):
    """B1's Head with one extra memory token: g(tokens, status, memory token)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.mem = nn.Sequential(nn.Linear(MEM_DIM, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 3)

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mem = torch.cat([self.stat(u)[:, None], self.mem(m)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
        return torch.cumsum(self.out(h), 1)


class HeadingMemTied(nn.Module):
    """P = 1/2 [g(a, u, m) + M g(b, M u, M m)]; m is computed from the recurrent state, t, speed and the command it is given."""

    def __init__(self, trunk: nn.Module | None, head: HMHead, symmetric: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, symmetric

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        m = memory_token(raw, t, speed, u[..., :4])
        if not self.symmetric:
            return self.head(a.float(), u, m)
        um = MT.mirror_status(u)
        mm = memory_token(mirror_raw(raw), t, speed, um[..., :4])
        return 0.5 * (self.head(a.float(), u, m) + MT.mirror_plan(self.head(b.float(), um, mm)))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        with torch.no_grad():
            a = self.trunk(stitch)
            b = self.trunk(torch.flip(stitch, dims=[-1])) if self.symmetric else None
        return self.combine(a, b, u, raw, t, speed)


# ----------------------------------------------------------------------------------------------- road-cue dropout (public frames)
DROPOUTS = ("lower_mask", "blur", "colour_flatten", "regolith_noise")
REGOLITH_RGB = (150, 110, 85)


def ground_degrade(stitch: "object", rng, kind: str | None = None, horizon_frac: float | None = None):
    """uint8 stitch (256, 1024, 3) -> copy with the ground region (rows below a horizon at 45-60 % of the height) degraded.
    Synthetic masks only; no road / edge detection is involved (a fixed horizontal band)."""
    import cv2
    import numpy as np

    img = np.array(stitch, copy=True)
    h = img.shape[0]
    hf = float(rng.uniform(0.45, 0.60)) if horizon_frac is None else horizon_frac
    r0 = int(round(hf * h))
    kind = kind or DROPOUTS[int(rng.integers(len(DROPOUTS)))]
    g = img[r0:]
    if kind == "lower_mask":
        g[:] = 0
    elif kind == "blur":
        img[r0:] = cv2.GaussianBlur(img, (0, 0), sigmaX=float(rng.uniform(8, 16)))[r0:]
    elif kind == "colour_flatten":
        g[:] = g.reshape(-1, 3).mean(0).astype(np.uint8)
    elif kind == "regolith_noise":
        base = np.array(REGOLITH_RGB, np.float32) * float(rng.uniform(0.8, 1.2))
        noise = rng.normal(0, float(rng.uniform(6, 18)), g.shape)
        g[:] = np.clip(base + noise, 0, 255).astype(np.uint8)
    else:
        raise ValueError(kind)
    return img


# ------------------------------------------------------------------------------------------------------------- losses
def command_order_hinge(y_left: torch.Tensor, y_straight: torch.Tensor, y_right: torch.Tensor, margin: float = 1.5) -> torch.Tensor:
    """lat4s(LEFT) > lat4s(STRAIGHT) > lat4s(RIGHT) by 1.5 m (y of pose index 7, left +)."""
    return (torch.relu(margin - (y_left - y_straight)) + torch.relu(margin - (y_straight - y_right))).mean()


def pairwise_gain_loss(p_pert: torch.Tensor, p_orig: torch.Tensor, y_pert: torch.Tensor, y_orig: torch.Tensor, idx: int = 1) -> torch.Tensor:
    """The 1 s plan DIFFERENCE (perturbed - original, pose idx = 1 -> 1.0 s) must equal the expert recovery difference, in y and heading."""
    dp, dy = p_pert[:, idx] - p_orig[:, idx], y_pert[:, idx] - y_orig[:, idx]
    return (dp[:, 1] - dy[:, 1]).abs().mean() + 0.5 * (dp[:, 2] - dy[:, 2]).abs().mean()
'''
_m = _types.ModuleType('heading_mem_model')
_m.__file__ = 'heading_mem_model.py'
exec(compile(_SRC, 'heading_mem_model.py', 'exec'), _m.__dict__)
_sys.modules['heading_mem_model'] = _m

# kaggle_b1/train_b1.py sha256 fcb3fe5930decdfc3add7d7363c6058a98b00a806e04d5298024c61adaa64bd3
_SRC = r'''#!/usr/bin/env python3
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

from __future__ import annotations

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
'''
_m = _types.ModuleType('train_b1')
_m.__file__ = 'train_b1.py'
exec(compile(_SRC, 'train_b1.py', 'exec'), _m.__dict__)
_sys.modules['train_b1'] = _m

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
