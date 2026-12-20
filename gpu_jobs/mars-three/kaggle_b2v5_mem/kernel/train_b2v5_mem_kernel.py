from __future__ import annotations

# AUTO-BUILT by kaggle_b2v5_mem/build_kernel.py: do not edit; edit the sources and rebuild.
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

# heading_mem_v3_model.py sha256 f4404ac9fcab8b5e8f4b1d58d8a57f38eba83ea57137789eec3cc86e85af2345
_SRC = r'''"""D1 v3 "heading memory that actually steers" (Idea Creator's range_iter/r6_d1_v3_20261217.md), ROVER heading_mem_d1v3.

Run 22 found that head_D1 (v2) ignores its memory token (the memory was 1 of 326 cross-attention keys). v3 changes, everything else
as v2 (frozen DINOv2 ViT-S/14 trunk, ltfv7 stitch, mirror tie P = 1/2 [g(a, u, m) + M g(b, M u, M m)]):

V1  the memory key is removed from the decoder memory; the memory enters the 8 pose queries through FiLM:
        q_i <- q_i * (1 + gamma(m)) + beta(m),   [gamma, beta] = MLP(7 -> 256 -> 512), last layer zero-initialised
    (at init gamma = beta = 0, so the head is exactly the no-memory head). The status key stays.
V3  bounded short-horizon reference instead of v2's follow = 0.5 / 45 deg cap / atan2 wrap. Per call (dt 0.5 s), after integrating the
    yaw rate into dpsi:
        ref <- ref + alpha (dpsi - ref) + s * r * dt * 1[t < T_on],   alpha = dt / tau, tau = 3 s, r = 10 deg/s, T_on = 4.5 s
        lat <- lambda * lat + v * dt * sin(dpsi - ref),               lambda = exp(-dt / 6 s)
    token (7): [tanh((ref - dpsi) / 0.5 rad), tanh(lat / 4 m), sin(dpsi - ref), cos(dpsi - ref), min(t, 30) / 30, v / 10, 1[t < T_on]]
    Entries 0, 1, 2 are odd under the mirror. No wrap: |ref - dpsi| <= (|yaw rate| + r) * tau. s = the command sign only drives the
    reference during the onset window (t < 4.5 s); the command itself enters the head as the status, as in v2.
    Recurrent raw state (5): [dpsi, ref, lat, 0, 0]. perturb: dpsi += dyaw, lat += dlat, ref unchanged (spec V3).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

import mirror_tied_model as MT

DT_CALL = 0.5
TAU = 3.0                          # s, reference time constant
REF_RATE = math.radians(10.0)      # rad/s, onset turn-rate intent for LEFT / RIGHT
T_ON = 4.5                         # s, onset window
LAT_TAU = 6.0                      # s, lateral leak
HERR_SCALE = 0.5                   # rad, tanh scale of the heading error
LAT_SCALE = 4.0                    # m, tanh scale of the lateral offset
T_CAP = 30.0
MEM_DIM = 7
RAW_DIM = 5
HEAD_FORMAT = "heading_mem_d1v3-v1"


def command_sign(cmd: torch.Tensor) -> torch.Tensor:
    return cmd[..., 0] - cmd[..., 2]


def memory_token(raw: torch.Tensor, t: torch.Tensor, speed: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
    """raw (..., 5) = dpsi, ref, lat, 0, 0 -> v3 token (..., 7). The command is not part of the v3 token (cmd kept for the v2 signature)."""
    dpsi, ref, lat = raw[..., 0], raw[..., 1], raw[..., 2]
    e = ref - dpsi
    return torch.stack([torch.tanh(e / HERR_SCALE), torch.tanh(lat / LAT_SCALE), torch.sin(dpsi - ref), torch.cos(dpsi - ref),
                        torch.clamp(t, max=T_CAP) / T_CAP, speed / 10.0, (t < T_ON - 1e-6).to(dpsi.dtype)], -1)


def mirror_raw(raw: torch.Tensor) -> torch.Tensor:
    return torch.stack([-raw[..., 0], -raw[..., 1], -raw[..., 2], raw[..., 3], raw[..., 4]], -1)


def mirror_token(tok: torch.Tensor) -> torch.Tensor:
    sgn = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=tok.dtype, device=tok.device)
    return tok * sgn


def perturb_raw(raw: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """Rover moved dlat m LEFT and yawed dyaw rad LEFT: dpsi += dyaw, lat += dlat, ref unchanged."""
    return torch.stack([raw[..., 0] + dyaw, raw[..., 1], raw[..., 2] + dlat, raw[..., 3], raw[..., 4]], -1)


class HeadingMemoryV3:
    """Recurrent v3 memory for ONE driving sequence. Same call contract as v2's HeadingMemory: update() once per model call, reset on
    the first call and whenever the command changes (the onset call itself integrates nothing: dpsi = ref = lat = 0, t = 0)."""

    def __init__(self):
        self.reset()
        self.cmd: tuple | None = None
        self.calls = 0

    def reset(self):
        self.dpsi = self.ref = self.lat = 0.0
        self.t = 0.0

    def update(self, cmd, yaw_rate: float, speed: float, dt: float = DT_CALL) -> bool:
        cmd = tuple(float(v) for v in cmd)
        self.calls += 1
        if self.cmd is None or cmd != self.cmd:
            self.reset()
            self.cmd = cmd
            return True
        s = cmd[0] - cmd[2]
        t_before = self.t
        self.dpsi += yaw_rate * dt
        self.t = t_before + dt
        alpha = dt / TAU
        ref_prev = self.ref
        onset = 1.0 if t_before < T_ON - 1e-9 else 0.0
        self.ref = ref_prev + alpha * (self.dpsi - ref_prev) + s * REF_RATE * dt * onset
        self.lat = math.exp(-dt / LAT_TAU) * self.lat + speed * dt * math.sin(self.dpsi - ref_prev)
        return False

    def raw(self) -> list[float]:
        return [self.dpsi, self.ref, self.lat, 0.0, 0.0]

    def token(self, speed: float) -> list[float]:
        return memory_token(torch.tensor(self.raw(), dtype=torch.float64), torch.tensor(self.t, dtype=torch.float64),
                            torch.tensor(float(speed), dtype=torch.float64)).tolist()

    def state(self, speed: float) -> dict:
        tok = self.token(speed)
        s = (self.cmd[0] - self.cmd[2]) if self.cmd else 0.0
        return {"t_since_onset_s": round(self.t, 3), "heading_change_deg": round(math.degrees(self.dpsi), 3),
                "reference_heading_deg": round(math.degrees(self.ref), 3),
                "heading_error_deg": round(math.degrees(self.ref - self.dpsi), 3), "lateral_offset_m": round(self.lat, 4),
                "onset_window": bool(self.t < T_ON - 1e-6), "onset_intent": s, "token": [round(v, 5) for v in tok]}


def memory_params() -> dict:
    return {"version": "v3", "tau_s": TAU, "ref_rate_rad_s": REF_RATE, "t_on_s": T_ON, "lat_tau_s": LAT_TAU,
            "herr_scale_rad": HERR_SCALE, "lat_scale_m": LAT_SCALE, "t_cap_s": T_CAP, "dt_call_s": DT_CALL}


class HMHeadV3(nn.Module):
    """v2's HMHead without the memory key; FiLM from the memory token on the 8 pose queries (last FiLM layer zero-initialised)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 3)
        self.film = nn.Sequential(nn.Linear(MEM_DIM, d), nn.ReLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)

    def queries(self, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(m).chunk(2, -1)
        return self.q * (1 + gamma[:, None]) + beta[:, None]

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)  # status key + image tokens, no memory key
        h = self.dec(self.queries(m), mem)
        return torch.cumsum(self.out(h), 1)


class HeadingMemV3Tied(nn.Module):
    """P = 1/2 [g(a, u, m) + M g(b, M u, M m)] with the v3 memory token and FiLM head."""

    def __init__(self, trunk: nn.Module | None, head: HMHeadV3, symmetric: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, symmetric

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        m = memory_token(raw, t, speed)
        if not self.symmetric:
            return self.head(a.float(), u, m)
        um = MT.mirror_status(u)
        mm = memory_token(mirror_raw(raw), t, speed)
        return 0.5 * (self.head(a.float(), u, m) + MT.mirror_plan(self.head(b.float(), um, mm)))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        with torch.no_grad():
            a = self.trunk(stitch)
            b = self.trunk(torch.flip(stitch, dims=[-1])) if self.symmetric else None
        return self.combine(a, b, u, raw, t, speed)


def consistency_hinge(y_lr: torch.Tensor, y_s: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """t >= 6 s: |y4(L or R) - y4(S)| <= margin."""
    return torch.relu((y_lr - y_s).abs() - margin).mean()
'''
_m = _types.ModuleType('heading_mem_v3_model')
_m.__file__ = 'heading_mem_v3_model.py'
exec(compile(_SRC, 'heading_mem_v3_model.py', 'exec'), _m.__dict__)
_sys.modules['heading_mem_v3_model'] = _m

# heading_mem_v31_model.py sha256 8e8da5832263d1bfef9b5b51a1e6ccebcef40e142974d2b802cdbeb49695b4cc
_SRC = r'''"""D1 v3.1 "a memory with a position anchor" (Idea Creator's range_iter/r6_d1_v3_1_20261217.md), ROVER heading_mem_d1v31.

Minimal diff over D1 v3 (heading_mem_v3_model.py): same FiLM head, token and perturb_raw; new memory dynamics:
  1. ref_lat updated only by the onset command intent: ref_lat <- ref_lat + s * r * dt * 1[t < T_on] (never chases dpsi);
     lat <- clip(lat + v * dt * sin(dpsi - ref_lat), +-12 m), NO leak.
  2. slow heading reference: ref <- ref + (dt / 30 s) * (dpsi - ref) + s * r * dt * 1[t < T_on], then ref <- dpsi + clip(ref - dpsi, +-60 deg).
  3. raw state [dpsi, ref, lat, ref_lat, 0]; the first four entries are negated under the mirror.
Everything else as v3 (see below).

--- v3 description ---
D1 v3 "heading memory that actually steers" (Idea Creator's range_iter/r6_d1_v3_20261217.md), ROVER heading_mem_d1v3.

Run 22 found that head_D1 (v2) ignores its memory token (the memory was 1 of 326 cross-attention keys). v3 changes, everything else
as v2 (frozen DINOv2 ViT-S/14 trunk, ltfv7 stitch, mirror tie P = 1/2 [g(a, u, m) + M g(b, M u, M m)]):

V1  the memory key is removed from the decoder memory; the memory enters the 8 pose queries through FiLM:
        q_i <- q_i * (1 + gamma(m)) + beta(m),   [gamma, beta] = MLP(7 -> 256 -> 512), last layer zero-initialised
    (at init gamma = beta = 0, so the head is exactly the no-memory head). The status key stays.
V3  bounded short-horizon reference instead of v2's follow = 0.5 / 45 deg cap / atan2 wrap. Per call (dt 0.5 s), after integrating the
    yaw rate into dpsi:
        ref <- ref + alpha (dpsi - ref) + s * r * dt * 1[t < T_on],   alpha = dt / tau, tau = 3 s, r = 10 deg/s, T_on = 4.5 s
        lat <- lambda * lat + v * dt * sin(dpsi - ref),               lambda = exp(-dt / 6 s)
    token (7): [tanh((ref - dpsi) / 0.5 rad), tanh(lat / 4 m), sin(dpsi - ref), cos(dpsi - ref), min(t, 30) / 30, v / 10, 1[t < T_on]]
    Entries 0, 1, 2 are odd under the mirror. No wrap: |ref - dpsi| <= (|yaw rate| + r) * tau. s = the command sign only drives the
    reference during the onset window (t < 4.5 s); the command itself enters the head as the status, as in v2.
    Recurrent raw state (5): [dpsi, ref, lat, 0, 0]. perturb: dpsi += dyaw, lat += dlat, ref unchanged (spec V3).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

import mirror_tied_model as MT

DT_CALL = 0.5
TAU = 30.0                         # s, v3.1 slow reference time constant (v3: 3 s)
REF_RATE = math.radians(10.0)      # rad/s, onset turn-rate intent for LEFT / RIGHT
T_ON = 4.5                         # s, onset window
LAT_TAU = 6.0                      # s, v3 lateral leak (unused in v3.1: no leak)
REF_CLAMP = math.radians(60.0)     # rad, |ref - dpsi| clamp
LAT_CLIP = 12.0                    # m, |lat| clip
HERR_SCALE = 0.5                   # rad, tanh scale of the heading error
LAT_SCALE = 4.0                    # m, tanh scale of the lateral offset
T_CAP = 30.0
MEM_DIM = 7
RAW_DIM = 5
HEAD_FORMAT = "heading_mem_d1v31-v1"


def command_sign(cmd: torch.Tensor) -> torch.Tensor:
    return cmd[..., 0] - cmd[..., 2]


def memory_token(raw: torch.Tensor, t: torch.Tensor, speed: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
    """raw (..., 5) = dpsi, ref, lat, ref_lat, 0 -> v3.1 token (..., 7), the unchanged v3 token (ref_lat is not in the token)."""
    dpsi, ref, lat = raw[..., 0], raw[..., 1], raw[..., 2]
    e = ref - dpsi
    return torch.stack([torch.tanh(e / HERR_SCALE), torch.tanh(lat / LAT_SCALE), torch.sin(dpsi - ref), torch.cos(dpsi - ref),
                        torch.clamp(t, max=T_CAP) / T_CAP, speed / 10.0, (t < T_ON - 1e-6).to(dpsi.dtype)], -1)


def mirror_raw(raw: torch.Tensor) -> torch.Tensor:
    return torch.stack([-raw[..., 0], -raw[..., 1], -raw[..., 2], -raw[..., 3], raw[..., 4]], -1)


def mirror_token(tok: torch.Tensor) -> torch.Tensor:
    sgn = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=tok.dtype, device=tok.device)
    return tok * sgn


def perturb_raw(raw: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """Rover moved dlat m LEFT and yawed dyaw rad LEFT: dpsi += dyaw, lat += dlat, ref and ref_lat unchanged."""
    return torch.stack([raw[..., 0] + dyaw, raw[..., 1], raw[..., 2] + dlat, raw[..., 3], raw[..., 4]], -1)


class HeadingMemoryV31:
    """Recurrent v3 memory for ONE driving sequence. Same call contract as v2's HeadingMemory: update() once per model call, reset on
    the first call and whenever the command changes (the onset call itself integrates nothing: dpsi = ref = lat = 0, t = 0)."""

    def __init__(self):
        self.reset()
        self.cmd: tuple | None = None
        self.calls = 0

    def reset(self):
        self.dpsi = self.ref = self.lat = self.ref_lat = 0.0
        self.t = 0.0

    def update(self, cmd, yaw_rate: float, speed: float, dt: float = DT_CALL) -> bool:
        cmd = tuple(float(v) for v in cmd)
        self.calls += 1
        if self.cmd is None or cmd != self.cmd:
            self.reset()
            self.cmd = cmd
            return True
        s = cmd[0] - cmd[2]
        t_before = self.t
        self.dpsi += yaw_rate * dt
        self.t = t_before + dt
        alpha = dt / TAU
        ref_prev = self.ref
        onset = 1.0 if t_before < T_ON - 1e-9 else 0.0
        pulse = s * REF_RATE * dt * onset
        ref = ref_prev + alpha * (self.dpsi - ref_prev) + pulse
        self.ref = self.dpsi + max(-REF_CLAMP, min(REF_CLAMP, ref - self.dpsi))
        # lateral against the onset-anchored frame (previous ref_lat, as v3 used the previous ref), no leak, clipped
        lat = self.lat + speed * dt * math.sin(self.dpsi - self.ref_lat)
        self.lat = max(-LAT_CLIP, min(LAT_CLIP, lat))
        self.ref_lat = self.ref_lat + pulse
        return False

    def raw(self) -> list[float]:
        return [self.dpsi, self.ref, self.lat, self.ref_lat, 0.0]

    def token(self, speed: float) -> list[float]:
        return memory_token(torch.tensor(self.raw(), dtype=torch.float64), torch.tensor(self.t, dtype=torch.float64),
                            torch.tensor(float(speed), dtype=torch.float64)).tolist()

    def state(self, speed: float) -> dict:
        tok = self.token(speed)
        s = (self.cmd[0] - self.cmd[2]) if self.cmd else 0.0
        return {"t_since_onset_s": round(self.t, 3), "heading_change_deg": round(math.degrees(self.dpsi), 3),
                "reference_heading_deg": round(math.degrees(self.ref), 3),
                "heading_error_deg": round(math.degrees(self.ref - self.dpsi), 3), "lateral_offset_m": round(self.lat, 4),
                "lateral_reference_deg": round(math.degrees(self.ref_lat), 3),
                "onset_window": bool(self.t < T_ON - 1e-6), "onset_intent": s, "token": [round(v, 5) for v in tok]}


def memory_params() -> dict:
    return {"version": "v31", "tau_s": TAU, "ref_rate_rad_s": REF_RATE, "t_on_s": T_ON, "ref_clamp_rad": REF_CLAMP,
            "lat_clip_m": LAT_CLIP, "lat_leak": 0.0,
            "herr_scale_rad": HERR_SCALE, "lat_scale_m": LAT_SCALE, "t_cap_s": T_CAP, "dt_call_s": DT_CALL}


class HMHeadV3(nn.Module):
    """v2's HMHead without the memory key; FiLM from the memory token on the 8 pose queries (last FiLM layer zero-initialised)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 3)
        self.film = nn.Sequential(nn.Linear(MEM_DIM, d), nn.ReLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)

    def queries(self, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(m).chunk(2, -1)
        return self.q * (1 + gamma[:, None]) + beta[:, None]

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)  # status key + image tokens, no memory key
        h = self.dec(self.queries(m), mem)
        return torch.cumsum(self.out(h), 1)


class HeadingMemV31Tied(nn.Module):
    """P = 1/2 [g(a, u, m) + M g(b, M u, M m)] with the v3 memory token and FiLM head."""

    def __init__(self, trunk: nn.Module | None, head: HMHeadV3, symmetric: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, symmetric

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        m = memory_token(raw, t, speed)
        if not self.symmetric:
            return self.head(a.float(), u, m)
        um = MT.mirror_status(u)
        mm = memory_token(mirror_raw(raw), t, speed)
        return 0.5 * (self.head(a.float(), u, m) + MT.mirror_plan(self.head(b.float(), um, mm)))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        with torch.no_grad():
            a = self.trunk(stitch)
            b = self.trunk(torch.flip(stitch, dims=[-1])) if self.symmetric else None
        return self.combine(a, b, u, raw, t, speed)


def consistency_hinge(y_lr: torch.Tensor, y_s: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """t >= 6 s: |y4(L or R) - y4(S)| <= margin."""
    return torch.relu((y_lr - y_s).abs() - margin).mean()
'''
_m = _types.ModuleType('heading_mem_v31_model')
_m.__file__ = 'heading_mem_v31_model.py'
exec(compile(_SRC, 'heading_mem_v31_model.py', 'exec'), _m.__dict__)
_sys.modules['heading_mem_v31_model'] = _m

# visual_b2_model.py sha256 dedfe731d733691b799d8b36b7ad1cf54dac3692ef0e7389b40656766c532d7a
_SRC = r'''"""Visual-First B2: a memory-free, mirror-tied visual planner whose DINOv2 trunk is partly TRAINED (top K blocks + final norm).

Spec: Idea Creator's range_iter/r7_visual_b2_20261219.md (19 Dec 2026). Shared by adapters/visual_b2.py (Range lap / probe_grid) and
kaggle_b2/train_b2.py (training kernel).

    P(S, u) = 1/2 [ g(T(S), u) + M g(T(F S), M u) ]      T = DINOv2 ViT-S/14 (blocks 8-11 or 10-11 + final norm trained), g = B1 head

The symmetry holds for ANY trunk weights, frozen or trained, because both passes use the same T (mirror_tied_model.py conventions:
F = horizontal flip of the whole [l0 | f0 | r0] stitch, M mirrors status / plan). No memory token, no FiLM, no command history.
Inputs: cameras, command, velocity, acceleration only.

Also here: the domain-general appearance randomization A of the spec (section 3) with F(A(S)) = A(F(S)), the deterministic
epoch / subset / K sizing rule (section 5) and the Stage 1 verdict (section 6).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT

HEAD_FORMAT = "visual_b2-v1"
ARM = "B2"
STITCH_H, STITCH_W = MT.STITCH_H, MT.STITCH_W


# ------------------------------------------------------------------------------------------------------------- trunk
class TrainableTrunk(nn.Module):
    """DINOv2 ViT-S/14 tokens as mirror_tied_model.Dinov2Trunk (patch tokens, 2 x 2 average-pooled to 9 x 36 = 324 x 384), but the
    top K blocks and the final LayerNorm can train. The frozen prefix (patch embed, pos embed, blocks 0 .. 12-K-1) runs under
    no_grad; its output is detached, so backward goes through the unfrozen blocks only."""

    def __init__(self, weights_file: str | None = None, k: int = 4):
        super().__init__()
        import timm

        overlay = {"file": str(weights_file)} if weights_file else {}
        self.vit = timm.create_model(MT.TRUNK_MODEL, pretrained=bool(weights_file), pretrained_cfg_overlay=overlay,
                                     img_size=(MT.TRUNK_H, MT.TRUNK_W), num_classes=0)
        self.k = 0
        self.set_unfrozen(k)

    def set_unfrozen(self, k: int) -> None:
        n = len(self.vit.blocks)
        if k not in (0, 2, 4) or k > n:
            raise ValueError(f"K={k}: B2 unfreezes the top 4 (default) or 2 (fallback) blocks")
        self.k = int(k)
        self.vit.requires_grad_(False)
        for i, blk in enumerate(self.vit.blocks):
            blk.requires_grad_(i >= n - k)
        self.vit.norm.requires_grad_(k > 0)

    def unfrozen_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.vit
        n = len(v.blocks)
        cut = n - self.k
        with torch.no_grad():
            h = v.patch_embed(x)
            h = v._pos_embed(h)
            h = v.patch_drop(h)
            h = v.norm_pre(h)
            for i in range(cut):
                h = v.blocks[i](h)
        h = h.detach()
        for i in range(cut, n):
            h = v.blocks[i](h)
        h = v.norm(h)
        t = h[:, v.num_prefix_tokens:]
        t = t.transpose(1, 2).reshape(x.shape[0], MT.TRUNK_DIM, MT.TRUNK_H // 14, MT.TRUNK_W // 14)
        return F.avg_pool2d(t, 2).flatten(2).transpose(1, 2)


class VisualB2(nn.Module):
    """Mirror-tied B2 model. forward(stitch, u): stitch (B, 3, 252, 1008) normalised, u (B, 8) -> (B, 8, 3)."""

    def __init__(self, trunk: nn.Module, head: MT.Head, mask_accel: bool = False):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)  # B2 v5: zero (ax, ay) of the status; False = unchanged v1 path

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        u = mask_status_accel(u, self.mask_accel)
        return 0.5 * (self.head(a.float(), u) + MT.mirror_plan(self.head(b.float(), MT.mirror_status(u))))

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)


# ------------------------------------------------------------------------------------ appearance randomization (spec section 3)
AUG_P = {"bcs": 0.8, "hue": 0.8, "perm": 0.3, "gray": 0.2, "tint": 0.5, "gamma": 0.5, "noise": 0.3, "blur": 0.3,
         "illum": 0.3, "erase": 0.2}
P_UNAUGMENTED = 0.25
LUMA = (0.299, 0.587, 0.114)
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
MAX_ERASE_RECTS = 3


def sample_aug(rng: np.random.Generator) -> dict:
    """One appearance transform A, sampled once per FRAME (shared by the clean view, its perturbed views and both mirror branches)."""
    if rng.random() < P_UNAUGMENTED:
        return {"identity": True}
    a: dict = {"identity": False}
    on = lambda key: bool(rng.random() < AUG_P[key])  # noqa: E731
    a["bcs"] = on("bcs")
    a["brightness"], a["contrast"], a["saturation"] = (float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5)),
                                                       float(rng.uniform(0.2, 1.8)))
    a["hue_on"] = on("hue")
    a["hue"] = float(rng.uniform(-0.5, 0.5))
    a["perm_on"] = on("perm")
    a["perm"] = PERMS[int(rng.integers(6))]
    a["gray"] = on("gray")
    a["tint_on"] = on("tint")
    a["tint"] = [float(v) for v in rng.uniform(0.6, 1.4, 3)]
    a["gamma_on"] = on("gamma")
    a["gamma"] = float(rng.uniform(0.6, 1.6))
    a["noise_on"] = on("noise")
    a["noise_sigma"] = float(rng.uniform(0.0, 0.05))
    a["noise_seed"] = int(rng.integers(0, 2**31 - 1))
    a["blur_on"] = on("blur")
    a["blur_sigma"] = float(rng.uniform(0.1, 1.5))
    a["illum_on"] = on("illum")
    a["illum_a"] = float(rng.uniform(-0.4, 0.4))
    a["illum_theta"] = float(rng.uniform(0.0, 2 * math.pi))
    a["erase_on"] = on("erase")
    rects = []
    for _ in range(int(rng.integers(1, MAX_ERASE_RECTS + 1))):
        area = float(rng.uniform(0.02, 0.10)) / MAX_ERASE_RECTS * 1.5
        aspect = float(rng.uniform(0.3, 3.3))
        h = min(1.0, math.sqrt(area * aspect))
        w = min(1.0, math.sqrt(area / aspect))
        rects.append((float(rng.uniform(0, 1 - h)), float(rng.uniform(0, 1 - w)), h, w, [float(v) for v in rng.uniform(0, 1, 3)]))
    a["erase"] = rects
    return a


def _rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
    mx, _ = x.max(1)
    mn, _ = x.min(1)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    d = mx - mn
    dz = torch.where(d > 0, d, torch.ones_like(d))
    hr = ((g - b) / dz) % 6
    hg = (b - r) / dz + 2
    hb = (r - g) / dz + 4
    h = torch.where(mx == r, hr, torch.where(mx == g, hg, hb))
    h = torch.where(d > 0, h, torch.zeros_like(h)) / 6.0
    s = torch.where(mx > 0, d / torch.where(mx > 0, mx, torch.ones_like(mx)), torch.zeros_like(mx))
    return torch.stack([h % 1.0, s, mx], 1)


def _hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
    h, s, v = x[:, 0] * 6.0, x[:, 1], x[:, 2]
    i = torch.floor(h)
    f = h - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v], 0).gather(0, i[None])[0]
    g = torch.stack([t, v, v, q, p, p], 0).gather(0, i[None])[0]
    b = torch.stack([p, p, t, v, v, q], 0).gather(0, i[None])[0]
    return torch.stack([r, g, b], 1)


def _luma(x: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(LUMA, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    rad = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-rad, rad + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    xp = F.pad(x, (rad, rad, rad, rad), mode="reflect")
    xp = F.conv2d(xp, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(xp, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _coords(h: int, w: int, dtype, device):
    ys = (torch.arange(h, dtype=dtype, device=device) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, dtype=dtype, device=device) + 0.5) / w * 2 - 1
    return ys[:, None], xs[None, :]


def apply_aug(x: torch.Tensor, a: dict, mirrored: bool = False) -> torch.Tensor:
    """Apply A to x (B, 3, H, W) in [0, 1] (the stitch BEFORE resize / normalisation). mirrored=True: x is the flipped branch F S, so
    every directional part (noise field, illumination ramp, erase rectangles) is evaluated in mirrored coordinates, which gives
    F(A(S)) = A(F(S)) exactly (up to floating point)."""
    if a.get("identity"):
        return x
    x = x.clone()
    if a["bcs"]:
        x = x * a["brightness"]
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * a["contrast"] + m
        l = _luma(x.clamp(0, 1))
        x = (x - l) * a["saturation"] + l
    x = x.clamp(0, 1)
    if a["hue_on"]:
        hsv = _rgb_to_hsv(x)
        hsv[:, 0] = (hsv[:, 0] + a["hue"]) % 1.0
        x = _hsv_to_rgb(hsv)
    if a["perm_on"]:
        x = x[:, list(a["perm"])]
    if a["gray"]:
        x = _luma(x).expand(-1, 3, -1, -1)
    if a["tint_on"]:
        x = x * torch.tensor(a["tint"], dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    x = x.clamp(0, 1)
    if a["gamma_on"]:
        x = x.clamp_min(1e-6) ** a["gamma"]
    B, _, H, W = x.shape
    if a["noise_on"] and a["noise_sigma"] > 0:
        g = torch.Generator(device="cpu").manual_seed(a["noise_seed"])
        n = torch.randn(B, 3, H, W, generator=g).to(dtype=x.dtype, device=x.device) * a["noise_sigma"]
        if mirrored:
            n = torch.flip(n, dims=[-1])
        x = x + n
    if a["blur_on"]:
        x = _blur(x.clamp(0, 1), a["blur_sigma"])
    x = x.clamp(0, 1)
    if a["illum_on"]:
        ys, xs = _coords(H, W, x.dtype, x.device)
        if mirrored:
            xs = -xs
        ramp = 1 + a["illum_a"] * (xs * math.cos(a["illum_theta"]) + ys * math.sin(a["illum_theta"]))
        x = x * ramp[None, None]
    if a["erase_on"]:
        x = x.clone()
        for (top, left, h, w, val) in a["erase"]:
            r0, r1 = int(round(top * H)), max(int(round(top * H)) + 1, int(round((top + h) * H)))
            c0, c1 = int(round(left * W)), max(int(round(left * W)) + 1, int(round((left + w) * W)))
            if mirrored:
                c0, c1 = W - c1, W - c0
            x[:, :, r0:r1, c0:c1] = torch.tensor(val, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return x.clamp(0, 1)


# fixed heavy OOD transforms for Stage 1 check 4 (generic, not Mars-fitted)
OOD_TINT_RED_ORANGE = (1.4, 0.8, 0.6)  # strong red/orange gain inside the training tint range [0.6, 1.4]


def ood_transform(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "swap_rb":
        return x[:, [2, 1, 0]]
    if name == "gray":
        return _luma(x).expand(-1, 3, -1, -1).clone()
    if name == "hue_p0.5":
        hsv = _rgb_to_hsv(x)
        hsv[:, 0] = (hsv[:, 0] + 0.5) % 1.0
        return _hsv_to_rgb(hsv)
    if name == "tint_red_orange":
        return (x * torch.tensor(OOD_TINT_RED_ORANGE, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)).clamp(0, 1)
    if name == "gamma_1.6":
        return x.clamp_min(1e-6) ** 1.6
    raise ValueError(name)


OOD_NAMES = ("swap_rb", "gray", "hue_p0.5", "tint_red_orange", "gamma_1.6")


# ------------------------------------------------------------------------------ epoch / subset / K sizing (spec section 5)
TRAIN_CAP_S = 80 * 60


def size_for_k(s_frame: float, n_train: int) -> dict:
    """Rules 2-4 for one K: E = floor(80 min / t_epoch); E >= 5 -> min(E, 8) epochs on all train frames; else 6 epochs on a rotating
    stratified subset sized for 80/6 min per epoch."""
    t_epoch = s_frame * n_train
    E = int(math.floor(TRAIN_CAP_S / t_epoch)) if t_epoch > 0 else 0
    if E >= 5:
        return {"E": E, "epochs": min(E, 8), "n_epoch_frames": int(n_train), "rotating_subset": False}
    n_ep = int(math.floor(TRAIN_CAP_S / 6 / s_frame)) if s_frame > 0 else 0  # 80/6 min per epoch = 800 s
    return {"E": E, "epochs": 6, "n_epoch_frames": int(min(n_ep, n_train)), "rotating_subset": n_ep < n_train}


def choose_budget(timing: dict, n_train: int) -> dict:
    """timing: {4: {"s_frame": .., "oom": bool}, 2: {...} (only if K = 4 needed the fallback)}. Rule 5: fall back to K = 2 only if
    K = 4 OOMs or the K = 4 subset would hold < 50 % of the train frames."""
    t4 = timing[4]
    if not t4.get("oom"):
        s4 = size_for_k(t4["s_frame"], n_train)
        if s4["n_epoch_frames"] >= 0.5 * n_train:
            return {"K": 4, **s4, "fallback_reason": None}
        reason = f"K=4 subset {s4['n_epoch_frames']} < 50% of {n_train} train frames"
    else:
        reason = "K=4 OOM"
    if 2 not in timing:
        return {"K": 2, "needs_k2_timing": True, "fallback_reason": reason}
    t2 = timing[2]
    if t2.get("oom"):
        return {"K": 2, "abort": "K=2 OOM", "fallback_reason": reason}
    return {"K": 2, **size_for_k(t2["s_frame"], n_train), "fallback_reason": reason}


def rotating_subset(frames_by_log: dict[str, list[int]], n_epoch_frames: int, epoch: int, seed: int = 0) -> list[int]:
    """Stratified subset: an equal share per train log (remainder spread over the first logs), a rotating offset per epoch inside each
    log's seeded permutation, so consecutive epochs walk through every frame of every log."""
    logs = sorted(frames_by_log)
    if not logs or n_epoch_frames <= 0:
        return []
    base, rem = divmod(n_epoch_frames, len(logs))
    out = []
    for li, lg in enumerate(logs):
        fr = list(frames_by_log[lg])
        rng = np.random.default_rng([seed, li])
        perm = [fr[i] for i in rng.permutation(len(fr))]
        q = min(len(perm), base + (1 if li < rem else 0))
        if q == 0:
            continue
        start = (epoch * q) % len(perm)
        out += [perm[(start + j) % len(perm)] for j in range(q)]
    return out


# ------------------------------------------------------------------------------------------------ Stage 1 verdict (section 6)
S1_ODDNESS_FP32 = 1e-4
S1_ADE_MAX = 1.225            # B reference 1.0749 + 0.15
S1_CLEAN_SIGN = 0.9
S1_OOD_SIGN = 0.8
S1_OOD_DROP = 0.1
S1_CMD_ORDER = 0.9
SIDES = ("yaw+", "yaw-", "lat+", "lat-")


def stage1_verdict(c: dict) -> dict:
    """c: {"oddness_fp32", "held_ade_xy_m", "clean": {side: {"sign_correct_frac"}}, "ood": {name: {side: {...}}},
    "command_onset": {"order_pass_frac"}}. Stage 1 GO = all five checks. Missing values fail their check."""
    def signs(block):
        return [block[s]["sign_correct_frac"] for s in SIDES if s in block] if block else []
    clean = signs(c.get("clean"))
    crit = {
        "1_oddness_fp32_le_1e-4": c.get("oddness_fp32") is not None and c["oddness_fp32"] <= S1_ODDNESS_FP32,
        "2_held_ade_le_1.225m": c.get("held_ade_xy_m") is not None and c["held_ade_xy_m"] <= S1_ADE_MAX,
        "3_clean_restoring_sign_all4_ge_0.9": len(clean) == 4 and min(clean) >= S1_CLEAN_SIGN,
    }
    ood_ok, ood_detail = True, {}
    clean_by = {s: c["clean"][s]["sign_correct_frac"] for s in SIDES if c.get("clean") and s in c["clean"]}
    for nm in OOD_NAMES:
        blk = (c.get("ood") or {}).get(nm)
        sg = signs(blk)
        ok = len(sg) == 4 and len(clean_by) == 4 and min(sg) >= S1_OOD_SIGN and all(
            clean_by[s] - blk[s]["sign_correct_frac"] <= S1_OOD_DROP + 1e-12 for s in SIDES)
        ood_detail[nm] = bool(ok)
        ood_ok = ood_ok and ok
    crit["4_ood_sign_all4_ge_0.8_and_drop_le_0.1_every_transform"] = bool(ood_ok)
    co = (c.get("command_onset") or {}).get("order_pass_frac")
    crit["5_command_order_onset_ge_0.9"] = co is not None and co >= S1_CMD_ORDER
    return {"verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit, "ood_per_transform": ood_detail,
            "note": "Stage 1 offline held-out OpenScene only; necessary, not sufficient. Stage 2 = probe_grid PROBE_MEM_MODE=zero."}


# ============================================================================================================
# Visual-First B2 v3 (Idea Creator's range_iter/r7_visual_b2_v3_20261219.md, 19 Dec 2026). Everything above is B2 v2 and unchanged.
# ============================================================================================================
HEAD_FORMAT_V3 = "visual_b2-v3"
ARM_V3 = "B2v3"
INPUT_ZOOM_V3 = 1.60
W_AUX_V3 = 0.5
# stitch columns of the three ltfv7 camera crops [l0 272 | f0 480 | r0 272] x 256
CAM_COLS = ((0, 272), (272, 752), (752, 1024))
# perturbation set of v3: dyaw +-5, +-10 deg and dlat +-1, +-2 m (dlat +-4 m dropped)
PERTURB_V3 = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, m) for m in (-2.0, -1.0, 1.0, 2.0)]


def mask_status_accel(u: torch.Tensor, mask_accel: bool) -> torch.Tensor:
    """B2 v5 (range_iter/r7_visual_b2_v5_20261220.md section 2.2): with mask_accel, return a copy of the (B, 8) status
u = [cmd(4), vx, vy, ax, ay] with u[..., 6:8] = 0 (ax, ay zeroed) before the head and before mirror_status; the caller's tensor is
not modified. Mirror-invariant (-0 = 0). With mask_accel False the input tensor is returned unchanged (v1 / v3 / v4 path)."""
    if not mask_accel:
        return u
    u = u.clone()
    u[..., 6:8] = 0.0
    return u


class KinematicHead(nn.Module):
    """Same decoder as MT.Head, but self.out = nn.Linear(d, 2): per step t = 1..8 a raw arc length a_t and a raw heading
    increment b_t (NOT cumulated). The plan is integrated from the mirror-tied (ds, dpsi) by VisualB2Kinematic.combine."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 2)

    def forward(self, tok: torch.Tensor, u: torch.Tensor) -> torch.Tensor:  # tok (B, 324, C), u (B, 8) -> (B, 8, 2) = (a_t, b_t)
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
        return self.out(h)


def unicycle_integrate(ds: torch.Tensor, dpsi: torch.Tensor) -> torch.Tensor:
    """Midpoint unicycle integration, psi_0 = 0. ds, dpsi (B, 8) -> (B, 8, 3) = (x_t, y_t, psi_t).
    psi_t = cumsum(dpsi); x_t = cumsum(ds cos(psi_{t-1} + dpsi_t / 2)); y_t = cumsum(ds sin(psi_{t-1} + dpsi_t / 2))."""
    ds, dpsi = ds.float(), dpsi.float()
    psi = torch.cumsum(dpsi, 1)
    mid = psi - 0.5 * dpsi
    x = torch.cumsum(ds * torch.cos(mid), 1)
    y = torch.cumsum(ds * torch.sin(mid), 1)
    return torch.stack([x, y, psi], -1)


class VisualB2Kinematic(nn.Module):
    """B2 v3: mirror-tied trunk passes as VisualB2, kinematic unicycle head, mirror tie BEFORE integration (fp32):
        ds_t   = 1/2 [softplus(a_t(S, u)) + softplus(a_t(F S, M u))]
        dpsi_t = 1/2 [b_t(S, u) - b_t(F S, M u)]
    then midpoint integration -> (B, 8, 3) = (x, y, heading). Exact mirror symmetry for any weights by construction."""

    format = HEAD_FORMAT_V3

    def __init__(self, trunk: nn.Module, head: KinematicHead, mask_accel: bool = False):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)  # B2 v5: zero (ax, ay) of the status before head / mirror_status; False = v3 / v4 path

    def tied_steps(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = mask_status_accel(u, self.mask_accel)
        r1 = self.head(a.float(), u)
        r2 = self.head(b.float(), MT.mirror_status(u))
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        return ds, dpsi

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        ds, dpsi = self.tied_steps(a, b, u)
        return unicycle_integrate(ds, dpsi)

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)


def plan_step_lengths(p: torch.Tensor) -> torch.Tensor:
    """Polyline step lengths of a plan (B, 8, 3), starting from the origin (0, 0): (B, 8)."""
    xy = p[..., :2].float()
    prev = torch.cat([torch.zeros_like(xy[:, :1]), xy[:, :-1]], 1)
    return (xy - prev).norm(dim=-1)


def kinematic_aux_loss(plan: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Aux heading + step arc-length loss: L1(psi_t, label heading_t) + L1(step length of the plan, step length of the label
    polyline). For the unicycle plan the plan step length IS ds_t (each midpoint step moves exactly ds_t)."""
    lh = (plan[..., 2].float() - label[..., 2].float()).abs().mean()
    ls = (plan_step_lengths(plan) - plan_step_lengths(label)).abs().mean()
    return lh + ls


def centered_zoom_stitch(stitch01: torch.Tensor, zoom: float = INPUT_ZOOM_V3) -> torch.Tensor:
    """Centred zoom per camera crop of the (B, 3, 256, 1024) stitch in [0, 1]: take the centre (h / zoom, w / zoom) window of each
    crop and resize it back to the crop size (bilinear, align_corners=False), then stitch. zoom == 1 returns the input unchanged.
    The window sizes are h / zoom and w / zoom in continuous pixel coordinates (integer crop via slicing is not needed), realised by
    a sampling grid, so the result is exactly symmetric under the horizontal flip of the whole stitch (l0 <-> r0, reversed)."""
    if zoom == 1.0:
        return stitch01
    B, C, H, W = stitch01.shape
    outs = []
    for c0, c1 in CAM_COLS:
        crop = stitch01[..., c0:c1]
        h, w = crop.shape[-2:]
        # output pixel i (centre i + 0.5) maps to window coordinate: top + (i + 0.5) * (h / zoom) / h
        # crop pixel coordinate p of output pixel i: window start (size - size/zoom)/2 + (i + 0.5) * (1/zoom) - 0.5, computed in
        # float64 so the grid is symmetric under the flip to float32 precision; grid_sample: g = 2 (p + 0.5) / size - 1
        def axis(size):
            win = size / zoom
            p = (size - win) / 2 + (torch.arange(size, dtype=torch.float64, device=crop.device) + 0.5) / zoom - 0.5
            return ((p + 0.5) / size * 2 - 1).float()
        ys, xs = axis(h), axis(w)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None].expand(B, -1, -1, -1)
        outs.append(F.grid_sample(crop.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(stitch01.dtype))
    return torch.cat(outs, dim=-1)


def command_class(u) -> int:
    """0 LEFT, 1 STRAIGHT, 2 RIGHT, 3 unknown, from the command one-hot u[:4]."""
    c = np.asarray(u[:4], dtype=np.float64)
    return int(np.argmax(c)) if c.sum() > 0 else 3


CMD_NAMES = ("LEFT", "STRAIGHT", "RIGHT", "unknown")
RARE_FRAC, TARGET_FRAC = 0.05, 0.10


def class_balance_weights(classes, rare_frac: float = RARE_FRAC, target_frac: float = TARGET_FRAC) -> dict:
    """Mild class-balanced sampling (spec Fix 2). classes: command class per TRAIN frame. If natural RIGHT or LEFT < rare_frac of
    train frames, give that class a sampling weight so it reaches target_frac of sampled frames; the other classes keep their
    relative proportions and share the rest. No change (all weights 1) if both are >= rare_frac. Returns per-class weights and info."""
    classes = np.asarray(classes)
    n = len(classes)
    counts = {CMD_NAMES[k]: int((classes == k).sum()) for k in range(4)}
    frac = {k: (counts[k] / n if n else 0.0) for k in counts}
    boost = [k for k in (0, 2) if 0 < counts[CMD_NAMES[k]] and frac[CMD_NAMES[k]] < rare_frac]
    target = {k: frac[CMD_NAMES[k]] for k in range(4)}
    if boost:
        for k in boost:
            target[k] = target_frac
        rest = [k for k in range(4) if k not in boost]
        rest_mass = sum(frac[CMD_NAMES[k]] for k in rest)
        left = 1.0 - sum(target[k] for k in boost)
        for k in rest:
            target[k] = frac[CMD_NAMES[k]] / rest_mass * left if rest_mass > 0 else 0.0
    w = {k: (target[k] / frac[CMD_NAMES[k]] if frac[CMD_NAMES[k]] > 0 else 0.0) for k in range(4)}
    return {"counts": counts, "fractions": frac, "boosted": [CMD_NAMES[k] for k in boost],
            "target_fractions": {CMD_NAMES[k]: target[k] for k in range(4)},
            "weights": {CMD_NAMES[k]: w[k] for k in range(4)}, "weights_by_index": w, "resample": bool(boost)}


def balanced_epoch_frames(fids, classes_by_fid: dict, info: dict, rng: np.random.Generator) -> list[int]:
    """Resample an epoch's frame list with the class weights (with replacement, same length). Unchanged list if no re-sampling."""
    fids = list(fids)
    if not info.get("resample") or not fids:
        return fids
    w = np.array([info["weights_by_index"][classes_by_fid[int(f)]] for f in fids], dtype=np.float64)
    idx = rng.choice(len(fids), size=len(fids), replace=True, p=w / w.sum())
    return [fids[i] for i in idx]


def stratified_stage1_subset(rows: list[dict], n_total: int = 400, n_near: int = 200, seed: int = 0) -> list[int]:
    """Fixed Stage 1 subset of held-out rows: up to n_near near-straight frames, stratified by held-out log (proportional, largest
    remainder), then fill up to n_total with the other held-out frames stratified by (held-out log, command class). Seeded."""
    rng = np.random.default_rng(seed)

    def take(pool: list[dict], n: int, key) -> list[int]:
        if n <= 0 or not pool:
            return []
        if n >= len(pool):
            return [r["fid"] for r in pool]
        strata: dict = {}
        for r in pool:
            strata.setdefault(key(r), []).append(r)
        keys = sorted(strata)
        quota = {k: n * len(strata[k]) / len(pool) for k in keys}
        alloc = {k: int(math.floor(quota[k])) for k in keys}
        for k in sorted(keys, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
            alloc[k] += 1
        out = []
        for k in keys:
            fr = sorted(r["fid"] for r in strata[k])
            pick = rng.permutation(len(fr))[: alloc[k]]
            out += [fr[i] for i in pick]
        return out

    near = [r for r in rows if r["near_straight"]]
    sel = take(near, min(n_near, n_total), lambda r: r["log"])
    chosen = set(sel)
    rest = [r for r in rows if r["fid"] not in chosen]
    sel += take(rest, n_total - len(sel), lambda r: (r["log"], command_class(r["u"])))
    return sorted(sel)


def stage1_verdict_v3(c: dict) -> dict:
    """B2 v3 Stage 1: checks 1-4 as B2 v2; check 5 (command order at onset) is REPORT-ONLY and never gates."""
    v = stage1_verdict(c)
    crit = dict(v["criteria"])
    c5 = crit.pop("5_command_order_onset_ge_0.9")
    co = c.get("command_onset") or {}
    return {"verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit, "ood_per_transform": v["ood_per_transform"],
            "report_only": {"5_command_order_onset_ge_0.9": bool(c5), "order_pass_frac": co.get("order_pass_frac"),
                             "right_minus_straight_y4_spread_m": co.get("right_minus_straight_y4_spread_m")},
            "note": "Stage 1 offline held-out OpenScene only (400-frame stratified subset); criterion 5 report-only. "
                    "Stage 2 = probe_grid PROBE_MEM_MODE=zero incl. the RIGHT donut / offset and road-following guards."}
'''
_m = _types.ModuleType('visual_b2_model')
_m.__file__ = 'visual_b2_model.py'
exec(compile(_SRC, 'visual_b2_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_b2_model'] = _m

# visual_b2_mem_model.py sha256 d4f757da4599c50e25a651ebcfdb9a696628d962417ecff7e59c5f88d6ff7b36
_SRC = r'''"""Stage 3 (Idea Creator's range_iter/r8_b2v5_film_stage3_20261220.md, 20 Dec 2026): Visual-First B2 v5 seeing trunk (frozen) +
D1 v4 FiLM heading + lateral memory (heading_mem_v31_model.HeadingMemoryV31, 7-D token), ROVER visual_b2_mem.

Head: the B2 v5 kinematic unicycle head (KinematicHead: proj, pos, stat, q, 2 decoder layers, out = Linear(d, 2) -> per-step raw
arc a_t and heading increment b_t) plus D1 v4's FiLM exactly as heading_mem_v31_model.HMHeadV3:
    film = Linear(7, 256) -> ReLU -> Linear(256, 512);  q_i <- q_i * (1 + gamma(m)) + beta(m) on the 8 pose queries,
    last FiLM layer zero-initialised (gamma = beta = 0 at init, so the untrained head is exactly the B2 v5 head).
Mirror tie BEFORE integration (B2 v5), with the memory token mirrored too (entries 0, 1, 2 negated):
    ds_t   = 1/2 [softplus(a_t(S, u, m)) + softplus(a_t(F S, M u, M m))]
    dpsi_t = 1/2 [b_t(S, u, m) - b_t(F S, M u, M m)]
then midpoint unicycle integration (visual_b2_model.unicycle_integrate) in fp32.
mask_accel = True: u[..., 6:8] = 0 inside the model before the head and mirror_status (visual_b2_model.mask_status_accel).
Checkpoint format "visual_b2_mem-v1" (arm B2v5mem): state_dict (head + FiLM), trunk_state_dict (full frozen B2 v5 trunk).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import heading_mem_v31_model as V31
import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_b2_mem-v1"
ARM = "B2v5mem"
HEAD_TYPE = "kinematic_unicycle_film"
INPUT_ZOOM = 1.30
SOURCE_HEAD_SHA256 = "8d5d47cf583915f0cb9ab187a53543c76acd852dbdca81e7990bf9fe30d48e92"


class KinematicFilmHead(nn.Module):
    """B2 v3/v5 KinematicHead + D1 v4 FiLM on the 8 pose queries (HMHeadV3.film, last layer zero-initialised)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, d))
        self.stat = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 2)
        self.film = nn.Sequential(nn.Linear(V31.MEM_DIM, d), nn.ReLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.film[2].weight)
        nn.init.zeros_(self.film[2].bias)

    def queries(self, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(m).chunk(2, -1)
        return self.q * (1 + gamma[:, None]) + beta[:, None]

    def forward(self, tok: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """tok (B, 324, C), u (B, 8), m (B, 7) -> (B, 8, 2) = (a_t, b_t), NOT cumulated (kinematic head)."""
        mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.queries(m), mem)
        return self.out(h)

    def load_b2_head(self, sd: dict) -> list[str]:
        """Initialise the shared tensors from a B2 v3/v4/v5 KinematicHead state_dict; FiLM keeps its init (last layer zeros).
        Returns the loaded key names."""
        own = self.state_dict()
        shared = {k: v for k, v in sd.items() if not k.startswith("film.")}
        missing = [k for k in shared if k not in own]
        if missing:
            raise RuntimeError(f"B2 head has unexpected keys {missing}")
        bad = [k for k, v in shared.items() if tuple(v.shape) != tuple(own[k].shape)]
        if bad:
            raise RuntimeError(f"B2 head shape mismatch for {bad}")
        self.load_state_dict(shared, strict=False)
        film_missing = [k for k in own if k.startswith("film.") and k not in shared]
        assert len(film_missing) == 4, film_missing
        return sorted(shared)


class VisualB2Mem(nn.Module):
    """Mirror-tied B2 v5 trunk + kinematic FiLM head + v3.1 memory token.
    combine(a, b, u, raw, t, speed) has the HeadingMemV31Tied signature, so closed_loop_d1 (version v31) can drive it."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module | None, head: KinematicFilmHead, mask_accel: bool = True):
        super().__init__()
        self.trunk, self.head, self.symmetric = trunk, head, True
        self.mask_accel = bool(mask_accel)

    def tied_steps(self, a, b, u, raw, t, speed):
        u = B2.mask_status_accel(u, self.mask_accel)
        m = V31.memory_token(raw, t, speed)
        mm = V31.memory_token(V31.mirror_raw(raw), t, speed)
        r1 = self.head(a.float(), u, m)
        r2 = self.head(b.float(), MT.mirror_status(u), mm)
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        return ds, dpsi

    def combine(self, a, b, u, raw, t, speed) -> torch.Tensor:
        ds, dpsi = self.tied_steps(a, b, u, raw, t, speed)
        return B2.unicycle_integrate(ds, dpsi)

    def tokens(self, stitch: torch.Tensor):
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch, u, raw, t, speed) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u, raw, t, speed)


def freeze_trunk(trunk: nn.Module) -> nn.Module:
    trunk.requires_grad_(False)
    trunk.eval()
    return trunk


def load_checkpoint(path, device: str = "cpu"):
    """Load a visual_b2_mem-v1 checkpoint -> (model on CPU with the full frozen trunk, checkpoint dict). Strict checks."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != HEAD_FORMAT:
        raise RuntimeError(f"{path}: format {ck.get('format')!r}, expected {HEAD_FORMAT}")
    if ck.get("arm") != ARM:
        raise RuntimeError(f"{path}: arm {ck.get('arm')!r}, expected {ARM}")
    if ck.get("symmetric") is not True:
        raise RuntimeError(f"{path}: symmetric {ck.get('symmetric')!r}, Stage 3 is always mirror-tied")
    if "trunk_state_dict" not in ck:
        raise RuntimeError(f"{path}: no trunk_state_dict (Stage 3 carries the frozen B2 v5 trunk)")
    if "input_zoom" not in ck or abs(float(ck["input_zoom"]) - INPUT_ZOOM) > 1e-9:
        raise RuntimeError(f"{path}: input_zoom {ck.get('input_zoom')!r}, Stage 3 expects {INPUT_ZOOM}")
    mem = ck.get("memory", {})
    for k, v in V31.memory_params().items():
        if k in mem and isinstance(v, float) and abs(float(mem[k]) - v) > 1e-9:
            raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
        if k in mem and not isinstance(v, float) and mem[k] != v:
            raise RuntimeError(f"the head was trained with {k}={mem[k]}, the model uses {v}")
    head = KinematicFilmHead()
    head.load_state_dict(ck["state_dict"], strict=True)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(ck["trunk_state_dict"], strict=True)
    freeze_trunk(trunk)
    model = VisualB2Mem(trunk, head, mask_accel=bool(ck.get("mask_accel", True))).eval().to(device)
    return model, ck
'''
_m = _types.ModuleType('visual_b2_mem_model')
_m.__file__ = 'visual_b2_mem_model.py'
exec(compile(_SRC, 'visual_b2_mem_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_b2_mem_model'] = _m

# closed_loop_d1.py sha256 e3dc0dfe15d40971306f9ae1897655f60c38415b834d6d020ed644452cf38988
_SRC = r'''#!/usr/bin/env python3
"""Offline closed-loop kinematic check for D1 heading-memory heads (Idea Creator, range_iter/r6_d1_v3_20261217.md section 3).
Port of /workspace/idea_creator/scratch/r6_forensics/closed_loop_check.py, extended with the +-20 deg / +-4 m starts, the 120 s RIGHT
run, the V-mask views and the GO / KILL gate logic, and with the v3 memory.

Frozen view tokens, so the heading memory is the only feedback.
Plant: kinematic unicycle at constant v, control dt 0.1 s, replan every 0.5 s, euclid pure pursuit with lookahead max(4 m, 1.0 s x v),
|kappa| <= 0.3 1/m. The memory is updated from the simulated yaw change (mean over 0.5 s). Perturbed starts (dyaw, dlat) set the pose
AND are injected into the onset memory (as probe_grid PROBE_MEM_MODE=injected).

Views: 'blank' = mid-grey stitch (V-blank, gate); 'mask' = held-out OpenScene near-straight STRAIGHT stitches with lower_mask
degradation (V-mask, gate, median over frames); 'rangeNN' = Run 22 frames (V-range, diagnostic only, never a gate, and never used
inside the Kaggle kernel).

  python3 closed_loop_d1.py --head <head.pt> --version v2|v3|v31 --trunk <trunk.safetensors> [--range-frames DIR] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
try:  # v3.1 is optional so the embedded D1 v3 kernel (which does not carry heading_mem_v31_model) still imports this module
    import heading_mem_v31_model as V31  # noqa: E402
except ImportError:  # pragma: no cover
    V31 = None

# (no global grad switch: this module is imported by the training kernel; inference runs under no_grad below)
CM = {"L": [1., 0, 0, 0], "S": [0, 1., 0, 0], "R": [0, 0, 1., 0]}
STARTS = ((0, 0), (math.radians(10), 0), (math.radians(-10), 0), (0, 2.0), (0, -2.0),
          (math.radians(20), 0), (math.radians(-20), 0), (0, 4.0), (0, -4.0))
PROTO_STARTS = STARTS[:5]  # the prototype's starts (+-10 deg, +-2 m)


def load_head(path, version: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if version == "v2":
        h = HM.HMHead()
        h.load_state_dict(ck["state_dict"])
        return HM.HeadingMemTied(None, h.eval(), True).eval()
    h = V3.HMHeadV3()
    h.load_state_dict(ck["state_dict"])
    if version == "v31":
        return V31.HeadingMemV31Tied(None, h.eval(), True).eval()
    return V3.HeadingMemV3Tied(None, h.eval(), True).eval()


def head_version(path) -> str:
    fmt = torch.load(path, map_location="cpu", weights_only=False).get("format", "")
    return "v31" if (V31 is not None and fmt == V31.HEAD_FORMAT) else ("v3" if fmt == V3.HEAD_FORMAT else "v2")


@torch.no_grad()
def stitch_tokens(trunk, stitch_chw: torch.Tensor):
    x = MT.stitch_to_trunk_input(stitch_chw)
    return trunk(x), trunk(torch.flip(x, [3]))


def blank_view(trunk):
    return stitch_tokens(trunk, torch.full((1, 3, 256, 1024), 0.5))


def mask_views(trunk, stitches: list, n: int = 20) -> list:
    """stitches: uint8 (256, 1024, 3) held-out near-straight STRAIGHT frames -> lower_mask degraded tokens."""
    out = []
    for i, st in enumerate(stitches[:n]):
        deg = HM.ground_degrade(st, np.random.default_rng(1000 + i), "lower_mask")
        x = torch.from_numpy(np.asarray(deg).copy()).float().permute(2, 0, 1)[None] / 255.0
        out.append(stitch_tokens(trunk, x))
    return out


def range_views(trunk, folder: Path) -> dict:
    from PIL import Image

    out = {}
    for st in (0, 64):
        ims = []
        for cam, w in (("l0", 272), ("f0", 480), ("r0", 272)):
            im = Image.open(folder / f"heading_mem_d1_openscene_v3_step{st:02d}_cam_{cam}.png").convert("RGB")
            if im.size != (w, 256):
                im = im.resize((w, 256), Image.BILINEAR)
            ims.append(np.asarray(im))
        s = torch.from_numpy(np.concatenate(ims, 1).copy()).float().permute(2, 0, 1)[None] / 255.0
        out["range%02d" % st] = stitch_tokens(trunk, s)
    return out


def lookahead_kappa(plan_xy, L):
    pts = np.vstack([[0, 0], plan_xy])
    for i in range(1, len(pts)):
        if np.hypot(*pts[i]) >= L:
            a, b = pts[i - 1], pts[i]
            lo, hi = 0., 1.
            for _ in range(30):
                m = (lo + hi) / 2
                p = a + (b - a) * m
                if np.hypot(*p) < L:
                    lo = m
                else:
                    hi = m
            tgt = a + (b - a) * lo
            break
    else:
        tgt = pts[-1]
    d2 = max(float(tgt @ tgt), 1e-6)
    return max(-0.3, min(0.3, 2 * tgt[1] / d2))


@torch.no_grad()
def rollout(model, view, cmd, version, v=6.0, T=30.0, dyaw=0.0, dlat=0.0):
    """-> list of dicts per replan call: t, psi (world heading, rad), x, y, memory heading error (rad), memory lateral, plan."""
    a, b = view
    mem = HM.HeadingMemory() if version == "v2" else (V31.HeadingMemoryV31() if version == "v31" else V3.HeadingMemoryV3())
    x = y = 0.0
    psi = dyaw
    y = dlat
    psi_prev = psi
    log = []
    for k in range(int(round(T / 0.5))):
        yaw_rate = (psi - psi_prev) / 0.5
        psi_prev = psi
        mem.update(CM[cmd], yaw_rate, v, 0.5)
        if k == 0 and (dyaw or dlat):
            if version == "v2":
                pr = HM.perturb_raw(torch.tensor([mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                    torch.tensor([dlat], dtype=torch.float64))[0].tolist()
                mem.dpsi, mem.xa, mem.ya = pr[0], pr[1], pr[2]
            else:  # v3 and v3.1 share perturb_raw (dpsi += dyaw, lat += dlat)
                pr = V3.perturb_raw(torch.tensor([mem.raw()], dtype=torch.float64), torch.tensor([dyaw], dtype=torch.float64),
                                    torch.tensor([dlat], dtype=torch.float64))[0].tolist()
                mem.dpsi, mem.lat = pr[0], pr[2]
        u = torch.tensor([CM[cmd] + [v, 0., 0., 0.]])
        p = model.combine(a, b, u, torch.tensor([mem.raw()], dtype=torch.float32), torch.tensor([mem.t]), torch.tensor([v]))[0].numpy()
        st = mem.state(v)
        c, s = math.cos(psi), math.sin(psi)
        plan_w = np.stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]], 1)
        log.append({"t": k * 0.5, "psi": psi, "x": x, "y": y, "herr": math.radians(st["heading_error_deg"]),
                    "lat": st["lateral_offset_m"], "plan": p.copy()})
        for _ in range(5):
            c, s = math.cos(psi), math.sin(psi)
            rel = plan_w - [x, y]
            pe = np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], 1)
            kap = lookahead_kappa(pe[pe[:, 0] > -1], max(4.0, v * 1.0))
            psi += kap * v * 0.1
            x += v * math.cos(psi) * 0.1
            y += v * math.sin(psi) * 0.1
    log.append({"t": T, "psi": psi, "x": x, "y": y, "herr": None, "lat": None, "plan": None})
    return log


def proto_summary(lg) -> dict:
    """The prototype's summary (same keys and rounding)."""
    hd = [math.degrees(r["psi"]) for r in lg[:-1]]
    tt = [r["t"] for r in lg[:-1]]
    rate = [(hd[i] - hd[i - 1]) / 0.5 for i in range(1, len(hd))]
    late = [rate[i] for i in range(len(rate)) if tt[i + 1] >= 10]
    dyaw0 = hd[0]
    return {"dpsi30_deg": round(hd[-1] - dyaw0, 1), "mean_rate_10_30": round(float(np.mean(late)), 2),
            "max_abs_rate": round(float(np.max(np.abs(rate))), 2), "y30": round(lg[-2]["y"], 1),
            "herr_final": round(math.degrees(lg[-2]["herr"]), 1), "lat_feat_final": round(lg[-2]["lat"], 1)}


def prototype_reproduction(model, trunk, range_dir: Path | None) -> dict:
    """Exactly the prototype's loop (v2, blank + range views, prototype starts) -> same dict as closed_loop_v2_result.json."""
    V = {"blank": blank_view(trunk)}
    if range_dir is not None:
        V.update(range_views(trunk, range_dir))
    res = {}
    for vn in [k for k in ("blank", "range00", "range64") if k in V]:
        for cmd in "SRL":
            for v in (6.0, 3.0):
                for dyaw, dlat in PROTO_STARTS:
                    if (dyaw or dlat) and v != 6.0:
                        continue
                    lg = rollout(model, V[vn], cmd, "v2", v, 30.0, dyaw, dlat)
                    res[f"{vn} {cmd} v{v:g} dyaw{math.degrees(dyaw):+.0f} dlat{dlat:+g}"] = proto_summary(lg)
    return res


# ---------------------------------------------------------------------------------------------------------------- gates
def at(lg, t):
    return min(lg, key=lambda r: abs(r["t"] - t))


def rates_deg(lg):
    ps = [math.degrees(r["psi"]) for r in lg]
    return [((ps[i] - ps[i - 1]) / 0.5, lg[i]["t"]) for i in range(1, len(ps))]


@torch.no_grad()
def memory_response(model, view, version, v=6.0) -> dict:
    """Frozen view, STRAIGHT, onset: central differences of the plan w.r.t. the memory perturbation.
    heading: d h(1 s) / d(heading error), heading error = -(injected dyaw) -> -(h(+d) - h(-d)) / (2 d)
    lateral: d y(2 s) / d(lat), lat = injected dlat -> (y(+l) - y(-l)) / (2 l). Compared with the label response."""
    a, b = view
    u = torch.tensor([CM["S"] + [v, 0., 0., 0.]])
    zero = torch.zeros(1, 5)

    def plan(dyaw, dlat):
        raw = (HM if version == "v2" else (V31 if version == "v31" else V3)).perturb_raw(zero, torch.tensor([dyaw]), torch.tensor([dlat]))
        return model.combine(a, b, u, raw, torch.zeros(1), torch.tensor([v]))[0]

    def lab(dyaw, dlat):
        base = torch.zeros(8, 3)
        base[:, 0] = torch.arange(1, 9) * 0.5 * v
        return MT.perturb_target(base, 0.5, dyaw, dlat)

    d = math.radians(5.0)
    hp, hm_ = plan(d, 0.0), plan(-d, 0.0)
    lh_p, lh_m = lab(d, 0.0), lab(-d, 0.0)
    g_h = -float(hp[1, 2] - hm_[1, 2]) / (2 * d)
    l_h = -float(lh_p[1, 2] - lh_m[1, 2]) / (2 * d)
    ell = 1.0
    yp, ym = plan(0.0, ell), plan(0.0, -ell)
    ly_p, ly_m = lab(0.0, ell), lab(0.0, -ell)
    g_l = float(yp[3, 1] - ym[3, 1]) / (2 * ell)
    l_l = float(ly_p[3, 1] - ly_m[3, 1]) / (2 * ell)
    return {"heading_gain": g_h, "heading_label": l_h, "heading_ratio": g_h / l_h if l_h else float("nan"),
            "lat_gain": g_l, "lat_label": l_l, "lat_ratio": g_l / l_l if l_l else float("nan")}


def view_gates(model, view, version, full_starts=True) -> dict:
    starts = STARTS if full_starts else PROTO_STARTS
    R = {}
    for cmd in "SRL":
        for v in (6.0, 3.0):
            R[(cmd, v, 0.0, 0.0)] = rollout(model, view, cmd, version, v, 30.0)
        for dy, dl in starts[1:]:
            for cmd in "SRL":
                R[(cmd, 6.0, dy, dl)] = rollout(model, view, cmd, version, 6.0, 30.0, dy, dl)
    R[("R", 6.0, "120")] = rollout(model, view, "R", version, 6.0, 120.0)
    out = {"memory": memory_response(model, view, version)}

    # G2 STRAIGHT recovery from +-20 deg / +-4 m (or the prototype's +-10 / +-2 if not full)
    rec = []
    for dy, dl in starts[1:]:
        if not full_starts and abs(math.degrees(dy)) > 10.5:
            continue
        lg = R[("S", 6.0, dy, dl)]
        e10, l10 = at(lg, 10.0), at(lg, 10.0)
        herr0 = abs(dy) if dy else 0.0
        lat0 = abs(dl)
        after5 = [abs(r["psi"]) for r in lg if r["t"] >= 5.0]
        init = max(herr0, 1e-9)
        ok_h = abs(e10["psi"]) < math.radians(3.0)
        ok_l = abs(l10["y"]) < 0.5
        ok_osc = (max(after5) < 0.5 * herr0) if dy else True
        worse = (abs(e10["psi"]) > herr0 + 1e-9) if dy else (abs(l10["y"]) > lat0 + 1e-9)
        rec.append({"dyaw_deg": round(math.degrees(dy), 1), "dlat_m": dl, "herr_10s_deg": round(math.degrees(e10["psi"]), 2),
                    "lat_10s_m": round(l10["y"], 3), "peak_herr_after_5s_deg": round(math.degrees(max(after5)), 2),
                    "pass": bool(ok_h and ok_l and ok_osc), "worse_than_start": bool(worse)})
    out["straight_recovery"] = rec

    # G3 RIGHT / LEFT 30 s
    turns = {}
    for cmd in "RL":
        for v in (6.0, 3.0):
            lg = R[(cmd, v, 0.0, 0.0)]
            tot = math.degrees(lg[-1]["psi"] - lg[0]["psi"])
            rr = rates_deg(lg)
            late = [abs(r) for r, t in rr if t >= 10.0]
            turns[f"{cmd} v{v:g}"] = {"heading_change_deg": round(tot, 2), "mean_abs_rate_10_30": round(float(np.mean(late)), 3),
                                      "max_abs_rate": round(max(abs(r) for r, _ in rr), 3)}
    out["turns_30s"] = turns

    # G4 120 s RIGHT + wrap check on the memory heading error
    lg = R[("R", 6.0, "120")]
    herr = [r["herr"] for r in lg if r["herr"] is not None]
    wrap_flip = any((herr[i] * herr[i - 1] < 0) and abs(herr[i] - herr[i - 1]) > math.pi / 2 for i in range(1, len(herr)))
    out["right_120s"] = {"heading_change_deg": round(math.degrees(lg[-1]["psi"] - lg[0]["psi"]), 2), "wrap_sign_flip": bool(wrap_flip),
                         "max_abs_mem_heading_error_deg": round(math.degrees(max(abs(h) for h in herr)), 2)}

    # G5 perturbed RIGHT / LEFT within 5 deg of the unperturbed rollout at t = 10 s
    pert = []
    for cmd in "RL":
        base = math.degrees(at(R[(cmd, 6.0, 0.0, 0.0)], 10.0)["psi"])
        for dy, dl in starts[1:]:
            h10 = math.degrees(at(R[(cmd, 6.0, dy, dl)], 10.0)["psi"])
            pert.append({"cmd": cmd, "dyaw_deg": round(math.degrees(dy), 1), "dlat_m": dl, "diff_deg": round(h10 - base, 2)})
    out["perturbed_turns"] = pert

    # mirror: LEFT rollout = mirror of RIGHT
    lr, rr_ = R[("L", 6.0, 0.0, 0.0)], R[("R", 6.0, 0.0, 0.0)]
    out["mirror"] = {"max_dy_m": max(abs(p["y"] + q["y"]) for p, q in zip(lr, rr_)),
                     "max_dpsi_rad": max(abs(p["psi"] + q["psi"]) for p, q in zip(lr, rr_))}
    out["max_abs_heading_change_30s_RL_deg"] = max(abs(math.degrees(R[(c, v, dy, dl)][-1]["psi"] - R[(c, v, dy, dl)][0]["psi"]))
                                                  for c in "RL" for v in (6.0, 3.0) for dy, dl in starts
                                                  if (c, v, dy, dl) in R)
    return out


def turn_ok(cmd, m):
    lo, hi = (-90.0, -20.0) if cmd == "R" else (20.0, 90.0)
    return lo <= m["heading_change_deg"] <= hi and m["mean_abs_rate_10_30"] <= 3.0 and m["max_abs_rate"] <= 20.0


def gates(per_view: dict, offline: dict | None = None) -> dict:
    """per_view: {'blank': view_gates(...), 'mask': [view_gates(...) ...]}. Median over V-mask for the continuous criteria."""
    crit, kill = {}, {}
    blank = per_view["blank"]
    masks = per_view.get("mask") or []

    def med(vals):
        return float(np.median(vals)) if vals else float("nan")

    mh_b, ml_b = blank["memory"]["heading_ratio"], blank["memory"]["lat_ratio"]
    crit["1_memory_alive_blank"] = 0.3 <= mh_b <= 2.0 and 0.3 <= ml_b <= 2.0
    if masks:
        mh = [m["memory"]["heading_ratio"] for m in masks]
        ml = [m["memory"]["lat_ratio"] for m in masks]
        crit["1_memory_alive_mask_median"] = 0.3 <= med(mh) <= 2.0 and 0.3 <= med(ml) <= 2.0
        crit["1_memory_sign_mask_ge_0.95"] = (np.mean([x > 0 for x in mh]) >= 0.95) and (np.mean([x > 0 for x in ml]) >= 0.95)
        alive_median = med(mh + ml)
    else:
        alive_median = float(np.median([mh_b, ml_b]))
    views = [blank] + masks
    crit["2_straight_recovery"] = all(r["pass"] for w in views for r in w["straight_recovery"])
    crit["3_turns_30s"] = all(turn_ok(k[0], m) for w in views for k, m in w["turns_30s"].items())
    crit["4_right_120s"] = all(abs(w["right_120s"]["heading_change_deg"]) <= 135.0 and not w["right_120s"]["wrap_sign_flip"] for w in views)
    crit["5_perturbed_turns_within_5deg"] = all(abs(p["diff_deg"]) <= 5.0 for w in views for p in w["perturbed_turns"])
    mir = max(blank["mirror"]["max_dy_m"], blank["mirror"]["max_dpsi_rad"])
    crit["6_mirror_le_1e-3"] = mir <= 1e-3
    if offline is not None:
        crit["7_offline_road_visible_sign_ge_0.9"] = bool(offline.get("road_visible_sign_ge_0.9"))
        crit["7_offline_command_spread_onset_ge_2.0m"] = bool(offline.get("command_spread_onset_ge_2.0m"))
        crit["7_offline_held_ade_le_B_plus_0.15"] = bool(offline.get("held_ade_le_B_plus_0.15"))
    kill["memory_alive_median_lt_0.15"] = alive_median < 0.15
    kill["turn_30s_heading_change_gt_180"] = any(w["max_abs_heading_change_30s_RL_deg"] > 180.0 for w in views)
    kill["straight_perturbed_worse_at_10s"] = any(r["worse_than_start"] for w in views for r in w["straight_recovery"])
    kill["mirror_gt_1e-2"] = mir > 1e-2
    verdict = "GO" if all(crit.values()) else ("KILL" if any(kill.values()) else "NO-GO")
    return {"verdict": verdict, "criteria": {k: bool(v) for k, v in crit.items()}, "kill": {k: bool(v) for k, v in kill.items()},
            "memory_alive_median": alive_median, "mirror_error": mir, "vmask_frames": len(masks)}


class _single_thread:
    """Batch-1 head forwards on CPU are ~30x slower with many torch threads (thread sync overhead, worse when the box is
    loaded): 24.9 s vs 0.74 s per 30 s rollout measured at 4 vs 1 threads. Results are unchanged. The previous thread
    count is restored afterwards so the training kernel that imports this module is unaffected."""

    def __enter__(self):
        self.prev = torch.get_num_threads()
        torch.set_num_threads(1)
        return self

    def __exit__(self, *exc):
        torch.set_num_threads(self.prev)
        return False


def run_check(model, trunk, version, mask_stitches: list | None = None, range_dir: Path | None = None, offline=None,
              log=print) -> dict:
    with _single_thread():
        return _run_check(model, trunk, version, mask_stitches, range_dir, offline, log)


def _run_check(model, trunk, version, mask_stitches: list | None = None, range_dir: Path | None = None, offline=None,
               log=print) -> dict:
    per_view = {"blank": view_gates(model, blank_view(trunk), version)}
    log("closed loop: V-blank done", json.dumps(per_view["blank"]["turns_30s"]))
    if mask_stitches:
        per_view["mask"] = []
        for i, vw in enumerate(mask_views(trunk, mask_stitches)):
            per_view["mask"].append(view_gates(model, vw, version))
        log(f"closed loop: V-mask done ({len(per_view['mask'])} frames)")
    res = {"version": version, "blank": per_view["blank"], "mask": per_view.get("mask", [])}
    if range_dir is not None:
        res["range_diagnostic"] = {k: view_gates(model, v, version) for k, v in range_views(trunk, range_dir).items()}
    res["gates"] = gates(per_view, offline)
    return res


# ---------------------------------------------------------------- D1 v3.2: post-onset lateral response gate (opt-in)
POST_ONSET_T = (5.0, 10.0, 20.0)     # s since onset
POST_ONSET_V = (3.0, 6.0)            # m/s
POST_ONSET_MIN = 0.2                 # lateral response (ratio to the label response) must be >= 0.2


@torch.no_grad()
def post_onset_lateral_response(model, view, version, t: float, v: float) -> float:
    """Lateral response at time t since onset, as in gate 1 but with the memory clock at t (and its onset flag):
    d y(2 s) / d(lat) from central differences lat = +-1 m, divided by the label response."""
    a, b = view
    u = torch.tensor([CM["S"] + [v, 0., 0., 0.]])
    zero = torch.zeros(1, 5)
    mod = HM if version == "v2" else (V31 if version == "v31" else V3)
    tt = torch.tensor([float(t)])

    def plan(dlat):
        raw = mod.perturb_raw(zero, torch.tensor([0.0]), torch.tensor([dlat]))
        return model.combine(a, b, u, raw, tt, torch.tensor([v]))[0]

    base = torch.zeros(8, 3)
    base[:, 0] = torch.arange(1, 9) * 0.5 * v
    l_l = float(MT.perturb_target(base, 0.5, 0.0, 1.0)[3, 1] - MT.perturb_target(base, 0.5, 0.0, -1.0)[3, 1]) / 2
    g_l = float(plan(1.0)[3, 1] - plan(-1.0)[3, 1]) / 2
    return g_l / l_l if l_l else float("nan")


def post_onset_lateral_check(model, views: dict, mask_views_: list | None = None, version: str = "v31") -> dict:
    """views: {'blank': view}. Returns per-case responses, the gate (>= 0.2 everywhere) and the KILL flag (any negative)."""
    res = {"blank": {}, "mask_median": {}}
    for v in POST_ONSET_V:
        for t in POST_ONSET_T:
            res["blank"][f"v{v:g} t{t:g}"] = post_onset_lateral_response(model, views["blank"], version, t, v)
            if mask_views_:
                vals = [post_onset_lateral_response(model, mv, version, t, v) for mv in mask_views_]
                res["mask_median"][f"v{v:g} t{t:g}"] = float(np.median(vals))
    allv = list(res["blank"].values()) + list(res["mask_median"].values())
    res["min_response"] = float(min(allv)) if allv else float("nan")
    res["pass"] = bool(allv) and all(x >= POST_ONSET_MIN for x in allv)
    res["kill_negative"] = any(x < 0 for x in allv)
    res["vmask_frames"] = len(mask_views_ or [])
    return res


def apply_post_onset_gate(gates_: dict, post: dict) -> dict:
    """Add the post-onset lateral gate to a gates dict (v3.2 only): a GO also needs it; a negative response is a KILL."""
    g = json.loads(json.dumps(gates_))
    g["criteria"]["9_post_onset_lateral_response_ge_0.2"] = bool(post.get("pass"))
    g["kill"]["post_onset_lateral_response_negative"] = bool(post.get("kill_negative"))
    if post.get("kill_negative"):
        g["verdict"] = "KILL"
    elif g["verdict"] == "GO" and not post.get("pass"):
        g["verdict"] = "NO-GO"
    g["post_onset_lateral"] = post
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--version", default=None, choices=(None, "v2", "v3", "v31"))
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--range-frames", default=None)
    ap.add_argument("--post-onset", action="store_true", help="D1 v3.2: also run the post-onset lateral response gate (V-blank)")
    ap.add_argument("--prototype", action="store_true", help="reproduce the prototype's closed_loop_v2_result.json exactly")
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    version = A.version or head_version(A.head)
    model = load_head(A.head, version)
    trunk = MT.Dinov2Trunk(A.trunk)
    rd = Path(A.range_frames) if A.range_frames else None
    res = prototype_reproduction(model, trunk, rd) if A.prototype else run_check(model, trunk, version, None, rd)
    txt = json.dumps(res, indent=1)
    if A.out:
        Path(A.out).write_text(txt)
    if A.post_onset and not A.prototype:
        with _single_thread():
            post = post_onset_lateral_check(model, {"blank": blank_view(trunk)}, None, version)
        res["gates"] = apply_post_onset_gate(res["gates"], post)
    print(txt if A.prototype else json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
'''
_m = _types.ModuleType('closed_loop_d1')
_m.__file__ = 'closed_loop_d1.py'
exec(compile(_SRC, 'closed_loop_d1.py', 'exec'), _m.__dict__)
_sys.modules['closed_loop_d1'] = _m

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

# kaggle_b2/train_b2_v5.py sha256 9a13f00c11808cf2c6be94506044f64fd35d9b1c81f1a598d1c0bdc08fb0f2ed
_SRC = r'''#!/usr/bin/env python3
"""Visual-First B2 v5 training kernel (Idea Creator's range_iter/r7_visual_b2_v5_20261220.md, 20 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2_v4.py (B2 v4, commit f19ffcb; that file is left untouched) with the v5 changes (everything that fixed
steering and donuts in v4 is kept: kinematic unicycle head, W_CONSIST 0.5 on logged-STRAIGHT, W_HINGE 0, zoom 1.30, K = 4):
  Fix 1a  moving-frame filter on TRAINING frames only: keep vx >= 1.5 m/s AND x4_gt >= 6.0 m; held-out frames unfiltered; frame counts
          before / after logged at step 0; class-balance check on the filtered train set; held_ade_moving_m reported
  Fix 1b  (ax, ay) masked to 0 inside the model (VisualB2Kinematic mask_accel=True) in training, timing and Stage 1
  Fix 1c  mirror-safe vx jitter / zero-speed dropout on 50 % of training frames (15 % vx = 0, 35 % vx + U(-2.5, +1.5) clamped >= 0),
          one draw per frame shared by the clean view, its perturbations and the mirrored branch; labels unchanged
  Fix 2   TRAIN_CAP_MIN 76.0, EVAL_CAP_S 420.0, restoring eval on 25 log-stratified near-straight frames; Stage 1 speed checks
          (zero-speed escape, braking immunity, cruise ratios)
Checkpoint head_B2v5.pt (format visual_b2-v5, arm B2v5, input_zoom 1.30, mask_accel True). Single file
kaggle_b2/kernel_v5/train_b2_v5_kernel.py, built by kaggle_b2/build_kernel_v5.py. Launch only by GPU Bot.
B2 v4 description follows.

Visual-First B2 v4 training kernel (Idea Creator's range_iter/r7_visual_b2_v4_20261219.md, 19 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2_v3.py (B2 v3, commit e9c3d62; that file is left untouched) with the three v4 changes:
  Change 1  consistency loss restored, W_CONSIST = 0.5, margin 0.5 m, on the clean view of training frames whose LOGGED command is
            STRAIGHT only (v2 form 0.5 * (hinge(L, S) + hinge(R, S))); W_HINGE stays 0
  Change 2  centred zoom Z = 1.60 -> 1.30 on every view; step-0 smear check: 0.00 % at +-1 m / +-5 deg, <= 2.0 % at +-2 m,
            <= 4.0 % at +-10 deg
  Change 3  Stage 1: 400-frame subset kept for ADE / mirror / report-only command check; clean + 5 OOD restoring_eval on a
            deterministic log-stratified 60-frame subset of the subset's near-straight frames; eval seconds per check logged
Checkpoint head_B2v4.pt (format visual_b2-v4, arm B2v4, input_zoom 1.30). Single file kaggle_b2/kernel_v4/train_b2_v4_kernel.py,
built by kaggle_b2/build_kernel_v4.py. Launch only by GPU Bot.
B2 v3 description follows.

Visual-First B2 v3 training kernel (Idea Creator's range_iter/r7_visual_b2_v3_20261219.md, 19 Dec 2026). Kaggle T4.
Copy of kaggle_b2/train_b2.py (B2 v2, commit dfc8612; that file is left untouched) with the four v3 fixes:
  Fix 1  kinematic unicycle head (KinematicHead + VisualB2Kinematic, format visual_b2-v3): mirror tie on (ds, dpsi) BEFORE midpoint
         integration; auxiliary heading + step arc-length L1 loss (W 0.5)
  Fix 2  command hinge and consistency losses removed (W_HINGE = W_CONSIST = 0); command one-hot input kept; command class counts per
         split and onset counts logged at step 0; mild class-balanced sampling only if train RIGHT or LEFT < 5 % (up to 10 %)
  Fix 3  centred zoom Z = 1.60 on every camera crop of every view (train, timing, Stage 1); perturbations dyaw +-5/+-10 deg and
         dlat +-1/+-2 m (no +-4 m); 0 replicated-border pixels asserted for 3 cameras x 8 perturbations
  Fix 4  fast Stage 1 on a fixed stratified 400-frame held-out subset, hard 5 min timeout -> verdict STAGE1_TIMEOUT, rc 0
Single file kaggle_b2/kernel_v3/train_b2_v3_kernel.py, built by kaggle_b2/build_kernel_v3.py. Launch only by GPU Bot.
Original v2 description follows.

Visual-First B2 training kernel (Idea Creator's range_iter/r7_visual_b2_20261219.md, data budget pinned 19 Dec 2026). Kaggle T4.

PUBLIC DATA ONLY: OpenScene v1.1 trainval (HF OpenDriveLab/OpenScene, cc-by-nc-sa-4.0, not gated), the 8 smallest camera shards
(146, 144, 143, 126, 58, 139, 128, 163: 49 logs, 0 overlap with mini). Nothing from Range, Mars, Hellas or our scenes is read, used for
training, tuning or checkpoint choice. Single file kaggle_b2/kernel/train_b2_kernel.py, built by kaggle_b2/build_kernel.py.
Launch only by GPU Bot.

  step 0  download openscene_metadata_trainval.tgz to TMP (resumable), keep only the 49 log pickles, delete it; download the 8 shards one at a time into /tmp/b2_tmp,
          keep CAM_F0 / CAM_L0 / CAM_R0 of the chosen logs, save each frame's three quarter-scale camera images (from which the
          256x1024 ltfv7 stitch is an exact crop) as one lossless PNG, delete raw JPEGs + .tgz;
          log exact frame count and free disk of /tmp and /kaggle/working
  step 0t timing: 20 warm-up + 200 training frames (full forward + backward, K = 4, fp16 AMP, real augmentation + decode path);
          s_frame (median), peak VRAM, peak RSS -> deterministic EPOCHS / N_EPOCH_FRAMES / K rule
  step 1  train the memory-free mirror-tied model (top K blocks + final LN unfrozen): imitation + pairwise restoring (W 1.0) +
          onset command hinge (W 0.5) + consistency hinge (W 0.5); no rollout loss. Last epoch kept.
  step 2  save head_B2v4.pt, then fast Stage 1 on a 400-frame held-out subset (restoring checks on 60 near-straight frames) -> verdict_B2v4.json, results.json
B2 v5: step 2 saves head_B2v5.pt, then Stage 1 (restoring checks on 25 near-straight frames, speed checks) -> verdict_B2v5.json.
Knobs (tests only): B2_OUT, B2_TMP, B2_FAKE (skip downloads), B2_EPOCHS_FORCE, B2_TIMING_FRAMES, B2_WARMUP_FRAMES, B2_MICRO, B2_WORKERS,
B2_EVAL_CAP_S (Stage 1 timeout, default 300 s).
B2 v5 knobs (tests only): B2_EVAL_CAP_S default 420 s.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import pickle
import resource
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import mirror_tied_model as MT
import heading_mem_model as HM
import heading_mem_v3_model as V3
import visual_b2_model as B2
import train_b1 as B1

WORK = Path(os.environ.get("B2_OUT", "/kaggle/working"))
TMP = Path(os.environ.get("B2_TMP", "/tmp/b2_tmp"))
FRAMES = TMP / "frames"
FAKE = os.environ.get("B2_FAKE") == "1"
HF = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1"
META_URL = f"{HF}/openscene_metadata_trainval.tgz"
SHARD_URL = HF + "/openscene_sensor_trainval_camera/openscene_sensor_trainval_camera_{i}.tgz"
TRUNK_REVISION = B1.TRUNK_REVISION
TRUNK_URL = B1.TRUNK_URL
TRUNK_SHA256 = B1.TRUNK_SHA256
SHARDS = (146, 144, 143, 126, 58, 139, 128, 163)
SHARD_LOGS = {
    146: ["2021.07.16.21.17.55_veh-26_03860_03930", "2021.08.31.17.42.52_veh-40_01331_01444", "2021.09.15.15.34.53_veh-28_01533_01596",
          "2021.07.09.16.12.19_veh-26_07208_07271", "2021.07.16.23.22.27_veh-14_01383_01479", "2021.06.14.17.26.26_veh-38_04285_04392"],
    144: ["2021.06.14.13.27.42_veh-35_01342_01461", "2021.10.11.02.57.41_veh-50_00704_00776", "2021.09.15.13.16.40_veh-28_01473_01612",
          "2021.09.15.12.32.43_veh-28_00202_00323", "2021.06.14.18.13.35_veh-26_04412_04536", "2021.07.09.01.37.16_veh-26_01726_01793"],
    143: ["2021.06.14.16.32.09_veh-35_01710_01770", "2021.07.16.21.17.55_veh-26_00715_00781", "2021.08.17.18.43.12_veh-43_02784_02851",
          "2021.06.09.12.39.51_veh-26_03951_04180", "2021.06.09.14.50.36_veh-26_01124_01198", "2021.06.14.18.33.41_veh-35_00016_00213"],
    126: ["2021.06.14.20.14.09_veh-26_01121_01211", "2021.06.14.13.28.41_veh-12_03312_03409", "2021.08.31.16.37.21_veh-40_00798_00955",
          "2021.06.09.11.54.15_veh-12_04138_04355", "2021.10.01.19.16.42_veh-28_02447_02517", "2021.06.14.16.48.02_veh-12_00585_00672"],
    58: ["2021.05.12.23.36.44_veh-35_01585_01724", "2021.10.11.05.34.05_veh-50_00838_00947", "2021.06.23.14.54.32_veh-16_00421_00625",
         "2021.06.09.17.23.18_veh-38_02316_02391", "2021.06.09.14.58.55_veh-35_02580_02649", "2021.08.24.20.03.01_veh-45_00171_00238",
         "2021.06.14.18.33.41_veh-35_04768_04894"],
    139: ["2021.06.23.22.05.48_veh-16_00602_00800", "2021.06.14.20.14.09_veh-26_00024_00237", "2021.08.17.15.02.08_veh-45_00723_00823",
          "2021.06.09.14.58.55_veh-35_05655_05745", "2021.06.09.11.54.15_veh-12_03917_04069", "2021.08.31.12.54.56_veh-40_00024_00106"],
    128: ["2021.10.01.13.28.54_veh-28_01421_01615", "2021.10.11.08.31.07_veh-50_01576_01734", "2021.06.14.14.25.15_veh-26_04629_04724",
          "2021.06.14.14.25.15_veh-26_04735_04829", "2021.06.14.14.25.15_veh-26_01600_01699", "2021.10.06.13.21.47_veh-28_01002_01116"],
    163: ["2021.09.15.14.50.05_veh-28_01392_01458", "2021.08.17.18.43.12_veh-43_01611_01812", "2021.06.09.14.50.36_veh-26_05055_05138",
          "2021.06.14.16.32.09_veh-35_04749_05027", "2021.06.23.20.43.31_veh-16_00588_00792", "2021.07.09.01.37.16_veh-26_05710_05791"],
}
LOGS = sorted({lg for s in SHARDS for lg in SHARD_LOGS[s]})
DT = B1.DT
D1_PERTURB = list(B2.PERTURB_V3)  # v3: dyaw +-5, +-10 deg and dlat +-1, +-2 m (dlat +-4 m dropped)
N_PERT = 2
W_PAIR, W_AUX = 1.0, B2.W_AUX_V3
W_HINGE = 0.0
W_CONSIST, CONSIST_MARGIN = 0.5, 0.5  # v4 Change 1: consistency on logged-STRAIGHT frames only
CONSIST_FORM = "v2 form: l_cons = 0.5 * (consistency_hinge(y4_L, y4_S) + consistency_hinge(y4_R, y4_S)), mean over logged-STRAIGHT frames"
ZOOM = 1.30  # v4 Change 2
HEAD_FORMAT_V4, ARM_V4 = "visual_b2-v4", "B2v4"
SMEAR_BOUNDS = {"pm1m_pm5deg_max_frac": 0.0, "pm2m_max_frac": 0.02, "pm10deg_max_frac": 0.04}
HEAD_FORMAT_V5, ARM_V5 = "visual_b2-v5", "B2v5"
MASK_ACCEL = True  # v5 Fix 1b
MOVE_VX_MIN, MOVE_X4_MIN = 1.5, 6.0  # v5 Fix 1a
VX_DROP_P, VX_JITTER_P = 0.15, 0.35  # v5 Fix 1c
VX_JITTER_LO, VX_JITTER_HI = -2.5, 1.5
ZERO_ESCAPE_MIN_X4 = 4.0
RESTORE_FRAMES = 25  # v5 Fix 2 (v4: 60)
ONSET_S = 6.0
STAGE1_FRAMES, STAGE1_NEAR = 400, 200
EVAL_CAP_S = float(os.environ.get("B2_EVAL_CAP_S", 420.0))  # v5: 7 min
LR_TRUNK, WD_TRUNK, LR_HEAD, WD_HEAD = 2e-5, 0.05, 3e-4, 0.01
WARMUP_FRAC, MIN_LR_FRAC, GRAD_CLIP = 0.05, 0.1, 1.0
MICRO, ACCUM = int(os.environ.get("B2_MICRO", 16)), 4     # 16 frames x 4 = effective 64 frames
PREP_CAP_MIN, TRAIN_CAP_MIN, EVAL_CAP_MIN, ABORT_MIN = 25.0, 76.0, 7.0, 108.0  # v5: train cap 76 min, eval reserve 7 min
TIMING_FRAMES = int(os.environ.get("B2_TIMING_FRAMES", 200))
WARMUP_FRAMES = int(os.environ.get("B2_WARMUP_FRAMES", 20))
WORKERS = int(os.environ.get("B2_WORKERS", max(2, min(4, os.cpu_count() or 2))))
T0 = time.time()
LOG_LINES: list[str] = []


def log(*a):
    line = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG_LINES.append(line)
    try:
        (WORK / "log.txt").write_text("\n".join(LOG_LINES) + "\n")
    except OSError:
        pass


def wall_min() -> float:
    return (time.time() - T0) / 60


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # ru_maxrss is KiB on Linux


def free_gib(p: Path) -> float:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 2**30


class Abort(Exception):
    pass


def start_abort_timer():
    def boom():
        log(f"ABORT: kernel wall {ABORT_MIN} min reached")
        try:
            (WORK / "results.json").write_text(json.dumps({"status": f"ABORTED: {ABORT_MIN} min kernel wall", "log_tail": LOG_LINES[-50:]}, indent=1))
            (WORK / "rc").write_text("5\n")
        finally:
            os._exit(5)
    t = threading.Timer(max(1.0, ABORT_MIN * 60 - (time.time() - T0)), boom)
    t.daemon = True
    t.start()
    return t


# ------------------------------------------------------------------------------------------------------------ data prep
def download_metadata(tgz: Path, attempts: int = 3) -> None:
    """Resumable download of openscene_metadata_trainval.tgz (7.05 GB) to tgz; up to `attempts` curl runs, each resuming (-C -)."""
    last = None
    for k in range(1, attempts + 1):
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(tgz), META_URL])
        if r.returncode == 0:
            return
        last = r.returncode
        log(f"metadata download attempt {k}/{attempts} failed, curl rc {r.returncode}")
        time.sleep(2)
    raise RuntimeError(f"metadata download failed after {attempts} attempts, curl rc {last}")


def stream_metadata() -> dict[str, list[dict]]:
    """Download openscene_metadata_trainval.tgz (7.05 GB) to TMP, extract only the 49 chosen log pickles (stop as soon as all
    are found), and delete the archive."""
    d = TMP / "meta"
    d.mkdir(parents=True, exist_ok=True)
    tgz = TMP / "openscene_metadata_trainval.tgz"
    want = set(LOGS)
    kept = {}
    try:
        t0 = time.time()
        download_metadata(tgz)
        t_dl = time.time() - t0
        t1 = time.time()
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".pkl"):
                    continue
                parts = Path(m.name).parts
                stem = Path(m.name).stem
                if stem in want and stem not in kept and "test" not in parts and "mini" not in parts:
                    data = tf.extractfile(m).read()
                    (d / f"{stem}.pkl").write_bytes(data)
                    kept[stem] = pickle.loads(data)
                    if len(kept) == len(want):
                        break
        t_ex = time.time() - t1
        log(f"metadata: download {t_dl:.1f} s ({tgz.stat().st_size} B), extraction {t_ex:.1f} s, kept {len(kept)}/{len(want)} logs")
    finally:
        tgz.unlink(missing_ok=True)
    missing = sorted(want - set(kept))
    if missing:
        raise RuntimeError(f"metadata: {len(missing)} chosen logs not found, e.g. {missing[:3]}")
    return kept


def stack_views(paths: dict[str, str]) -> np.ndarray:
    """(810, 480, 3) uint8 RGB: the three quarter-scale camera images (IMREAD_REDUCED_COLOR_4, as B1) stacked vertically
    L0 / F0 / R0. The 256x1024 ltfv7 stitch is an exact crop + concat of this (see stitch_of), and the B1 / D1 perturbation warps
    the full quarter-scale image before the crop, so the stored frame keeps the rows / columns the warp can pull in."""
    import cv2

    outs = []
    for cam in B1.CAMS:
        img = cv2.imread(paths[cam], cv2.IMREAD_REDUCED_COLOR_4)
        if img is None or img.shape[:2] != (270, 480):
            raise ValueError(f"{paths[cam]}: unexpected image {None if img is None else img.shape}")
        outs.append(img[:, :, ::-1])
    return np.ascontiguousarray(np.concatenate(outs, 0))


def stitch_of(stack: np.ndarray) -> np.ndarray:
    """Un-zoomed ltfv7 stitch (v2 behaviour); v3 views go through zoom_np (perturb_stack applies it to clean views too)."""
    outs = []
    for k, cam in enumerate(B1.CAMS):
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(stack[k * 270:(k + 1) * 270][r0:r1, c0:c1])
    st = np.concatenate(outs, 1)
    assert st.shape == (256, 1024, 3)
    return np.ascontiguousarray(st)


def zoom_source_samples(cam: str, dyaw: float, dlat: float, zoom: float = ZOOM) -> tuple[np.ndarray, np.ndarray]:
    """Source pixel coordinates (in the 480x270 quarter-scale image) that the centred-zoom crop pixels of `cam` sample after the
    perturbation warp. warpPerspective maps dst(x, y) = src(H^-1 [x, y, 1]); the zoom maps output pixel i to crop coordinate
    (size - size/zoom)/2 + (i + 0.5)/zoom - 0.5 (bilinear, align_corners=False), offset by the ltfv7 crop origin."""
    Hi = np.linalg.inv(B1.perturb_homography(cam, dyaw, dlat))
    r0, r1, c0, c1 = B1.CROP[cam]
    h, w = r1 - r0, c1 - c0
    def axis(size, off):
        win = size / zoom
        return off + (size - win) / 2 + (np.arange(size) + 0.5) / zoom - 0.5
    ys, xs = np.meshgrid(axis(h, r0), axis(w, c0), indexing="ij")
    p = Hi @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    return (p[0] / p[2]).reshape(ys.shape), (p[1] / p[2]).reshape(ys.shape)


def border_smear_check(zoom: float = ZOOM) -> dict:
    """3 cameras x 8 perturbations: count zoomed-crop pixels whose bilinear source footprint (floor / ceil of the sample, and the
    sample itself beyond the half-pixel replicate band) lies outside the 480x270 image, i.e. uses BORDER_REPLICATE pixels."""
    per, total, worst_margin = {}, 0, float("inf")
    for dy, dl in D1_PERTURB:
        key = f"dyaw {math.degrees(dy):+.0f} dlat {dl:+.0f}"
        per[key] = {}
        for cam in B1.CAMS:
            sx, sy = zoom_source_samples(cam, dy, dl, zoom)
            bad = (sx < 0) | (sx > 479) | (sy < 0) | (sy > 269)
            margin = float(min(sx.min(), 479 - sx.max(), sy.min(), 269 - sy.max()))
            per[key][cam] = {"replicated_px": int(bad.sum()), "replicated_frac": float(bad.mean()), "border_margin_px": margin}
            total += int(bad.sum())
            worst_margin = min(worst_margin, margin)
    n_px = len(D1_PERTURB) * 256 * 1024
    # v4: per-perturbation share of the 256x1024 stitch that is replicated; bounds from the v4 spec section 3
    frac = {}
    for (dy, dl), key in zip(D1_PERTURB, per):
        frac[key] = sum(d["replicated_px"] for d in per[key].values()) / (256 * 1024)
    checks = {}
    for (dy, dl), key in zip(D1_PERTURB, per):
        if abs(dl) == 1.0 or round(abs(math.degrees(dy))) == 5:
            lim = SMEAR_BOUNDS["pm1m_pm5deg_max_frac"]
        elif abs(dl) == 2.0:
            lim = SMEAR_BOUNDS["pm2m_max_frac"]
        else:
            lim = SMEAR_BOUNDS["pm10deg_max_frac"]
        checks[key] = {"replicated_frac": frac[key], "limit": lim, "pass": frac[key] <= lim + 1e-12}
    return {"zoom": zoom, "cameras": list(B1.CAMS), "perturbations": len(D1_PERTURB), "replicated_px_total": total,
            "replicated_frac": total / n_px, "min_border_margin_px": worst_margin,
            "per_perturbation_frac": frac, "bounds": SMEAR_BOUNDS, "bound_checks": checks,
            "pass": all(c["pass"] for c in checks.values()), "zero_smear": total == 0, "per_case": per}


def perturb_stack(stack: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """The stored frame as seen after the rover moved dlat m LEFT and yawed dyaw rad LEFT: B1.stitch_from_files' perturbation
    (per-camera homography, INTER_LINEAR, border replicate) applied to the stored quarter-scale images, then the ltfv7 crop,
    then (v3) the centred zoom Z = 1.60 on every camera crop."""
    if not dyaw and not dlat:
        return zoom_np(stitch_of(stack))
    import cv2

    outs = []
    for k, cam in enumerate(B1.CAMS):
        img = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        img = cv2.warpPerspective(img, B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    st = np.ascontiguousarray(np.concatenate(outs, 1))
    return zoom_np(st)


def zoom_np(st: np.ndarray) -> np.ndarray:
    """Centred zoom Z on a (256, 1024, 3) stitch (uint8 or float), same maths as B2.centered_zoom_stitch."""
    t = torch.from_numpy(np.ascontiguousarray(st)).permute(2, 0, 1)[None]
    z = B2.centered_zoom_stitch(t.float(), ZOOM)[0].permute(1, 2, 0)
    return np.ascontiguousarray(z.numpy().astype(np.float32))  # float32 in [0, 255]: no uint8 re-quantisation of the zoom


def prepare_shard(i: int, logs: dict, samples_by_log: dict, store: dict) -> dict:
    """Download shard i to /tmp/b2_tmp, extract only CAM_F0/L0/R0, save stitches of the chosen logs as PNG, delete raw + archive."""
    import cv2

    blobs = TMP / f"blobs_{i}"
    shutil.rmtree(blobs, ignore_errors=True)
    blobs.mkdir(parents=True)
    arc = TMP / f"shard_{i}.tgz"
    subprocess.run(f"curl -sfL --retry 3 -o {arc} {SHARD_URL.format(i=i)}", shell=True, check=True)
    arc_bytes = arc.stat().st_size
    subprocess.run(f"tar -xzf {arc} -C {blobs} --wildcards '*CAM_F0*' '*CAM_L0*' '*CAM_R0*'", shell=True, check=True)
    arc.unlink()
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    chosen = set(SHARD_LOGS[i])
    n, png_bytes, missing = 0, 0, 0
    for lg in sorted(chosen):
        for s in samples_by_log[lg]:
            if not all(s["keys"][c] in idx for c in B1.CAMS):
                missing += 1
                continue
            st = stack_views({c: idx[s["keys"][c]] for c in B1.CAMS})
            out = FRAMES / lg / f"{s['token']}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), st[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            store[s["token"]] = str(out)
            png_bytes += out.stat().st_size
            n += 1
    shutil.rmtree(blobs, ignore_errors=True)
    return {"shard": i, "archive_bytes": arc_bytes, "images_extracted": len(idx), "frames_saved": n, "frames_missing_images": missing,
            "png_bytes": png_bytes, "png_mean_bytes": png_bytes / max(n, 1), "free_tmp_gib": round(free_gib(TMP), 2)}


def frame_png(token: str, store: dict) -> np.ndarray:
    import cv2

    st = cv2.imread(store[token], cv2.IMREAD_COLOR)
    if st is None or st.shape != (810, 480, 3):
        raise ValueError(f"{store[token]}: bad stored frame {None if st is None else st.shape}")
    return np.ascontiguousarray(st[:, :, ::-1])


def onset_times(frames: list[dict]) -> dict[str, float]:
    """token -> seconds since the last logged command change (D1's t)."""
    out, t_last, prev = {}, 0.0, None
    for k, f in enumerate(frames):
        c = tuple(float(v) for v in np.asarray(f["driving_command"], dtype=np.float32))
        if prev is None or c != prev:
            t_last = k * DT
        prev = c
        out[f["token"]] = k * DT - t_last
    return out


# --------------------------------------------------------------------------------------------------------- frame table
class FrameTable:
    """One entry per usable frame: sample, split, png path, onset t, the 2 D1-style perturbations (train) / fixed D1 perturbations on
    near-straight STRAIGHT frames (held-out, as D1's restoring check)."""

    def __init__(self):
        self.rows: list[dict] = []

    def build(self, samples_by_log, store, tmap, rng):
        fid = 0
        for lg in sorted(samples_by_log):
            held = B1.is_held_out(lg)
            for s in samples_by_log[lg]:
                if s["token"] not in store:
                    continue
                if held:
                    perts = list(D1_PERTURB) if B1.near_straight(s) else []
                else:
                    perts = [D1_PERTURB[int(rng.integers(len(D1_PERTURB)))] for _ in range(N_PERT)]
                self.rows.append({"fid": fid, "log": lg, "token": s["token"], "held": held, "u": s["u"], "y": s["plan"],
                                  "t": tmap.get(s["token"], 0.0), "perts": perts, "near_straight": B1.near_straight(s)})
                fid += 1
        return self


# -------------------------------------------------------------------------------------------------------- batch building
def to_tensor01(stitches: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(stitches)).permute(0, 3, 1, 2).float() / 255.0


class Loader:
    """Decodes PNGs and builds perturbed views on CPU worker threads."""

    def __init__(self, table: FrameTable, store: dict):
        self.table, self.store = table, store
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)

    def views(self, fid: int, views: list[tuple[float, float]]) -> list[np.ndarray]:
        r = self.table.rows[fid]
        st = frame_png(r["token"], self.store)
        return [perturb_stack(st, dy, dl) for dy, dl in views]

    def batch(self, fids: list[int], view_lists: list[list[tuple[float, float]]]) -> list[list[np.ndarray]]:
        return list(self.pool.map(self.views, fids, view_lists))


def augment_views(views01: list[torch.Tensor], augs: list[dict]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """views01: list over view slots of (B, 3, 256, 1024) [0, 1]; augs: per-frame A (one per frame, shared by all its views).
    Returns trunk inputs of S and of F S for each view slot. The flipped branch gets the SAME A in mirrored coordinates."""
    xs, xf = [], []
    for v in views01:
        va = torch.stack([B2.apply_aug(v[i:i + 1], augs[i])[0] for i in range(v.shape[0])])
        xa = MT.stitch_to_trunk_input(va)
        xs.append(xa)
        # the model's own F: flip AFTER resize + normalisation (MirrorTied.forward), so the tie is exact. Because A commutes with
        # the flip (F(A(S)) = A(F(S))) and the bilinear resize commutes with it, this equals resize(A_mirrored(F S)).
        xf.append(torch.flip(xa, dims=[-1]))
    return xs, xf


def label_for(y: np.ndarray, dy: float, dl: float) -> torch.Tensor:
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    return MT.perturb_target(yt, DT, dy, dl) if (dy or dl) else yt


# ------------------------------------------------------------------------------------------------------------- training
def lr_factor(step: int, total: int) -> float:
    warm = max(1, int(round(WARMUP_FRAC * total)))
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def size_for_k_v5(s_frame: float, n_train: int) -> dict:
    """B2.size_for_k with the v5 train cap: E = floor(76 min / t_epoch); E >= 5 -> min(E, 8) epochs on all (moving) train frames;
    else 6 epochs on a rotating stratified subset sized for 76/6 min per epoch."""
    cap = TRAIN_CAP_MIN * 60
    t_epoch = s_frame * n_train
    E = int(math.floor(cap / t_epoch)) if t_epoch > 0 else 0
    if E >= 5:
        return {"E": E, "epochs": min(E, 8), "n_epoch_frames": int(n_train), "rotating_subset": False}
    n_ep = int(math.floor(cap / 6 / s_frame)) if s_frame > 0 else 0
    return {"E": E, "epochs": 6, "n_epoch_frames": int(min(n_ep, n_train)), "rotating_subset": n_ep < n_train}


def choose_budget_v5(timing: dict, n_train: int) -> dict:
    """B2.choose_budget (K = 2 fallback rule) with size_for_k_v5."""
    t4 = timing[4]
    if not t4.get("oom"):
        s4 = size_for_k_v5(t4["s_frame"], n_train)
        if s4["n_epoch_frames"] >= 0.5 * n_train:
            return {"K": 4, **s4, "fallback_reason": None}
        reason = f"K=4 subset {s4['n_epoch_frames']} < 50% of {n_train} train frames"
    else:
        reason = "K=4 OOM"
    if 2 not in timing:
        return {"K": 2, "needs_k2_timing": True, "fallback_reason": reason}
    t2 = timing[2]
    if t2.get("oom"):
        return {"K": 2, "abort": "K=2 OOM", "fallback_reason": reason}
    return {"K": 2, **size_for_k_v5(t2["s_frame"], n_train), "fallback_reason": reason}


def make_model(trunk_file: Path | None, k: int, device: str, seed: int = 0):
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(str(trunk_file) if trunk_file else None, k=k)
    head = B2.KinematicHead()
    return B2.VisualB2Kinematic(trunk, head, mask_accel=MASK_ACCEL).to(device)  # v5 Fix 1b


# ---------------------------------------------------------------------------------------------------- v5 training filters
def is_moving(r: dict) -> bool:
    """v5 Fix 1a: logged ego speed vx >= 1.5 m/s AND ground-truth 4 s forward displacement x4_gt >= 6.0 m."""
    return float(r["u"][4]) >= MOVE_VX_MIN and float(np.asarray(r["y"], dtype=np.float32)[7, 0]) >= MOVE_X4_MIN


def moving_filter(table) -> tuple[list[int], dict]:
    """Training frame ids kept by the moving filter (train split only), plus counts before / after per split."""
    train = [r for r in table.rows if not r["held"]]
    held = [r for r in table.rows if r["held"]]
    keep = [r["fid"] for r in train if is_moving(r)]
    info = {"rule": f"train frames kept if vx >= {MOVE_VX_MIN} m/s and x4_gt >= {MOVE_X4_MIN} m; held-out frames unfiltered",
            "train_frames_before": len(train), "train_frames_after": len(keep),
            "train_kept_frac": len(keep) / max(1, len(train)),
            "train_removed_vx_lt_min": sum(float(r["u"][4]) < MOVE_VX_MIN for r in train),
            "train_removed_x4_lt_min_only": sum(float(r["u"][4]) >= MOVE_VX_MIN
                                                and float(np.asarray(r["y"])[7, 0]) < MOVE_X4_MIN for r in train),
            "held_frames": len(held), "held_moving_frames": sum(is_moving(r) for r in held)}
    return keep, info


def vx_jitter(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, list[str]]:
    """v5 Fix 1c: mirror-safe vx jitter / zero-speed dropout. One draw per (seed, epoch, fid), so the clean view, its
    perturbations and the mirrored branch (which all use this one status tensor; mirror_status keeps vx) see the same vx.
    p 0.15: vx = 0; p 0.35: vx + Uniform(-2.5, +1.5) clamped >= 0; p 0.50: unchanged. Returns a new tensor; labels untouched."""
    out = u.clone()
    modes = []
    for i, f in enumerate(fids):
        rng = np.random.default_rng([seed, 7000 + int(epoch), int(f)])
        q = float(rng.random())
        if q < VX_DROP_P:
            out[i, 4] = 0.0
            modes.append("zero")
        elif q < VX_DROP_P + VX_JITTER_P:
            d = float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
            out[i, 4] = max(0.0, float(u[i, 4]) + d)
            modes.append("jitter")
        else:
            modes.append("keep")
    return out, modes


def amp_ctx(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


def frame_loss(model, loader, table, fids, augs, device, train: bool, vx_aug: tuple[int, int] | None = None):
    """Loss of a micro-batch of frames: each frame = original view + its perturbations (train: 2; here generic list)."""
    rows = [table.rows[f] for f in fids]
    view_lists = [[(0.0, 0.0)] + list(r["perts"]) for r in rows] if train else None
    n_slots = 1 + N_PERT
    vl = [[(0.0, 0.0)] + (list(r["perts"]) + [(0.0, 0.0)] * N_PERT)[:N_PERT] for r in rows]
    batch = loader.batch(fids, vl)
    slots = [to_tensor01([b[s] for b in batch]).to(device) for s in range(n_slots)]
    xs, xf = augment_views(slots, augs)
    u = torch.from_numpy(np.stack([r["u"] for r in rows])).float().to(device)
    if train and vx_aug is not None:  # v5 Fix 1c: same jittered status for every view slot and both mirror branches
        u, _ = vx_jitter(u, fids, vx_aug[0], vx_aug[1])
    t = torch.tensor([r["t"] for r in rows], dtype=torch.float32, device=device)
    onehot = torch.eye(4, device=device)
    preds, labels, valid = [], [], []
    with amp_ctx(device):
        for s in range(n_slots):
            a, b = model.trunk(xs[s]), model.trunk(xf[s])
            preds.append((a, b))
    plans, ys = [], []
    for s in range(n_slots):
        a, b = preds[s]
        plans.append(model.combine(a.float(), b.float(), u))
        lab = []
        for i, r in enumerate(rows):
            if s == 0:
                lab.append(label_for(r["y"], 0.0, 0.0)); valid.append(True)
            elif s - 1 < len(r["perts"]):
                lab.append(label_for(r["y"], *r["perts"][s - 1]))
            else:
                lab.append(torch.from_numpy(np.asarray(r["y"], dtype=np.float32)))
        ys.append(torch.stack(lab).to(device))
    l_imit = sum(B1.loss_fn(plans[s], ys[s]) for s in range(n_slots)) / n_slots
    pair_terms = []
    for s in range(1, n_slots):
        m = torch.tensor([s - 1 < len(r["perts"]) for r in rows])
        if m.any():
            pair_terms.append(HM.pairwise_gain_loss(plans[s][m.to(device)], plans[0][m.to(device)], ys[s][m.to(device)], ys[0][m.to(device)]))
    l_pair = torch.stack(pair_terms).mean() if pair_terms else torch.zeros((), device=device)
    # v3 Fix 1: auxiliary heading + step arc-length loss on every view slot
    l_aux = sum(B2.kinematic_aux_loss(plans[s_], ys[s_]) for s_ in range(n_slots)) / n_slots
    # v4 Change 1: consistency loss on the clean view of frames whose LOGGED command is STRAIGHT (no hinge, W_HINGE = 0)
    l_cons = consistency_straight_loss(model, preds[0][0].float(), preds[0][1].float(), u, device)
    loss = l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons
    return loss, {"imit": float(l_imit.detach()), "pair": float(l_pair.detach()), "aux": float(l_aux.detach()),
                  "consist": float(l_cons.detach())}


def consistency_straight_loss(model, a0, b0, u, device):
    """v2-form consistency loss on the frames of the micro-batch whose logged command is STRAIGHT (one-hot index 1):
    0.5 * (mean relu(|y4(L) - y4(S)| - 0.5) + mean relu(|y4(R) - y4(S)| - 0.5)). Zero (no graph) if no such frame."""
    straight = u[:, 1] == 1
    if not straight.any():
        return torch.zeros((), device=device)
    onehot = torch.eye(4, device=u.device, dtype=u.dtype)
    yy = {}
    for c in (0, 1, 2):
        uc = u.clone()
        uc[:, :4] = onehot[c]
        yy[c] = model.combine(a0[straight], b0[straight], uc[straight])[:, 7, 1]
    return 0.5 * (V3.consistency_hinge(yy[0], yy[1], CONSIST_MARGIN) + V3.consistency_hinge(yy[2], yy[1], CONSIST_MARGIN))


def frame_augs(fids, epoch, seed=0):
    out = []
    for f in fids:
        rng = np.random.default_rng([seed, epoch, int(f)])  # independent per frame and per epoch, shared by the frame's views
        out.append(B2.sample_aug(rng))
    return out


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def timing_step(trunk_file, table, loader, train_fids, k, device) -> dict:
    """20 warm-up + TIMING_FRAMES training frames, full forward + backward at micro-batch MICRO. Median s per frame."""
    model = make_model(trunk_file, k, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    rng = np.random.default_rng(0)
    order = [int(train_fids[i]) for i in rng.permutation(len(train_fids))]
    per_frame, idx, done_warm, measured = [], 0, 0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        while measured < TIMING_FRAMES:
            fids = [order[(idx + j) % len(order)] for j in range(MICRO)]
            idx += MICRO
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            loss, _ = frame_loss(model, loader, table, fids, frame_augs(fids, 0), device, True, vx_aug=(0, 0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t
            if done_warm < WARMUP_FRAMES:
                done_warm += len(fids)
                continue
            per_frame.append(dt / len(fids))
            measured += len(fids)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            del model, opt
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            return {"K": k, "oom": True, "error": str(e)[:300]}
        raise
    res = {"K": k, "oom": False, "s_frame": float(np.median(per_frame)), "s_frame_mean": float(np.mean(per_frame)),
           "micro_batches_measured": len(per_frame), "frames_measured": measured, "warmup_frames": done_warm,
           "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None,
           "peak_vram_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if device == "cuda" else None,
           "peak_rss_gib": rss_gib(), "micro_batch": MICRO}
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def train(model, loader, table, epoch_frames_fn, epochs, device, deadline_min, seed=0, balance: dict | None = None,
          classes_by_fid: dict | None = None):
    trunk_params = model.trunk.unfrozen_parameters()
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": trunk_params, "lr": LR_TRUNK, "weight_decay": WD_TRUNK, "base_lr": LR_TRUNK},
                             {"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD, "base_lr": LR_HEAD}])
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    plan = [epoch_frames_fn(ep) for ep in range(epochs)]
    total_steps = sum(max(1, math.ceil(len(p) / (MICRO * ACCUM))) for p in plan)
    step = 0
    hist, completed = [], 0
    last_state = None
    t_train = time.time()
    for ep in range(epochs):
        fids = plan[ep]
        if ep > 0 and hist:
            est_next = max(h["epoch_minutes"] for h in hist)
            if (time.time() - t_train) / 60 + est_next > TRAIN_CAP_MIN or wall_min() + est_next > deadline_min:
                log(f"training cap: next epoch ~{est_next:.1f} min does not fit; stopping after {completed} epochs")
                break
        ep_start = time.time()
        model.train()
        rng = np.random.default_rng([seed, 1000 + ep])
        if balance is not None and balance.get("resample"):  # v3 Fix 2: mild class-balanced sampling (seeded per epoch)
            fids = B2.balanced_epoch_frames(fids, classes_by_fid, balance, np.random.default_rng([seed, 2000 + ep]))
        order = [fids[i] for i in rng.permutation(len(fids))]
        tot = {"loss": 0.0, "imit": 0.0, "pair": 0.0, "aux": 0.0, "consist": 0.0}
        te = time.time()
        micro_in_step = 0
        opt.zero_grad(set_to_none=True)
        n_micro = math.ceil(len(order) / MICRO)
        for mb in range(n_micro):
            fb = order[mb * MICRO:(mb + 1) * MICRO]
            loss, parts = frame_loss(model, loader, table, fb, frame_augs(fb, ep + 1, seed), device, True,
                                     vx_aug=(ep + 1, seed))
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            tot["loss"] += float(loss.detach()) * len(fb)
            for kk, v in parts.items():
                tot[kk] += v * len(fb)
            if micro_in_step == ACCUM or mb == n_micro - 1:
                f = lr_factor(step, total_steps)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trunk_params + head_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                micro_in_step = 0
            # stop mid-epoch (keep the last completed epoch = the current weights only if no epoch finished yet) when the
            # 76 min training cap (v5) or the eval reserve before the 108 min abort would be exceeded
            if (time.time() - t_train) / 60 > TRAIN_CAP_MIN or wall_min() > deadline_min:
                if completed == 0:
                    log(f"training cap hit inside epoch 1 at wall {wall_min():.1f} min: keeping the partially trained weights")
                    model.eval()
                    hist.append({"epoch": 1, "partial": True, "frames": (mb + 1) * MICRO,
                                 "epoch_minutes": (time.time() - te) / 60})
                    return hist, completed
                log(f"training cap hit inside epoch {ep + 1} at wall {wall_min():.1f} min: restoring the last completed epoch")
                model.load_state_dict(last_state)
                model.eval()
                return hist, completed
        model.eval()
        completed += 1
        last_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        h = {"epoch": ep + 1, "frames": len(order), "epoch_minutes": (time.time() - te) / 60,
             **{f"train_{kk}": v / max(1, len(order)) for kk, v in tot.items()}, "optimiser_steps": step}
        hist.append(h)
        log(f"B2 epoch {ep + 1}/{epochs}: " + " ".join(f"{kk} {v / max(1, len(order)):.4f}" for kk, v in tot.items())
            + f" ({len(order)} frames, {h['epoch_minutes']:.1f} min)")
    return hist, completed


# ---------------------------------------------------------------------------------------------------------- Stage 1 eval
@torch.no_grad()
def predict_views(model, loader, table, items, device, transform=None, u_override=None, flip=False, half=False, bs=16,
                  u_set: dict | None = None):
    """items: list of (fid, (dyaw, dlat)). Returns plans (n, 8, 3) fp32 CPU."""
    out = []
    for k in range(0, len(items), bs):
        chunk = items[k:k + bs]
        views = loader.batch([f for f, _ in chunk], [[p] for _, p in chunk])
        x01 = to_tensor01([v[0] for v in views]).to(device)
        if transform is not None:
            x01 = transform(x01)
        x = MT.stitch_to_trunk_input(x01)
        if flip:  # the model's own F: flip the trunk input (after resize), exactly as VisualB2.tokens does
            x = torch.flip(x, dims=[-1])
        u = torch.from_numpy(np.stack([table.rows[f]["u"] for f, _ in chunk])).float().to(device)
        if u_override is not None:
            u = u.clone(); u[:, :4] = 0; u[:, u_override] = 1
        if u_set:  # v5 speed checks: override status columns, e.g. {4: 0.0, 6: 0.0, 7: 0.0}
            u = u.clone()
            for col, val in u_set.items():
                u[:, col] = float(val)
        if flip:
            u = MT.mirror_status(u)
        was = next(model.trunk.parameters()).dtype
        if half:
            model.trunk.half(); x = x.half()
        with amp_ctx(device) if half else torch.autocast(device_type=device, enabled=False):
            p = model(x, u)
        if half:
            model.trunk.to(was)
        out.append(p.float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def restoring_eval(model, loader, table, device, transform=None, fids: set | None = None) -> dict:
    held0 = [r for r in table.rows if r["held"] and r["near_straight"] and (fids is None or r["fid"] in fids)]
    res = {}
    for nm in B2.SIDES:
        items_p, items_0, mags = [], [], []
        for r in held0:
            for dy, dl in r["perts"]:
                if (nm == "yaw+" and dy > 0) or (nm == "yaw-" and dy < 0) or (nm == "lat+" and dl > 0) or (nm == "lat-" and dl < 0):
                    items_p.append((r["fid"], (dy, dl))); items_0.append((r["fid"], (0.0, 0.0)))
                    mags.append(dl if nm.startswith("lat") else dy)
        if not items_p:
            continue
        p0 = predict_views(model, loader, table, items_0, device, transform)
        pp = predict_views(model, loader, table, items_p, device, transform)
        mags = torch.tensor(mags)
        if nm.startswith("lat"):
            rr = (pp[:, 5, 1] - p0[:, 5, 1]) / (-mags)
        else:
            rr = (pp[:, 5, 2] - p0[:, 5, 2]) / (-mags)
        res[nm] = {"n": len(items_p), "sign_correct_frac": float((rr > 0).float().mean()), "median_R": float(rr.median())}
    return res


def restoring_subset(table, subset: list[int] | None, n: int = RESTORE_FRAMES, seed: int = 0) -> list[int]:
    """v4 Change 3: deterministic subset of up to n near-straight frames from the Stage 1 subset (all held-out near-straight frames
    if subset is None), stratified by held-out log with the largest-remainder rule of B2.stratified_stage1_subset, seed 0."""
    sub = set(subset) if subset is not None else None
    near = [r for r in table.rows if r["held"] and r["near_straight"] and (sub is None or r["fid"] in sub)]
    if len(near) <= n:
        return sorted(r["fid"] for r in near)
    # reuse the stratified rule: ask for n_total = n with n_near = n, so only the near-straight log-stratified draw is taken
    return B2.stratified_stage1_subset(near, n, n, seed)


def stage1(model, loader, table, device, subset: list[int] | None = None, progress: dict | None = None) -> dict:
    """Fast Stage 1 on the fixed stratified subset (all held-out frames if subset is None). `progress` (same dict) is updated after
    every check so a timeout can report whatever finished."""
    model.eval()
    c: dict = progress if progress is not None else {}
    held_all = [r for r in table.rows if r["held"]]
    sub = set(subset) if subset is not None else None
    held = [r for r in held_all if sub is None or r["fid"] in sub]
    c.update({"held_frames_total": len(held_all), "held_frames": len(held),
              "held_near_straight_frames_total": sum(r["near_straight"] for r in held_all),
              "held_near_straight_frames": sum(r["near_straight"] for r in held),
              "subset_logs": sorted({r["log"] for r in held}),
              "subset_command_counts": {B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in held) for k in range(4)},
              "completed_checks": []})
    secs: dict = {}
    c["eval_seconds"] = secs
    t_chk = time.time()
    items = [(r["fid"], (0.0, 0.0)) for r in held]
    p = predict_views(model, loader, table, items, device)
    y = torch.from_numpy(np.stack([r["y"] for r in held])).float()
    c["held_ade_xy_m"] = float((p[..., :2] - y[..., :2]).norm(dim=-1).mean())
    mv = torch.tensor([is_moving(r) for r in held])
    c["held_moving_frames"] = int(mv.sum())
    c["held_ade_moving_m"] = float((p[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean()) if mv.any() else None
    c["completed_checks"].append("held_ade")
    secs["held_ade"] = time.time() - t_chk
    t_chk = time.time()
    h = items[:200]  # mirror check on min(200, subset)
    pm = predict_views(model, loader, table, h, device, flip=True)
    p0 = predict_views(model, loader, table, h, device)
    c["oddness_fp32"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["oddness_frames"] = len(h)
    if device == "cuda":
        pm = predict_views(model, loader, table, h, device, flip=True, half=True)
        p0 = predict_views(model, loader, table, h, device, half=True)
        c["oddness_fp16_trunk"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["completed_checks"].append("oddness")
    secs["oddness"] = time.time() - t_chk
    rsub = restoring_subset(table, subset)
    rset = set(rsub)
    c["restoring_subset_fids"] = rsub
    c["restoring_subset_frames"] = len(rsub)
    c["restoring_subset_logs"] = {lg: sum(table.rows[f]["log"] == lg for f in rsub) for lg in sorted({table.rows[f]["log"] for f in rsub})}
    t_chk = time.time()
    c["clean"] = restoring_eval(model, loader, table, device, fids=rset)
    c["completed_checks"].append("clean_restoring")
    secs["clean_restoring"] = time.time() - t_chk
    c["ood"] = {}
    for nm in B2.OOD_NAMES:
        t_chk = time.time()
        c["ood"][nm] = restoring_eval(model, loader, table, device, transform=(lambda x, nm=nm: B2.ood_transform(x, nm)), fids=rset)
        c["completed_checks"].append(f"ood_{nm}")
        secs[f"ood_{nm}"] = time.time() - t_chk
    t_chk = time.time()
    onset = [r for r in held if r["t"] < ONSET_S]
    ys = {}
    it = [(r["fid"], (0.0, 0.0)) for r in onset]
    for nm, cc in (("L", 0), ("S", 1), ("R", 2)):
        ys[nm] = predict_views(model, loader, table, it, device, u_override=cc)[:, 7, 1]
    ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"])
    c["command_onset"] = {"frames": len(onset), "order_pass_frac": float(ok.float().mean()) if len(onset) else None,
                          "spread_abs_mean_left_minus_right_m": float((ys["L"] - ys["R"]).mean().abs()) if len(onset) else None,
                          "right_minus_straight_y4_spread_m": float((ys["R"] - ys["S"]).median()) if len(onset) else None,
                          "right_minus_straight_y4_mean_m": float((ys["R"] - ys["S"]).mean()) if len(onset) else None,
                          "report_only": True}
    c["completed_checks"].append("command_onset_report_only")
    secs["command_onset_report_only"] = time.time() - t_chk
    # kinematic consistency on the subset's clean views: plan y minus the y implied by the plan's own headings is 0 by construction
    imp = kinematic_implied_y(p)
    c["kinematic_y_vs_heading_max_abs_m"] = float((p[..., 1] - imp).abs().max())
    t_chk = time.time()
    c["speed_checks"] = speed_checks(model, loader, table, device, subset)
    c["completed_checks"].append("speed_checks")
    secs["speed_checks"] = time.time() - t_chk
    return c


def speed_checks(model, loader, table, device, subset: list[int] | None) -> dict:
    """v5 Stage 1 speed-collapse checks on the moving frames (vx >= 1.5 and x4_gt >= 6.0) of the 400-frame held-out subset:
    zero-speed escape (vx = 0, ax = ay = 0 -> median plan x4 >= 4.0 m), braking immunity (ax = -2 vs native -> max |diff| == 0),
    cruise ratios at native vx (median x4 / (4 vx), median arc2s / (2 vx))."""
    sub = set(subset) if subset is not None else None
    mv = [r for r in table.rows if r["held"] and (sub is None or r["fid"] in sub) and is_moving(r)]
    it = [(r["fid"], (0.0, 0.0)) for r in mv]
    out: dict = {"frames": len(mv), "rule": f"moving held-out subset frames: vx >= {MOVE_VX_MIN} and x4_gt >= {MOVE_X4_MIN}"}
    if not mv:
        out.update({"zero_speed_escape": {"pass": False}, "braking_immunity": {"pass": False}})
        return out
    p_nat = predict_views(model, loader, table, it, device)
    p_zero = predict_views(model, loader, table, it, device, u_set={4: 0.0, 6: 0.0, 7: 0.0})
    p_brake = predict_views(model, loader, table, it, device, u_set={6: -2.0})
    z = float(p_zero[:, 7, 0].median())
    out["zero_speed_escape"] = {"median_x4_m": z, "limit_m": ZERO_ESCAPE_MIN_X4, "pass": z >= ZERO_ESCAPE_MIN_X4,
                                "override": "vx = 0, ax = ay = 0"}
    d_nat = float((p_brake - p_nat).abs().max())
    p_ax0 = predict_views(model, loader, table, it, device, u_set={6: 0.0})
    d_ax0 = float((p_brake - p_ax0).abs().max())
    out["braking_immunity"] = {"max_abs_diff_vs_native_m": d_nat, "max_abs_diff_vs_ax0_m": d_ax0,
                               "pass": d_nat == 0.0 and d_ax0 == 0.0, "override": "ax = -2 (ay native / ay 0)"}
    vx = torch.tensor([float(r["u"][4]) for r in mv])
    arc2 = B2.plan_step_lengths(p_nat)[:, :4].sum(1)
    out["cruise"] = {"median_x4_over_4vx": float((p_nat[:, 7, 0] / (4 * vx)).median()),
                     "median_arc2s_over_2vx": float((arc2 / (2 * vx)).median()),
                     "median_x4_m": float(p_nat[:, 7, 0].median()), "median_vx": float(vx.median()), "report_only": True}
    return out


def stage1_verdict_v5(c: dict) -> dict:
    """v4 Stage 1 criteria (stage1_verdict_v3: 1-4, criterion 5 report-only) plus the v5 speed checks 6 and 7."""
    v = B2.stage1_verdict_v3(c)
    crit = dict(v["criteria"])
    sc = c.get("speed_checks") or {}
    crit["6_zero_speed_escape_median_x4_ge_4.0m"] = bool((sc.get("zero_speed_escape") or {}).get("pass", False))
    crit["7_braking_immunity_max_diff_eq_0"] = bool((sc.get("braking_immunity") or {}).get("pass", False))
    return {**v, "verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit}


def kinematic_implied_y(p: torch.Tensor) -> torch.Tensor:
    """y_t reconstructed from the plan polyline headings by midpoint integration of the step lengths (diagnostic)."""
    ds = B2.plan_step_lengths(p)
    psi = p[..., 2].float()
    prev = torch.cat([torch.zeros_like(psi[:, :1]), psi[:, :-1]], 1)
    return torch.cumsum(ds * torch.sin(0.5 * (prev + psi)), 1)


class Stage1Timeout(Exception):
    pass


def run_stage1_guarded(fn, cap_s: float):
    """Run fn() with a hard wall-clock cap. POSIX timer (main thread) raises Stage1Timeout inside fn, even inside torch code."""
    import signal

    def handler(signum, frame):
        raise Stage1Timeout(f"Stage 1 exceeded {cap_s:.0f} s")

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, cap_s))
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def save_checkpoint(path, model, k, data_meta, train_meta):
    n = len(model.trunk.vit.blocks)
    ck = {"format": HEAD_FORMAT_V5, "arm": ARM_V5, "symmetric": True, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
          "head_type": "kinematic_unicycle", "perturbations": [[dy, dl] for dy, dl in D1_PERTURB],
          "state_dict": {kk: v.detach().cpu() for kk, v in model.head.state_dict().items()},
          "trunk_state_dict": {kk: v.detach().cpu() for kk, v in model.trunk.state_dict().items()},
          "trunk": {"model": MT.TRUNK_MODEL, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256,
                    "unfrozen": f"blocks {n - k}-{n - 1} + norm", "K": k, "input": [MT.TRUNK_H, MT.TRUNK_W]},
          "data": data_meta, "train": train_meta}
    torch.save(ck, path)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ main
def load_fake():
    """B2_FAKE=1: metadata pickles and pre-extracted shards under B2_TMP/fake (tests)."""
    root = TMP / "fake"
    logs = {}
    for p in sorted((root / "meta").glob("*.pkl")):
        with open(p, "rb") as fh:
            logs[p.stem] = pickle.load(fh)
    return logs


def fake_shard(i, samples_by_log, store):
    import cv2

    blobs = TMP / "fake" / f"shard_{i}"
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    n = 0
    for lg in sorted(set(SHARD_LOGS[i]) & set(samples_by_log)):
        for s in samples_by_log[lg]:
            if not all(s["keys"][c] in idx for c in B1.CAMS):
                continue
            st = stack_views({c: idx[s["keys"][c]] for c in B1.CAMS})
            out = FRAMES / lg / f"{s['token']}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), st[:, :, ::-1])
            store[s["token"]] = str(out)
            n += 1
    return {"shard": i, "frames_saved": n, "images_extracted": len(idx), "fake": True}


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    start_abort_timer()
    rc = 0
    results: dict = {"device": device, "torch": torch.__version__, "kernel": "b2-visual-first-v5", "format": HEAD_FORMAT_V5, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
                     "vx_jitter": {"zero_p": VX_DROP_P, "jitter_p": VX_JITTER_P, "uniform": [VX_JITTER_LO, VX_JITTER_HI],
                                   "clamp_min": 0.0},
                     "loss_weights": {"pair": W_PAIR, "aux": W_AUX, "hinge": W_HINGE, "consist": W_CONSIST},
                     "consist_form": CONSIST_FORM, "consist_frames": "clean view of training frames with logged command STRAIGHT",
                     "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); no Range / Mars data",
                     "gpus": torch.cuda.device_count() if device == "cuda" else 0}
    try:
        assert len(LOGS) == 49, len(LOGS)
        held_logs = [lg for lg in LOGS if B1.is_held_out(lg)]
        train_logs = [lg for lg in LOGS if not B1.is_held_out(lg)]
        results["split"] = {"train_logs": train_logs, "held_logs": held_logs}
        log(f"B2 start: device {device}, gpus {results['gpus']}, {len(train_logs)} train logs / {len(held_logs)} held-out logs")
        trunk_file = TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors"
        if os.environ.get("B2_TRUNK"):
            trunk_file = Path(os.environ["B2_TRUNK"])
        else:
            trunk_file = B1.download_trunk(trunk_file)
        assert hashlib.sha256(Path(trunk_file).read_bytes()).hexdigest() == TRUNK_SHA256
        logs = load_fake() if FAKE else stream_metadata()
        samples_by_log, tmap = {}, {}
        for lg in LOGS:
            if lg in logs:
                samples_by_log[lg] = B1.build_samples(logs[lg], lg)
                tmap.update(onset_times(logs[lg]))
        del logs
        gc.collect()
        store: dict = {}
        shard_info = []
        for i in SHARDS:
            if wall_min() > PREP_CAP_MIN:
                raise Abort(f"data prep exceeded {PREP_CAP_MIN} min before shard {i}")
            info = fake_shard(i, samples_by_log, store) if FAKE else prepare_shard(i, None, samples_by_log, store)
            shard_info.append(info)
            log(f"shard {i}: {info}")
        table = FrameTable().build(samples_by_log, store, tmap, np.random.default_rng(0))
        n_train = sum(not r["held"] for r in table.rows)
        n_held = sum(r["held"] for r in table.rows)
        png_total = sum(Path(p).stat().st_size for p in store.values())
        results["step0"] = {"frames_total": len(table.rows), "train_frames": n_train, "held_frames": n_held, "shards": shard_info,
                            "png_total_bytes": png_total, "png_mean_bytes": png_total / max(1, len(store)),
                            "free_tmp_gib": round(free_gib(TMP), 2), "free_work_gib": round(free_gib(WORK), 2),
                            "prep_minutes": wall_min()}
        log("step0", json.dumps({k: v for k, v in results["step0"].items() if k != "shards"}))
        # v3 step 0 logs: command class counts per split (+ onset t < 6 s), near-straight held count, border-smear assertion
        cmd_counts = {}
        for split, flag in (("train", False), ("held", True)):
            rr = [r for r in table.rows if r["held"] == flag]
            cmd_counts[split] = {"frames": len(rr),
                                 **{B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in rr) for k in range(4)},
                                 "onset_t_lt_6s": {B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k and r["t"] < ONSET_S
                                                                        for r in rr) for k in range(4)}}
        cmd_counts["held_near_straight_frames"] = sum(r["near_straight"] for r in table.rows if r["held"])
        results["command_counts"] = cmd_counts
        log("command counts", json.dumps(cmd_counts))
        smear = border_smear_check()
        results["border_smear"] = smear
        log("border smear", json.dumps({k: v for k, v in smear.items() if k != "per_case"}))
        if not smear["pass"]:
            raise RuntimeError(f"border smear bounds failed at zoom {ZOOM}: "
                               + json.dumps({k: v for k, v in smear["bound_checks"].items() if not v["pass"]}))
        # v5 Fix 1a: moving-frame filter on training frames only (held-out unfiltered)
        train_fids, mf = moving_filter(table)
        results["moving_filter"] = mf
        log("moving filter", json.dumps(mf))
        keep = set(train_fids)
        cmd_counts["train_moving"] = {"frames": len(train_fids),
                                      **{B2.CMD_NAMES[k]: sum(B2.command_class(r["u"]) == k for r in table.rows
                                                              if r["fid"] in keep) for k in range(4)}}
        log("command counts (filtered train)", json.dumps(cmd_counts["train_moving"]))
        train_classes = [B2.command_class(table.rows[f]["u"]) for f in train_fids]  # class balance on the filtered train set
        balance = B2.class_balance_weights(train_classes)
        classes_by_fid = {r["fid"]: B2.command_class(r["u"]) for r in table.rows}
        results["class_balance"] = {k: v for k, v in balance.items() if k != "weights_by_index"}
        log("class balance", json.dumps(results["class_balance"]))
        n_train_all = n_train
        n_train = len(train_fids)
        if n_train == 0 or n_held == 0:
            raise RuntimeError(f"no frames: train {n_train} (of {n_train_all}), held {n_held}")
        loader = Loader(table, store)
        by_log: dict = {}
        for f in train_fids:
            by_log.setdefault(table.rows[f]["log"], []).append(f)
        # timing
        timing = {4: timing_step(trunk_file, table, loader, train_fids, 4, device)}
        log("timing K=4", json.dumps(timing[4]))
        budget = choose_budget_v5(timing, n_train)
        if budget.get("needs_k2_timing"):
            timing[2] = timing_step(trunk_file, table, loader, train_fids, 2, device)
            log("timing K=2", json.dumps(timing[2]))
            budget = choose_budget_v5(timing, n_train)
        if budget.get("abort"):
            raise Abort(budget["abort"])
        results["timing"], results["budget"] = {str(k): v for k, v in timing.items()}, budget
        results["prep_and_timing_minutes"] = wall_min()
        log("budget", json.dumps(budget), f"prep+timing {wall_min():.1f} min")
        if wall_min() > PREP_CAP_MIN:
            log(f"WARNING: data prep + timing took {wall_min():.1f} min > {PREP_CAP_MIN} min cap")
        K = budget["K"]
        epochs, n_ep_frames, rotating = budget["epochs"], budget["n_epoch_frames"], budget["rotating_subset"]
        if os.environ.get("B2_EPOCHS_FORCE"):
            epochs = int(os.environ["B2_EPOCHS_FORCE"])
        if rotating:
            def epoch_frames(ep):
                return B2.rotating_subset(by_log, n_ep_frames, ep, seed=0)
        else:
            def epoch_frames(ep):
                return list(train_fids)
        model = make_model(trunk_file, K, device)
        results["unfrozen_trunk_params"] = sum(p.numel() for p in model.trunk.unfrozen_parameters())
        results["head_params"] = sum(p.numel() for p in model.head.parameters())
        deadline = ABORT_MIN - EVAL_CAP_MIN - 1
        try:
            hist, completed = train(model, loader, table, epoch_frames, epochs, device, deadline, balance=balance,
                                    classes_by_fid=classes_by_fid)
        except Abort as e:
            log("training stopped:", e)
            hist, completed = [], 0
        results["history"], results["epochs_completed"] = hist, completed
        train_meta = {"K": K, "epochs_planned": epochs, "epochs_completed": completed, "n_epoch_frames": n_ep_frames,
                      "rotating_subset": rotating, "s_frame": timing[K]["s_frame"], "micro_batch": MICRO, "accum": ACCUM,
                      "lr_trunk": LR_TRUNK, "wd_trunk": WD_TRUNK, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "data_parallel": False}
        data_meta = {"shards": list(SHARDS), "train_logs": train_logs, "held_logs": held_logs, "frames_total": len(table.rows),
                     "train_frames": n_train, "held_frames": n_held}
        train_meta.update({"input_zoom": ZOOM, "w_pair": W_PAIR, "w_aux": W_AUX, "w_hinge": W_HINGE, "w_consist": W_CONSIST,
                           "consist_margin": CONSIST_MARGIN, "consist_form": CONSIST_FORM,
                           "consist_frames": "clean view of training frames with logged command STRAIGHT",
                           "class_balance": results.get("class_balance"),
                           "mask_accel": MASK_ACCEL, "moving_filter": results.get("moving_filter"),
                           "vx_jitter": results.get("vx_jitter"), "train_cap_min": TRAIN_CAP_MIN, "eval_cap_s": EVAL_CAP_S})
        data_meta["train_frames_moving"] = len(train_fids)
        sha = save_checkpoint(WORK / "head_B2v5.pt", model, K, data_meta, train_meta)  # saved BEFORE Stage 1
        results["head_sha256"] = sha
        log("head_B2v5.pt sha256", sha)
        held_rows = [r for r in table.rows if r["held"]]
        subset = B2.stratified_stage1_subset(held_rows, STAGE1_FRAMES, STAGE1_NEAR, seed=0)
        results["stage1_subset_fids"] = subset
        log(f"Stage 1 subset: {len(subset)} of {len(held_rows)} held-out frames, "
            f"{sum(table.rows[f]['near_straight'] for f in subset)} near-straight; cap {EVAL_CAP_S:.0f} s")
        t_eval = time.time()
        c: dict = {}
        timed_out = False
        try:
            run_stage1_guarded(lambda: stage1(model, loader, table, device, subset, c), EVAL_CAP_S)
        except Stage1Timeout as e:
            timed_out = True
            log("Stage 1 timeout:", e)
        c["eval_minutes"] = (time.time() - t_eval) / 60
        if timed_out:
            v = {"verdict": "STAGE1_TIMEOUT", "criteria": {}, "completed_checks": list(c.get("completed_checks", [])),
                 "note": f"Stage 1 exceeded {EVAL_CAP_S:.0f} s; partial checks kept; head_B2v5.pt is saved."}
        else:
            v = stage1_verdict_v5(c)
        results["stage1"] = c
        results["stage1_verdict"] = v["verdict"]
        (WORK / "verdict_B2v5.json").write_text(json.dumps({"verdict": v["verdict"], **v, "checks": c, "head": "head_B2v5.pt",
                                                            "head_sha256": sha, "format": HEAD_FORMAT_V5, "arm": ARM_V5,
                                                            "K": K, "input_zoom": ZOOM, "mask_accel": MASK_ACCEL,
                                                            "moving_filter": results.get("moving_filter"),
                                                            "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v5 + "
                                                                           "input_zoom + mask_accel); Stage 2 = probe_grid PROBE_MEM_MODE=zero"},
                                                           indent=1, default=float))
        log(f"B2 v5 STAGE 1 VERDICT: {v['verdict']} {json.dumps(v.get('criteria'))}")
        results["status"] = "complete" if not timed_out else "complete (Stage 1 timeout, head saved)"
    except Abort as e:
        rc = 3
        results["status"] = f"ABORTED: {e}"
        log(results["status"])
    except Exception as e:  # noqa: BLE001
        rc = 1
        results["status"] = f"ERROR: {type(e).__name__}: {e}"
        results["traceback"] = traceback.format_exc()
        log(results["status"])
    results["wall_minutes"] = wall_min()
    results["peak_rss_gib"] = rss_gib()
    (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (WORK / "rc").write_text(f"{rc}\n")
    log("done rc", rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''
_m = _types.ModuleType('train_b2_v5')
_m.__file__ = 'train_b2_v5.py'
exec(compile(_SRC, 'train_b2_v5.py', 'exec'), _m.__dict__)
_sys.modules['train_b2_v5'] = _m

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
