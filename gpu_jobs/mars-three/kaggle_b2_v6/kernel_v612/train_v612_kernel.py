from __future__ import annotations

# AUTO-BUILT by kaggle_b2_v6/kernel_v612/build_kernel_v612.py: do not edit; edit the sources and rebuild.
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

# navsim_path.py sha256 ece681d16cac9d619616b0f73cdff83c128c02ea469a0774a770e64d031a3107
_SRC = r'''#!/usr/bin/env python3
"""Per-rover navsim / nuplan import setup. No torch. Used by infer.py and test_djepa_import.py.

Each official repo (Drive-JEPA navsim_v1, iPad, SGDrive) ships its own `navsim` package. A single process
runs one rover, so we drop any previous `navsim.*` modules, put that rover's tree first on sys.path, and only
then install stubs. Stubs are never allowed to replace the `navsim` package itself: a ModuleType without
__path__ makes `import navsim.agents...` fail with "navsim is not a package".
"""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import sys
import types
from enum import Enum
from pathlib import Path


def drop_modules(*prefixes: str) -> None:
    """Remove packages and their submodules from sys.modules so the next import can pick a different tree."""
    hold = set(prefixes)
    for name in list(sys.modules):
        if name in hold or any(name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


def use_navsim(root: Path) -> Path:
    """Put the official `navsim` package under `root` on sys.path and clear earlier navsim imports.

    `root` is the directory that *contains* `navsim/` (Drive-JEPA's navsim_v1, the iPad repo, or the SGDrive repo).
    Also rewrites navsim.common.enums so StateSE2Index.HEADING is the integer 2 on Python 3.13.
    """
    root = Path(root).resolve()
    pkg = root / "navsim"
    if not pkg.is_dir():
        raise SystemExit(f"no navsim package under {root}")
    drop_modules("navsim")
    path = str(root)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    # Import the real packages (their __init__.py files are empty) so enums can hang off them.
    import navsim  # noqa: F401
    import navsim.common  # noqa: F401

    if not getattr(sys.modules["navsim"], "__path__", None):
        raise RuntimeError(f"navsim at {root} has no __path__; it is not a package")
    patch_navsim_enums(pkg / "common" / "enums.py")
    return pkg


def _stub_package(name: str) -> types.ModuleType:
    """A namespace package stub. Always has __path__ so a later child stub (or a real submodule) can load."""
    if name in sys.modules:
        mod = sys.modules[name]
        if getattr(mod, "__path__", None) is None:
            mod.__path__ = []
        if getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
            mod.__spec__.submodule_search_locations = mod.__path__
        return mod
    mod = types.ModuleType(name)
    mod.__path__ = []
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    mod.__spec__.submodule_search_locations = mod.__path__
    sys.modules[name] = mod
    return mod


def _stub_module(name: str) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts)):
        _stub_package(".".join(parts[:i]))
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name] = mod
    return mod


def stub_nuplan() -> None:
    """TrajectorySampling, used at import time by all three official models. nuplan-devkit is not installed."""
    name = "nuplan.planning.simulation.trajectory.trajectory_sampling"
    if name in sys.modules and hasattr(sys.modules[name], "TrajectorySampling"):
        return
    mod = _stub_module(name)

    class TrajectorySampling:
        def __init__(self, time_horizon: float = 4.0, interval_length: float = 0.5, **_: object) -> None:
            self.time_horizon = time_horizon
            self.interval_length = interval_length
            self.num_poses = int(round(time_horizon / interval_length))

    mod.TrajectorySampling = TrajectorySampling


def stub_nuplan_for_pad() -> None:
    """PadConfig imports three nuplan names only for type defaults. nuplan-devkit is not installed on Kaggle."""
    stub_nuplan()
    mods = {
        "nuplan.common.actor_state.tracked_objects_types": (
            "TrackedObjectType",
            ["VEHICLE", "PEDESTRIAN", "BICYCLE", "TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT", "EGO"],
        ),
        "nuplan.common.maps.abstract_map": (
            "SemanticMapLayer",
            ["LANE", "INTERSECTION", "STOP_LINE", "TURN_STOP", "CROSSWALK", "DRIVABLE_AREA", "YIELD",
             "TRAFFIC_LIGHT", "STOP_SIGN", "EXTENDED_PUDO", "SPEED_BUMP", "LANE_CONNECTOR", "BASELINE_PATHS",
             "BOUNDARIES", "WALKWAYS", "CARPARK_AREA", "PUDO", "ROADBLOCK", "ROADBLOCK_CONNECTOR"],
        ),
    }
    for name, (cls, members) in mods.items():
        mod = _stub_module(name)
        if not hasattr(mod, cls):
            setattr(mod, cls, Enum(cls, {m: i for i, m in enumerate(members)}))


def stub_navsim_for_sg() -> None:
    """The planner module imports NAVSIM/nuplan scoring only for GRPO training rewards. Inference never calls them.

    Only the leaf modules are stubbed. Parent packages stay the official SGDrive `navsim` (already selected by
    use_navsim). The official dataclasses.py would otherwise pull in nuplan maps at import time.
    """
    stub_nuplan()

    class _Unused:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    def _unused_fn(*_a, **_k):
        raise RuntimeError("NAVSIM PDM scoring is training-only and not available here")

    names = {
        "navsim.common.dataclasses": {"Trajectory": _Unused},
        "navsim.common.dataloader": {"MetricCacheLoader": _Unused},
        "navsim.evaluate.pdm_score": {"pdm_score": _unused_fn},
        "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer": {"PDMScorer": _Unused,
                                                                              "PDMScorerConfig": _Unused},
        "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator": {"PDMSimulator": _Unused},
    }
    for name, attrs in names.items():
        # Keep already-imported official parent packages; replace only the leaf.
        if name in sys.modules:
            del sys.modules[name]
        mod = _stub_module(name)
        for key, value in attrs.items():
            setattr(mod, key, value)



def _index_privates(cls) -> dict[str, int]:
    out = {}
    for name in dir(cls):
        if name.startswith("_") and not name.startswith("__"):
            val = getattr(cls, name)
            if isinstance(val, int) and not callable(val):
                out[name] = int(val)
    return out


def _plain_index_attrs(cls) -> None:
    """Turn official @classmethod @property index aliases into plain ints and slices."""
    priv = _index_privates(cls)
    for name, val in priv.items():
        setattr(cls, name[1:], val)  # _HEADING -> HEADING = 2
    if "_X" in priv and "_Y" in priv:
        if hasattr(cls, "POINT"):
            setattr(cls, "POINT", slice(priv["_X"], priv["_Y"] + 1))
        if hasattr(cls, "POINT2D"):
            setattr(cls, "POINT2D", slice(priv["_X"], priv["_Y"] + 1))
    if "_X" in priv and "_Z" in priv and hasattr(cls, "POSITION"):
        setattr(cls, "POSITION", slice(priv["_X"], priv["_Z"] + 1))
    if "_X" in priv and "_HEADING" in priv and hasattr(cls, "STATE_SE2"):
        setattr(cls, "STATE_SE2", slice(priv["_X"], priv["_HEADING"] + 1))
    if "_LENGTH" in priv and "_HEIGHT" in priv and hasattr(cls, "DIMENSION"):
        setattr(cls, "DIMENSION", slice(priv["_LENGTH"], priv["_HEIGHT"] + 1))


def _strip_class_properties(source: str, filename: str):
    """Drop @classmethod @property methods so the IntEnum class body can execute on any Python."""

    class _Strip(ast.NodeTransformer):
        def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
            self.generic_visit(node)
            body = []
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and _is_class_property(stmt):
                    continue
                body.append(stmt)
            node.body = body
            return node

    def _is_class_property(stmt: ast.FunctionDef) -> bool:
        names = []
        for dec in stmt.decorator_list:
            if isinstance(dec, ast.Name):
                names.append(dec.id)
            elif isinstance(dec, ast.Attribute):
                names.append(dec.attr)
        return "classmethod" in names and "property" in names

    tree = _Strip().visit(ast.parse(source, filename=filename))
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")


def _load_enums_module(enums_path: Path):
    drop_modules("navsim.common.enums")
    try:
        import navsim.common.enums as enums
        return enums
    except Exception:
        pass
    mod = types.ModuleType("navsim.common.enums")
    mod.__file__ = str(enums_path)
    mod.__spec__ = importlib.machinery.ModuleSpec("navsim.common.enums", loader=None, origin=str(enums_path))
    sys.modules["navsim.common.enums"] = mod
    exec(_strip_class_properties(enums_path.read_text(), str(enums_path)), mod.__dict__)  # noqa: S102
    return mod


def patch_navsim_enums(enums_path: Path | None = None) -> None:
    """Make navsim.common.enums index attributes plain ints/slices.

    Official StateSE2Index uses @classmethod stacked on @property. On Python 3.13 that either fails at
    class-body execution or binds HEADING/X/Y as methods, so `trajectory[..., StateSE2Index.HEADING]`
    breaks. After the official module is loaded (or a stripped copy, if the class body raised), we set
    the values those properties were written to return. `size()` stays a classmethod.
    """
    if enums_path is None:
        import navsim

        enums_path = Path(next(iter(navsim.__path__))) / "common" / "enums.py"
    enums_path = Path(enums_path)
    if not enums_path.is_file():
        return
    enums = _load_enums_module(enums_path)
    for name in ("StateSE2Index", "BoundingBoxIndex", "LidarIndex"):
        if hasattr(enums, name):
            _plain_index_attrs(getattr(enums, name))
    se2 = enums.StateSE2Index
    if se2.HEADING != 2 or se2.X != 0 or se2.STATE_SE2 != slice(0, 3):
        raise RuntimeError(
            f"navsim.common.enums rewrite did not produce integer indices: HEADING={se2.HEADING!r}"
        )


def find_navsim_spec(name: str = "navsim.agents.drive_jepa_perception_free.drive_jepa_model"):
    """Return the importlib spec or None. Used by the local import test."""
    return importlib.util.find_spec(name)
'''
_m = _types.ModuleType('navsim_path')
_m.__file__ = 'navsim_path.py'
exec(compile(_SRC, 'navsim_path.py', 'exec'), _m.__dict__)
_sys.modules['navsim_path'] = _m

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

# kaggle_b2_v6/kernel_v612/train_v612.py sha256 401dab67e84bbbe93e472d472cc924eea5a23d20baf09fd75185feeeb603104d
"""Visual-Only B2 v6.12 training kernel (Idea Creator range_iter/r18_visual_b2_v6_12_gtrs_distill_20261228.md, 28 Dec 2026):
distill public gtrs_dense into VisualB2Kinematic on the 8 public OpenScene trainval shards at matched train_zoom = input_zoom = 1.00.

Standalone copy of kernel_v611/train_v611.py with the r18 changes:
  1  Teacher pre-pass (public OpenScene only, zero Mars data): public gtrs_dense (Zzxxxxxxxx/gtrs rev ee629749,
     gtrs_dense_vov.ckpt, 945,297,414 B, sha256 8bab5fb8...; pinned NVlabs/GTRS 92a740d, traj_final/16384.npy
     sha256 e8c29cfc...) on all clean + dyaw (+-5 / +-10 deg) train and held rows in the v6.11 view table.
     Exact 2x rig/crop (512x2048 RGB via IMREAD_REDUCED_COLOR_2, perturb_homography(..., scale=0.50), BORDER_REPLICATE,
     crop CAM_L0/R0 14:526, 208:752 and CAM_F0 14:526, 0:960), 8-dim status mask_status_accel(u, True),
     y_teacher = out["trajectory"][:, 4::5] (N, 8, 3). Teacher freed from GPU before student training.
  2  Pre-training label_check & fail-fast guard: logs clean train & held dyaw metrics; aborts cleanly with
     verdict = ABORT_TEACHER_CHECK before epoch 1 if any y_teacher is non-finite, teacher_dyaw_sign_1s < 0.70,
     or teacher_dyaw_recovery_1s < 0.10.
  3  Student: unchanged VisualB2Kinematic (frozen v6.3 DINOv2 ViT-S/14 trunk, 46-tensor KinematicHead, exact mirror tie,
     mask_accel True). Warm start head_B2v6_11.pt (hiddenslave/b2v611-head-private, sha256 750cd304..., input_zoom 1.00).
  4  Matched zoom: ZOOM = 1.00, DEPLOY_ZOOM = 1.00 (train_zoom = 1.00, input_zoom = 1.00).
  5  Losses: unchanged v6.11 weights (imit 1.0, W_PAIR 1.0 / W_PAIR_H 4.0 / PAIR_SCALE 0.5, W_AUX 0.5, W_CONSIST 1.0,
     W_SMOOTH 0.05, W_CURV 0.5) using y_teacher directly (replacing analytic recovery_target).
  6  Optimizer & schedule: AdamW lr_head 1e-4, wd 0.01, cosine over 4 epochs, grad clip 1.0, MICRO 16 x ACCUM 4,
     seed 612, unchanged vx_jitter_v6 and B2 v5 appearance aug. Final epoch (ep04) is head_B2v6_12.pt.
Knobs (tests only): V612_EPOCHS (4), V612_STOP_AFTER_EPOCH, V612_RESUME, V612_RESUME_CKPT, V612_WARM_START_HEAD,
V612_GTRS_REPO, V612_GTRS_CKPT, V612_TEACHER_BS (8), V612_OUT or V6_OUT, V6_TMP, V6_FAKE=1, V6_MICRO (16), V6_ACCUM (4),
V6_HARD_CAP_MIN, V6_SKIP_STAGE1 (default 1).
"""

import gc
import ast
import contextlib
import glob
import hashlib
import shutil
import subprocess
import types
from concurrent.futures import ThreadPoolExecutor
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

OUT = Path(os.environ.get("V612_OUT", os.environ.get("V6_OUT", "/kaggle/working")))
TMP = Path(os.environ.get("V6_TMP", "/tmp/b2_tmp"))
# B2 v5 data prep reads B2_OUT / B2_TMP / B2_FAKE at import: point it at the v6 paths
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():  # running the source file: make the job modules importable
    _here = Path(__file__).resolve().parent
    if _here.name in ("kernel_v62", "kernel_v63", "kernel_v7", "kernel_v65", "kernel_v611", "kernel_v612"):  # standalone v6.2 / v6.3 / v7 source lives one level below kaggle_b2_v6
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import heading_mem_model as HM  # noqa: E402
import heading_mem_v3_model as V3  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import train_b1 as B1  # noqa: E402
import navsim_path  # noqa: E402
import train_b2_v5 as T5  # noqa: E402  (B2 v5 data prep, frame table, loader, moving filter, Stage 1 helpers)

# In the single-file kernel train_b2_v5 is executed BEFORE this file, so its TMP / FRAMES came from the B2_* defaults.
T5.WORK, T5.TMP, T5.FRAMES = OUT, TMP, TMP / "frames"

WORK = OUT
FAKE = os.environ.get("B2_FAKE") == "1"
ZOOM = 1.00  # v6.12: matched train_zoom = input_zoom = 1.00
T5.ZOOM = ZOOM  # the shared B2 v5 loader / perturb_stack / zoom_np read this module global at call time (file unchanged)

# ------------------------------------------------------------------------------------------------------ v6.5: horizon-clamped dlat warp
HORIZON_FEATHER_PX = 8.0  # total width of the linear feather centred on the horizon (half-width 4 px), quarter-scale rows
HORIZON_HALF_FEATHER_PX = HORIZON_FEATHER_PX / 2.0


def rig_horizon_row(cam: str, scale: float = 0.25) -> float:
    """Row (quarter-scale 480x270 pixel coordinates, pixel centres at integers) where a camera ray parallel to the ground plane
    hits the image: n_c . K^-1 [cx, v, 1] = 0, n_c = R_cam_to_ego^T (0, 0, 1). Fixed by the rig only (scene independent);
    the horizon is horizontal because the rig has no roll."""
    r, _c = B1.cam_to_ego(cam)
    n_c = r.T @ np.array([0.0, 0.0, 1.0])
    k = B1.K_FULL.copy() * np.array([[scale], [scale], [1.0]])
    m = np.linalg.inv(k).T @ n_c
    return float(-(m[0] * k[0, 2] + m[2]) / m[1])


RIG_HORIZON_QUARTER = {cam: rig_horizon_row(cam) for cam in B1.CAMS}
# mirror symmetry: the horizontal flip of the stitch swaps L0 and R0, so both side cameras use ONE horizon, the mean of the two
# rig horizons (the rig pitches differ: L0 0.84 deg, R0 0.41 deg down)
_SIDE_HORIZON = 0.5 * (RIG_HORIZON_QUARTER["CAM_L0"] + RIG_HORIZON_QUARTER["CAM_R0"])
HORIZON_QUARTER = {"CAM_L0": _SIDE_HORIZON, "CAM_F0": RIG_HORIZON_QUARTER["CAM_F0"], "CAM_R0": _SIDE_HORIZON}


def horizon_alpha(cam: str, height: int = 270) -> np.ndarray:
    """(height, 1, 1) float32 blend weight per row: 0 (clean) above y_h - half, 1 (warped) below y_h + half, linear between."""
    rows = np.arange(height, dtype=np.float64)
    a = (rows - (HORIZON_QUARTER[cam] - HORIZON_HALF_FEATHER_PX)) / HORIZON_FEATHER_PX
    return np.clip(a, 0.0, 1.0).astype(np.float32)[:, None, None]


_HORIZON_ALPHA = {cam: horizon_alpha(cam) for cam in B1.CAMS}
# the unchanged v5 / v7.1 renderer (dyaw warps and clean views); kept on T5 so a re-import never captures the patched one
if not hasattr(T5, "_perturb_stack_unclamped"):
    T5._perturb_stack_unclamped = T5.perturb_stack
_PERTURB_STACK_V71 = T5._perturb_stack_unclamped


def perturb_stack_v65(stack: np.ndarray, dyaw: float, dlat: float) -> np.ndarray:
    """T5.perturb_stack with the horizon clamp on PURE dlat views (dlat != 0, dyaw == 0). Everything else is delegated unchanged.
    Same per-camera warp, ltfv7 crop and centred zoom as T5.perturb_stack; the clamp is a per-row convex blend of the clean and
    the warped quarter-scale image, so it commutes with the horizontal mirror (rows are untouched by a left-right flip)."""
    if not dlat or dyaw:
        return _PERTURB_STACK_V71(stack, dyaw, dlat)
    import cv2

    outs = []
    for k, cam in enumerate(B1.CAMS):
        clean = np.ascontiguousarray(stack[k * 270:(k + 1) * 270])
        warped = cv2.warpPerspective(clean, B1.perturb_homography(cam, dyaw, dlat), (480, 270), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        a = _HORIZON_ALPHA[cam]
        img = (1.0 - a) * clean.astype(np.float32) + a * warped.astype(np.float32)
        r0, r1, c0, c1 = B1.CROP[cam]
        outs.append(img[r0:r1, c0:c1])
    st = np.ascontiguousarray(np.concatenate(outs, 1))
    return T5.zoom_np(st)


# v6.6: no pure-dlat row is ever rendered (dropped below), so the v5 / v6.3 renderer stays in place unchanged.
HEAD_FORMAT_V6, ARM_V6 = "visual_b2-v6", "B2v6"  # adapter requires arm B2v6 for format visual_b2-v6
HEAD_FORMAT_V7, ARM_V7 = HEAD_FORMAT_V6, ARM_V6  # names kept from the v7.2 source
TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
HEAD_INIT_SEED = 612  # v6.12: training seed (warm start from head_B2v6_11.pt)
TRAIN_SEED = 612
SOURCE_SHA256 = "750cd304f0cbb02eb54f72e46b522c5d1c263295d78d78be3fd51804f2a1dd46"  # head_B2v6_11.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-v6-11/train/kout/head_B2v6_11.pt")
DEPLOY_ZOOM = 1.00  # v6.12: matched train_zoom = input_zoom = 1.00
T_REC = 2.0  # v6.11: recovery heading ramp, seconds
# v6.6: the v6.3 sampling pool (dyaw +-5/+-10 deg + dlat +-1/+-2 m) so the view table and its rng draws are exactly v6.3's;
# every pure-dlat row is then dropped by drop_pure_dlat_rows().
PERTURB = [(math.radians(d), 0.0) for d in (-10, -5, 5, 10)] + [(0.0, dl) for dl in (-2.0, -1.0, 1.0, 2.0)]  # v6.3 set
DYAW_ONLY = [(dy, dl) for dy, dl in PERTURB if dl == 0.0]
W_PAIR_DLAT, W_PAIR_DYAW = 1.0, 1.0  # v6.3 balanced L_pair row weights
HELD_PERTURB = list(PERTURB)  # v7: held-out views use the same 8-perturbation grid
N_PERT = 2
W_PAIR, W_AUX, W_CONSIST, W_HINGE, W_SMOOTH = 1.0, 0.5, 1.0, 0.0, 0.05  # v7: W_CONSIST 1.0, W_SMOOTH 0.05 (as v6.4)
W_CURV = 0.5  # v7: L_curv = mean(|kap4_pred - kap4_gt|) on clean rows, kap4 in deg/m (v6.4)
CONSIST_MARGIN_Y, CONSIST_MARGIN_PSI = 0.25, math.radians(2.0)  # v6.2: y_8 endpoint margin 0.25 m
SIGMA_J = math.radians(1.0)
VX_ZERO_P, VX_JITTER_P, VX_KEEP_P = 0.05, 0.35, 0.60  # v6 3.1 (v5: 0.15 / 0.35 / 0.50)
VX_JITTER_LO, VX_JITTER_HI = T5.VX_JITTER_LO, T5.VX_JITTER_HI
EPOCHS = int(os.environ.get("V6_EPOCHS", 20))
MICRO, ACCUM = int(os.environ.get("V6_MICRO", 16)), int(os.environ.get("V6_ACCUM", 4))
LR_HEAD, WD_HEAD = 1e-4, 0.01  # v6.5: lr_head 1e-4
LR_HEAD_B, WD_HEAD_B = 1e-4, 0.01  # v6.5 Stage B: lr_head 1e-4
LR_TRUNK, WD_TRUNK = 1e-5, 0.05  # v6.5 Stage B: unfrozen trunk blocks 8-11 + norm, lr_trunk 1e-5  # v6.3: unfrozen trunk blocks 8-11 + norm (B2 v5 trunk optimiser settings)
UNFREEZE_K = 0  # v6.6: trunk frozen 100 % (0 trunk tensors trainable)
KAPPA_GAIN_MIN = 0.10  # deg/m: held-out rows with |kap4_gt| below this are left out of the curvature-gain median
GAIN_MIN_ARC_M, GAIN_MIN_VX = 6.0, 1.5  # v7: held-out curvature gain uses moving frames only (arc_gt >= 6 m, vx >= 1.5 m/s)
APPEARANCE_AUG = "B2 v5 sample_aug / apply_aug, one A per (seed, epoch, frame), shared by clean + perturbed views + both mirrors"
GRAD_CLIP = 1.0
HARD_CAP_MIN = float(os.environ.get("V6_HARD_CAP_MIN", 330))
EVAL_CAP_S = float(os.environ.get("V6_EVAL_CAP_S", 420.0))  # v5 Stage 1 cap
TOKEN_ROW_BYTES = 2 * 324 * 384 * 2
RESTORE_FRAMES = 25
STAGE1_FRAMES, STAGE1_NEAR = T5.STAGE1_FRAMES, T5.STAGE1_NEAR
KINK_KAPPA_MIN = 0.05  # deg/m
KINK_STAGE1_MAX = 2.5
KINK_FLAT_MIN = 0.5  # W_SMOOTH guard (spec 3.3)
HEAD_NAME = "head_B2v6_12.pt"
EPOCH_HEAD_PREFIX = "head_B2v6_12_ep"
CKPT_LATEST = "ckpt_v612_latest.pt"
CKPT_PREFIX = "ckpt_v612_epoch"
TRAIN_CKPT_FORMAT = "b2v612_train_ckpt"
TEACHER_CACHE_NAME = "y_teacher_v612.pt"
# B2 v6.2: the B2 v6.1 settings are the defaults of this standalone file (an explicit environment value still wins)
for _k, _v in (("V6_VARIANT", "v6.1"), ("V6_TARGET", "v5"), ("V6_SKIP_STAGE1", "1")):
    os.environ.setdefault(_k, _v)
EPOCHS = int(os.environ.get("V612_EPOCHS", 4))  # v6.12: 4 epochs
STAGE_A_EPOCHS = EPOCHS  # v6.12: the whole run is the frozen-trunk (head-only) stage
STOP_AFTER_EPOCH = int(os.environ.get("V612_STOP_AFTER_EPOCH", 0))  # tests: stop cleanly after this epoch (0 = off)
TARGET_MODE = os.environ.get("V6_TARGET", "v6")  # v6.1 knob: "v5" = B2 v5 perturbed labels
if TARGET_MODE not in ("v6", "v5"):
    raise ValueError(f"V6_TARGET {TARGET_MODE!r}, expected v6 or v5")
VARIANT = os.environ.get("V6_VARIANT", "v6")  # v6.1 knob: "v6.1" = ablation output names / metadata
if VARIANT not in ("v6", "v6.1"):
    raise ValueError(f"V6_VARIANT {VARIANT!r}, expected v6 or v6.1")
ABLATION = VARIANT == "v6.1"
VERDICT_NAME = "verdict_B2v6_12.json"
KERNEL_NAME = "b2-visual-v6-12"
ABLATION_NAME = "B2v6.12"
TRAIN_TARGET = "gtrs_dense_distill_v612"

# ------------------------------------------------------------------------------------------------------ v6.12 gtrs_dense teacher
GTRS_REPO_URL = "https://github.com/NVlabs/GTRS.git"
GTRS_REPO_SHA = "92a740def80610e4096962d25cc837b21e72ef78"
GTRS_VOCAB_FILE = Path("traj_final") / "16384.npy"
GTRS_VOCAB_SHA256 = "e8c29cfc25add59ae8b64769a4554c6518878726178c0bd889fc8518ebe1261d"
GTRS_VOCAB_SHAPE = (16384, 40, 3)
GTRS_CKPT_URL = "https://huggingface.co/Zzxxxxxxxx/gtrs/resolve/ee629749/gtrs_dense_vov.ckpt"
GTRS_CKPT_FILE = "gtrs_dense_vov.ckpt"
GTRS_CKPT_BYTES = 945_297_414
GTRS_CKPT_SHA256 = "8bab5fb86fe9071365e53a18328d5fa1c91000515f9446bcb05eadc34ae5b95d"
GTRS_WEIGHTS_EXPECTED = 796
GTRS_CKPT_PREFIX = "agent.model."
GTRS_CROP = {"CAM_L0": (14, 526, 208, 752), "CAM_F0": (14, 526, 0, 960), "CAM_R0": (14, 526, 208, 752)}
TEACHER_BS = int(os.environ.get("V612_TEACHER_BS", 8))
TEACHER_WORKERS = int(os.environ.get("V612_TEACHER_WORKERS", max(2, min(8, os.cpu_count() or 2))))
TEACHER_SIGN_MIN = 0.70
TEACHER_REC1S_MIN = 0.10
RAW_FRAMES = TMP / "raw_jpgs"
if not 0 <= STAGE_A_EPOCHS <= EPOCHS:
    raise ValueError(f"V611_STAGE_A_EPOCHS {STAGE_A_EPOCHS} must be within 0..{EPOCHS}")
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


# ------------------------------------------------------------------------------------------------------ fresh init (v7)
def find_trunk_file() -> tuple[Path, str]:
    """Fresh pretrained DINOv2 ViT-S/14 weights: B2_TRUNK, else downloaded from the pinned HF revision (B1.download_trunk).
    Returns (path, sha256); the sha256 must equal the pinned TRUNK_SHA256."""
    trunk_file = TMP / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors"
    if os.environ.get("B2_TRUNK"):
        trunk_file = Path(os.environ["B2_TRUNK"])
    else:
        trunk_file.parent.mkdir(parents=True, exist_ok=True)
        trunk_file = Path(B1.download_trunk(trunk_file))
    sha = sha256_file(trunk_file)
    if sha != TRUNK_SHA256:
        raise RuntimeError(f"{trunk_file}: trunk sha256 {sha} != pinned {TRUNK_SHA256}")
    return trunk_file, sha


def find_source_head() -> tuple[Path, list[str]]:
    """Locate head_B2v6_11.pt: V612_WARM_START_HEAD, the Kaggle dataset hiddenslave/b2v611-head-private, any /kaggle/input copy,
    the box copy. Returns (path, candidates tried); the sha256 is verified by load_source_head."""
    tried: list[str] = []
    cands: list[Path] = []
    if os.environ.get("V612_WARM_START_HEAD"):
        cands.append(Path(os.environ["V612_WARM_START_HEAD"]))
    cands += [Path("/kaggle/input/b2v611-head-private/head_B2v6_11.pt"),
              Path("/kaggle/input/datasets/hiddenslave/b2v611-head-private/head_B2v6_11.pt")]
    if Path("/kaggle/input").is_dir():
        cands += [Path(q) for q in sorted(glob.glob("/kaggle/input/**/head_B2v6_11.pt", recursive=True))]
    cands.append(SOURCE_LOCAL)
    for c in cands:
        tried.append(str(c))
        if c.is_file():
            return c, tried
    raise FileNotFoundError(f"head_B2v6_11.pt not found; tried {tried}. Attach dataset hiddenslave/b2v611-head-private or set "
                            "V612_WARM_START_HEAD.")


def load_source_head() -> tuple[dict, dict]:
    pth, tried = find_source_head()
    sha = sha256_file(pth)
    if sha != SOURCE_SHA256 and os.environ.get("V612_ALLOW_FAKE_SOURCE") != "1":
        raise RuntimeError(f"{pth}: sha256 {sha} != expected {SOURCE_SHA256}")
    ck = torch.load(pth, map_location="cpu", weights_only=True)
    if ck.get("format") != HEAD_FORMAT_V6 or ck.get("arm") != ARM_V6 or ck.get("ablation") != "B2v6.11":
        raise RuntimeError(f"{pth}: format {ck.get('format')} arm {ck.get('arm')} ablation {ck.get('ablation')}, "
                           "expected visual_b2-v6 / B2v6 / B2v6.11")
    if abs(float(ck.get("input_zoom", -1)) - 1.00) > 1e-9 or ck.get("mask_accel") is not True:
        raise RuntimeError(f"{pth}: input_zoom {ck.get('input_zoom')} mask_accel {ck.get('mask_accel')}, expected 1.00 / True")
    assert len(ck["trunk_state_dict"]) == 174 and len(ck["state_dict"]) == 46
    info = {"name": "head_B2v6_11.pt", "path": str(pth), "sha256": sha, "candidates_tried": tried,
            "trunk_tensors": len(ck["trunk_state_dict"]), "head_tensors": len(ck["state_dict"]), "trunk": ck.get("trunk", {})}
    return ck, info


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED):
    """v6.6 warm start from head_B2v6_3.pt: trunk = its trunk_state_dict (174 tensors), frozen 100 %;
    head = its head state_dict (46 tensors)."""
    torch.manual_seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    trunk.requires_grad_(False)
    trunk.eval()
    head = B2.KinematicHead()
    head.load_state_dict(src["state_dict"], strict=True)
    model = B2.VisualB2Kinematic(trunk, head, mask_accel=True).to(device)
    chk = frozen_report(model)
    assert chk["exact"], chk
    return model, len(src["state_dict"])


def unfrozen_report(model) -> dict:
    """Names of trainable / frozen trunk parameters and whether the trainable set is exactly blocks 8-11 + final norm."""
    n = len(model.trunk.vit.blocks)
    want = {nm for nm, _ in model.trunk.named_parameters()
            if nm.startswith("vit.norm.") or any(nm.startswith(f"vit.blocks.{i}.") for i in range(n - UNFREEZE_K, n))}
    got = {nm for nm, p in model.trunk.named_parameters() if p.requires_grad}
    frozen_bad = [nm for nm, p in model.trunk.named_parameters() if not p.requires_grad and nm in want]
    return {"trunk_blocks": n, "unfrozen_trunk_tensors": len(got),
            "unfrozen_trunk_params": int(sum(p.numel() for p in model.trunk.parameters() if p.requires_grad)),
            "frozen_trunk_tensors": sum(1 for p in model.trunk.parameters() if not p.requires_grad),
            "unfrozen_blocks": sorted({int(nm.split(".")[2]) for nm in got if nm.startswith("vit.blocks.")}),
            "norm_unfrozen": any(nm.startswith("vit.norm.") for nm in got),
            "head_params": int(sum(p.numel() for p in model.head.parameters())),
            "exact": got == want and not frozen_bad and n == 12}


def frozen_report(model) -> dict:
    """v6.6: trunk fully frozen (0 trainable trunk tensors / params), trunk in eval mode, head trainable."""
    tp = list(model.trunk.parameters())
    trainable = [p for p in tp if p.requires_grad]
    return {"trunk_param_tensors": len(tp),
            "trainable_trunk_tensors": len(trainable),
            "trainable_trunk_params": int(sum(p.numel() for p in trainable)),
            "trunk_training_mode": bool(model.trunk.training),
            "trunk_k": int(getattr(model.trunk, "k", -1)),
            "head_trainable_tensors": sum(1 for p in model.head.parameters() if p.requires_grad),
            "head_tensors": len(list(model.head.parameters())),
            "exact": not trainable and not model.trunk.training and int(getattr(model.trunk, "k", -1)) == 0
            and all(p.requires_grad for p in model.head.parameters())}


def trunk_diff_vs(model, ref: dict) -> dict:
    """Compare every trunk state tensor (parameters + buffers) with ref (the loaded head_B2v6_11.pt trunk)."""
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
    return {"trunk_tensors": len(ref), "changed_tensors": len(changed), "changed": changed[:20], "max_abs_diff": mx,
            "bit_identical": not changed and mx == 0.0}


def drop_pure_dlat_rows(d: dict) -> tuple[dict, dict]:
    """v6.6: drop EVERY pure-dlat row (dlat != 0) from the view table (train and held-out), keeping clean rows and dyaw rows in
    their original order. Returns (filtered dict, counts)."""
    n0 = len(d["dlat"])
    pure = d["dlat"] != 0
    assert not bool((pure & (d["dyaw"] != 0)).any()), "mixed dyaw+dlat rows are not expected"
    keep = ~pure
    out = {k: (v[keep] if torch.is_tensor(v) and k != "_loader" else v) for k, v in d.items()}
    tr0, tr1 = d["split"] == 0, out["split"] == 0
    info = {"rows_before": int(n0), "pure_dlat_rows_dropped": int(pure.sum()), "rows_after": int(keep.sum()),
            "train_rows_before": int(tr0.sum()), "train_pure_dlat_rows_dropped": int((pure & tr0).sum()),
            "train_rows_after": int(tr1.sum()),
            "train_clean_rows_after": int((tr1 & (out["cond"] == 0)).sum()),
            "train_dyaw_rows_after": int((tr1 & (out["dyaw"] != 0) & (out["dlat"] == 0)).sum()),
            "train_pure_dlat_rows_after": int((tr1 & (out["dlat"] != 0)).sum()),
            "held_rows_before": int((~tr0).sum()), "held_pure_dlat_rows_dropped": int((pure & ~tr0).sum()),
            "held_rows_after": int((~tr1).sum()), "held_pure_dlat_rows_after": int(((~tr1) & (out["dlat"] != 0)).sum()),
            "rule": "drop every row with dlat != 0 (pure-dlat), keep clean rows and dyaw rows"}
    assert info["train_pure_dlat_rows_after"] == 0 and info["held_pure_dlat_rows_after"] == 0
    assert info["rows_after"] + info["pure_dlat_rows_dropped"] == n0
    return out, info


# ------------------------------------------------------------------------------------------------------ v6 targets (3.4)
def unwrap_from_zero(theta: torch.Tensor) -> torch.Tensor:
    """Unwrap angles (..., 8) along the last axis; theta_1 is kept in (-pi, pi] (continues from the start heading 0)."""
    out = [theta[..., :1]]
    for t in range(1, theta.shape[-1]):
        d = theta[..., t:t + 1] - theta[..., t - 1:t]
        d = torch.atan2(torch.sin(d), torch.cos(d))
        out.append(out[-1] + d)
    return torch.cat(out, -1)


def unicycle_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """v6 3.4 unicycle-consistent perturbed target. y (N, 8, 3) logged labels; dyaw, dlat (N,).
    Positions q_t from MT.perturb_target (3 s smoothstep, new ego frame); headings psi~_t = unwrap(atan2(dy, dx)) of the target
    polyline with q_0 = (0, 0). Unperturbed rows (dyaw = dlat = 0) keep the logged label unchanged.
    Mirror exact: negating y, psi of the label and dyaw, dlat negates q.y and theta."""
    y = y.float()
    out = []
    for i in range(y.shape[0]):
        dy, dl = float(dyaw[i]), float(dlat[i])
        if dy == 0.0 and dl == 0.0:
            out.append(y[i])
            continue
        q = MT.perturb_target(y[i], T5.DT, dy, dl)[:, :2]
        prev = torch.cat([torch.zeros(1, 2, dtype=q.dtype), q[:-1]], 0)
        d = q - prev
        theta = torch.atan2(d[:, 1], d[:, 0])
        psi = unwrap_from_zero(theta)
        out.append(torch.cat([q, psi[:, None]], -1))
    return torch.stack(out)


def v5_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """The B2 v5 training label (T5.label_for): perturb_target for perturbed rows, logged label otherwise."""
    y = y.float()
    out = []
    for i in range(y.shape[0]):
        dy, dl = float(dyaw[i]), float(dlat[i])
        out.append(MT.perturb_target(y[i], T5.DT, dy, dl) if (dy or dl) else y[i])
    return torch.stack(out)


def heading_implied_y(label: torch.Tensor) -> torch.Tensor:
    """y_t implied by the label's own headings and polyline step lengths: each step moves ds_t along the label heading psi_t
    (the v6 target heading IS the direction of travel of step t, so v6 targets give ~0; midpoint integration would not)."""
    ds = B2.plan_step_lengths(label)
    return torch.cumsum(ds * torch.sin(label[..., 2].float()), 1)


def dpsi_of(p: torch.Tensor) -> torch.Tensor:
    """Step heading increments dpsi_t = wrap(psi_t - psi_{t-1}), psi_0 = 0, of plans / labels (N, 8, 3)."""
    psi = p[..., 2].float()
    prev = torch.cat([torch.zeros_like(psi[:, :1]), psi[:, :-1]], 1)
    d = psi - prev
    return torch.atan2(torch.sin(d), torch.cos(d))


def label_check(d: dict, n_rows: int = 200, seed: int = 0) -> dict:
    """Spec 3.4 CPU check before training on cached perturbed TRAIN rows."""
    rows = torch.nonzero((d["split"] == 0) & (d["cond"] == 1)).flatten()
    if len(rows) == 0:
        return {"rows": 0}
    g = torch.Generator().manual_seed(seed)
    rows = rows[torch.randperm(len(rows), generator=g)[:n_rows]]
    y, dy, dl = d["y"][rows], d["dyaw"][rows], d["dlat"][rows]
    t5, t6 = v5_target(y, dy, dl), unicycle_target(y, dy, dl)
    assert torch.equal(t5[..., :2], t6[..., :2]), "v6 keeps the v5 target positions"
    dlat_rows = (dl != 0) & (dy == 0)
    dyaw_rows = dy != 0

    def viol(t):
        return ((t[..., 1] - heading_implied_y(t)).abs() > 0.1).any(1)

    res = {"rows": int(len(rows)), "dlat_rows": int(dlat_rows.sum()), "dyaw_rows": int(dyaw_rows.sum()),
           "positions_identical_to_v5": True,
           "v5_target_dpsi_deg_mean_per_step": torch.rad2deg(dpsi_of(t5)).mean(0).tolist(),
           "v6_target_dpsi_deg_mean_per_step": torch.rad2deg(dpsi_of(t6)).mean(0).tolist()}
    if dlat_rows.any():
        res["dlat_rows_v5_dpsi_deg_mean_per_step"] = torch.rad2deg(dpsi_of(t5[dlat_rows])).mean(0).tolist()
        res["dlat_rows_v6_dpsi_deg_mean_per_step"] = torch.rad2deg(dpsi_of(t6[dlat_rows])).mean(0).tolist()
        res["dlat_violation_frac_v5"] = float(viol(t5)[dlat_rows].float().mean())
        res["dlat_violation_frac_v6"] = float(viol(t6)[dlat_rows].float().mean())
    if dyaw_rows.any():
        res["dyaw_rows_max_abs_heading_diff_v5_v6_deg"] = float(torch.rad2deg((t5[dyaw_rows][..., 2] - t6[dyaw_rows][..., 2]).abs()).max())
        res["dyaw_rows_mean_abs_heading_diff_v5_v6_deg"] = float(torch.rad2deg((t5[dyaw_rows][..., 2] - t6[dyaw_rows][..., 2]).abs()).mean())
    # unperturbed rows keep the logged label
    clean = torch.nonzero((d["split"] == 0) & (d["cond"] == 0)).flatten()[:n_rows]
    if len(clean):
        res["unperturbed_rows_keep_logged_label"] = bool(torch.equal(unicycle_target(d["y"][clean], d["dyaw"][clean], d["dlat"][clean]),
                                                                  d["y"][clean].float()))
    # v6.11 recovery target report
    assert int((d["dlat"] != 0).sum()) == 0, "v6.11: no dlat rows"
    tr_rows = torch.nonzero(d["split"] == 0).flatten()
    rt = recovery_target(d["y"][tr_rows], d["dyaw"][tr_rows], d["dlat"][tr_rows])
    dy_tr = d["dyaw"][tr_rows]
    dyaw_m = dy_tr != 0
    rec = {
        "t_rec": T_REC,
        "dpsi_deg_mean_per_step": torch.rad2deg(_recovery_dpsi(rt[..., 2])).abs().mean(0).tolist() if len(tr_rows) else None,
    }
    if dyaw_m.any():
        deg = torch.rad2deg(dy_tr[dyaw_m].float())
        dh1 = torch.rad2deg(rt[dyaw_m][:, 1, 2] - d["y"][tr_rows][dyaw_m][:, 1, 2])
        dh4 = torch.rad2deg(rt[dyaw_m][:, 7, 2] - d["y"][tr_rows][dyaw_m][:, 7, 2])
        rec["heading_per_deg_1s"] = float((-(dh1 / deg)).mean())  # recovery heading opposes dyaw; 1 s target is 0.5 deg/deg
        rec["heading_per_deg_4s"] = float((-(dh4 / deg)).mean())
        rec["dyaw_rows"] = int(dyaw_m.sum())
    clean_all = torch.nonzero((d["split"] == 0) & (d["dyaw"] == 0)).flatten()
    if len(clean_all):
        same = bool(torch.equal(recovery_target(d["y"][clean_all], d["dyaw"][clean_all], d["dlat"][clean_all]),
                                d["y"][clean_all].float()))
        rec["clean_rows_unchanged"] = same
        assert same, "v6.11: clean rows must keep the logged label"
    res["recovery_target"] = rec
    return res



# ------------------------------------------------------------------------------------------------------ v6.12 gtrs_dense teacher pre-pass
def gtrs_stitch_from_files(paths: dict[str, str], dyaw: float = 0.0) -> np.ndarray:
    """(512, 2048, 3) uint8 RGB stitch at Z = 1.00 matching adapters/gtrs_dense.py (exact 2x scale of B2):
    decode each camera with cv2.IMREAD_REDUCED_COLOR_2 (960x540), apply B1.perturb_homography(cam, dyaw, 0.0, scale=0.50)
    with BORDER_REPLICATE when dyaw != 0, crop CAM_L0/R0 (14:526, 208:752) and CAM_F0 (14:526, 0:960), concat l0 | f0 | r0."""
    import cv2

    outs = []
    for cam in B1.CAMS:
        img = cv2.imread(paths[cam], cv2.IMREAD_REDUCED_COLOR_2)
        if img is None or img.shape[:2] != (540, 960):
            raise ValueError(f"{paths[cam]}: unexpected half-scale image {None if img is None else img.shape}")
        if dyaw != 0.0:
            img = cv2.warpPerspective(
                img,
                B1.perturb_homography(cam, dyaw, 0.0, scale=0.50),
                (960, 540),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        r0, r1, c0, c1 = GTRS_CROP[cam]
        outs.append(img[r0:r1, c0:c1, ::-1])
    st = np.concatenate(outs, axis=1)
    assert st.shape == (512, 2048, 3) and st.dtype == np.uint8
    return np.ascontiguousarray(st)


def gtrs_camera_batch(stitches: list[np.ndarray]) -> torch.Tensor:
    """List of (512, 2048, 3) uint8 RGB stitches -> (B, 3, 512, 2048) float32 in [0, 1]."""
    return torch.from_numpy(np.stack(stitches)).permute(0, 3, 1, 2).float() / 255.0


def _ensure_gtrs_deps(cache: Path) -> dict:
    torch_before = torch.__version__
    try:
        import einops  # noqa: F401
    except ImportError:
        target = cache / "hydradeps"
        if not (target / "einops").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", str(target), "einops==0.8.1"])
        sys.path.insert(0, str(target))
    import einops
    import timm

    if torch.__version__ != torch_before:
        raise RuntimeError(f"torch changed {torch_before} -> {torch.__version__}; refusing")
    return {"torch": torch.__version__, "einops": einops.__version__, "timm": timm.__version__}


def _ensure_gtrs_repo(dest: Path) -> Path:
    if os.environ.get("V612_GTRS_REPO"):
        dest = Path(os.environ["V612_GTRS_REPO"])
    model_file = Path("navsim") / "agents" / "gtrs_dense" / "hydra_model.py"
    if not (dest / model_file).exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        subprocess.check_call(["git", "clone", "--depth", "1", GTRS_REPO_URL, str(dest)])
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != GTRS_REPO_SHA:
        subprocess.check_call(["git", "fetch", "--depth", "1", "origin", GTRS_REPO_SHA], cwd=dest)
        subprocess.check_call(["git", "-c", "advice.detachedHead=false", "checkout", "--quiet", GTRS_REPO_SHA], cwd=dest)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if sha != GTRS_REPO_SHA:
        raise RuntimeError(f"GTRS HEAD {sha} != {GTRS_REPO_SHA}")
    return dest


def _ensure_gtrs_ckpt(cache: Path) -> Path:
    cands: list[Path] = []
    if os.environ.get("V612_GTRS_CKPT"):
        cands.append(Path(os.environ["V612_GTRS_CKPT"]))
    if Path("/kaggle/input").is_dir():
        cands += [Path(q) for q in sorted(glob.glob(f"/kaggle/input/**/{GTRS_CKPT_FILE}", recursive=True))]
    cands.append(cache / GTRS_CKPT_FILE)
    for p in cands:
        if p.is_file() and p.stat().st_size == GTRS_CKPT_BYTES:
            sha = sha256_file(p)
            if sha != GTRS_CKPT_SHA256:
                raise RuntimeError(f"{p}: sha256 {sha} != {GTRS_CKPT_SHA256}")
            return p
    dst = cache / GTRS_CKPT_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".ckpt.tmp")
    log("downloading gtrs_dense_vov.ckpt from Zzxxxxxxxx/gtrs @ ee629749")
    subprocess.check_call(["curl", "-sfL", "--retry", "3", "-o", str(tmp), GTRS_CKPT_URL])
    if tmp.stat().st_size != GTRS_CKPT_BYTES:
        raise RuntimeError(f"gtrs_dense_vov.ckpt size {tmp.stat().st_size} != {GTRS_CKPT_BYTES}")
    sha = sha256_file(tmp)
    if sha != GTRS_CKPT_SHA256:
        raise RuntimeError(f"gtrs_dense_vov.ckpt sha256 {sha} != {GTRS_CKPT_SHA256}")
    os.replace(tmp, dst)
    return dst


def _install_gtrs_features_module(repo: Path) -> types.ModuleType:
    """Load only BoundingBox2DIndex from transfuser_features.py (mirrors adapters/ltf.py:install_features_module)."""
    features_file = Path("navsim") / "agents" / "transfuser" / "transfuser_features.py"
    path = repo / features_file
    tree = ast.parse(path.read_text(), filename=str(path))
    keep = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == "BoundingBox2DIndex"]
    if len(keep) != 1:
        raise RuntimeError(f"{path}: BoundingBox2DIndex not found")
    name = ".".join(features_file.with_suffix("").parts)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    from enum import IntEnum

    mod.__dict__["IntEnum"] = IntEnum
    code = navsim_path._strip_class_properties(ast.unparse(ast.Module(body=keep, type_ignores=[])), mod.__file__)
    exec(code, mod.__dict__)  # noqa: S102
    idx = mod.BoundingBox2DIndex
    for attr in ("X", "Y", "HEADING", "LENGTH", "WIDTH"):
        setattr(idx, attr, int(getattr(idx, "_" + attr)))
    idx.POINT = slice(idx._X, idx._Y + 1)
    idx.STATE_SE2 = slice(idx._X, idx._HEADING + 1)
    sys.modules[name] = mod
    return mod


@contextlib.contextmanager
def _no_dd3d_init():
    from navsim.agents.backbones import vov

    real = vov.VoVNet.init_weights
    vov.VoVNet.init_weights = lambda self: None
    try:
        yield
    finally:
        vov.VoVNet.init_weights = real


def load_gtrs_dense_teacher(cache: Path, device: str) -> tuple[nn.Module, dict]:
    """Load official gtrs_dense (HydraModel V2-99-eSE + 16384 vocab) strictly, matching adapters/gtrs_dense.py."""
    deps = _ensure_gtrs_deps(cache)
    repo = _ensure_gtrs_repo(cache / "gtrs-hydra")
    ckpt = _ensure_gtrs_ckpt(cache / "weights")
    vocab_path = repo / GTRS_VOCAB_FILE
    vocab_sha = sha256_file(vocab_path)
    if vocab_sha != GTRS_VOCAB_SHA256:
        raise RuntimeError(f"{vocab_path}: sha256 {vocab_sha} != {GTRS_VOCAB_SHA256}")
    navsim_path.use_navsim(repo)
    navsim_path.stub_nuplan_for_pad()
    _install_gtrs_features_module(repo)
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.agents.gtrs_dense.hydra_config import HydraConfig
    from navsim.agents.gtrs_dense.hydra_model import HydraModel

    config = HydraConfig(
        vocab_path=str(vocab_path), vocab_size=16384, lidar_seq_len=4, sigma=0.5,
        trajectory_imi_weight=1.0, progress_weight=2.0, vocab_dropout=False, normalize_vocab_pos=True,
        camera_width=2048, camera_height=512, img_vert_anchors=16, img_horz_anchors=64,
        backbone_type="vov", vov_ckpt="", lr_mult_backbone=1.0,
        trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.1),
    )
    with _no_dd3d_init():
        model = HydraModel(config)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    state = {k[len(GTRS_CKPT_PREFIX):]: v for k, v in raw.items() if k.startswith(GTRS_CKPT_PREFIX)}
    own = model.state_dict()
    state["_trajectory_head.vocab"] = own["_trajectory_head.vocab"]
    expected = GTRS_WEIGHTS_EXPECTED + 1
    missing = [k for k in own if k not in state]
    unexpected = [k for k in raw if not k.startswith(GTRS_CKPT_PREFIX)] + [k for k in state if k not in own]
    wrong = [k for k in state if k in own and tuple(own[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong or len(state) != expected:
        raise RuntimeError(f"gtrs_dense ckpt mismatch: {len(state)}/{expected}, missing {missing[:4]}, unexpected {unexpected[:4]}, wrong {wrong[:4]}")
    if tuple(model._trajectory_head.vocab.shape) != GTRS_VOCAB_SHAPE:
        raise RuntimeError(f"unexpected vocab shape {tuple(model._trajectory_head.vocab.shape)}")
    model.load_state_dict(state, strict=True)
    if device == "cuda":
        torch.backends.cuda.enable_flash_sdp(False)
    model.float().eval().to(device)
    info = {
        "teacher": "gtrs_dense", "repo_sha": GTRS_REPO_SHA, "vocab_sha256": vocab_sha,
        "ckpt_file": GTRS_CKPT_FILE, "ckpt_bytes": GTRS_CKPT_BYTES, "ckpt_sha256": GTRS_CKPT_SHA256,
        "weights_matched": f"{len(state)}/{len(own)}", "device": f"{device} fp32", **deps,
    }
    return model, info


def prepare_shard_v612(i: int, samples_by_log: dict, store: dict, raw_store: dict) -> dict:
    """Download shard i, save quarter-scale (810, 480, 3) PNGs for student training (as T5.prepare_shard) AND keep the
    3 raw JPGs per chosen frame in RAW_FRAMES for the gtrs_dense 2x (960x540) teacher pre-pass."""
    import cv2

    blobs = TMP / f"blobs_{i}"
    shutil.rmtree(blobs, ignore_errors=True)
    blobs.mkdir(parents=True)
    arc = TMP / f"shard_{i}.tgz"
    subprocess.run(f"curl -sfL --retry 3 -o {arc} {T5.SHARD_URL.format(i=i)}", shell=True, check=True)
    arc_bytes = arc.stat().st_size
    subprocess.run(f"tar -xzf {arc} -C {blobs} --wildcards '*CAM_F0*' '*CAM_L0*' '*CAM_R0*'", shell=True, check=True)
    arc.unlink()
    idx = {(p.parts[-3], p.parts[-2], p.name): str(p) for p in blobs.rglob("*.jpg")}
    chosen = set(T5.SHARD_LOGS[i])
    n, png_bytes, raw_bytes, missing = 0, 0, 0, 0
    for lg in sorted(chosen):
        for s in samples_by_log[lg]:
            if not all(s["keys"][c] in idx for c in B1.CAMS):
                missing += 1
                continue
            src_paths = {c: idx[s["keys"][c]] for c in B1.CAMS}
            st = T5.stack_views(src_paths)
            out = T5.FRAMES / lg / f"{s['token']}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), st[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            store[s["token"]] = str(out)
            png_bytes += out.stat().st_size
            raw_dir = RAW_FRAMES / lg
            raw_dir.mkdir(parents=True, exist_ok=True)
            rpaths = {}
            for c in B1.CAMS:
                dst = raw_dir / f"{s['token']}_{c}.jpg"
                os.replace(src_paths[c], dst)
                raw_bytes += dst.stat().st_size
                rpaths[c] = str(dst)
            raw_store[s["token"]] = rpaths
            n += 1
    shutil.rmtree(blobs, ignore_errors=True)
    return {"shard": i, "archive_bytes": arc_bytes, "images_extracted": len(idx), "frames_saved": n,
            "frames_missing_images": missing, "png_bytes": png_bytes, "raw_jpg_bytes": raw_bytes,
            "free_tmp_gib": round(T5.free_gib(TMP), 2)}


def fake_shard_v612(i: int, samples_by_log: dict, store: dict, raw_store: dict) -> dict:
    """Synthetic shard for V6_FAKE=1 tests: writes quarter-scale PNG + 1920x1080 JPGs so IMREAD_REDUCED_COLOR_2 runs."""
    import cv2

    info = T5.fake_shard(i, samples_by_log, store)
    for lg in sorted(set(T5.SHARD_LOGS[i])):
        for s in samples_by_log.get(lg, []):
            tok = s["token"]
            if tok not in store or tok in raw_store:
                continue
            raw_dir = RAW_FRAMES / lg
            raw_dir.mkdir(parents=True, exist_ok=True)
            rpaths = {}
            st = T5.frame_png(tok, store)
            for k, c in enumerate(B1.CAMS):
                q = st[k * 270:(k + 1) * 270]
                full = cv2.resize(q[:, :, ::-1], (1920, 1080), interpolation=cv2.INTER_LINEAR)
                dst = raw_dir / f"{tok}_{c}.jpg"
                cv2.imwrite(str(dst), full, [cv2.IMWRITE_JPEG_QUALITY, 85])
                rpaths[c] = str(dst)
            raw_store[tok] = rpaths
    return info


def run_teacher_prepass(d: dict, table, raw_store: dict, device: str, teacher_model: nn.Module | None = None,
                        bs: int = TEACHER_BS) -> tuple[torch.Tensor, dict]:
    """Run public gtrs_dense in fp32 torch.no_grad() on every clean + dyaw row in the view table (train and held).
    Takes out['trajectory'][:, 4::5] (N, 8, 3) at 0.5 s intervals, then frees teacher from GPU."""
    n = len(d["frame"])
    assert int((d["dlat"] != 0).sum()) == 0, "v6.12: pure-dlat rows must be dropped before teacher pre-pass"
    cache_path = WORK / TEACHER_CACHE_NAME
    if cache_path.is_file():
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        yt = blob["y_teacher"]
        if tuple(yt.shape) == (n, 8, 3) and torch.equal(blob["frame"], d["frame"]) and torch.equal(blob["dyaw"], d["dyaw"]):
            log(f"B2 v6.12 teacher pre-pass: loaded cached {cache_path} ({n} rows)")
            return yt.float(), {**blob.get("meta", {}), "from_cache": True}
    t0 = time.time()
    owned = teacher_model is None
    if owned:
        teacher_model, tinfo = load_gtrs_dense_teacher(TMP / "gtrs_teacher", device)
    else:
        tinfo = {"teacher": "injected", "device": f"{device} fp32"}
    teacher_model.eval()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    y_teacher = torch.empty((n, 8, 3), dtype=torch.float32)

    def _make_stitch(row_idx: int) -> np.ndarray:
        fid = int(d["frame"][row_idx])
        tok = table.rows[fid]["token"]
        return gtrs_stitch_from_files(raw_store[tok], float(d["dyaw"][row_idx]))

    with ThreadPoolExecutor(max_workers=TEACHER_WORKERS) as pool, torch.no_grad():
        for k in range(0, n, bs):
            batch_ids = list(range(k, min(k + bs, n)))
            stitches = list(pool.map(_make_stitch, batch_ids))
            cam = gtrs_camera_batch(stitches).to(device)
            u_raw = d["u"][batch_ids].float()
            status = B2.mask_status_accel(u_raw, True).to(device)  # ax = ay = 0, un-jittered
            out = teacher_model({"camera_feature": [cam], "status_feature": [status]})
            traj = out["trajectory"][:, 4::5].detach().float().cpu()
            if traj.shape != (len(batch_ids), 8, 3):
                raise RuntimeError(f"gtrs_dense trajectory shape {tuple(traj.shape)} != ({len(batch_ids)}, 8, 3)")
            y_teacher[k:k + len(batch_ids)] = traj
            if ((k // bs) % 100 == 0) or (k + bs >= n):
                log(f"teacher pre-pass: {min(k + bs, n)}/{n} rows ({(time.time() - t0) / 60:.2f} min)")
    peak_vram = (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else 0.0
    if owned:
        del teacher_model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    meta = {**tinfo, "rows": int(n), "bs": int(bs), "minutes": (time.time() - t0) / 60,
            "peak_vram_gib": round(peak_vram, 3), "from_cache": False}
    atomic_save({"y_teacher": y_teacher, "frame": d["frame"].cpu(), "dyaw": d["dyaw"].cpu(), "meta": meta}, cache_path)
    log(f"B2 v6.12 teacher pre-pass done: {n} rows in {meta['minutes']:.2f} min, peak VRAM {meta['peak_vram_gib']:.3f} GiB; teacher freed")
    return y_teacher, meta


def teacher_label_check(d: dict, y_teacher: torch.Tensor | None = None) -> dict:
    """r18 pre-training label_check & fail-fast guard on y_teacher (clean train rows + held dyaw rows).
    Aborts before epoch 1 if any y_teacher is non-finite, teacher_dyaw_sign_1s < 0.70, or teacher_dyaw_recovery_1s < 0.10."""
    yt = d["y_teacher"] if y_teacher is None else y_teacher
    assert int((d["dlat"] != 0).sum()) == 0, "v6.12: no dlat rows"
    all_finite = bool(torch.isfinite(yt).all())
    clean_tr = torch.nonzero((d["split"] == 0) & (d["cond"] == 0)).flatten()
    res: dict = {
        "rows_total": int(len(yt)),
        "clean_train_rows": int(len(clean_tr)),
        "dlat_rows": int((d["dlat"] != 0).sum()),
        "all_finite": all_finite,
    }
    if len(clean_tr):
        yt_c = yt[clean_tr].float()
        ygt_c = d["y"][clean_tr].float()
        u_c = d["u"][clean_tr].float()
        res["teacher_vs_gt_l1_xy"] = float((yt_c[..., :2] - ygt_c[..., :2]).abs().mean())
        res["teacher_vs_gt_l1_h_deg"] = float(torch.rad2deg((yt_c[..., 2] - ygt_c[..., 2]).abs()).mean())
        st_m = u_c[:, 1] == 1
        ri_m = u_c[:, 2] == 1
        res["teacher_kink_STRAIGHT"] = kink_summary(yt_c[st_m], min_frames=1).get("median_abs_k1_over_kap4") if st_m.any() else None
        res["teacher_kink_RIGHT"] = kink_summary(yt_c[ri_m], min_frames=1).get("median_abs_k1_over_kap4") if ri_m.any() else None
        kg = curvature_gain(yt_c, ygt_c, vx=u_c[:, 4])
        res["teacher_kap4_gain_vs_gt"] = kg.get("median_abs_kap4_pred_over_gt")
        res["teacher_kap4_gain_detail"] = kg
    held = d["split"] == 1
    dy_rows = torch.nonzero(held & (d["dyaw"] != 0)).flatten()
    clean_of = {int(d["frame"][r]): int(r) for r in torch.nonzero(held & (d["cond"] == 0)).flatten().tolist()}
    pert, base = [], []
    for r in dy_rows.tolist():
        c = clean_of.get(int(d["frame"][r]))
        if c is not None:
            pert.append(int(r))
            base.append(int(c))
    res["held_dyaw_rows"] = int(len(pert))
    if pert:
        ip = torch.tensor(pert, dtype=torch.long)
        ib = torch.tensor(base, dtype=torch.long)
        deg = torch.rad2deg(d["dyaw"][ip].float())
        rec_1s = -(torch.rad2deg(yt[ip, 1, 2].float() - yt[ib, 1, 2].float()) / deg)
        rec_4s = -(torch.rad2deg(yt[ip, 7, 2].float() - yt[ib, 7, 2].float()) / deg)
        dy4 = -((yt[ip, 7, 1].float() - yt[ib, 7, 1].float()) / deg)
        res["teacher_dyaw_sign_1s"] = float((rec_1s > 0).float().mean())
        res["teacher_dyaw_recovery_1s"] = float(rec_1s.median())
        res["teacher_dyaw_recovery_1s_mean"] = float(rec_1s.mean())
        res["teacher_dyaw_recovery_4s"] = float(rec_4s.median())
        res["teacher_dyaw_dy4_per_deg"] = float(dy4.median())
    else:
        res["teacher_dyaw_sign_1s"] = None
        res["teacher_dyaw_recovery_1s"] = None
        res["teacher_dyaw_recovery_4s"] = None
        res["teacher_dyaw_dy4_per_deg"] = None
    reasons = []
    if not all_finite:
        reasons.append("non_finite_y_teacher")
    if res["teacher_dyaw_sign_1s"] is None or res["teacher_dyaw_sign_1s"] < TEACHER_SIGN_MIN:
        reasons.append(f"teacher_dyaw_sign_1s {res['teacher_dyaw_sign_1s']} < {TEACHER_SIGN_MIN}")
    if res["teacher_dyaw_recovery_1s"] is None or res["teacher_dyaw_recovery_1s"] < TEACHER_REC1S_MIN:
        reasons.append(f"teacher_dyaw_recovery_1s {res['teacher_dyaw_recovery_1s']} < {TEACHER_REC1S_MIN}")
    res["thresholds"] = {"teacher_dyaw_sign_1s_min": TEACHER_SIGN_MIN, "teacher_dyaw_recovery_1s_min": TEACHER_REC1S_MIN}
    res["abort_reasons"] = reasons
    res["passed"] = len(reasons) == 0
    return res


# ------------------------------------------------------------------------------------------------------ view table (v6.3)
class ViewTable:
    """v6.3: the rows of the v6 feature cache (same frames, same view sampling) WITHOUT tokens, because the trunk trains.
    Only the row metadata is kept; images are rendered from the stored PNGs on demand (render_rows)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.n = 0
        self.meta: dict[str, list] = {k: [] for k in ("u", "y", "frame", "split", "dyaw", "dlat", "cond", "moving", "near")}

    def add(self, r, split, dyaw, dlat, cond):
        if self.n >= self.capacity:
            raise RuntimeError(f"view table capacity {self.capacity} exceeded")
        self.n += 1
        for k, v in (("u", r["u"]), ("y", r["y"]), ("frame", r["fid"]), ("split", split), ("dyaw", dyaw), ("dlat", dlat),
                     ("cond", cond), ("moving", T5.is_moving(r)), ("near", r["near_straight"])):
            self.meta[k].append(v)

    def __len__(self):
        return self.n

    def tensors(self) -> dict:
        M, n = self.meta, self.n
        d = {"u": torch.from_numpy(np.stack(M["u"])).float(), "y": torch.from_numpy(np.stack(M["y"])).float()}
        for k in ("frame", "split", "cond", "moving", "near"):
            d[k] = torch.tensor([int(v) for v in M[k]])
        for k in ("dyaw", "dlat"):
            d[k] = torch.tensor([float(v) for v in M[k]])
        return d


def frame_views(r: dict, rng) -> list[tuple[float, float, int]]:
    """(dyaw, dlat, cond) views of a frame: original + perturbations (train: N_PERT random from the v5 set; held near-straight: all
    8; other held: none)."""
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
    """Same job order and the same rng draws as the v6.2 cache_frames, so the rows (frame, dyaw, dlat, cond) are identical."""
    for r in rows:
        for dy, dl, c in frame_views(r, rng):
            table.add(r, int(r["held"]), dy, dl, c)


def render_rows(loader, d: dict, rows) -> list[np.ndarray]:
    """Zoomed (Z 1.30) float32 [0, 255] stitches of cached rows, rendered from the stored PNGs exactly as the v6 cache did."""
    rows = [int(r) for r in rows]
    if not rows:
        return []
    views = loader.batch([int(d["frame"][r]) for r in rows],
                         [[(float(d["dyaw"][r]), float(d["dlat"][r]))] for r in rows])
    return [v[0] if v[0].dtype != np.uint8 else v[0].astype(np.float32) for v in views]


def frame_aug(fid: int, epoch: int, seed: int = 0) -> dict:
    """B2 v5 appearance randomization draw for (seed, epoch, fid): B2.sample_aug(np.random.default_rng([seed, epoch, fid])), the
    same generator as T5.frame_augs. One A per frame and epoch, shared by its clean view, its perturbations and both mirrors."""
    return B2.sample_aug(np.random.default_rng([seed, int(epoch), int(fid)]))


def trunk_inputs(stitches: list[np.ndarray], augs: list[dict] | None, device: str):
    """Stitches -> trunk inputs of S and of F S. With augs (training) T5.augment_views applies each frame's A to its views; the
    flipped branch is flip(A(S)) after resize + normalisation, which equals A applied in mirrored coordinates (v5)."""
    x01 = T5.to_tensor01(stitches).to(device)
    if augs is None:
        xa = MT.stitch_to_trunk_input(x01)
        return xa, torch.flip(xa, dims=[-1])
    xs, xf = T5.augment_views([x01], augs)
    return xs[0], xf[0]


def row_tokens(model, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0, grad: bool = False):
    """Tokens (a, b) of cached rows from the CURRENT trunk. epoch given -> training appearance randomization of that epoch."""
    rows = [int(r) for r in (rows.tolist() if torch.is_tensor(rows) else rows)]
    st = render_rows(loader, d, rows)
    augs = [frame_aug(int(d["frame"][r]), epoch, seed) for r in rows] if epoch is not None else None
    xa, xb = trunk_inputs(st, augs, device)
    grad = False  # v6.6: the trunk is frozen for the whole run; tokens never carry trunk gradients
    with torch.set_grad_enabled(grad), amp_ctx(device):
        a = model.trunk(xa)
        b = model.trunk(xb)
    return a.detach(), b.detach()


# ------------------------------------------------------------------------------------------------------ training rows
def gather_to(t, ids, device, chunk: int = 1024):
    out = torch.empty((len(ids), *t.shape[1:]), dtype=t.dtype, device=device)
    for k in range(0, len(ids), chunk):
        out[k:k + chunk] = t[ids[k:k + chunk]].to(device)
    return out


def partner_of(d: dict, ids: torch.Tensor) -> torch.Tensor:
    """For each training row: the training-row index of the clean (original) row of the same frame if the row is perturbed and
    that clean row exists, else itself (B2 v5 pairs each perturbation with the clean view of its frame)."""
    clean = {}
    for n, r in enumerate(ids.tolist()):
        if int(d["cond"][r]) == 0:
            clean[int(d["frame"][r])] = n
    out = []
    for n, r in enumerate(ids.tolist()):
        c = clean.get(int(d["frame"][r]))
        out.append(c if (int(d["cond"][r]) == 1 and c is not None) else n)
    return torch.tensor(out, dtype=torch.long)


# ------------------------------------------------------------------------------------------------------ vx jitter (3.1)
def vx_draw_v6(fid: int, epoch: int, seed: int = 0) -> tuple[str, float]:
    """v6 vx draw for (seed, epoch, fid): ('zero', 0) p 0.05 | ('jitter', U(-2.5, +1.5)) p 0.35 | ('keep', 0) p 0.60.
    Same generator / stream as B2 v5 (np.random.default_rng([seed, 7000 + epoch, fid])); only the zero-speed probability differs."""
    rng = np.random.default_rng([seed, 7000 + int(epoch), int(fid)])
    q = float(rng.random())
    if q < VX_ZERO_P:
        return "zero", 0.0
    if q < VX_ZERO_P + VX_JITTER_P:
        return "jitter", float(rng.uniform(VX_JITTER_LO, VX_JITTER_HI))
    return "keep", 0.0


def vx_jitter_v6(u: torch.Tensor, fids, epoch: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    """One draw per frame, shared by the clean view, its perturbations and the mirrored branch (mirror_status keeps vx).
    Returns a new status tensor; labels untouched."""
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


# ------------------------------------------------------------------------------------------------------ losses (3.2, 3.3)
def full_horizon_consistency_loss(plans: dict, m_y: float = CONSIST_MARGIN_Y, m_psi: float = CONSIST_MARGIN_PSI):
    """plans: {0: L, 1: S, 2: R} plans (N, 8, 3) of the clean view under each command. Returns (L_cons6, L_y, L_psi).
        L_y   = mean_t 0.5 [relu(|y_t(L) - y_t(S)| - m_y t/8) + relu(|y_t(R) - y_t(S)| - m_y t/8)]
        L_psi = mean_t 0.5 [relu(|psi_t(L) - psi_t(S)| - m_psi t/8) + relu(|psi_t(R) - psi_t(S)| - m_psi t/8)]
        L_cons6 = 0.5 (L_y + L_psi).   Mirror (swap L / R, negate y and psi) maps the loss to itself."""
    T = plans[1].shape[1]
    scale = torch.arange(1, T + 1, dtype=torch.float32, device=plans[1].device) / T
    ly = 0.5 * (torch.relu((plans[0][..., 1] - plans[1][..., 1]).abs() - m_y * scale)
                + torch.relu((plans[2][..., 1] - plans[1][..., 1]).abs() - m_y * scale))
    dl_ = plans[0][..., 2] - plans[1][..., 2]
    dr_ = plans[2][..., 2] - plans[1][..., 2]
    dl_, dr_ = torch.atan2(torch.sin(dl_), torch.cos(dl_)).abs(), torch.atan2(torch.sin(dr_), torch.cos(dr_)).abs()
    lp = 0.5 * (torch.relu(dl_ - m_psi * scale) + torch.relu(dr_ - m_psi * scale))
    L_y, L_psi = ly.mean(), lp.mean()
    return 0.5 * (L_y + L_psi), L_y, L_psi


def consistency_straight_loss_y8(plans: dict, margin: float = CONSIST_MARGIN_Y) -> torch.Tensor:
    """v6.2: B2 v5 endpoint consistency on the clean logged-STRAIGHT rows of the micro-batch (selection done by the caller):
    0.5 * (mean relu(|y_8(L) - y_8(S)| - margin) + mean relu(|y_8(R) - y_8(S)| - margin)), y_8 = pose index 7 (+4 s).
    plans: {0: L, 1: S, 2: R} plans (N, 8, 3). Mirror (swap L / R, negate y) maps the loss to itself."""
    yl, ys, yr = plans[0][:, 7, 1], plans[1][:, 7, 1], plans[2][:, 7, 1]
    return 0.5 * (torch.relu((yl - ys).abs() - margin).mean() + torch.relu((yr - ys).abs() - margin).mean())


def pairwise_gain_rows(p_pert: torch.Tensor, p_orig: torch.Tensor, y_pert: torch.Tensor, y_orig: torch.Tensor,
                       idx: int = 1) -> torch.Tensor:
    """Per-row HM.pairwise_gain_loss terms (the mean of these rows is HM.pairwise_gain_loss)."""
    dp, dy = p_pert[:, idx] - p_orig[:, idx], y_pert[:, idx] - y_orig[:, idx]
    return (dp[:, 1] - dy[:, 1]).abs() + 0.5 * (dp[:, 2] - dy[:, 2]).abs()


def weighted_pair_loss(rows: torch.Tensor, dlat: torch.Tensor) -> torch.Tensor:
    """v6.2: sum_i w_i l_i / n over the pair rows, w_i = W_PAIR_DLAT for dlat rows (dlat != 0), W_PAIR_DYAW otherwise."""
    w = torch.where(dlat != 0, torch.full_like(rows, W_PAIR_DLAT), torch.full_like(rows, W_PAIR_DYAW))
    return (w * rows).sum() / len(rows)


def smoothness_loss(plan: torch.Tensor, sigma: float = SIGMA_J) -> torch.Tensor:
    """L_smooth = mean_{t=2..8} ((dpsi_t - dpsi_{t-1}) / sigma)^2 on the mirror-tied plan headings (odd under mirror)."""
    d = dpsi_of(plan)
    return ((d[:, 1:] - d[:, :-1]) / sigma).pow(2).mean()


def amp_ctx(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda"))


def fwd(model, a, b, u, device):
    with amp_ctx(device):
        return model.combine(a, b, u)


# ------------------------------------------------------------------------------------------------------ kink metrics
def kink_metrics(p: torch.Tensor) -> dict:
    """Per plan (N, 8, 3): ds_t = ||p_t - p_{t-1}|| (p_0 = 0), dpsi_t = wrap(psi_t - psi_{t-1}) (psi_0 = 0),
    k1 = deg(dpsi_1) / ds_1, kap4 = deg(psi_8) / sum ds_t, kink = |k1 / kap4|, share = |dpsi_1| / sum_t |dpsi_t|."""
    ds = B2.plan_step_lengths(p)
    d = dpsi_of(p)
    arc = ds.sum(1)
    k1 = torch.rad2deg(d[:, 0]) / ds[:, 0].clamp(min=1e-6)
    kap4 = torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)
    kink = (k1 / torch.where(kap4.abs() < 1e-12, torch.full_like(kap4, float("nan")), kap4)).abs()
    share = d[:, 0].abs() / d.abs().sum(1).clamp(min=1e-12)
    return {"ds": ds, "dpsi": d, "k1": k1, "kap4": kap4, "kink": kink, "share": share, "arc": arc}


def kink_summary(p: torch.Tensor, min_frames: int = 5) -> dict:
    m = kink_metrics(p)
    use = m["kap4"].abs() >= KINK_KAPPA_MIN
    n = int(use.sum())
    out = {"frames": int(len(p)), "usable_frames": n, "kappa_min_deg_per_m": KINK_KAPPA_MIN}
    if n:
        out["median_abs_k1_over_kap4"] = float(m["kink"][use].median())
        out["median_dpsi1_share"] = float(m["share"][use].median())
        out["per_frame_kink"] = [round(float(v), 4) for v in m["kink"].tolist()]
    out["report_only"] = n < min_frames
    out["pass"] = (out.get("median_abs_k1_over_kap4", float("inf")) <= KINK_STAGE1_MAX) if n >= min_frames else None
    return out


def stage2_kink_guard(plans_by_cmd: dict) -> dict:
    """Stage 2 Kink Guard (spec 6) from plans at lat 0, head 0, v = 4, keyed by command 'RIGHT' / 'STRAIGHT' (each (n, 8, 3),
    one plan per station). RIGHT: median kink over the stations <= 1.8; STRAIGHT: median over stations with |kap4| >= 0.05 <= 1.8;
    KILL if the RIGHT median > 4.0. Pure function; probe_grid is not modified."""
    out = {}
    for cmd in ("RIGHT", "STRAIGHT"):
        p = plans_by_cmd.get(cmd)
        if p is None or len(p) == 0:
            out[cmd] = {"stations": 0, "median": None}
            continue
        m = kink_metrics(torch.as_tensor(p).float())
        use = torch.ones(len(p), dtype=torch.bool) if cmd == "RIGHT" else (m["kap4"].abs() >= KINK_KAPPA_MIN)
        if cmd == "RIGHT":
            use = use & torch.isfinite(m["kink"])
        vals = m["kink"][use]
        out[cmd] = {"stations": int(len(p)), "usable": int(use.sum()),
                    "median": float(vals.median()) if len(vals) else None,
                    "per_station_kink": [round(float(v), 4) for v in m["kink"].tolist()],
                    "per_station_kap4": [round(float(v), 4) for v in m["kap4"].tolist()],
                    "median_dpsi1_share": float(m["share"][use].median()) if len(vals) else None}
    r, s = out["RIGHT"]["median"], out["STRAIGHT"]["median"]
    out["right_pass"] = r is not None and r <= 1.8
    out["straight_pass"] = s is not None and s <= 1.8
    out["kill_right_gt_4"] = r is not None and r > 4.0
    out["pass"] = bool(out["right_pass"] and out["straight_pass"])
    return out


def kink_from_probe_step1(plan_h1_ego_deg, plan_x1_m, plan_y1_m, kap4_deg_per_m) -> float:
    """Fallback for probe outputs without raw plans: k1 = plan_h1_ego_deg / hypot(plan_x1_m, plan_y1_m)."""
    k1 = float(plan_h1_ego_deg) / max(1e-9, math.hypot(float(plan_x1_m), float(plan_y1_m)))
    return abs(k1 / float(kap4_deg_per_m))


# ------------------------------------------------------------------------------------------------------ training
def kap4_deg_per_m(p: torch.Tensor) -> torch.Tensor:
    """v6.4: signed kap4 in deg/m of plans / labels (N, 8, 3) = rad2deg(psi_8) / sum_t ds_t. The heading channel psi is stored in
    RADIANS for both the model output (unicycle_integrate cumsums dpsi in rad) and the OpenScene labels (wrap of yaw differences),
    so the SAME rad -> deg conversion is applied to kap4_pred and kap4_gt. Mirror: psi -> -psi, arc unchanged -> kap4 -> -kap4."""
    arc = B2.plan_step_lengths(p).sum(1)
    return torch.rad2deg(p[:, 7, 2].float()) / arc.clamp(min=1e-6)


def curvature_match_loss(p: torch.Tensor, y: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """v6.4 L_curv = mean_{clean rows} |kap4_pred - kap4_gt|, both in deg/m. Mirror-exact:
    |(-kap4_pred) - (-kap4_gt)| == |kap4_pred - kap4_gt|. clean: bool (N,) mask of the unperturbed (cond 0) rows of the batch."""
    if not bool(clean.any()):
        return p.sum() * 0.0
    kp, kg = kap4_deg_per_m(p[clean]), kap4_deg_per_m(y[clean].float())
    return (kp - kg).abs().mean()


@torch.no_grad()
def curvature_gain(p: torch.Tensor, y: torch.Tensor, thr: float = KAPPA_GAIN_MIN, vx: torch.Tensor | None = None,
                   min_arc: float = GAIN_MIN_ARC_M, min_vx: float = GAIN_MIN_VX) -> dict:
    """v7 held-out curvature gain median(|kap4_pred| / |kap4_gt|), both kap4 from kap4_deg_per_m (deg/m), over MOVING rows only:
    arc_gt >= min_arc (6.0 m) AND vx >= min_vx (1.5 m/s, when vx is given) AND |kap4_gt| >= thr (0.10 deg/m). Stopped frames
    (arc_gt ~ 0) are excluded. Unit cross-check as v6.4: median |psi_8| in rad and deg, kap4 without rad2deg (rad/m); the deg/m
    medians must equal 180/pi x the rad/m value (expected 57.29578)."""
    kp, kg = kap4_deg_per_m(p), kap4_deg_per_m(y)
    arc_gt = B2.plan_step_lengths(y).sum(1)
    moving = (arc_gt >= min_arc) & torch.isfinite(arc_gt)
    if vx is not None:
        moving = moving & (vx.float().cpu() >= min_vx)
    use = moving & (kg.abs() >= thr) & torch.isfinite(kp) & torch.isfinite(kg)
    r = kp[use].abs() / kg[use].abs()
    out = {"median_abs_kap4_pred_over_gt": float(r.median()) if len(r) else None, "n": int(use.sum()),
           "rows": int(len(p)), "rows_moving": int(moving.sum()),
           "rows_excluded_not_moving": int((~moving).sum()),
           "rows_excluded_small_kap4_gt": int((moving & ~(kg.abs() >= thr)).sum()),
           "min_abs_kap4_gt_deg_per_m": thr, "min_arc_gt_m": min_arc, "min_vx_mps": min_vx if vx is not None else None,
           "filter": "arc_gt >= 6.0 m AND vx >= 1.5 m/s AND |kap4_gt| >= 0.10 deg/m",
           "units": "kap4_pred and kap4_gt in deg/m",
           "median_abs_kap4_pred_deg_per_m": float(kp[use].abs().median()) if len(r) else None,
           "median_abs_kap4_gt_deg_per_m": float(kg[use].abs().median()) if len(r) else None}
    if len(r):
        ap, ag = B2.plan_step_lengths(p).sum(1), arc_gt
        kp_rad = p[:, 7, 2].float() / ap.clamp(min=1e-6)
        kg_rad = y[:, 7, 2].float() / ag.clamp(min=1e-6)
        out.update({
            "median_abs_psi8_pred_rad": float(p[use, 7, 2].abs().median()),
            "median_abs_psi8_pred_deg": float(torch.rad2deg(p[use, 7, 2].float()).abs().median()),
            "median_abs_psi8_gt_rad": float(y[use, 7, 2].abs().median()),
            "median_abs_psi8_gt_deg": float(torch.rad2deg(y[use, 7, 2].float()).abs().median()),
            "median_abs_kap4_pred_rad_per_m": float(kp_rad[use].abs().median()),
            "median_abs_kap4_gt_rad_per_m": float(kg_rad[use].abs().median()),
            "deg_over_rad_check_pred": float(kp[use].abs().median() / kp_rad[use].abs().median().clamp(min=1e-12)),
            "deg_over_rad_check_gt": float(kg[use].abs().median() / kg_rad[use].abs().median().clamp(min=1e-12)),
            "min_arc_gt_m_used": float(arc_gt[use].min()),
            "median_abs_kap4_pred_over_gt_all_rows": float((kp.abs() / kg.abs().clamp(min=1e-12)).median()),
        })
        if vx is not None:
            out["min_vx_mps_used"] = float(vx.float().cpu()[use].min())
    return out


def log_curvature_gain(tag: str, kg: dict):
    """Held-out curvature gain log; kap4_pred and kap4_gt both printed in deg/m."""
    log(f"{tag} curvature gain: median(|kap4_pred| / |kap4_gt|) = {kg.get('median_abs_kap4_pred_over_gt')} over n = "
        f"{kg.get('n')} held-out clean rows with arc_gt >= {GAIN_MIN_ARC_M} m, vx >= {GAIN_MIN_VX} m/s and |kap4_gt| >= "
        f"{KAPPA_GAIN_MIN} deg/m (of {kg.get('rows')} rows, {kg.get('rows_moving')} moving); median |kap4_pred| = "
        f"{kg.get('median_abs_kap4_pred_deg_per_m')} deg/m, median |kap4_gt| = {kg.get('median_abs_kap4_gt_deg_per_m')} deg/m"
        + (f"; unit check median |psi8_pred| = {kg['median_abs_psi8_pred_rad']:.5f} rad = {kg['median_abs_psi8_pred_deg']:.4f} deg,"
           f" median |psi8_gt| = {kg['median_abs_psi8_gt_rad']:.5f} rad = {kg['median_abs_psi8_gt_deg']:.4f} deg,"
           f" deg/rad {kg['deg_over_rad_check_pred']:.4f} / {kg['deg_over_rad_check_gt']:.4f}"
           if kg.get("median_abs_psi8_pred_rad") is not None else ""))


@torch.no_grad()
def held_epoch_report(model, d, loader, device) -> dict:
    """Per-epoch log (spec 3.3): kink on held-out clean views, logged STRAIGHT and RIGHT, plus a road-following sign proxy
    (sign of plan psi_8 equals sign of logged psi_8 on frames with |logged psi_8| >= 2 deg)."""
    was = model.head.training
    was_t = model.trunk.training
    model.head.eval()
    model.trunk.eval()
    res = {}
    base = (d["split"] == 1) & (d["cond"] == 0)
    ks = []
    all_rows = torch.nonzero(base).flatten()
    tk_all = eval_tokens(model, d, all_rows, device)  # current trunk, no appearance aug; reused per command
    pos = {int(r): i for i, r in enumerate(all_rows.tolist())}
    gains_p, gains_y, gains_vx = [], [], []
    for nm, c in (("STRAIGHT", 1), ("RIGHT", 2)):
        rows = torch.nonzero(base & (d["u"][:, c] == 1)).flatten()
        if not len(rows):
            continue
        sel = torch.tensor([pos[int(r)] for r in rows.tolist()], dtype=torch.long)
        p = predict_cached(model, d, rows, device, tokens=(tk_all[0][sel], tk_all[1][sel]))
        gains_p.append(p)
        gains_y.append(d["y"][rows])
        gains_vx.append(d["u"][rows][:, 4])
        s = kink_summary(p, min_frames=1)
        res[f"kink_{nm}"] = s.get("median_abs_k1_over_kap4")
        if s.get("median_abs_k1_over_kap4") is not None:
            ks.append(s["median_abs_k1_over_kap4"])
        y = d["y"][rows]
        m = y[:, 7, 2].abs() >= math.radians(2.0)
        if m.any():
            res[f"road_sign_{nm}"] = float((torch.sign(p[m, 7, 2]) == torch.sign(y[m, 7, 2])).float().mean())
    res["kink_median_straight_right"] = float(np.median(ks)) if ks else None
    signs = [v for k, v in res.items() if k.startswith("road_sign_")]
    res["road_sign_mean"] = float(np.mean(signs)) if signs else None
    res["curvature_gain"] = curvature_gain(torch.cat(gains_p), torch.cat(gains_y), vx=torch.cat(gains_vx)) if gains_p else \
        {"median_abs_kap4_pred_over_gt": None, "n": 0}
    res.update(held_recovery_report(model, d, device))
    if was:
        model.head.train()
    model.trunk.eval()  # v6.6: trunk stays in eval mode
    return res



T_REC_DT = 0.5
W_PAIR_H = 4.0
PAIR_SCALE = 0.5


def _recovery_dpsi(psi: torch.Tensor) -> torch.Tensor:
    d = torch.diff(torch.cat([torch.zeros_like(psi[:, :1]), psi], 1), dim=1)
    return torch.atan2(torch.sin(d), torch.cos(d))


def recovery_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, dt: float = T_REC_DT,
                    t_rec: float = T_REC) -> torch.Tensor:
    """v6.11 recovery target (audit_v611/recovery_v611.py). dyaw rows: heading ramps by -dyaw over t_rec (smoothstep);
    xy = logged xy + the change that the midpoint unicycle produces for that heading change. Clean rows unchanged.
    Mirror exact. No dlat rows."""
    assert not bool((dlat != 0).any()), "v6.11: no dlat rows"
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
    """v6.11 full-horizon pair loss on the dyaw-minus-clean difference (audit_v611/recovery_v611.py)."""
    dp = p_pert - p_orig
    dy = y_pert - y_orig
    return PAIR_SCALE * ((dp[..., 1] - dy[..., 1]).abs().mean(1) + W_PAIR_H * (dp[..., 2] - dy[..., 2]).abs().mean(1))


def held_recovery_report(model, d, device) -> dict:
    """Held dyaw rows at the training zoom Z 1.30: mean recovery heading per degree of dyaw at 1 s and 4 s,
    -(heading_dyaw - heading_clean) / degrees(dyaw), relative to the clean partner of the same frame."""
    held = d["split"] == 1
    dy_rows = torch.nonzero(held & (d["dyaw"] != 0)).flatten()
    if not len(dy_rows):
        return {"held_recovery_heading_per_deg_1s": None, "held_recovery_heading_per_deg_4s": None, "held_recovery_n": 0}
    clean_of = {}
    for r in torch.nonzero(held & (d["cond"] == 0)).flatten().tolist():
        clean_of[int(d["frame"][r])] = int(r)
    pert, base = [], []
    for r in dy_rows.tolist():
        c = clean_of.get(int(d["frame"][r]))
        if c is None:
            continue
        pert.append(int(r))
        base.append(int(c))
    if not pert:
        return {"held_recovery_heading_per_deg_1s": None, "held_recovery_heading_per_deg_4s": None, "held_recovery_n": 0}
    ip = torch.tensor(pert, dtype=torch.long)
    ib = torch.tensor(base, dtype=torch.long)
    pp = predict_cached(model, d, ip, device)
    pb = predict_cached(model, d, ib, device)
    deg = torch.rad2deg(d["dyaw"][ip].float().cpu())
    h1 = torch.rad2deg(pp[:, 1, 2].float().cpu() - pb[:, 1, 2].float().cpu())
    h4 = torch.rad2deg(pp[:, 7, 2].float().cpu() - pb[:, 7, 2].float().cpu())
    return {"held_recovery_heading_per_deg_1s": float((-(h1 / deg)).mean()),
            "held_recovery_heading_per_deg_4s": float((-(h4 / deg)).mean()),
            "held_recovery_n": int(len(pert))}


def training_target(y: torch.Tensor, dyaw: torch.Tensor, dlat: torch.Tensor, mode: str | None = None) -> torch.Tensor:
    """v6.11 training labels: recovery_target. Clean rows keep the logged label bit-for-bit."""
    assert not bool((dlat != 0).any()), "v6.11: no dlat rows"
    return recovery_target(y, dyaw, dlat)


def train(model, d, loader, device, epochs: int = EPOCHS, seed: int = TRAIN_SEED, resume: dict | None = None,
          on_epoch_end=None, stop_after: int = 0):
    """v6.3 training on images: the v6.2 losses and row logic, with trunk tokens computed (with grad) from rendered,
    appearance-randomized views by the partially unfrozen trunk."""
    torch.manual_seed(seed)
    head = model.head
    ids = torch.nonzero(d["split"] == 0).flatten()
    n = len(ids)
    if "y_teacher" not in d:
        raise RuntimeError("v6.12: d['y_teacher'] missing before student training")
    y = d["y_teacher"][ids].float().to(device)  # v6.12: gtrs_dense teacher targets (clean + dyaw)
    u0 = d["u"][ids].to(device)
    frames = d["frame"][ids]
    cond = d["cond"][ids]
    consist_rows = ((cond == 0) & (u0[:, 1].cpu() == 1)).to(device)  # clean view of logged-STRAIGHT training frames
    pair = partner_of(d, ids)
    is_pair = (pair != torch.arange(n)).to(device)
    pair_d = pair.to(device)
    dlat_rows = d["dlat"][ids].to(device)
    clean_rows = (cond == 0).to(device)  # v7: L_curv rows (training rows are already moving-filtered)
    head_params = list(head.parameters())
    trunk_params: list = []
    # v6.6: no pure-dlat row in training or in L_pair
    assert int((d["dlat"] != 0).sum()) == 0, "v6.6: pure-dlat rows must be dropped before training"
    assert int((dlat_rows != 0).sum()) == 0
    row_counts = {"train_rows": int(n), "train_clean_rows": int((cond == 0).sum()),
                  "train_dyaw_rows": int(((d["dyaw"][ids] != 0) & (dlat_rows.cpu() == 0)).sum()),
                  "train_pure_dlat_rows": int((dlat_rows != 0).sum()),
                  "held_rows": int((d["split"] == 1).sum()),
                  "held_pure_dlat_rows": int(((d["split"] == 1) & (d["dlat"] != 0)).sum())}
    model.trunk.set_unfrozen(0)
    model.trunk.requires_grad_(False)
    model.trunk.eval()
    steps_per_epoch = max(1, math.ceil(n / (MICRO * ACCUM)))

    def stage_of(ep0: int) -> str:
        """Stage of the epoch with index ep0 (0-based): A while ep0 < STAGE_A_EPOCHS, else B."""
        return "A" if ep0 < STAGE_A_EPOCHS else "B"

    def make_stage(stage: str):
        """Build the optimiser + cosine schedule of a stage (fresh AdamW moments). Stage A: trunk frozen, head only.
        Stage B: blocks 8-11 + norm unfrozen, trunk + head groups."""
        nonlocal trunk_params
        stage = "A"  # v6.6: head-only for the whole run
        if stage == "A":
            model.trunk.set_unfrozen(0)
            model.trunk.requires_grad_(False)
            model.trunk.eval()
            trunk_params = []
            o = torch.optim.AdamW([{"params": head_params, "lr": LR_HEAD, "weight_decay": WD_HEAD}])
            opt_ids = {id(q) for g in o.param_groups for q in g["params"]}
            assert not (opt_ids & {id(q) for q in model.trunk.parameters()}), "v6.6: trunk parameter in the optimiser"
            assert opt_ids == {id(q) for q in head_params} and len(o.param_groups) == 1
            fr = frozen_report(model)
            assert fr["exact"], fr
            n_ep = STAGE_A_EPOCHS
        else:
            model.trunk.set_unfrozen(UNFREEZE_K)
            trunk_params = model.trunk.unfrozen_parameters()
            o = torch.optim.AdamW([{"params": trunk_params, "lr": LR_TRUNK, "weight_decay": WD_TRUNK},
                                   {"params": head_params, "lr": LR_HEAD_B, "weight_decay": WD_HEAD_B}])
            chk = unfrozen_report(model)
            assert chk["exact"], chk
            n_ep = EPOCHS - STAGE_A_EPOCHS
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, max(1, n_ep * steps_per_epoch))
        log(f"B2 v6.12 stage {stage}: trunk {'frozen 100 %' if stage == 'A' else 'blocks 8-11 + norm unfrozen'}, "
            f"{sum(p.numel() for p in model.trunk.parameters() if p.requires_grad)} trainable trunk params, "
            f"groups {[(g['lr'], g['weight_decay']) for g in o.param_groups]}, cosine over {n_ep} epochs x {steps_per_epoch} steps")
        return o, sc

    cur_stage = stage_of(0)
    opt, sched = make_stage(cur_stage)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    onehot = torch.eye(4, device=device)
    w_smooth = W_SMOOTH
    base_kink = base_sign = None
    hist = []
    vx_modes_total = {"zero": 0, "jitter": 0, "keep": 0}
    smooth_events = []
    aug_counts = {"identity": 0, "augmented": 0}
    start_ep = 0
    if resume is not None:  # v6.5 resume: continue after the checkpoint's completed epoch
        model.head.load_state_dict(resume["head_state_dict"], strict=True)
        model.trunk.load_state_dict(resume["trunk_state_dict"], strict=True)
        start_ep = int(resume["epoch"])
        nxt = stage_of(start_ep)
        cur_stage = nxt
        opt, sched = make_stage(cur_stage)  # sets requires_grad for the stage
        if not (resume.get("stage") == "A" and nxt == "B"):  # else: boundary -> Stage B starts fresh, as uninterrupted
            opt.load_state_dict(resume["optimizer"])
            sched.load_state_dict(resume["scheduler"])
        assert resume.get("stage") in ("A", "B"), resume.get("stage")
        scaler.load_state_dict(resume["scaler"])
        torch.set_rng_state(resume["torch_rng"].cpu())
        if device == "cuda" and resume.get("cuda_rng"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng"]])
        hist = list(resume["history"])
        w_smooth = float(resume["w_smooth"])
        base_kink, base_sign = resume["base_kink"], resume["base_sign"]
        vx_modes_total = dict(resume["vx_modes_total"])
        smooth_events = list(resume["smooth_events"])
        aug_counts = dict(resume["aug_counts"])
        log(f"B2 v6.12 RESUME: continuing after epoch {start_ep}/{epochs} in stage {cur_stage} "
            f"(history {len(hist)} epochs, w_smooth {w_smooth})")

    def tok(j_local, ep):
        rows = ids[j_local.cpu()]
        return row_tokens(model, loader, d, rows, device, epoch=ep, seed=seed, grad=False)

    stopped_after = None
    for ep in range(start_ep, epochs):
        check_budget(f"epoch {ep}")
        if stage_of(ep) != cur_stage:  # Stage A -> Stage B: unfreeze blocks 8-11 + norm, new AdamW, cosine restarted
            cur_stage = stage_of(ep)
            opt, sched = make_stage(cur_stage)
            log(f"B2 v6.12 entering stage B at epoch {ep + 1}")
        t_ep = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        head.train()
        model.trunk.eval()  # v6.6: frozen trunk always in eval mode (no dropout / stochastic depth)
        assert not model.trunk.training and not any(q.requires_grad for q in model.trunk.parameters())
        ep_pair_dlat_rows = 0
        ep_rows_seen = 0
        u_ep, modes = vx_jitter_v6(u0, frames.tolist(), ep + 1, seed)  # epoch numbering as B2 v5 (ep + 1)
        for kk in modes:
            vx_modes_total[kk] += modes[kk]
        for f in sorted(set(int(x) for x in frames.tolist())):
            aug_counts["identity" if frame_aug(f, ep + 1, seed).get("identity") else "augmented"] += 1
        perm = torch.randperm(n, device=device)
        tot = {k: 0.0 for k in ("loss", "imit", "pair", "aux", "consist", "smooth", "curv")}
        pair_split = {"dlat": [0.0, 0], "dyaw": [0.0, 0]}  # v6.5: [sum of per-row pair losses, rows] per perturbation type
        n_opt, micro_in_step = 0, 0
        opt.zero_grad(set_to_none=True)
        for k in range(0, n, MICRO):
            j = perm[k:k + MICRO]
            ep_rows_seen += len(j)
            ep_pair_dlat_rows += int((dlat_rows[j] != 0).sum())
            a, b = tok(j, ep + 1)
            p = fwd(model, a, b, u_ep[j], device)
            l_imit = B1.loss_fn(p, y[j])
            jp_mask = is_pair[j]
            jp = j[jp_mask]
            if len(jp):
                po = pair_d[jp]
                a_o, b_o = tok(po, ep + 1)  # same frame -> same A and same vx draw
                p_o = fwd(model, a_o, b_o, u_ep[po], device)
                pr_rows = pair_profile_rows(p[jp_mask], p_o, y[jp], y[po])  # v6.11: full-horizon recovery pair loss
                l_pair = weighted_pair_loss(pr_rows, dlat_rows[jp])
                dm = dlat_rows[jp] != 0
                assert not bool(dm.any()), "v6.6: a pure-dlat row entered L_pair"
                pair_split["dlat"][0] += float(pr_rows[dm].detach().sum())
                pair_split["dlat"][1] += int(dm.sum())
                pair_split["dyaw"][0] += float(pr_rows[~dm].detach().sum())
                pair_split["dyaw"][1] += int((~dm).sum())
            else:
                l_pair = torch.zeros((), device=device)
            l_aux = B2.kinematic_aux_loss(p, y[j])
            cmask = consist_rows[j]
            jcons = j[cmask]
            if len(jcons):
                a_c, b_c = a[cmask], b[cmask]  # clean rows: tokens already computed with this epoch's A
                pp = {}
                for c in (0, 1, 2):
                    uc = u_ep[jcons].clone()
                    uc[:, :4] = onehot[c]
                    pp[c] = fwd(model, a_c, b_c, uc, device)
                l_cons = consistency_straight_loss_y8(pp)
            else:
                l_cons = torch.zeros((), device=device)
            l_smooth = smoothness_loss(p)
            l_curv = curvature_match_loss(p, y[j], clean_rows[j])  # v6.4 / v7, deg/m, clean rows only
            loss = (l_imit + W_PAIR * l_pair + W_AUX * l_aux + W_CONSIST * l_cons + w_smooth * l_smooth
                    + W_CURV * l_curv)  # W_HINGE = 0
            scaler.scale(loss / ACCUM).backward()
            micro_in_step += 1
            if micro_in_step == ACCUM or (k + MICRO >= n):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_((trunk_params if cur_stage == "B" else []) + head_params, GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                n_opt += 1
                micro_in_step = 0
            for nm, v in (("loss", loss), ("imit", l_imit), ("pair", l_pair), ("aux", l_aux), ("consist", l_cons),
                          ("smooth", l_smooth), ("curv", l_curv)):
                tot[nm] += float(v.detach()) * len(j)
        rep = held_epoch_report(model, d, loader, device)
        if ep == 0:
            base_kink, base_sign = rep.get("kink_median_straight_right"), rep.get("road_sign_mean")
        elif (rep.get("kink_median_straight_right") is not None and rep["kink_median_straight_right"] < KINK_FLAT_MIN
              and rep.get("road_sign_mean") is not None and base_sign is not None and rep["road_sign_mean"] < base_sign):
            w_smooth = w_smooth / 2
            smooth_events.append({"epoch": ep + 1, "w_smooth_after": w_smooth, **rep})
            log(f"W_SMOOTH guard: kink {rep['kink_median_straight_right']:.3f} < {KINK_FLAT_MIN} and road sign fell -> "
                f"W_SMOOTH halved to {w_smooth}")
        h = {"epoch": ep + 1, "stage": cur_stage, **{f"train_{nm}": v / n for nm, v in tot.items()},
             "pair_loss_dlat": pair_split["dlat"][0] / pair_split["dlat"][1] if pair_split["dlat"][1] else None,
             "pair_loss_dyaw": pair_split["dyaw"][0] / pair_split["dyaw"][1] if pair_split["dyaw"][1] else None,
             "pair_rows_dlat": pair_split["dlat"][1], "pair_rows_dyaw": pair_split["dyaw"][1], "w_smooth": w_smooth,
             "row_counts": {**row_counts, "rows_seen_this_epoch": ep_rows_seen,
                            "pure_dlat_rows_seen_this_epoch": ep_pair_dlat_rows,
                            "pair_rows_pure_dlat_this_epoch": pair_split["dlat"][1]},
             "trunk_trainable_tensors": sum(1 for q in model.trunk.parameters() if q.requires_grad),
             "trunk_training_mode": bool(model.trunk.training),
             "held_report": rep, "optimiser_steps": n_opt, "epoch_minutes": (time.time() - t_ep) / 60,
             "lr_trunk": opt.param_groups[0]["lr"] if cur_stage == "B" else 0.0,
             "lr_head": opt.param_groups[-1]["lr"]}
        if device == "cuda":
            h["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        hist.append(h)
        kg = rep.get("curvature_gain", {})
        log(f"B2 v6.12 epoch {ep + 1}/{epochs} stage {cur_stage}: " + " ".join(f"{nm} {v / n:.4f}" for nm, v in tot.items())
            + f" | held {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != 'curvature_gain'})}"
            + f" ({n} rows, {h['epoch_minutes']:.2f} min)")
        log(f"B2 v6.12 epoch {ep + 1}/{epochs} pair loss split: pair_loss_dlat {h['pair_loss_dlat']} "
            f"({h['pair_rows_dlat']} dlat rows), pair_loss_dyaw {h['pair_loss_dyaw']} ({h['pair_rows_dyaw']} dyaw rows)")
        log(f"B2 v6.12 epoch {ep + 1}/{epochs} row counts: {json.dumps(h['row_counts'])} | trunk trainable tensors "
            f"{h['trunk_trainable_tensors']} trunk training mode {h['trunk_training_mode']}")
        assert h["row_counts"]["pure_dlat_rows_seen_this_epoch"] == 0 and h["pair_rows_dlat"] == 0
        assert h["trunk_trainable_tensors"] == 0 and h["trunk_training_mode"] is False
        log_curvature_gain(f"B2 v6.12 epoch {ep + 1}/{epochs}", kg)
        if "peak_vram_gib" in h:
            log(f"B2 v6.12 epoch {ep + 1}/{epochs} peak VRAM {h['peak_vram_gib']:.2f} GiB")
        if on_epoch_end is not None:  # v7 per-epoch checkpoint (after the epoch's held-out report and W_SMOOTH guard)
            on_epoch_end({"format": TRAIN_CKPT_FORMAT, "epoch": ep + 1, "epochs": epochs, "stage": cur_stage,
                          "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                          "trunk_state_dict": {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()},
                          "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                          "history": hist, "w_smooth": w_smooth, "base_kink": base_kink, "base_sign": base_sign,
                          "vx_modes_total": vx_modes_total, "smooth_events": smooth_events, "aug_counts": aug_counts,
                          "config": train_config()})
        if stop_after and ep + 1 >= stop_after and ep + 1 < epochs:
            stopped_after = ep + 1
            log(f"B2 v6.12 STOP after epoch {ep + 1} (V612_STOP_AFTER_EPOCH); checkpoint kept for resume")
            break
    info = {"train_rows": int(n), "clean_rows": int((cond == 0).sum()), "perturbed_rows": int((cond == 1).sum()),
            "consistency_rows_clean_logged_straight": int(consist_rows.sum()), "pair_rows": int(is_pair.sum()),
            "vx_modes_rows_summed_over_epochs": vx_modes_total, "w_smooth_final": w_smooth,
            "w_smooth_halving_events": smooth_events, "micro": MICRO, "accum": ACCUM,
            "appearance_aug_frame_epochs": aug_counts, "curvature_rows_clean": int(clean_rows.sum()),
            "resumed_from_epoch": start_ep, "stopped_after_epoch": stopped_after,
            "row_counts": row_counts, "pure_dlat_rows_in_training": row_counts["train_pure_dlat_rows"]}
    log(f"B2 v6.12 rows: {info}")
    return hist, info


def train_config() -> dict:
    """Recipe fingerprint stored in the per-epoch checkpoints; a resume refuses a checkpoint from a different recipe."""
    return {"format": HEAD_FORMAT_V7, "variant": "v6.12", "zoom": ZOOM, "deploy_zoom": DEPLOY_ZOOM, "epochs": EPOCHS, "stage_a_epochs": STAGE_A_EPOCHS,
            "micro": MICRO, "accum": ACCUM,
            "perturb": [[round(dy, 9), dl] for dy, dl in PERTURB], "lr_trunk": LR_TRUNK, "lr_head": LR_HEAD,
            "lr_head_b": LR_HEAD_B, "w_curv": W_CURV, "w_smooth": W_SMOOTH, "w_consist": W_CONSIST,
            "head_init_seed": HEAD_INIT_SEED,
            "trunk": "frozen 100 %", "pure_dlat_rows": "dropped", "seed": TRAIN_SEED,
            "T_REC": T_REC, "train_target": TRAIN_TARGET}


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


on_epoch_head = None  # set in main: writes head_B2v6_11_epNN.pt after every epoch


def save_epoch_ckpt(state: dict):
    ep = int(state["epoch"])
    atomic_save(state, WORK / f"{CKPT_PREFIX}{ep:02d}.pt")
    atomic_save(state, WORK / CKPT_LATEST)
    log(f"B2 v6.12 checkpoint after epoch {ep} (stage {state.get('stage')}): {CKPT_LATEST} (+ {CKPT_PREFIX}{ep:02d}.pt)")
    if on_epoch_head is not None:  # v6.6: save every epoch as an adapter-loadable head
        on_epoch_head(ep)


def find_resume_ckpt() -> Path | None:
    if os.environ.get("V612_RESUME_CKPT"):
        pth = Path(os.environ["V612_RESUME_CKPT"])
        if not pth.is_file():
            raise FileNotFoundError(f"V612_RESUME_CKPT {pth} not found")
        return pth
    if os.environ.get("V612_RESUME") == "1" and (WORK / CKPT_LATEST).is_file():
        return WORK / CKPT_LATEST
    return None


def load_resume_ckpt(pth: Path) -> dict:
    ck = torch.load(pth, map_location="cpu", weights_only=False)
    if ck.get("format") != TRAIN_CKPT_FORMAT:
        raise RuntimeError(f"{pth}: format {ck.get('format')}, expected {TRAIN_CKPT_FORMAT}")
    if ck.get("config") != train_config():
        raise RuntimeError(f"{pth}: checkpoint recipe {ck.get('config')} differs from this run {train_config()}")
    return ck


# ------------------------------------------------------------------------------------------------------ Stage 1 (CPU)
def module_devices(m: nn.Module) -> set:
    return {p.device for p in m.parameters()} | {b.device for b in m.buffers()}


def assert_same_device(where: str, model: nn.Module, *tensors, expect: str | None = None) -> str:
    """Explicit device assertion before every Stage 1 check: all parameters, buffers and tensor inputs share one device."""
    devs = module_devices(model)
    for t in tensors:
        if torch.is_tensor(t):
            devs.add(t.device)
    types = {dv.type for dv in devs}
    if len(devs) != 1:
        raise AssertionError(f"{where}: mixed devices {sorted(str(x) for x in devs)}")
    dev = next(iter(devs))
    if expect is not None and dev.type != expect:
        raise AssertionError(f"{where}: device {dev}, expected {expect}")
    assert len(types) == 1
    return str(dev)


def cpu_eval_model(model) -> B2.VisualB2Kinematic:
    """Stage 1 evaluation model: a fresh copy built from CPU state dicts (fp32), so it can never hold CUDA tensors."""
    head = B2.KinematicHead()
    head.load_state_dict({k: v.detach().cpu().float() for k, v in model.head.state_dict().items()}, strict=True)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict({k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()}, strict=True)
    m = B2.VisualB2Kinematic(trunk, head, mask_accel=True).cpu().float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    assert module_devices(m) == {torch.device("cpu")}
    return m


@torch.no_grad()
@torch.no_grad()
def eval_tokens(model, d, ids, device="cpu", bs: int = 16):
    """v6.3: tokens of cached rows from images with the CURRENT trunk, no appearance randomization (evaluation views)."""
    loader = d["_loader"]
    A, Bh = [], []
    ids = [int(i) for i in ids.tolist()]
    for k in range(0, len(ids), bs):
        a, b = row_tokens(model, loader, d, ids[k:k + bs], device, epoch=None, grad=False)
        A.append(a.float().cpu())
        Bh.append(b.float().cpu())
    if not A:
        return torch.zeros(0, 324, 384), torch.zeros(0, 324, 384)
    return torch.cat(A), torch.cat(Bh)


def predict_cached(model, d, ids, device="cpu", u_override: int | None = None, u_set: dict | None = None,
                   flip: bool = False, tokens: tuple | None = None, where: str = "predict"):
    assert_same_device(where, model, expect="cpu" if device == "cpu" else None)
    out = []
    for k in range(0, len(ids), 128):
        j = ids[k:k + 128]
        if tokens is None:
            a, b = eval_tokens(model, d, j, device)
            a, b = a.to(device), b.to(device)
        else:
            a, b = tokens[0][k:k + 128].float().to(device), tokens[1][k:k + 128].float().to(device)
        u = d["u"][j].clone()
        if u_override is not None:
            u[:, :4] = 0
            u[:, u_override] = 1
        if u_set:
            for col, val in u_set.items():
                u[:, col] = float(val)
        if flip:
            a, b = b, a
            u = MT.mirror_status(u)
        u = u.to(device)
        assert_same_device(where, model, a, b, u)
        out.append(model.combine(a, b, u).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 8, 3)


def _sgn(pp, p0, mags, lat: bool):
    r = (pp[:, 5, 1] - p0[:, 5, 1]) / (-mags) if lat else (pp[:, 5, 2] - p0[:, 5, 2]) / (-mags)
    return {"n": int(len(r)), "sign_correct_frac": float((r > 0).float().mean()), "median_R": float(r.median())}


def restoring_cached(model, d, device, frames: set, tokens_of: dict | None = None) -> dict:
    """Held-out near-straight frames: perturbed held rows vs the original row of the same frame (v5 sign definitions)."""
    base_rows = torch.nonzero((d["split"] == 1) & (d["cond"] == 0)).flatten()
    base = {int(d["frame"][i]): int(i) for i in base_rows.tolist() if int(d["frame"][i]) in frames}
    res = {}
    for nm in B2.SIDES:
        rows = []
        for r in torch.nonzero((d["split"] == 1) & (d["cond"] == 1)).flatten().tolist():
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
        p0 = predict_cached(model, d, b0, device, tokens=tk_0, where=f"restoring {nm} base")
        pp = predict_cached(model, d, rt, device, tokens=tk_p, where=f"restoring {nm} pert")
        mags = d["dlat"][rt] if nm.startswith("lat") else d["dyaw"][rt]
        res[nm] = _sgn(pp, p0, mags, nm.startswith("lat"))
    return res


class EvalFeaturizer:
    """CPU fp32 trunk tokens (a = T(S), b = T(F S)) of zoomed stitches, no appearance randomization (Stage 1 OOD views)."""

    def __init__(self, trunk):
        self.trunk = trunk.cpu().float().eval()

    @torch.no_grad()
    def tokens_np(self, stitches):
        x = MT.stitch_to_trunk_input(torch.from_numpy(np.stack(stitches)).permute(0, 3, 1, 2).float() / 255.0)
        return self.trunk(x).float().cpu(), self.trunk(torch.flip(x, dims=[-1])).float().cpu()


@torch.no_grad()
def ood_tokens(feat, loader, d, rows: list[int], name: str) -> dict:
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


def stage1(model, feat, loader, table, d) -> dict:
    """Full Stage 1 on CPU (B2 v5 checks and definitions, evaluation labels = logged / v5 labels) + kink sanity."""
    device = "cpu"
    m = cpu_eval_model(model)
    assert_same_device("stage1 start", m, expect="cpu")
    c: dict = {"device": "cpu", "eval_model": "fresh CPU fp32 copy built from CPU state dicts",
               "device_assertions": []}
    held_rows = [r for r in table.rows if r["held"]]
    subset = B2.stratified_stage1_subset(held_rows, STAGE1_FRAMES, STAGE1_NEAR, seed=0)
    subset_set = set(subset)
    orig = torch.nonzero((d["split"] == 1) & (d["cond"] == 0)).flatten()
    sub_rows = torch.tensor([int(i) for i in orig.tolist() if int(d["frame"][i]) in subset_set], dtype=torch.long)
    sub_fids = [int(d["frame"][i]) for i in sub_rows.tolist()]
    c.update({"held_frames_total": len(held_rows), "held_frames": len(subset), "stage1_subset_rows_found": int(len(sub_rows)),
              "completed_checks": []})
    secs: dict = {}
    c["eval_seconds"] = secs
    t_chk = time.time()
    p = predict_cached(m, d, sub_rows, device, where="held_ade")
    y = d["y"][sub_rows]
    c["held_ade_xy_m"] = float((p[..., :2] - y[..., :2]).norm(dim=-1).mean())
    mv = torch.tensor([T5.is_moving(table.rows[f]) for f in sub_fids])
    c["held_moving_frames"] = int(mv.sum())
    c["held_ade_moving_m"] = float((p[mv][..., :2] - y[mv][..., :2]).norm(dim=-1).mean()) if mv.any() else None
    c["completed_checks"].append("held_ade")
    secs["held_ade"] = time.time() - t_chk
    t_chk = time.time()
    h = sub_rows[:200]
    pm = predict_cached(m, d, h, device, flip=True, where="oddness flip")
    p0 = predict_cached(m, d, h, device, where="oddness")
    c["oddness_fp32"] = float((pm - MT.mirror_plan(p0)).abs().max())
    c["oddness_frames"] = int(len(h))
    c["oddness_fp16_trunk_note"] = "Stage 1 runs on CPU in fp32; the fp16-trunk oddness is the CUDA path (exact by the mirror tie)"
    c["completed_checks"].append("oddness")
    secs["oddness"] = time.time() - t_chk
    rsub = T5.restoring_subset(table, subset, RESTORE_FRAMES, seed=0)
    rset = set(rsub)
    c["restoring_subset_fids"] = rsub
    c["restoring_subset_frames"] = len(rsub)
    t_chk = time.time()
    c["clean"] = restoring_cached(m, d, device, rset)
    c["completed_checks"].append("clean_restoring")
    secs["clean_restoring"] = time.time() - t_chk
    c["ood"] = {}
    need = [int(i) for i in torch.nonzero((d["split"] == 1) & ((d["cond"] == 0) | (d["cond"] == 1))).flatten().tolist()
            if int(d["frame"][i]) in rset]
    feat_cpu = EvalFeaturizer(m.trunk)
    for nm in B2.OOD_NAMES:
        t_chk = time.time()
        tk = ood_tokens(feat_cpu, loader, d, need, nm)
        c["ood"][nm] = restoring_cached(m, d, device, rset, tokens_of=tk)
        c["completed_checks"].append(f"ood_{nm}")
        secs[f"ood_{nm}"] = time.time() - t_chk
    t_chk = time.time()
    onset = [k for k, f in enumerate(sub_fids) if table.rows[f]["t"] < T5.ONSET_S]
    it = sub_rows[torch.tensor(onset, dtype=torch.long)] if onset else sub_rows[:0]
    ys = {nm: predict_cached(m, d, it, device, u_override=cc, where="command onset")[:, 7, 1]
          for nm, cc in (("L", 0), ("S", 1), ("R", 2))}
    ok = (ys["L"] > ys["S"]) & (ys["S"] > ys["R"])
    c["command_onset"] = {"frames": len(onset), "order_pass_frac": float(ok.float().mean()) if len(onset) else None,
                          "spread_abs_mean_left_minus_right_m": float((ys["L"] - ys["R"]).mean().abs()) if len(onset) else None,
                          "right_minus_straight_y4_spread_m": float((ys["R"] - ys["S"]).median()) if len(onset) else None,
                          "right_minus_straight_y4_mean_m": float((ys["R"] - ys["S"]).mean()) if len(onset) else None,
                          "report_only": True}
    c["completed_checks"].append("command_onset_report_only")
    secs["command_onset_report_only"] = time.time() - t_chk
    c["kinematic_y_vs_heading_max_abs_m"] = float((p[..., 1] - T5.kinematic_implied_y(p)).abs().max())
    # speed checks (v5) on the moving frames of the subset
    t_chk = time.time()
    mvr = sub_rows[mv]
    sc: dict = {"frames": int(len(mvr)), "rule": f"moving held-out subset frames: vx >= {T5.MOVE_VX_MIN} and x4_gt >= {T5.MOVE_X4_MIN}"}
    if len(mvr):
        p_nat = predict_cached(m, d, mvr, device, where="speed native")
        p_zero = predict_cached(m, d, mvr, device, u_set={4: 0.0, 6: 0.0, 7: 0.0}, where="speed zero")
        p_brake = predict_cached(m, d, mvr, device, u_set={6: -2.0}, where="speed brake")
        p_ax0 = predict_cached(m, d, mvr, device, u_set={6: 0.0}, where="speed ax0")
        z = float(p_zero[:, 7, 0].median())
        sc["zero_speed_escape"] = {"median_x4_m": z, "limit_m": T5.ZERO_ESCAPE_MIN_X4, "pass": z >= T5.ZERO_ESCAPE_MIN_X4,
                                  "override": "vx = 0, ax = ay = 0"}
        dn = float((p_brake - p_nat).abs().max())
        d0 = float((p_brake - p_ax0).abs().max())
        sc["braking_immunity"] = {"max_abs_diff_vs_native_m": dn, "max_abs_diff_vs_ax0_m": d0, "pass": dn == 0.0 and d0 == 0.0,
                                 "override": "ax = -2 (ay native / ay 0)"}
        vx = d["u"][mvr][:, 4]
        arc2 = B2.plan_step_lengths(p_nat)[:, :4].sum(1)
        sc["cruise"] = {"median_x4_over_4vx": float((p_nat[:, 7, 0] / (4 * vx)).median()),
                        "median_arc2s_over_2vx": float((arc2 / (2 * vx)).median()),
                        "median_x4_m": float(p_nat[:, 7, 0].median()), "median_vx": float(vx.median()), "report_only": True}
    else:
        sc.update({"zero_speed_escape": {"pass": False}, "braking_immunity": {"pass": False}})
    c["speed_checks"] = sc
    c["completed_checks"].append("speed_checks")
    secs["speed_checks"] = time.time() - t_chk
    # kink sanity on the 25-frame restoring subset, clean views, logged STRAIGHT and RIGHT
    t_chk = time.time()
    rr = torch.tensor([int(i) for i in orig.tolist() if int(d["frame"][i]) in rset], dtype=torch.long)
    kink = {}
    for nm, cc in (("STRAIGHT", 1), ("RIGHT", 2)):
        sel = rr[d["u"][rr][:, cc] == 1] if len(rr) else rr
        kink[nm] = kink_summary(predict_cached(m, d, sel, device, where=f"kink {nm}")) if len(sel) else \
            {"frames": 0, "usable_frames": 0, "report_only": True, "pass": None}
    c["kink_sanity"] = kink
    c["completed_checks"].append("kink_sanity")
    secs["kink_sanity"] = time.time() - t_chk
    c["device_assertions"].append("all Stage 1 predictions asserted: model parameters / buffers and inputs on cpu")
    return c


def stage1_verdict_v6(c: dict) -> dict:
    """B2 v5 Stage 1 verdict (T5.stage1_verdict_v5) plus oddness fp32 == 0.0 and the kink sanity (<= 2.5 where >= 5 usable
    frames; report-only otherwise)."""
    v = T5.stage1_verdict_v5(c)
    crit = dict(v["criteria"])
    crit["1b_oddness_fp32_eq_0"] = c.get("oddness_fp32") == 0.0
    ks = c.get("kink_sanity") or {}
    for nm in ("STRAIGHT", "RIGHT"):
        blk = ks.get(nm) or {}
        if blk.get("pass") is not None:
            crit[f"8_kink_sanity_{nm}_median_le_2.5"] = bool(blk["pass"])
    return {**v, "verdict": "GO" if all(crit.values()) else "NO-GO", "criteria": crit,
            "kink_sanity_report_only": {nm: (ks.get(nm) or {}).get("report_only") for nm in ("STRAIGHT", "RIGHT")}}


def save_checkpoint(path, model, src_info, data_meta, train_meta, stage_label: str = "B"):
    ck = {"format": HEAD_FORMAT_V6, "arm": ARM_V6, "symmetric": True, "input_zoom": DEPLOY_ZOOM, "train_zoom": ZOOM, "mask_accel": True,
          "head_type": "kinematic_unicycle", "memory": "none",
          "state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
          "trunk_state_dict": {k: v.detach().cpu().float() for k, v in model.trunk.state_dict().items()},
          "trunk": {"model": MT.TRUNK_MODEL, "revision": TRUNK_REVISION, "sha256": TRUNK_SHA256, "frozen": True,
                    "K": 0, "unfrozen": "none (trunk frozen 100 %)",
                    "source": "trunk_state_dict of head_B2v6_11.pt (v6.3 frozen DINOv2 trunk); frozen for the whole run",
                    "schedule": "head-only, 4 epochs, trunk frozen 100 %"},
          "source_head": {"name": src_info["name"], "sha256": src_info["sha256"]},
          "init": {"trunk": "head_B2v6_11.pt trunk_state_dict", "head": "head_B2v6_11.pt state_dict",
                   "warm_start": "head_B2v6_11.pt", "train_seed": TRAIN_SEED},
          "perturbations": [[dy, dl] for dy, dl in DYAW_ONLY], "data": data_meta, "train": train_meta,
          "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET, "epochs": int(train_meta.get("epochs", EPOCHS)),
          "pure_dlat_rows": "dropped (clean OpenScene rows + dyaw rows only)"}
    ck["variant"] = "v6.12"
    if "epoch" in train_meta:
        ck["epoch"] = int(train_meta["epoch"])
    atomic_save(ck, Path(path))
    return sha256_file(path)


# ------------------------------------------------------------------------------------------------------ main
def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    T5.FRAMES.mkdir(parents=True, exist_ok=True)
    if not ((os.environ.get("V612_RESUME") == "1" or os.environ.get("V612_RESUME_CKPT")) and (WORK / "log.txt").is_file()):
        (WORK / "log.txt").write_text("")
    rc = 0
    results: dict = {"device": device, "torch": torch.__version__, "kernel": KERNEL_NAME, "format": HEAD_FORMAT_V6,
                     "arm": ARM_V6, "input_zoom": DEPLOY_ZOOM, "train_zoom": ZOOM, "mask_accel": True,
                     "loss_weights": {"pair": W_PAIR, "pair_dlat": W_PAIR_DLAT, "pair_dyaw": W_PAIR_DYAW, "aux": W_AUX,
                                   "consist": W_CONSIST, "hinge": W_HINGE, "smooth": W_SMOOTH, "curv": W_CURV},
                     "consistency": "y8_endpoint_v5_form", "held_perturbation_pool": [[dy, dl] for dy, dl in HELD_PERTURB],
                     "consist_margins": {"y_m": CONSIST_MARGIN_Y, "psi_deg": 2.0}, "sigma_j_deg": 1.0,
                     "vx_jitter": {"zero_p": VX_ZERO_P, "jitter_p": VX_JITTER_P, "keep_p": VX_KEEP_P,
                                   "uniform": [VX_JITTER_LO, VX_JITTER_HI]},
                     "perturbation_pool": [[dy, dl] for dy, dl in PERTURB], "epochs": EPOCHS, "appearance_aug": APPEARANCE_AUG,
                     "variant": "v6.12", "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET,
                     "init": {"trunk": "head_B2v6_11.pt trunk_state_dict", "head": "head_B2v6_11.pt state_dict",
                              "train_seed": TRAIN_SEED, "warm_start": "head_B2v6_11.pt"},
                     "schedule": {"epochs": EPOCHS, "trunk": "frozen 100 % for the whole run (head only)",
                                  "lr_head": LR_HEAD, "wd_head": WD_HEAD,
                                  "cosine": "over all epochs", "grad_clip": GRAD_CLIP, "seed": TRAIN_SEED},
                     "pure_dlat_rows": "dropped from the v6.3 view table (training, L_pair and held-out reports)",
                     "dyaw_rows": [[dy, dl] for dy, dl in DYAW_ONLY],
                     "curvature_loss": {"form": "mean(|kap4_pred - kap4_gt|) on clean rows", "units": "deg/m",
                                        "kap4": "rad2deg(psi_8) / arc length; psi_8 in radians for plans and labels"},
                     "curvature_gain_min_abs_kap4_gt_deg_per_m": KAPPA_GAIN_MIN,
                     "curvature_gain_filter": {"min_arc_gt_m": GAIN_MIN_ARC_M, "min_vx_mps": GAIN_MIN_VX,
                                               "min_abs_kap4_gt_deg_per_m": KAPPA_GAIN_MIN},
                     "data": "OpenScene v1.1 trainval, 8 smallest camera shards (public, cc-by-nc-sa-4.0); no Range / Mars data"}
    try:
        assert abs(T5.ZOOM - ZOOM) < 1e-12
        src, src_info = load_source_head()
        results["warm_start"] = src_info
        log("warm start", json.dumps({k: v for k, v in src_info.items() if k != "trunk"}))
        resume_path = find_resume_ckpt()
        resume = load_resume_ckpt(resume_path) if resume_path is not None else None
        results["resume"] = {"path": str(resume_path) if resume_path else None,
                             "epoch": int(resume["epoch"]) if resume is not None else 0}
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
        raw_store: dict = {}
        for i in T5.SHARDS:
            info = fake_shard_v612(i, samples_by_log, store, raw_store) if FAKE else prepare_shard_v612(i, samples_by_log, store, raw_store)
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
        model, loaded = make_model(src, device)
        results["head_tensors"] = loaded
        init_trunk = {k: v.detach().cpu().float().clone() for k, v in model.trunk.state_dict().items()}
        init_head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
        results["warm_start_check"] = {
            "trunk_tensors_equal_source": sum(1 for k, v in model.trunk.state_dict().items()
                                              if torch.equal(v.detach().cpu().float(), src["trunk_state_dict"][k].cpu().float())),
            "head_tensors_equal_source": sum(1 for k, v in model.head.state_dict().items()
                                             if torch.equal(v.detach().cpu(), src["state_dict"][k].cpu())),
            "trunk_tensors": len(model.trunk.state_dict()), "head_tensors": len(model.head.state_dict()),
            "trainable_trunk_tensors": sum(1 for p in model.trunk.parameters() if p.requires_grad)}
        assert results["warm_start_check"]["trunk_tensors_equal_source"] == 174
        assert results["warm_start_check"]["head_tensors_equal_source"] == 46
        log("warm start check", json.dumps(results["warm_start_check"]))
        loader = T5.Loader(table, store)
        cap = cache_capacity(rows)
        cache = ViewTable(cap)
        log(f"view table: capacity {cap} rows (no token cache: the trunk trains on images); frames {len(rows)}")
        t_feat = time.time()
        build_view_table(rows, cache, np.random.default_rng(0))
        results["view_table_minutes"] = (time.time() - t_feat) / 60
        d = cache.tensors()
        d["_loader"] = loader
        results["cache"] = {"rows": len(cache), "frames": len(rows), "tokens": "none (images rendered per step)",
                            "minutes": results["view_table_minutes"], "peak_rss_gib": rss_gib()}
        log("view table done", json.dumps(results["cache"]))
        d, drop_info = drop_pure_dlat_rows(d)  # v6.6: drop every pure-dlat row (dlat != 0)
        results["pure_dlat_drop"] = drop_info
        results["cache"]["rows_after_pure_dlat_drop"] = drop_info["rows_after"]
        log("B2 v6.12 pure-dlat drop", json.dumps(drop_info))
        del cache
        gc.collect()
        src_trunk = init_trunk
        if resume is not None:
            # resume: the initial (pre-epoch-1) held-out report was already computed and logged by the run that saved the
            # checkpoint; recomputing it is wasted work (it stalled Colab resumes), so skip it
            results["held_curvature_gain_initial"] = None
            results["held_curvature_gain_initial_skipped"] = "resume"
            log(f"B2 v6.12 RESUME from epoch {int(resume['epoch'])}: initial held-out report skipped")
        else:
            rng_state, cuda_rng = torch.get_rng_state(), (torch.cuda.get_rng_state_all() if device == "cuda" else None)
            m0 = cpu_eval_model(model).to(device).eval()  # eval copy of the initial model on the run device
            results["held_curvature_gain_initial"] = held_epoch_report(m0, d, loader, device).get("curvature_gain")
            log_curvature_gain("B2 v6.12 initial (warm start head_B2v6_11.pt)",
                               results["held_curvature_gain_initial"] or {})
            del m0
            torch.set_rng_state(rng_state)  # the report must not disturb the training RNG stream
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            gc.collect()
        y_teacher, teacher_meta = run_teacher_prepass(d, table, raw_store, device)
        d["y_teacher"] = y_teacher
        results["teacher_prepass"] = teacher_meta
        shutil.rmtree(RAW_FRAMES, ignore_errors=True)
        lc = teacher_label_check(d, y_teacher)
        results["label_check"] = lc
        log("teacher label check", json.dumps(lc))
        if not lc["passed"]:
            results["status"] = "ABORT_TEACHER_CHECK"
            results["verdict"] = "ABORT_TEACHER_CHECK"
            results["wall_minutes"] = wall_min()
            results["peak_rss_gib"] = rss_gib()
            (WORK / VERDICT_NAME).write_text(json.dumps({
                "verdict": "ABORT_TEACHER_CHECK", "label_check": lc, "abort_reasons": lc["abort_reasons"],
                "teacher_prepass": teacher_meta, "ablation": ABLATION_NAME, "variant": "v6.12",
                "train_target": TRAIN_TARGET, "input_zoom": DEPLOY_ZOOM, "train_zoom": ZOOM,
            }, indent=1, default=float))
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            log("B2 v6.12 ABORT_TEACHER_CHECK:", lc["abort_reasons"])
            return 0
        t = time.time()
        epoch_heads: dict = {}

        def _save_epoch(state: dict):
            save_epoch_ckpt(state)
            ep = int(state["epoch"])
            name = f"{EPOCH_HEAD_PREFIX}{ep:02d}.pt"
            td_ep = trunk_diff_vs(model, src["trunk_state_dict"])
            if td_ep["max_abs_diff"] != 0.0 or not td_ep["bit_identical"]:
                raise RuntimeError(f"v6.6: trunk changed after epoch {ep}: {td_ep}")
            epoch_heads[name] = save_checkpoint(WORK / name, model, src_info,
                                                {"shards": list(T5.SHARDS), "train_logs": train_logs,
                                                 "held_logs": held_logs, "frames_total": len(table.rows),
                                                 "cached_frames": len(rows)},
                                                {"epoch": ep, "epochs": EPOCHS, "trunk": "frozen 100 %",
                                                 "trunk_change": td_ep, "licence": "cc-by-nc-sa-4.0 (research only; keep private)"})
            log(f"B2 v6.12 saved {name} sha256 {epoch_heads[name]} (trunk max abs diff vs head_B2v6_11.pt {td_ep['max_abs_diff']})")

        hist, info = train(model, d, loader, device, EPOCHS, resume=resume, on_epoch_end=_save_epoch,
                           stop_after=STOP_AFTER_EPOCH)
        results["epoch_heads"] = epoch_heads
        td = trunk_diff_vs(model, src["trunk_state_dict"])
        td_init = trunk_diff_vs(model, src_trunk)
        results["trunk_change"] = {"changed_tensors": td["changed_tensors"], "max_abs_diff": td["max_abs_diff"],
                                   "bit_identical": td["bit_identical"], "trunk_tensors": td["trunk_tensors"],
                                   "changed": td["changed"], "vs_loaded_init_max_abs_diff": td_init["max_abs_diff"],
                                   "frozen_report": frozen_report(model)}
        log("trunk change vs head_B2v6_11.pt", json.dumps(results["trunk_change"]))
        if not (td["bit_identical"] and td["max_abs_diff"] == 0.0 and td_init["max_abs_diff"] == 0.0):
            raise RuntimeError(f"v6.6: trunk changed during head-only training: {results['trunk_change']}")
        results["head_change"] = {"head_tensors_changed_vs_warm_start": sum(
            1 for k, v in model.head.state_dict().items() if not torch.equal(v.detach().cpu(), init_head[k]))}
        if info.get("stopped_after_epoch"):
            results["status"] = f"STOPPED_AFTER_EPOCH_{info['stopped_after_epoch']}"
            results["wall_minutes"] = wall_min()
            (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
            (WORK / "rc").write_text("0\n")
            log("done rc 0 (stopped early; resume with V612_RESUME=1)")
            return 0
        results["pair_loss_split_by_epoch"] = [
            {"epoch": h["epoch"], "stage": h.get("stage"), "pair_loss_dlat": h.get("pair_loss_dlat"),
             "pair_loss_dyaw": h.get("pair_loss_dyaw"), "pair_rows_dlat": h.get("pair_rows_dlat"),
             "pair_rows_dyaw": h.get("pair_rows_dyaw")} for h in hist]
        results["held_curvature_gain_by_epoch"] = [
            {"epoch": h["epoch"], **(h["held_report"].get("curvature_gain") or {})} for h in hist]
        results["history"], results["train"] = hist, info
        results["train_minutes"] = (time.time() - t) / 60
        train_meta = {**info, "epochs": EPOCHS, "lr_head": LR_HEAD, "wd_head": WD_HEAD, "history": hist,
                      "moving_filter": mf, "vx_jitter": results["vx_jitter"], "loss_weights": results["loss_weights"],
                      "consist_margins": results["consist_margins"], "sigma_j_deg": 1.0,
                      "target": TRAIN_TARGET, "appearance_aug": APPEARANCE_AUG,
                      "trunk": "frozen 100 %", "pure_dlat_drop": drop_info, "trunk_change": results["trunk_change"],
                      "teacher_prepass": results["teacher_prepass"], "label_check": results["label_check"],
                      "licence": "cc-by-nc-sa-4.0 (research only; keep private)"}
        data_meta = {"shards": list(T5.SHARDS), "train_logs": train_logs, "held_logs": held_logs,
                     "frames_total": len(table.rows), "cached_frames": len(rows)}
        sha = save_checkpoint(WORK / HEAD_NAME, model, src_info, data_meta, train_meta, "B" if EPOCHS > STAGE_A_EPOCHS else "A")
        results["head_sha256"] = sha
        log(HEAD_NAME, "sha256", sha)
        (WORK / "results.json").write_text(json.dumps(results, indent=1, default=float))
        results.update({"variant": "v6.12", "ablation": ABLATION_NAME, "train_target": TRAIN_TARGET,
                        "target_mode": TARGET_MODE, "head": HEAD_NAME})
        if os.environ.get("V6_SKIP_STAGE1") == "1":
            results["stage1"] = {}
            results["stage1_skipped"] = True
            results["stage1_verdict"] = "STAGE1_SKIPPED"
            (WORK / VERDICT_NAME).write_text(json.dumps(
                {"verdict": "STAGE1_SKIPPED", "stage1_skipped": True, "criteria": {}, "checks": {},
                 "note": "Stage 1 skipped in the training kernel (V6_SKIP_STAGE1=1); " + HEAD_NAME + " is saved. "
                          "Next: Stage 2 probe_grid PROBE_MEM_MODE=zero + Kink Guard.",
                 "head": HEAD_NAME, "head_sha256": sha, "format": HEAD_FORMAT_V6, "arm": ARM_V6, "ablation": ABLATION_NAME,
                 "train_target": TRAIN_TARGET, "epochs": EPOCHS, "input_zoom": DEPLOY_ZOOM, "train_zoom": ZOOM, "mask_accel": True,
                 "moving_filter": mf,
                 "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v6: kinematic head, input_zoom 1.00, mask_accel); "
                                 "Stage 2 = probe_grid PROBE_MEM_MODE=zero + Kink Guard"}, indent=1, default=float))
            log("B2 v6.12 STAGE 1 SKIPPED; wrote", VERDICT_NAME)
        elif os.environ.get("V6_SKIP_STAGE1") != "1":
            t = time.time()
            model.cpu()
            c: dict = {}
            timed_out = False
            try:
                c = T5.run_stage1_guarded(lambda: stage1(model, feat, loader, table, d), EVAL_CAP_S)
            except T5.Stage1Timeout as e:
                timed_out = True
                log("Stage 1 timeout:", e)
            results["stage1"] = c
            results["stage1_minutes"] = (time.time() - t) / 60
            if timed_out:
                v = {"verdict": "STAGE1_TIMEOUT", "criteria": {}, "completed_checks": list(c.get("completed_checks", [])),
                     "note": f"Stage 1 exceeded {EVAL_CAP_S:.0f} s; partial checks kept; {HEAD_NAME} is saved."}
            else:
                v = stage1_verdict_v6(c)
            results["stage1_verdict"] = v["verdict"]
            (WORK / "verdict_B2v6.json").write_text(json.dumps({"verdict": v["verdict"], **v, "checks": c, "head": HEAD_NAME,
                                                                "head_sha256": sha, "format": HEAD_FORMAT_V6, "arm": ARM_V6,
                                                                "input_zoom": DEPLOY_ZOOM, "train_zoom": ZOOM, "mask_accel": True,
                                                                "moving_filter": mf,
                                                                "deployed_as": "ROVER visual_b2 (adapter reads format visual_b2-v6 as "
                                                                                "the visual_b2-v5 path); Stage 2 = probe_grid "
                                                                                "PROBE_MEM_MODE=zero + Kink Guard"},
                                                               indent=1, default=float))
            log("B2 v6 STAGE 1 VERDICT:", v["verdict"], json.dumps(v.get("criteria")))
        results["status"] = "complete"
    except Abort as e:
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
