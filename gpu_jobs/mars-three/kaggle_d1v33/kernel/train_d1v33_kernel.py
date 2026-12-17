from __future__ import annotations

# AUTO-BUILT by kaggle_d1v33/build_kernel.py: do not edit; edit the sources and rebuild.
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
