from __future__ import annotations

# AUTO-BUILT by kaggle_b2_v6/kernel_ppr_v1/build_kernel_ppr_v1.py: do not edit; edit the sources and rebuild.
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

# visual_scr_model.py sha256 d87d50e33b0c0acc1e2de3216d19b202bfc9bc7c67ce879309c081f73a0f6678
_SRC = r'''"""Split Curve-Recovery Planner (SCR) v1 (Idea Creator's range_iter/r21_split_curve_recovery_planner_v1_20261229.md).

One pass, no refinement loop. The plan is split into a sustained curve (kap, ramp) and a separate bounded heading
correction off = 12 deg * tanh(...). Heading psi_t = kap*arc_t + ramp*cumsum((um-0.5)*ds)_t + off*smoothstep(t/2.0),
integrated with B2.unicycle_integrate. Frozen v6.3 DINOv2 ViT-S/14 trunk, full 9x36 token grid. Exact mirror tie.
Human OpenScene labels only, no teacher or distillation, no Range/sim data, no road-edge cues, no memory.
Reference: audit_pcr/scp_proto.py (1,007,243 params).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_scr-v1"
ARM = "SCRv1"
INPUT_ZOOM = 1.00

D_MODEL = 192
K_SCALE = 0.02
OFF_MAX = math.radians(12.0)
T_REC = 2.0
DS_INIT_M = 3.0
DS_INIT_BIAS = math.log(math.expm1(DS_INIT_M))


def w_rec(dev="cpu") -> torch.Tensor:
    return MT.smoothstep(0.5 * torch.arange(1, 9, device=dev) / T_REC)


def bases(ds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = ds.cumsum(1)
    L = a[:, -1:].clamp_min(1e-3)
    um = (a - 0.5 * ds) / L
    return a, ((um - 0.5) * ds).cumsum(1)


def _d(psi: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros_like(psi[:, :1]), psi], 1).diff(dim=1)


def plan(ds: torch.Tensor, kap: torch.Tensor, ramp: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
    a, r = bases(ds)
    return B2.unicycle_integrate(ds, _d(kap * a + ramp * r + off * w_rec(ds.device)[None]))


def curve_target(y_clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sustained curvature and ramp fitted to the clean human label only."""
    ds = B2.plan_step_lengths(y_clean)
    d = _d(y_clean[..., 2])
    psi = torch.atan2(d.sin(), d.cos()).cumsum(1)
    M = torch.stack(bases(ds), -1).double()
    Mt = M.transpose(1, 2)
    eye = torch.eye(2, dtype=torch.double, device=ds.device)
    co = torch.linalg.solve(Mt @ M + 1e-6 * eye, Mt @ psi.double()[..., None])[..., 0].float()
    return co[:, :1], co[:, 1:]


def wrapped_jump_deg(p: torch.Tensor) -> dict:
    """Wrapped step-to-step heading jump |wrap(diff(step heading))| in deg: median and p95."""
    p = p.float().cpu()
    if p.shape[0] == 0:
        return {"median_deg": None, "p95_deg": None}
    q = torch.cat([torch.zeros(p.shape[0], 1, 3), p], dim=1)
    d = q[:, 1:, :2] - q[:, :-1, :2]
    hd = torch.atan2(d[..., 1], d[..., 0])
    dh = hd[:, 1:] - hd[:, :-1]
    w = torch.rad2deg(torch.atan2(dh.sin(), dh.cos())).abs().flatten()
    qv = torch.quantile(w, torch.tensor([0.5, 0.95]))
    return {"median_deg": float(qv[0]), "p95_deg": float(qv[1])}


class SCRHead(nn.Module):
    """Split Curve-Recovery Planner v1 head (1,007,243 params, dropout 0.0)."""

    def __init__(self, d: int = D_MODEL):
        super().__init__()
        self.d = int(d)
        self.proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, self.d))
        self.stat = nn.Sequential(nn.Linear(8, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        self.q = nn.Parameter(torch.randn(1, 2, self.d) * 0.02)
        self.dec = nn.ModuleList([
            nn.TransformerDecoderLayer(self.d, 4, 2 * self.d, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.ds = nn.Linear(self.d, 8)
        nn.init.constant_(self.ds.bias, DS_INIT_BIAS)
        self.curv = nn.Linear(self.d, 2)
        self.off = nn.Linear(self.d, 1)
        for layer in (self.curv, self.off):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def enc(self, t: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        f = self.proj(t)
        st = self.stat(u)
        q = self.q.expand(len(f), -1, -1) + st[:, None]
        for layer in self.dec:
            q = layer(q, f)
        return q + st[:, None]

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        u = B2.mask_status_accel(u.float(), mask_accel)
        A = self.enc(a.float(), u)
        B = self.enc(b.float(), MT.mirror_status(u))
        ds = 0.5 * (F.softplus(self.ds(A.mean(1))) + F.softplus(self.ds(B.mean(1))))
        c = K_SCALE * 0.5 * (self.curv(A[:, 0]) - self.curv(B[:, 0]))
        off = OFF_MAX * torch.tanh(0.5 * (self.off(A[:, 1]) - self.off(B[:, 1])))
        return ds, c[:, :1], c[:, 1:], off

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        return plan(*self.parts(a, b, u, mask_accel=mask_accel))


SCPHead = SCRHead


class VisualScr(nn.Module):
    """Frozen v6.3 DINOv2 trunk + mirror-tied Split Curve-Recovery Planner v1 head."""

    def __init__(self, trunk: nn.Module, head: SCRHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor):
        return self.head.parts(a, b, u, mask_accel=self.mask_accel)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a = self.tokens(x)
        b = self.tokens(torch.flip(x, dims=[-1]))
        return self.combine(a, b, u)
'''
_m = _types.ModuleType('visual_scr_model')
_m.__file__ = 'visual_scr_model.py'
exec(compile(_SRC, 'visual_scr_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_scr_model'] = _m

# visual_scr_cncb_model.py sha256 fe0c4be77fb4f0cffa02867e9efd34d82c367b08c53e8becde1ec7021e12d0dd
_SRC = r'''"""SCR-CNCB v1: SCR v1 with a command-neutral visual path and a scene-independent command curvature bias.
Idea Creator's range_iter/r22_scr_command_neutral_bias_20261230.md. Reference: audit_pcr/cncb_proto.py (1,007,468 params).

- The four command slots of the status are zeroed before the status MLP, so ds, kap_neutral, ramp and off do not see
  the turn command. Speed, vy, ax, ay stay.
- b = BIAS_MAX * tanh(0.5 * (g(c, vx) - g(mirror(c), vx))), BIAS_MAX 0.02 rad/m; g = Linear(5,32) -> GELU -> Linear(32,1),
  last layer zero-initialised; g input [LEFT, STRAIGHT, RIGHT, vx/10, 0]. kap = kap_neutral + b.
- Everything else (plan equation, split targets, recovery correction, mirror tie) is SCR v1, imported from
  visual_scr_model.py, which is left unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_scr_model as SCR

HEAD_FORMAT = "visual_scr_cncb-v1"
ARM = "CNCBv1"
INPUT_ZOOM = SCR.INPUT_ZOOM

D_MODEL = SCR.D_MODEL
K_SCALE = SCR.K_SCALE
OFF_MAX = SCR.OFF_MAX
BIAS_MAX = 0.02  # rad/m

plan = SCR.plan
curve_target = SCR.curve_target
wrapped_jump_deg = SCR.wrapped_jump_deg


def neutral_status(u: torch.Tensor) -> torch.Tensor:
    """Drop the turn command, keep speed, lateral speed and accelerations."""
    u = u.clone()
    u[..., :4] = 0.0
    return u


class CNCBHead(SCR.SCRHead):
    def __init__(self, d: int = D_MODEL):
        super().__init__(d)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """Odd command curvature bias (B, 1) rad/m from command and vx only (u already accel-masked by the caller)."""
        u = u.float()
        z = torch.cat([u[..., :3], (u[..., 4:5] / 10.0), torch.zeros_like(u[..., 4:5])], -1)
        zm = torch.cat([MT.mirror_status(u)[..., :3], (u[..., 4:5] / 10.0), torch.zeros_like(u[..., 4:5])], -1)
        raw = 0.5 * (self.cmd_bias(z) - self.cmd_bias(zm))
        return BIAS_MAX * torch.tanh(raw)

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        u = B2.mask_status_accel(u.float(), mask_accel)
        un = neutral_status(u)
        A = self.enc(a.float(), un)
        B = self.enc(b.float(), MT.mirror_status(un))
        ds = 0.5 * (F.softplus(self.ds(A.mean(1))) + F.softplus(self.ds(B.mean(1))))
        c = K_SCALE * 0.5 * (self.curv(A[:, 0]) - self.curv(B[:, 0]))
        off = OFF_MAX * torch.tanh(0.5 * (self.off(A[:, 1]) - self.off(B[:, 1])))
        kap = c[:, :1] + self.bias(u)
        return ds, kap, c[:, 1:], off

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        return plan(*self.parts(a, b, u, mask_accel=mask_accel))


class VisualScrCncb(nn.Module):
    """Frozen v6.3 DINOv2 trunk + mirror-tied SCR-CNCB v1 head."""

    def __init__(self, trunk: nn.Module, head: CNCBHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor):
        return self.head.parts(a, b, u, mask_accel=self.mask_accel)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a = self.tokens(x)
        b = self.tokens(torch.flip(x, dims=[-1]))
        return self.combine(a, b, u)
'''
_m = _types.ModuleType('visual_scr_cncb_model')
_m.__file__ = 'visual_scr_cncb_model.py'
exec(compile(_SRC, 'visual_scr_cncb_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_scr_cncb_model'] = _m

# visual_elr_model.py sha256 e6538907f911104429aef7bd0e933cd7eeea3e982b7d01e7b47b8cbfbd69cc03
_SRC = r'''"""Ego-Lifted ResNet Planner (ELR) v1 (Idea Creator's range_iter/r23_ego_lifted_resnet_planner_v1_20261230.md).

A new visual path (no B2 or DINOv2 trunk, no distillation):
  - Encoder: timm resnet34.a1_in1k (public, apache-2.0), features_only, out_indices=(2,), stride 8, 128 channels,
    trained end to end (1,347,904 encoder params).
  - Input: stitched cameras 256 x 1024, ImageNet normalisation (NO resize to 252 x 1008).
  - Lift: ego ground grid forward 0..32 m step 1 (33), lateral -12..12 m step 1 (25), projected with the symmetric
    camera rig (front and side cameras) using geometry only (no edge, marking or boundary targets). Bilinear sample
    the stride-8 map (32 x 128), append the visibility flag (78.42% visible). Exact mirror symmetry (residual 0.0).
  - BEV convs: 1x1 128->64, then 65->64 3x3, 64->64 3x3, 64->64 3x3 stride 2, GroupNorm(8, 64), GELU, GlobalAvgPool.
  - Status: vx, vy only (accel masked), command slots not used. MLP 4 -> 64 -> 64.
  - Readout: ds (8), kap, ramp. No correction offset. plan = unicycle of kap * arc + ramp * ramp-basis.
  - Command: b = 0.02 * tanh(0.5 * (g(c, vx) - g(mirror(c), vx))), added to kap only. Zero-initialised.
  - Mirror tie: run image and horizontal flip with mirrored status, average ds, odd-combine kap and ramp. Oddness 0.0.
  - Total params: 1,473,899 (encoder 1,347,904; rest 125,995).
Reference prototype: /workspace/idea_creator/research/range_iter/audit_r23/elr_proto.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_elr-v1"
ARM = "ELRv1"
ENCODER_MODEL = "resnet34.a1_in1k"
ENCODER_LICENCE = "apache-2.0"
INPUT_ZOOM = 1.00

K_SCALE = 0.02
BIAS_MAX = 0.02
DS_INIT_M = 3.0
DS_INIT_BIAS = math.log(math.expm1(DS_INIT_M))

# Symmetric camera rig (quarter-scale stitch 256 x 1024), identical to elr_proto.py and PCR projection.
FWD, LEFT, UP, SIDE, PITCH = 1.64, 0.155, 1.523 + 0.35, 55.18, 0.9
FX, CX, CY = 1545 / 4, 960 / 4, 560 / 4
X0 = {"l": 0, "f": 272, "r": 752}
Wc = {"l": 272, "f": 480, "r": 272}
C0 = {"l": 104, "f": 0, "r": 104}
STRIDE = 8  # ResNet stage with reduction 8 (256x1024 -> 32x128)


def _cam(yaw: float, left: float) -> tuple[np.ndarray, np.ndarray]:
    y, p = math.radians(yaw), math.radians(PITCH)
    z = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)])
    x = np.array([math.sin(y), -math.cos(y), 0.0])
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    return R, np.array([FWD, left, UP])


CAMS = [("f", *_cam(0.0, 0.0)), ("l", *_cam(SIDE, LEFT)), ("r", *_cam(-SIDE, -LEFT))]


def project_ground_grid(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ground points (N, 2) [x_fwd, y_left] onto the 256 x 1024 stitch using camera geometry only."""
    P = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
    best = np.full(len(P), -1e9)
    U = np.zeros(len(P))
    V = np.zeros(len(P))
    vis = np.zeros(len(P))
    for n, R, t in CAMS:
        q = (P - t) @ R
        z = np.clip(q[:, 2], 1e-3, None)
        cu = FX * q[:, 0] / z + CX - C0[n]
        cv = FX * q[:, 1] / z + CY - 7
        marg = np.minimum(cu, Wc[n] - cu)
        marg = np.where(q[:, 2] > 0.5, marg, -1e8)
        take = marg > best
        vv = ((marg >= 0) & (cv >= 0) & (cv < 256) & (q[:, 2] > 0.5)).astype(float)
        best = np.where(take, marg, best)
        vis = np.where(take, vv, vis)
        U = np.where(take, X0[n] + np.clip(cu, 0, Wc[n]), U)
        V = np.where(take, np.clip(cv, 0, 256), V)
    return U, V, vis


def build_ego_grid() -> tuple[torch.Tensor, torch.Tensor, float]:
    """Ego ground grid: forward 0..32 m step 1 (33), lateral -12..12 m step 1 (25).
    Returns (sample_grid (1, 33, 25, 2) in [-1, 1], vis_mask (1, 1, 33, 25), visible_fraction)."""
    gx_m = np.arange(0.0, 32.0 + 1e-6, 1.0)
    gy_m = np.arange(-12.0, 12.0 + 1e-6, 1.0)
    grid = np.array([[x, y] for x in gx_m for y in gy_m])
    U, V, vis = project_ground_grid(grid)
    gx = U / 1024.0 * 2.0 - 1.0
    gy = V / 256.0 * 2.0 - 1.0
    sample = torch.tensor(np.stack([gx, gy], -1), dtype=torch.float32).reshape(1, len(gx_m), len(gy_m), 2)
    vis_t = torch.tensor(vis, dtype=torch.float32).reshape(1, 1, len(gx_m), len(gy_m))
    return sample, vis_t, float(vis.mean())


SAMPLE_GRID, VIS_MASK, GRID_VISIBLE_FRAC = build_ego_grid()


def stitch_to_elr_input(stitch01: torch.Tensor) -> torch.Tensor:
    """(B, 3, 256, 1024) in [0, 1] -> ImageNet mean / std (exact 256 x 1024, no resize). Commutes with horizontal flip."""
    if stitch01.shape[-2:] != (MT.STITCH_H, MT.STITCH_W):
        raise ValueError(f"ELR expects stitch (B, 3, {MT.STITCH_H}, {MT.STITCH_W}), got {tuple(stitch01.shape)}")
    mean = torch.tensor(MT.IMAGENET_MEAN, dtype=stitch01.dtype, device=stitch01.device).view(1, 3, 1, 1)
    std = torch.tensor(MT.IMAGENET_STD, dtype=stitch01.dtype, device=stitch01.device).view(1, 3, 1, 1)
    return (stitch01 - mean) / std


def bases(ds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = ds.cumsum(1)
    L = a[:, -1:].clamp_min(1e-3)
    um = (a - 0.5 * ds) / L
    return a, ((um - 0.5) * ds).cumsum(1)


def _d(psi: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros_like(psi[:, :1]), psi], 1).diff(dim=1)


def plan(ds: torch.Tensor, kap: torch.Tensor, ramp: torch.Tensor) -> torch.Tensor:
    """Curve-only unicycle plan (no correction offset): psi = kap * arc + ramp * ramp_basis."""
    a, r = bases(ds)
    return B2.unicycle_integrate(ds, _d(kap * a + ramp * r))


def curve_target(y_clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sustained curvature and ramp fitted to the clean human label only."""
    ds = B2.plan_step_lengths(y_clean)
    d = _d(y_clean[..., 2])
    psi = torch.atan2(d.sin(), d.cos()).cumsum(1)
    M = torch.stack(bases(ds), -1).double()
    Mt = M.transpose(1, 2)
    eye = torch.eye(2, dtype=torch.double, device=ds.device)
    co = torch.linalg.solve(Mt @ M + 1e-6 * eye, Mt @ psi.double()[..., None])[..., 0].float()
    return co[:, :1], co[:, 1:]


def wrapped_jump_deg(p: torch.Tensor) -> dict:
    """Wrapped step-to-step heading jump |wrap(diff(step heading))| in deg: median and p95."""
    p = p.float().cpu()
    if p.shape[0] == 0:
        return {"median_deg": None, "p95_deg": None}
    q = torch.cat([torch.zeros(p.shape[0], 1, 3), p], dim=1)
    d = q[:, 1:, :2] - q[:, :-1, :2]
    hd = torch.atan2(d[..., 1], d[..., 0])
    dh = hd[:, 1:] - hd[:, :-1]
    w = torch.rad2deg(torch.atan2(dh.sin(), dh.cos())).abs().flatten()
    qv = torch.quantile(w, torch.tensor([0.5, 0.95]))
    return {"median_deg": float(qv[0]), "p95_deg": float(qv[1])}


class VisualElr(nn.Module):
    """Ego-Lifted ResNet planner v1 (1,473,899 params: encoder 1,347,904; rest 125,995)."""

    def __init__(
        self,
        pretrained: bool = True,
        pretrained_file: str | None = None,
        mask_accel: bool = True,
        symmetric: bool = True,
    ):
        super().__init__()
        import timm

        if not symmetric:
            raise ValueError("VisualElr requires symmetric=True")
        self.mask_accel = bool(mask_accel)
        self.symmetric = True

        overlay = {"file": str(pretrained_file)} if pretrained_file else {}
        self.enc = timm.create_model(
            ENCODER_MODEL,
            pretrained=bool(pretrained),
            pretrained_cfg_overlay=overlay,
            features_only=True,
            out_indices=(2,),
        )
        self.red = nn.Conv2d(128, 64, 1)
        self.bev = nn.Sequential(
            nn.Conv2d(65, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.stat = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.ds = nn.Linear(128, 8)
        nn.init.constant_(self.ds.bias, DS_INIT_BIAS)
        self.curv = nn.Linear(128, 2)  # kap, ramp
        nn.init.zeros_(self.curv.weight)
        nn.init.zeros_(self.curv.bias)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

        self.register_buffer("sample_grid", SAMPLE_GRID.clone(), persistent=False)
        self.register_buffer("vis_mask", VIS_MASK.clone(), persistent=False)

    def bev_feats(self, x: torch.Tensor) -> torch.Tensor:
        f = self.enc(x)[0]
        f = self.red(f)
        g = self.sample_grid.to(dtype=f.dtype, device=f.device).expand(f.shape[0], -1, -1, -1)
        s = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        v = self.vis_mask.to(dtype=s.dtype, device=s.device).expand(f.shape[0], -1, -1, -1)
        s = torch.cat([s, v], 1)
        return self.bev(s)

    def bev_vec(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled 64-d BEV feature vector (image-only, independent of status and command)."""
        return self.pool(self.bev_feats(x)).flatten(1).float()

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """Scene-independent odd command curvature bias (rad/m), added to kap only. Zero at init."""
        u = u.float()
        um = MT.mirror_status(u)
        vx = u[..., 4:5] / 10.0
        z = torch.cat([u[..., :3], vx, torch.zeros_like(vx)], -1)
        zm = torch.cat([um[..., :3], vx, torch.zeros_like(vx)], -1)
        return BIAS_MAX * torch.tanh(0.5 * (self.cmd_bias(z) - self.cmd_bias(zm)))

    def _one_from_bev(self, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = B2.mask_status_accel(u.float(), self.mask_accel)
        st = self.stat(u[:, 4:8])  # vx, vy, ax(=0), ay(=0); command slots not used
        h = torch.cat([b.float(), st], -1)
        ds = F.softplus(self.ds(h))
        c = K_SCALE * self.curv(h)
        return ds, c[:, :1], c[:, 1:]

    def parts_from_bev(
        self,
        b_a: torch.Tensor,
        b_b: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied (ds, kap, ramp) from pooled BEV vectors of S (b_a) and F(S) (b_b)."""
        u = u.float()
        um = MT.mirror_status(u)
        ds_a, kap_a, ramp_a = self._one_from_bev(b_a, u)
        ds_b, kap_b, ramp_b = self._one_from_bev(b_b, um)
        ds = 0.5 * (ds_a + ds_b)
        kap = 0.5 * (kap_a - kap_b)
        if use_bias:
            kap = kap + self.bias(u)
        ramp = 0.5 * (ramp_a - ramp_b)
        return ds, kap, ramp

    def parts(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied (ds, kap, ramp) from normalised 256 x 1024 stitch x and status u."""
        b_a = self.bev_vec(x)
        b_b = self.bev_vec(torch.flip(x, dims=[-1]))
        return self.parts_from_bev(b_a, b_b, u, use_bias=use_bias)

    def forward_with_parts(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ds, kap, ramp = self.parts(x, u, use_bias=use_bias)
        return plan(ds, kap, ramp), ds, kap, ramp

    def forward(self, x: torch.Tensor, u: torch.Tensor, use_bias: bool = True) -> torch.Tensor:
        """x: (B, 3, 256, 1024) ImageNet-normalised stitch; u: (B, 8) status -> (B, 8, 3) plan."""
        ds, kap, ramp = self.parts(x, u, use_bias=use_bias)
        return plan(ds, kap, ramp)
'''
_m = _types.ModuleType('visual_elr_model')
_m.__file__ = 'visual_elr_model.py'
exec(compile(_SRC, 'visual_elr_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_elr_model'] = _m

# visual_v63bevkin11_model.py sha256 15808238c3f1ff186cca92cfce67b0ec8e6caeadf369da21fd808e6ea57ef949
_SRC = r'''"""V63-BEV-KIN v1.1 (r33b): r33 V63-BEV-KIN v1 + r31 command-odd bias + SCR/CNCB lateral offset term.
Spec copy: Idea Creator's range_iter/r33b_v63_bev_kin_v1_1_20270101.md (base: r33_v63_bev_kin_v1_20260101.md).

Unchanged from r33: frozen B2 v6.3 DINOv2 ViT-S/14 trunk (174 tensors bit-identical), metric ground-plane lift via
ELR.SAMPLE_GRID / ELR.VIS_MASK (33x25, 0 learnable lift params, vehicle camera calibration only), BEV tokeniser
(1x1 385->128 + two 3x3 conv/GN/GELU, second stride 3 -> 11x9 = 99 tokens + analytic metric coords), command-neutral
mirror-tied 2-layer cross-attention decoder (d=128, 4 heads, status vx/vy only).

r33b additions (nothing derived from Mars):
  1. r31 CNCB63-KIN additive command-odd bias dpsi_bias(cmd, vx), same module as r31 (e673f0d):
     cmd_bias = Linear(5, 32) -> GELU -> Linear(32, 8), last layer zero-init, BIAS_STEP_MAX = 10 deg,
     raw = 0.5 * (g([cmd, vx/10, 0]) - g([mirror(cmd), vx/10, 0])). 456 params. 0 on STRAIGHT, exactly odd
     LEFT vs RIGHT, image-independent. Added to the per-step heading increments.
  2. SCR/CNCB lateral offset term off * smoothstep(t / 2 s), off = 12 deg * tanh(0.5 * (o_a - o_b)) from a
     zero-init Linear(128, 1) on the command-neutral mirror-tied decoder output (129 params). Command-neutral.
Heading profile: psi_t = kap*s_t + 0.5*ramp*s_t^2 + off*w_t + cumsum(dpsi_bias)_t, w_t = smoothstep(0.5*t/2).
Integrated with the r33 midpoint rule on the curve part (identical to r33 when off = 0 and bias = 0) and the
SCR/B2 midpoint rule on the offset and bias parts. w = 1, no shrinkage.
Trainable head params: 893,450 (r33) + 456 (bias) + 129 (offset) = 894,035.
FP32 only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_scr_model as SCR

HEAD_FORMAT = "visual_v63bevkin-v1.1"
ARM = "V63BEVKINv1_1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
DROPOUT = 0.1
RAMP_SCALE = 0.005
SIGMA_SMOOTH = math.radians(1.0)
EXPECTED_BASE_PARAMS = 893_450
EXPECTED_BIAS_PARAMS = 456
EXPECTED_OFF_PARAMS = 129
EXPECTED_HEAD_PARAMS = 894_035
BIAS_STEP_MAX = math.radians(10.0)  # r31 CNCB63-KIN value
OFF_MAX = math.radians(12.0)  # SCR/CNCB value
T_REC = 2.0  # SCR/CNCB value: offset profile smoothstep(t / 2 s)
CALIBRATION_SOURCE = "vehicle_camera_calibration_only_elr_sample_grid"

CALIBRATION_CONSTANTS = {
    "FWD": float(ELR.FWD),
    "LEFT": float(ELR.LEFT),
    "UP": float(ELR.UP),
    "SIDE": float(ELR.SIDE),
    "PITCH": float(ELR.PITCH),
    "FX": float(ELR.FX),
    "CX": float(ELR.CX),
    "CY": float(ELR.CY),
    "X0": dict(ELR.X0),
    "Wc": dict(ELR.Wc),
    "C0": dict(ELR.C0),
    "grid_shape": [33, 25],
    "x_range_m": [0.0, 32.0],
    "y_range_m": [-12.0, 12.0],
    "visible_frac": float(ELR.GRID_VISIBLE_FRAC),
}


def build_metric_bev_coords(H: int = 11, W: int = 9) -> torch.Tensor:
    """Exact analytic metric (X_m, Y_m) ground coordinates for the 11x9 stride-3 BEV grid
    derived from ELR's 33x25 grid (X in [0..32] m, Y in [-12..12] m).
    Mirror-symmetric by construction: X_m even, Y_m odd, Y_m^2 even, 1/(X_m+4) even."""
    xs = torch.linspace(1.0, 31.0, H) / 32.0
    ys = torch.linspace(-12.0, 12.0, W) / 12.0
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    inv_x = 1.0 / (gx * 32.0 + 4.0)
    return torch.stack([gx, gy, gy * gy, inv_x], dim=0).unsqueeze(0)  # (1, 4, 11, 9)


def offset_profile(dev="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """SCR/CNCB offset profile w_t = smoothstep(0.5 * t / 2 s) at step ends t = 1..8 (0.5 s steps), and the
    midpoint value 0.5 * (w_{t-1} + w_t) (w_0 = 0) used by B2.unicycle_integrate's midpoint rule."""
    t = torch.arange(1, 9, device=dev, dtype=torch.float32)
    w_end = SCR.w_rec(dev).float()
    w_prev = F.pad(w_end[:-1], (1, 0), value=0.0)
    _ = t
    return w_end, 0.5 * (w_prev + w_end)


def unicycle_plan(
    ds: torch.Tensor,
    kap: torch.Tensor,
    ramp: torch.Tensor,
    off: torch.Tensor | None = None,
    dpsi_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable kinematic unicycle integrator with SCR offset and r31 command bias.
    ds: (B, 8) positive step arc lengths [m]; kap, ramp, off: (B, 1); dpsi_bias: (B, 8) [rad].
    Curve part identical to r33 (heading at the arc midpoint); offset and bias parts use the midpoint rule of
    B2.unicycle_integrate. off=None and dpsi_bias=None reproduces r33 exactly. Returns (B, 8, 3)."""
    ds, kap, ramp = ds.float(), kap.float(), ramp.float()
    s_end = torch.cumsum(ds, dim=1)
    s_prev = F.pad(s_end[:, :-1], (1, 0), value=0.0)
    s_mid = 0.5 * (s_prev + s_end)
    th_mid = kap * s_mid + 0.5 * ramp * (s_mid ** 2)
    th_end = kap * s_end + 0.5 * ramp * (s_end ** 2)
    if off is not None:
        w_end, w_mid = offset_profile(ds.device)
        off = off.float()
        th_mid = th_mid + off * w_mid[None]
        th_end = th_end + off * w_end[None]
    if dpsi_bias is not None:
        b = dpsi_bias.float()
        b_end = torch.cumsum(b, dim=1)
        th_mid = th_mid + b_end - 0.5 * b
        th_end = th_end + b_end
    dx = ds * torch.cos(th_mid)
    dy = ds * torch.sin(th_mid)
    x = torch.cumsum(dx, dim=1)
    y = torch.cumsum(dy, dim=1)
    return torch.stack([x, y, th_end], dim=-1)


def plan_dpsi(plan: torch.Tensor) -> torch.Tensor:
    """Per-step heading increments dpsi_t = th_t - th_{t-1} (th_0 = 0) of a unicycle plan (B, 8, 3)."""
    th = plan[..., 2].float()
    prev = F.pad(th[:, :-1], (1, 0), value=0.0)
    return th - prev


def clean_curv_loss(plan: torch.Tensor, y: torch.Tensor, clean_mask: torch.Tensor) -> torch.Tensor:
    """Clean-only L_curv: mean |kap4_pred - kap4_gt| (deg/m) over clean rows (cond == 0)."""
    m = clean_mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return (plan * 0.0).sum()
    p, gt = plan[m].float(), y[m].float()
    arc_p = B2.plan_step_lengths(p).sum(1).clamp_min(1.0)
    arc_g = B2.plan_step_lengths(gt).sum(1).clamp_min(1.0)
    kp = torch.rad2deg(p[:, -1, 2]) / arc_p
    kg = torch.rad2deg(gt[:, -1, 2]) / arc_g
    return (kp - kg).abs().mean()


def smoothness_loss(dpsi: torch.Tensor, sigma: float = SIGMA_SMOOTH) -> torch.Tensor:
    """L_smooth: mean_{t=2..8} ((dpsi_t - dpsi_{t-1}) / sigma)^2 on per-step heading increments."""
    d = dpsi.float()
    return ((d[:, 1:] - d[:, :-1]) / float(sigma)).pow(2).mean()


def extract_v63_patch_grid(trunk: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract unpooled 18x72 patch token grid (B, 384, 18, 72) fp32 from frozen B2.TrainableTrunk (or test stub)."""
    if hasattr(trunk, "vit"):
        v = trunk.vit
        with torch.no_grad():
            h = v.patch_embed(x.float())
            h = v._pos_embed(h)
            h = v.patch_drop(h)
            h = v.norm_pre(h)
            for blk in v.blocks:
                h = blk(h)
            h = v.norm(h)
            t = h[:, v.num_prefix_tokens:]
            return t.transpose(1, 2).reshape(
                x.shape[0], MT.TRUNK_DIM, MT.TRUNK_H // 14, MT.TRUNK_W // 14
            ).float()
    if hasattr(trunk, "forward_grid"):
        return trunk.forward_grid(x.float()).float()
    out = trunk(x.float()).float()
    if out.ndim == 4:
        return out
    return out.transpose(1, 2).reshape(x.shape[0], MT.TRUNK_DIM, MT.GRID_H, MT.GRID_W)


class V63BevKin11Head(nn.Module):
    """r33 metric ground-plane lifted kinematic head + r31 command-odd bias + SCR offset
    (894,035 trainable params; 0 learnable lift params). Exact fp32 mirror symmetry and accel invariance."""

    def __init__(
        self,
        in_dim: int = MT.TRUNK_DIM,
        d_model: int = D_MODEL,
        nhead: int = N_HEAD,
        num_layers: int = N_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        # Fixed calibration-only lift & analytic metric coordinates (non-persistent, 0 learnable params)
        self.register_buffer("sample_grid", ELR.SAMPLE_GRID.clone(), persistent=False)        # (1, 33, 25, 2)
        self.register_buffer("vis_mask", ELR.VIS_MASK.clone(), persistent=False)              # (1, 1, 33, 25)
        self.register_buffer("bev_coords", build_metric_bev_coords(11, 9), persistent=False)  # (1, 4, 11, 9)

        # BEV tokeniser: 1x1 385->128, then two 3x3 Conv/GN(8)/GELU blocks (second stride 3, pad (0,1)) -> 11x9 = 99 tokens
        self.in_proj = nn.Conv2d(self.in_dim + 1, self.d_model, kernel_size=1)
        self.bev_conv = nn.Sequential(
            nn.Conv2d(self.d_model, self.d_model, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, self.d_model),
            nn.GELU(),
            nn.Conv2d(self.d_model, self.d_model, kernel_size=3, stride=3, padding=(0, 1)),
            nn.GroupNorm(8, self.d_model),
            nn.GELU(),
        )
        self.coord_proj = nn.Linear(4, self.d_model)

        # Ego status encoder: uses ONLY (vx, vy) — accel & command slots ignored (command-neutral)
        self.stat_mlp = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        # 2-layer Transformer cross-attention decoder (d=128, 4 heads, ff=512)
        self.query = nn.Parameter(torch.zeros(1, 1, self.d_model))
        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.d_model * 4,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=self.num_layers)
        self.norm = nn.LayerNorm(self.d_model)

        # Kinematic readout: ds (8), kap (1), ramp (1). Offset 0, w = 1 (no shrinkage).
        self.ds_head = nn.Linear(self.d_model, 8)
        nn.init.constant_(self.ds_head.bias, ELR.DS_INIT_BIAS)
        self.curv_head = nn.Linear(self.d_model, 2)
        nn.init.zeros_(self.curv_head.weight)
        nn.init.zeros_(self.curv_head.bias)
        # r33b: SCR/CNCB lateral offset readout from the same command-neutral decoder output (zero-init)
        self.off_head = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.off_head.weight)
        nn.init.zeros_(self.off_head.bias)
        # r33b: r31 CNCB63-KIN additive command-odd per-step heading bias (same module; last layer zero-init)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 8))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

    def _single_pass(
        self, tok_grid: torch.Tensor, vx_vy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_grid = tok_grid.float()
        vx_vy = vx_vy.float()
        B = tok_grid.shape[0]
        g = self.sample_grid.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        vis = self.vis_mask.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        lifted = F.grid_sample(tok_grid, g, mode="bilinear", padding_mode="zeros", align_corners=False) * vis
        x = torch.cat([lifted, vis], dim=1)                   # (B, 385, 33, 25)
        x = self.bev_conv(self.in_proj(x))                    # (B, 128, 11, 9)

        c = self.bev_coords.to(device=x.device, dtype=torch.float32).expand(B, -1, -1, -1)
        pos = self.coord_proj(c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        mem = (x + pos).flatten(2).transpose(1, 2)            # (B, 99, 128)

        q = self.query.expand(B, -1, -1) + self.stat_mlp(vx_vy).unsqueeze(1)
        h = self.norm(self.decoder(q, mem)).squeeze(1)        # (B, 128)
        ds = F.softplus(self.ds_head(h)) + 1e-4               # (B, 8)
        curv = self.curv_head(h)                              # (B, 2)
        kap = ELR.K_SCALE * torch.tanh(curv[:, 0:1])
        ramp = RAMP_SCALE * torch.tanh(curv[:, 1:2])
        off_raw = self.off_head(h)                             # (B, 1)
        return ds, kap, ramp, off_raw

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """r31 CNCB63-KIN odd per-step command heading bias (B, 8) rad from command and vx only."""
        u = u.float()
        vx10 = u[..., 4:5] / 10.0
        z0 = torch.zeros_like(vx10)
        z = torch.cat([u[..., :3], vx10, z0], dim=-1)
        zm = torch.cat([MT.mirror_status(u)[..., :3], vx10, z0], dim=-1)
        raw = 0.5 * (self.cmd_bias(z) - self.cmd_bias(zm))
        return BIAS_STEP_MAX * torch.tanh(raw)

    def parts(
        self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied dual forward.
        u: (B, 8) standard repo ego status [cmd(4), vx, vy, ax, ay]. The decoder ignores command & accel.
        Returns (ds (B,8), kap (B,1), ramp (B,1), off (B,1), dpsi_bias (B,8)) in fp32."""
        u = B2.mask_status_accel(u.float(), mask_accel)
        vx_vy = u[:, 4:6]
        vx_vy_m = torch.stack([u[:, 4], -u[:, 5]], dim=1)
        ds_a, kap_a, ramp_a, off_a = self._single_pass(tok_a, vx_vy)
        ds_b, kap_b, ramp_b, off_b = self._single_pass(tok_b, vx_vy_m)
        ds = 0.5 * (ds_a + ds_b)
        kap = 0.5 * (kap_a - kap_b)
        ramp = 0.5 * (ramp_a - ramp_b)
        off = OFF_MAX * torch.tanh(0.5 * (off_a - off_b))
        dpsi_bias = self.bias(u)
        return ds, kap, ramp, off, dpsi_bias

    def combine(self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        ds, kap, ramp, off, dpsi_bias = self.parts(tok_a, tok_b, u, mask_accel=mask_accel)
        return unicycle_plan(ds, kap, ramp, off, dpsi_bias)

    def forward(self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        return self.combine(tok_a, tok_b, u, mask_accel=mask_accel)


class VisualV63BevKin11(nn.Module):
    """Frozen B2 v6.3 DINOv2 trunk (18x72 tokens) + V63BevKin11Head (r33b)."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module, head: V63BevKin11Head, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return extract_v63_patch_grid(self.trunk, x)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.combine(self.tokens(stitch), self.tokens(torch.flip(stitch, dims=[-1])), u)
'''
_m = _types.ModuleType('visual_v63bevkin11_model')
_m.__file__ = 'visual_v63bevkin11_model.py'
exec(compile(_SRC, 'visual_v63bevkin11_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_v63bevkin11_model'] = _m

# visual_ppr1_model.py sha256 8e7817cc0f8ef8624e3ac35be834d0d3618b9420569f2cfdcf6b53d93f16b88d
_SRC = r'''"""PPR v1 (r36): 8 public-trajectory proposals + learned fusion on the frozen v6.3 metric BEV tokeniser.

Spec: Idea Creator range_iter/r36_ppr_v1_20270101.md. Base: r33b V63-BEV-KIN v1.1 (visual_v63bevkin11, ba4f3dc).

Kept from r33b up to the decoder memory: frozen B2 v6.3 DINOv2 ViT-S/14 trunk, ELR.SAMPLE_GRID lift,
1x1 + two 3x3 conv/GN/GELU to 11x9 = 99 tokens, analytic metric coordinates, command-neutral status (vx, vy).
The single zero query is replaced by 4 learned queries (seed 36, N(0, 0.02)). Each query reads ds (8), kap,
ramp and off_raw with the r33b bounds. The per-proposal offset is off = 12 deg * tanh(off_raw); the r33b
cross-view odd offset combination is not used inside a proposal.

Proposal set in the input ego frame (K = 8):
  P_a,i = integrate(decode(view a, query i), bias(u))
  P_b,i = mirror_plan(integrate(decode(view b, query i), -bias(u)))
bias is the r31 CNCB odd command bias, integrated into every proposal.
Score: zero-init Linear(128, 1) on each proposal's decoder output, shared by both views.
Fusion: softmax over the 8 scores in float64, cast back to float32. Final plan = sum_k w_k P_k.

Params: r33b head 894,035 + 4*128 queries + 129 score = 894,676, matching the prototype. The unused r33b zero
query stays in the state dict and receives no gradient.
FP32, except the float64 fusion softmax.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_v63bevkin11_model as V11

HEAD_FORMAT = "visual_ppr1-v1"
ARM = "PPRv1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
SEED = 36
K_HALF = 4
K = 8
QUERY_STD = 0.02
D_MODEL = V11.D_MODEL
N_HEAD = V11.N_HEAD
N_LAYERS = V11.N_LAYERS
EXPECTED_BASE_PARAMS = V11.EXPECTED_HEAD_PARAMS  # 894,035
EXPECTED_BIAS_PARAMS = V11.EXPECTED_BIAS_PARAMS
EXPECTED_OFF_PARAMS = V11.EXPECTED_OFF_PARAMS
build_metric_bev_coords = V11.build_metric_bev_coords
EXPECTED_QUERY_PARAMS = K_HALF * D_MODEL  # 512
EXPECTED_SCORE_PARAMS = D_MODEL + 1  # 129
EXPECTED_HEAD_PARAMS = 894_676
EXPECTED_FROZEN_QUERY_PARAMS = D_MODEL  # unused r33b zero query
CALIBRATION_SOURCE = V11.CALIBRATION_SOURCE
CALIBRATION_CONSTANTS = V11.CALIBRATION_CONSTANTS
OFF_MAX = V11.OFF_MAX
BIAS_STEP_MAX = V11.BIAS_STEP_MAX
RAMP_SCALE = V11.RAMP_SCALE

unicycle_plan = V11.unicycle_plan
plan_dpsi = V11.plan_dpsi
clean_curv_loss = V11.clean_curv_loss
smoothness_loss = V11.smoothness_loss
extract_v63_patch_grid = V11.extract_v63_patch_grid
offset_profile = V11.offset_profile


class PPRHead(nn.Module):
    """4 command-neutral queries decoded on the input view and the mirrored view, fused by a learned score."""

    def __init__(self):
        super().__init__()
        self.base = V11.V63BevKin11Head()
        d = self.base.d_model
        self.queries = nn.Parameter(torch.randn(K_HALF, d) * QUERY_STD)
        self.score = nn.Linear(d, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        # The r33b single zero query is unused; it stays counted, as in the prototype.

    def memory(self, tok_grid: torch.Tensor) -> torch.Tensor:
        b = self.base
        tok_grid = tok_grid.float()
        B = tok_grid.shape[0]
        g = b.sample_grid.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        vis = b.vis_mask.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        lifted = F.grid_sample(tok_grid, g, mode="bilinear", padding_mode="zeros", align_corners=False) * vis
        x = b.bev_conv(b.in_proj(torch.cat([lifted, vis], dim=1)))
        c = b.bev_coords.to(device=x.device, dtype=torch.float32).expand(B, -1, -1, -1)
        pos = b.coord_proj(c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return (x + pos).flatten(2).transpose(1, 2)

    def decode_view(self, mem: torch.Tensor, vx_vy: torch.Tensor):
        b = self.base
        B = mem.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1) + b.stat_mlp(vx_vy.float()).unsqueeze(1)
        h = b.norm(b.decoder(q, mem))
        ds = F.softplus(b.ds_head(h)) + 1e-4
        curv = b.curv_head(h)
        kap = ELR.K_SCALE * torch.tanh(curv[..., 0:1])
        ramp = RAMP_SCALE * torch.tanh(curv[..., 1:2])
        off = OFF_MAX * torch.tanh(b.off_head(h))
        return ds, kap, ramp, off, h

    def integrate(self, ds, kap, ramp, off, bias=None):
        B, Kq = ds.shape[:2]
        flat = lambda t: t.reshape(B * Kq, t.shape[-1])
        bb = None if bias is None else bias.repeat_interleave(Kq, dim=0)
        plan = unicycle_plan(flat(ds), flat(kap), flat(ramp), flat(off), bb)
        return plan.reshape(B, Kq, 8, 3)

    def proposals_and_logits(self, tok_a, tok_b, u, bias=None):
        u = u.float()
        vx_vy = u[:, 4:6]
        vx_vy_m = torch.stack([u[:, 4], -u[:, 5]], dim=1)
        ds_a, kap_a, ramp_a, off_a, h_a = self.decode_view(self.memory(tok_a), vx_vy)
        ds_b, kap_b, ramp_b, off_b, h_b = self.decode_view(self.memory(tok_b), vx_vy_m)
        bias_b = None if bias is None else -bias
        pa = self.integrate(ds_a, kap_a, ramp_a, off_a, bias)
        pb = MT.mirror_plan(self.integrate(ds_b, kap_b, ramp_b, off_b, bias_b))
        props = torch.cat([pa, pb], dim=1)
        logits = torch.cat([self.score(h_a).squeeze(-1), self.score(h_b).squeeze(-1)], dim=1)
        return props, logits

    def fuse(self, props: torch.Tensor, logits: torch.Tensor):
        w = torch.softmax(logits.double(), dim=1).to(props.dtype)
        fused = (w[:, :, None, None] * props).sum(dim=1)
        return fused, w

    def forward_all(self, tok_a, tok_b, u, mask_accel: bool = True):
        u = B2.mask_status_accel(u.float(), mask_accel)
        bias = self.base.bias(u)
        props, logits = self.proposals_and_logits(tok_a, tok_b, u, bias)
        fused, w = self.fuse(props, logits)
        return fused, props, w, logits

    def combine(self, tok_a, tok_b, u, mask_accel: bool = True) -> torch.Tensor:
        return self.forward_all(tok_a, tok_b, u, mask_accel=mask_accel)[0]

    def forward(self, tok_a, tok_b, u, mask_accel: bool = True) -> torch.Tensor:
        return self.combine(tok_a, tok_b, u, mask_accel=mask_accel)

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        return self.base.bias(u)


def ade_xy(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (p[..., :2] - y[..., :2]).norm(dim=-1).mean(dim=-1)


def winner_index(props: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """k* = argmin_k ADE(P_k, Y). torch.argmin keeps the lowest index on ties."""
    d = ade_xy(props, y[:, None])
    return d.argmin(dim=1)


def proposal_losses(props: torch.Tensor, logits: torch.Tensor, y: torch.Tensor):
    """Hard winner-takes-all ADE and score cross-entropy against the detached winner."""
    k = winner_index(props, y)
    win = props[torch.arange(props.shape[0], device=props.device), k]
    l_prop = ade_xy(win, y).mean()
    l_score = F.cross_entropy(logits, k.detach())
    return l_prop, l_score, k


class VisualPPR1(nn.Module):
    """Frozen B2 v6.3 DINOv2 trunk + PPRHead."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module, head: PPRHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return extract_v63_patch_grid(self.trunk, x)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.combine(self.tokens(stitch), self.tokens(torch.flip(stitch, dims=[-1])), u)
'''
_m = _types.ModuleType('visual_ppr1_model')
_m.__file__ = 'visual_ppr1_model.py'
exec(compile(_SRC, 'visual_ppr1_model.py', 'exec'), _m.__dict__)
_sys.modules['visual_ppr1_model'] = _m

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

# kaggle_b2_v6/kernel_ppr_v1/train_ppr_v1.py sha256 86b3569183d40540ebc74a118c65f8ae65b29e346f82f232af454bd28ffd40e7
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

Outputs: head_PPRv1.pt, head_PPRv1_ep01..ep06.pt, held_preds.npz, verdict_PPRv1.json,
results.json, rc, log.txt.
"""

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

# Precision rule: FP32 only. Flash attention off on every platform (Kaggle and GCP).
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

_DEFAULT_OUT = "/kaggle/working" if Path("/kaggle").is_dir() else str(Path.cwd() / "ppr_v1_out")
OUT = Path(os.environ.get("CNCB_OUT", os.environ.get("V6_OUT", _DEFAULT_OUT)))
TMP = Path(os.environ.get("CNCB_TMP", os.environ.get("V6_TMP", "/tmp/ppr_v1_tmp")))
os.environ.setdefault("B2_OUT", str(OUT))
os.environ.setdefault("B2_TMP", str(TMP))
if os.environ.get("V6_FAKE") == "1":
    os.environ["B2_FAKE"] = "1"
if "__file__" in globals():
    _here = Path(__file__).resolve().parent
    if _here.name == "kernel_ppr_v1":
        _here = _here.parent
    for _p in (_here.parent, _here.parent / "kaggle_b2", _here.parent / "kaggle_b1"):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import mirror_tied_model as MT  # noqa: E402
import visual_b2_model as B2  # noqa: E402
import visual_scr_cncb_model as SCR  # noqa: E402
import visual_elr_model as ELR  # noqa: E402
import visual_ppr1_model as BEVKIN  # noqa: E402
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
ABLATION_NAME = "PPRv1"
KERNEL_NAME = "ppr-v1"
HEAD_FILE = "head_PPRv1.pt"
EPOCH_HEAD_PREFIX = "head_PPRv1_ep"
HELD_PREDS_FILE = "held_preds.npz"
VERDICT_FILE = "verdict_PPRv1.json"
CKPT_LATEST = "ckpt_ppr_v1_latest.pt"
CKPT_PREFIX = "ckpt_ppr_v1_epoch"

TRUNK_REVISION = T5.TRUNK_REVISION
TRUNK_SHA256 = T5.TRUNK_SHA256
SOURCE_SHA256 = "f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b"  # head_B2v6_3.pt
SOURCE_LOCAL = Path("/workspace/gpubot/b2-visual-v6-3/kout/head_B2v6_3.pt")

EPOCHS = int(os.environ.get("CNCB_EPOCHS", "6"))
TRAIN_SEED = int(os.environ.get("CNCB_SEED", "36"))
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
W_PROP = 1.0
W_SCORE = 0.5
W_HINGE = 0.0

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
SELECTION_RULE = "held_only: eligible if kap4_gain >= 0.30 and rec1s >= 0.35; lowest moving-held B1; fallback lowest B1"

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


def frozen_report(model: BEVKIN.VisualPPR1) -> dict:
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


def make_model(src: dict, device: str = "cpu", seed: int = TRAIN_SEED) -> tuple[BEVKIN.VisualPPR1, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    trunk = B2.TrainableTrunk(None, k=0)
    trunk.load_state_dict(src["trunk_state_dict"], strict=True)
    trunk.set_unfrozen(0)
    for p in trunk.parameters():
        p.requires_grad_(False)
    trunk.eval()
    head = BEVKIN.PPRHead()
    model = BEVKIN.VisualPPR1(trunk, head, mask_accel=True).float().to(device)
    model.trunk.eval()
    return model, frozen_report(model)


def trunk_diff_vs(model: BEVKIN.VisualPPR1, ref: dict) -> dict:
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
def row_tokens(model: BEVKIN.VisualPPR1, loader, d: dict, rows, device: str, epoch: int | None = None, seed: int = 0):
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
def eval_tokens(model: BEVKIN.VisualPPR1, d: dict, ids: torch.Tensor, device: str = "cpu", bs: int = 16):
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
    model: BEVKIN.VisualPPR1,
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
            pl, props, _w, _lg = model.head.forward_all(
                aa[k:k + bs].to(device), bb[k:k + bs].to(device), u_b, mask_accel=model.mask_accel
            )
            ds = torch.zeros(pl.shape[0], 8)
            kap = torch.zeros(pl.shape[0], 1)
            ramp = torch.zeros(pl.shape[0], 1)
        P.append(pl.float().cpu()); DS.append(ds.float().cpu()); KP.append(kap.float().cpu()); RP.append(ramp.float().cpu())
    return torch.cat(P), torch.cat(DS), torch.cat(KP), torch.cat(RP)


@torch.no_grad()
def command_bias_right(model: BEVKIN.VisualPPR1, device: str = "cpu") -> dict:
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
    model: BEVKIN.VisualPPR1,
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
    model: BEVKIN.VisualPPR1,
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



@torch.no_grad()
def held_fusion_diagnostics(model, d, held_ids, device, held_tok_cache) -> dict:
    """Diagnostic only: held fusion max-weight (mean/median) and winner usage over the 8 proposals."""
    was = model.head.training
    model.head.eval()
    maxw, wins = [], []
    ids = list(held_ids.tolist()) if hasattr(held_ids, "tolist") else list(held_ids)
    for k0 in range(0, len(ids), 16):
        chunk = ids[k0:k0 + 16]
        aa = torch.stack([held_tok_cache[int(r)][0] for r in chunk]).to(device)
        bb = torch.stack([held_tok_cache[int(r)][1] for r in chunk]).to(device)
        u = d["u"][chunk].to(device)
        y = d["y"][chunk].to(device)
        _fused, props, w, _lg = model.head.forward_all(aa, bb, u, mask_accel=model.mask_accel)
        maxw.append(w.max(dim=1).values.float().cpu())
        wins.append(BEVKIN.winner_index(props, y).cpu())
    if was:
        model.head.train()
    if not maxw:
        return {"max_weight_mean": None, "max_weight_median": None, "winner_usage": [0] * BEVKIN.K, "n": 0}
    mw = torch.cat(maxw)
    kk = torch.cat(wins)
    usage = torch.bincount(kk, minlength=BEVKIN.K).tolist()
    return {
        "max_weight_mean": float(mw.mean()),
        "max_weight_median": float(mw.median()),
        "winner_usage": [int(x) for x in usage],
        "n": int(mw.numel()),
        "note": "diagnostic only; not used by the held-only selection rule",
    }


def train(
    model: BEVKIN.VisualPPR1,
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
    if row_counts["dlat"] != 0:
        raise RuntimeError(f"V63-BEV-KIN v1: pure-dlat rows present in training split: {row_counts}")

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
        tot = {k: 0.0 for k in ("loss", "imit", "aux", "pair", "cons", "curv", "smooth", "prop", "score")}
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
                p, props, _w, logits = head.forward_all(a, b, u_ep[j], mask_accel=model.mask_accel)
                dpsi = BEVKIN.plan_dpsi(p)
                # r33b imitation term on the fused plan is L_fuse = ADE(P_fuse, Y). No second fused ADE.
                l_imit = BEVKIN.ade_xy(p, y[j]).mean()
                l_prop, l_score, _k = BEVKIN.proposal_losses(props, logits, y[j])
                l_aux = B2.kinematic_aux_loss(p, y[j])
                l_curv = BEVKIN.clean_curv_loss(p, y[j], clean_j)
                l_smooth = BEVKIN.smoothness_loss(dpsi)
                jp_mask = is_pair[j]
                jp = j[jp_mask]
                if len(jp):
                    po = pair_d[jp]
                    a_o, b_o = tok(po, ep + 1)
                    p_o = head.combine(a_o, b_o, u_ep[po], mask_accel=model.mask_accel)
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
                    + W_PROP * l_prop
                    + W_SCORE * l_score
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
                          ("curv", l_curv), ("smooth", l_smooth), ("prop", l_prop), ("score", l_score)):
                tot[nm] += float(v.detach()) * len(j)

        rep, preds_payload = held_epoch_report(model, d, device, held_tok_cache=held_tok_cache)
        diag = held_fusion_diagnostics(model, d, held_ids, device, held_tok_cache)
        rep = dict(rep)
        rep["ppr_diagnostics"] = diag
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
            f"best {is_best} {h['epoch_minutes']:.1f} min "
            f"held_max_w mean {diag['max_weight_mean']:.4f} median {diag['max_weight_median']:.4f} "
            f"winner_usage {diag['winner_usage']}"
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


def save_checkpoint(path, model: BEVKIN.VisualPPR1, src_info: dict, data_meta: dict, train_meta: dict) -> str:
    ck = {
        "format": HEAD_FORMAT,
        "arm": ARM,
        "ablation": ABLATION_NAME,
        "symmetric": True,
        "input_zoom": DEPLOY_ZOOM,
        "train_zoom": ZOOM,
        "mask_accel": True,
        "head_type": "ppr_v1_8proposal_fusion",
        "memory": "none",
        "d_model": BEVKIN.D_MODEL,
        "n_head": BEVKIN.N_HEAD,
        "n_layers": BEVKIN.N_LAYERS,
        "command_neutral_status": True,
        "offset": "scr_smoothstep_t_over_2s",
        "off_max_rad": BEVKIN.OFF_MAX,
        "command_bias": "r31_cncb63kin_additive_dpsi_bias",
        "bias_step_max_rad": BEVKIN.BIAS_STEP_MAX,
        "n_bias_params": sum(p.numel() for p in model.head.base.cmd_bias.parameters()),
        "n_off_params": sum(p.numel() for p in model.head.base.off_head.parameters()),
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
        "init": {"trunk": f"{src_info['name']} trunk_state_dict", "head": "fresh PPRHead v1", "train_seed": TRAIN_SEED},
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
            "W_CONSIST": W_CONSIST, "W_SMOOTH": W_SMOOTH, "W_HINGE": W_HINGE,
            "W_PROP": W_PROP, "W_SCORE": W_SCORE, "imit_is": "ADE of fused plan",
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
        d, drop_info = drop_pure_dlat_rows(d)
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
        selected_ep = best["best_epoch"] or (hist[-1]["epoch"] if hist else 0)
        preds_payload = best["best_held_preds"] or {
            "frame": np.zeros((0,), dtype=np.int64),
            "u": np.zeros((0, 8), dtype=np.float32),
            "y": np.zeros((0, 8, 3), dtype=np.float32),
            "plan": np.zeros((0, 8, 3), dtype=np.float32),
            "ds": np.zeros((0, 8), dtype=np.float32),
            "dpsi_vis": np.zeros((0, 8), dtype=np.float32),
            "dpsi_bias": np.zeros((0, 8), dtype=np.float32),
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
        # The final file must carry the selected epoch's head and the frozen trunk.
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
            "note": "Selected epoch has lowest moving-held B1.loss_fn among eligible epochs. Run cpu_precheck_ppr_v1.py (Gate 1) before Stage 2.",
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
