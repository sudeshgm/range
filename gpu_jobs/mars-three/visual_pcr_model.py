"""Projected Curve Refiner (PCR) v1 (Idea Creator's range_iter/r20_projected_curve_refiner_v1_20261229.md).

Predicts one smooth two-curvature unicycle curve k = (k_start, k_end) rad/m over the 4 s horizon, then refines it
twice by projecting 10 arc-length points (8 m to max(1.5*L, 20 m), plus +-2 m lateral normals) into the frozen
v6.3 DINOv2 ViT-S/14 9x36 feature grid via bilinear sampling. Exact mirror tie at every stage (oddness 0.0).
Human OpenScene labels only, no teacher or distillation, no Range/sim data, no road-edge cues.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_pcr-v1"
ARM = "PCRv1"
INPUT_ZOOM = 1.00

D_MODEL = 192
N_REF = 2
N_PATH_PTS = 10
SCALE = 0.02
PATH_S_MIN = 8.0
PATH_FAR_MIN = 20.0
PATH_FAR_MULT = 1.5
PATH_INT_N = 96
PATH_OFF = 2.0
DS_INIT_M = 3.0
DS_INIT_BIAS = math.log(math.expm1(DS_INIT_M))

# Symmetric NAVSIM-rig projection geometry matching audit_pcr/pcr_proto.py
FWD, LEFT, UP, SIDE, PITCH = 1.64, 0.155, 1.523 + 0.35, 55.18, 0.9
FX, CX, CY = 1545 / 4, 960 / 4, 560 / 4
X0 = {"l": 0, "f": 272, "r": 752}
W = {"l": 272, "f": 480, "r": 272}
C0 = {"l": 104, "f": 0, "r": 104}


def cam(yaw: float, left: float) -> tuple[np.ndarray, np.ndarray]:
    y, p = math.radians(yaw), math.radians(PITCH)
    z = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)])
    x = np.array([math.sin(y), -math.cos(y), 0.0])
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    t = np.array([FWD, left, UP])
    return R, t


CAMS = [("f", *cam(0.0, 0.0)), ("l", *cam(SIDE, LEFT)), ("r", *cam(-SIDE, -LEFT))]


def project(xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """xy (..., 2) ego ground points -> stitch pixel (u, v) and visible flag. Symmetric rig."""
    sh = xy.shape[:-1]
    dev = xy.device
    P = torch.cat([xy.reshape(-1, 2).float(), torch.zeros(xy.numel() // 2, 1, device=dev, dtype=torch.float32)], 1)
    best = torch.full((len(P),), -1e9, device=dev, dtype=torch.float32)
    U = torch.zeros(len(P), device=dev, dtype=torch.float32)
    V = U.clone()
    vis = U.clone()
    for n, R_np, t_np in CAMS:
        R = torch.tensor(R_np, dtype=torch.float32, device=dev)
        t = torch.tensor(t_np, dtype=torch.float32, device=dev)
        q = (P - t) @ R
        z = q[:, 2].clamp_min(1e-3)
        cu = FX * q[:, 0] / z + CX - C0[n]
        cv = FX * q[:, 1] / z + CY - 7
        marg = torch.minimum(cu, W[n] - cu)
        marg = torch.where(q[:, 2] > 0.5, marg, torch.full_like(marg, -1e8))
        take = marg > best
        vv = ((marg >= 0) & (cv >= 0) & (cv < 256) & (q[:, 2] > 0.5)).float()
        best = torch.where(take, marg, best)
        vis = torch.where(take, vv, vis)
        U = torch.where(take, X0[n] + cu.clamp(0, W[n]), U)
        V = torch.where(take, cv.clamp(0, 256), V)
    return U.reshape(sh), V.reshape(sh), vis.reshape(sh)


def sample(grid: torch.Tensor, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear sample of (B, D, 9, 36) token grid at ego ground points xy (B, ..., 2)."""
    u, v, vis = project(xy)
    g = torch.stack([u / 1024.0 * 2.0 - 1.0, v / 256.0 * 2.0 - 1.0], -1)
    B = g.shape[0]
    out = F.grid_sample(grid, g.reshape(B, 1, -1, 2), mode="bilinear", padding_mode="border", align_corners=False)
    return out[:, :, 0].transpose(1, 2).reshape(*xy.shape[:-1], -1), vis


def curve(ds: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """k (B, 2) rad/m = curvature at start and end of the plan; linear over normalised arc position."""
    ds = ds.float()
    k = k.float()
    arc = ds.cumsum(1)
    L = arc[:, -1:].clamp_min(1e-3)
    um = (arc - 0.5 * ds) / L
    kap = k[:, :1] + (k[:, 1:] - k[:, :1]) * um
    return B2.unicycle_integrate(ds, kap * ds)


def fit_k(p: torch.Tensor) -> torch.Tensor:
    """Least-squares fit of k = (k_start, k_end) to plans p (B, 8, 3)."""
    dev = p.device
    ds = B2.plan_step_lengths(p)
    d = torch.cat([torch.zeros(len(p), 1, device=dev, dtype=p.dtype), p[..., 2]], 1).diff(dim=1)
    d = torch.atan2(d.sin(), d.cos())
    psi = d.cumsum(1).double()
    arc = ds.cumsum(1)
    L = arc[:, -1:].clamp_min(1e-3)
    u = ((arc - 0.5 * ds) / L).double()
    A0 = (ds * (1 - u)).cumsum(1)
    A1 = (ds * u).cumsum(1)
    M = torch.stack([A0, A1], -1)
    Mt = M.transpose(1, 2)
    eye = torch.eye(2, dtype=torch.double, device=dev)
    return torch.linalg.solve(Mt @ M + 1e-6 * eye, Mt @ psi[..., None])[..., 0].float()


def path_pts(ds: torch.Tensor, k: torch.Tensor, n: int = N_PATH_PTS) -> torch.Tensor:
    """Extend curve(ds, k) past its end at k_end and sample n poses from s = 8 m to max(1.5*L, 20 m)."""
    ds = ds.float()
    k = k.float()
    dev = ds.device
    arc = ds.cumsum(1)
    L = arc[:, -1:].clamp_min(1.0)
    far = (PATH_FAR_MULT * L).clamp_min(PATH_FAR_MIN)
    s = PATH_S_MIN + (far - PATH_S_MIN) * torch.linspace(0.0, 1.0, n, device=dev, dtype=torch.float32)[None]
    N = PATH_INT_N
    g = far * torch.arange(1, N + 1, device=dev, dtype=torch.float32)[None] / N
    st = far / N
    um = ((g - 0.5 * st) / L).clamp(max=1.0)
    kap = k[:, :1] + (k[:, 1:] - k[:, :1]) * um
    dp = kap * st
    psi = dp.cumsum(1)
    mid = psi - 0.5 * dp
    x = (st * mid.cos()).cumsum(1)
    yv = (st * mid.sin()).cumsum(1)
    z = torch.zeros(len(ds), 1, device=dev, dtype=torch.float32)
    G = torch.cat([z, g], 1)
    X = torch.cat([z, x], 1)
    Y = torch.cat([z, yv], 1)
    H = torch.cat([z, psi], 1)
    i = (s / st).floor().long().clamp(0, N - 1)
    w = (s - G.gather(1, i)) / st

    def lerp(A: torch.Tensor) -> torch.Tensor:
        return A.gather(1, i) * (1.0 - w) + A.gather(1, i + 1) * w

    return torch.stack([lerp(X), lerp(Y), lerp(H)], -1)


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


class PCRHead(nn.Module):
    """Projected Curve Refiner v1 head (1,567,694 params, dropout 0.0 everywhere)."""

    def __init__(self, d: int = D_MODEL, ref: int = N_REF):
        super().__init__()
        self.d = int(d)
        self.ref = int(ref)
        self.proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, self.d))
        self.stat = nn.Sequential(nn.Linear(8, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        self.ctx_q = nn.Parameter(torch.randn(1, 4, self.d) * 0.02)
        self.ctx = nn.TransformerDecoderLayer(
            self.d, 4, 2 * self.d, dropout=0.0, batch_first=True, norm_first=True
        )
        self.ds = nn.Linear(self.d, 8)
        self.init = nn.Linear(self.d, 2)
        self.pin = nn.Linear(3 * self.d + 6, self.d)
        self.tpos = nn.Parameter(torch.randn(1, N_PATH_PTS, self.d) * 0.02)
        self.dec = nn.ModuleList([
            nn.TransformerDecoderLayer(
                self.d, 4, 2 * self.d, dropout=0.0, batch_first=True, norm_first=True
            )
            for _ in range(self.ref)
        ])
        self.upd = nn.ModuleList([nn.Linear(self.d, 2) for _ in range(self.ref)])
        nn.init.constant_(self.ds.bias, DS_INIT_BIAS)
        for layer in [self.init, *self.upd]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self, tok: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.proj(tok)
        st = self.stat(u)
        c = self.ctx(self.ctx_q.expand(len(f), -1, -1) + st[:, None], f).mean(1) + st
        return f, c

    def delta(self, i: int, f: torch.Tensor, c: torch.Tensor, ds: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        g = f.transpose(1, 2).reshape(len(f), self.d, 9, 36)
        plan = path_pts(ds, k)
        xy, h = plan[..., :2], plan[..., 2]
        nrm = torch.stack([-h.sin(), h.cos()], -1)
        pts = torch.stack([xy, xy + PATH_OFF * nrm, xy - PATH_OFF * nrm], 2)
        smp, vis = sample(g, pts)
        geo = torch.cat([vis, xy / 30.0, (k[:, None].mean(-1, keepdim=True) / SCALE).expand(-1, N_PATH_PTS, 1)], -1)
        q = self.pin(torch.cat([smp.flatten(2), geo], -1)) + self.tpos + c[:, None]
        o = self.dec[i](q, f).mean(1)
        return self.upd[i](o) * SCALE

    def tied_stages(
        self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True
    ) -> list[torch.Tensor]:
        """Exact mirror-tied forward returning [stage0_proposal, stage1_ref1, stage2_final] in fp32."""
        u = B2.mask_status_accel(u.float(), mask_accel)
        fa, ca = self.encode(a.float(), u)
        fb, cb = self.encode(b.float(), MT.mirror_status(u))
        ds = 0.5 * (F.softplus(self.ds(ca)) + F.softplus(self.ds(cb)))
        k = 0.5 * (self.init(ca) - self.init(cb)) * SCALE
        outs = [curve(ds, k)]
        for i in range(self.ref):
            d0, k0 = ds.detach(), k.detach()
            k = k + 0.5 * (self.delta(i, fa, ca, d0, k0) - self.delta(i, fb, cb, d0, -k0))
            outs.append(curve(ds, k))
        return outs

    def combine(
        self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True
    ) -> torch.Tensor:
        return self.tied_stages(a, b, u, mask_accel=mask_accel)[-1]


PCR = PCRHead


class VisualPcr(nn.Module):
    """Frozen v6.3 DINOv2 trunk + mirror-tied Projected Curve Refiner v1 head."""

    def __init__(self, trunk: nn.Module, head: PCRHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def tied_stages(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> list[torch.Tensor]:
        return self.head.tied_stages(a, b, u, mask_accel=self.mask_accel)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a = self.tokens(x)
        b = self.tokens(torch.flip(x, dims=[-1]))
        return self.combine(a, b, u)
