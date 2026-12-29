"""Split Curve-Recovery Planner (SCR) v1 (Idea Creator's range_iter/r21_split_curve_recovery_planner_v1_20261229.md).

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
