"""CNCB63-KIN v1 (r31): Command-neutral time-step kinematic head on frozen B2 v6.3 DINOv2 trunk.
Idea Creator's range_iter/r31_cncb63_kin_20261231.md (with 31 Dec 2026 19:05 IST amendment: train_zoom = input_zoom = 1.00).
Prototype: audit_r31/r31_kin_proto.py.

Frozen v6.3 DINOv2 ViT-S/14 trunk (174 tensors, bit-identical) + CNCB63KinHead (2,359,498 params):
- Command-neutral visual kinematic decoder (2,359,042 params, same capacity as B2.KinematicHead: d=256, 8 waypoint
  queries, 2-layer TransformerDecoder, out=Linear(256, 2)), fed neutral_status(u) where cmd=[0, 1, 0].
  Mirror-tied passes give mirror-even ds_t (B, 8) and mirror-odd dpsi_vis_t (B, 8).
- Additive command-odd image-independent bias MLP cmd_bias (456 params): Linear(5, 32) -> GELU -> Linear(32, 8),
  last layer zero-initialized. Exact invariants: dpsi_bias(STRAIGHT) == 0.0, dpsi_bias(LEFT) == -dpsi_bias(RIGHT),
  image-independent.
- No shrinkage (w = 1): dpsi = dpsi_vis + dpsi_bias; plan = B2.unicycle_integrate(ds, dpsi).
Trained from scratch on public OpenScene human labels only. No distillation, no warm start from v6.7/v6.3 head.
FP32 only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_cncb63kin-v1"
ARM = "CNCB63KINv1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
D_MODEL = 256
N_POSE = 8
N_LAYERS = 2
BIAS_STEP_MAX = math.radians(10.0)
SIGMA_SMOOTH = math.radians(1.0)
EXPECTED_HEAD_PARAMS = 2_359_498
EXPECTED_BIAS_PARAMS = 456
EXPECTED_VIS_PARAMS = 2_359_042


def neutral_status(u: torch.Tensor) -> torch.Tensor:
    """Replace command one-hot u[..., :3] with STRAIGHT [0, 1, 0]; keep vx, vy, ax, ay, yaw_rate intact."""
    un = u.clone()
    un[..., 0] = 0.0
    un[..., 1] = 1.0
    un[..., 2] = 0.0
    return un


class CNCB63KinHead(nn.Module):
    """Command-neutral time-step kinematic head (2,359,498 params). Trained from scratch; no shrinkage (w=1)."""

    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = D_MODEL, n_pose: int = N_POSE, layers: int = N_LAYERS):
        super().__init__()
        self.c_in, self.d, self.n_pose, self.layers = int(c_in), int(d), int(n_pose), int(layers)
        # Visual decoder (same capacity as B2.KinematicHead, fed neutral_status(u))
        self.proj = nn.Linear(self.c_in, self.d)
        self.pos = nn.Parameter(torch.zeros(1, MT.GRID_H * MT.GRID_W, self.d))
        self.stat = nn.Sequential(nn.Linear(8, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.q = nn.Parameter(torch.randn(1, self.n_pose, self.d) * 0.02)
        dec = nn.TransformerDecoderLayer(self.d, 4, 4 * self.d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, self.layers)
        self.out = nn.Linear(self.d, 2)  # per step t=1..8: (a_t, b_t)
        # Additive command-odd per-step heading bias (zero-initialized at last layer)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, self.n_pose))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

    def _vis_raw(self, tok: torch.Tensor, un: torch.Tensor) -> torch.Tensor:
        mem = torch.cat([self.stat(un)[:, None], self.proj(tok) + self.pos], 1)
        h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
        return self.out(h)

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """Odd per-step command heading bias (B, 8) rad from command and vx only."""
        u = u.float()
        vx10 = u[..., 4:5] / 10.0
        z0 = torch.zeros_like(vx10)
        z = torch.cat([u[..., :3], vx10, z0], dim=-1)
        zm = torch.cat([MT.mirror_status(u)[..., :3], vx10, z0], dim=-1)
        raw = 0.5 * (self.cmd_bias(z) - self.cmd_bias(zm))
        return BIAS_STEP_MAX * torch.tanh(raw)

    def parts(
        self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (ds, dpsi_vis, dpsi_bias, dpsi), all (B, 8) fp32."""
        u = B2.mask_status_accel(u.float(), mask_accel)
        un = neutral_status(u)
        r1 = self._vis_raw(a.float(), un)
        r2 = self._vis_raw(b.float(), MT.mirror_status(un))
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi_vis = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        dpsi_bias = self.bias(u)
        dpsi = dpsi_vis + dpsi_bias
        return ds, dpsi_vis, dpsi_bias, dpsi

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        ds, _, _, dpsi = self.parts(a, b, u, mask_accel=mask_accel)
        return B2.unicycle_integrate(ds, dpsi)


class VisualCncb63Kin(nn.Module):
    """Frozen v6.3 DINOv2 trunk + CNCB63KinHead (mirror-tied, command-neutral time-step unicycle planner)."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module, head: CNCB63KinHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.combine(self.tokens(stitch), self.tokens(torch.flip(stitch, dims=[-1])), u)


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
