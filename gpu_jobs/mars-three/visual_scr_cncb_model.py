"""SCR-CNCB v1: SCR v1 with a command-neutral visual path and a scene-independent command curvature bias.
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
