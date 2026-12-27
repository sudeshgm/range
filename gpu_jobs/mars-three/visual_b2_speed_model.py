"""B2 v6.10: frozen KinematicHead plus a learned, mirror-tied speed scale that retimes the plan along its own path."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

SPEED_RETIME = "path_retime_v1"
SPEED_LOG_RANGE = math.log(1.25)


def retime_steps(ds: torch.Tensor, dpsi: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ds, dpsi (B, 8), g (B,). New cumulative arcs are g * old cumulative arcs; heading is read off the old
    heading-vs-arc polyline at those arcs. Past the old end, the last segment's curvature is extended."""
    z = torch.zeros_like(ds[:, :1])
    A = torch.cat([z, torch.cumsum(ds, 1)], 1)
    H = torch.cat([z, torch.cumsum(dpsi, 1)], 1)
    tgt = A[:, 1:] * g[:, None]
    i = torch.searchsorted(A.detach().contiguous(), tgt.detach().contiguous()).clamp(1, ds.shape[1])
    a0, a1 = A.gather(1, i - 1), A.gather(1, i)
    h0, h1 = H.gather(1, i - 1), H.gather(1, i)
    h = h0 + (tgt - a0) / (a1 - a0).clamp(min=1e-6) * (h1 - h0)
    return torch.diff(torch.cat([z, tgt], 1), dim=1), torch.diff(torch.cat([z, h], 1), dim=1)


class SpeedKinematicHead(B2.KinematicHead):
    def __init__(self, c_in: int = MT.TRUNK_DIM, d: int = 256, n_pose: int = 8, layers: int = 2):
        super().__init__(c_in, d, n_pose, layers)
        self.speed = nn.Linear(d + 1, 1)
        nn.init.zeros_(self.speed.weight)
        nn.init.zeros_(self.speed.bias)

    def forward_speed(self, tok: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mem = torch.cat([self.stat(u)[:, None], self.proj(tok) + self.pos], 1)
            h = self.dec(self.q.expand(tok.shape[0], -1, -1), mem)
            o = self.out(h)
        f = torch.cat([h.float().mean(1), u[:, 4:5].float() / 10.0], 1)
        with torch.autocast(device_type=f.device.type, enabled=False):
            zz = self.speed(f)[:, 0]
        return o, zz


class VisualB2Speed(B2.VisualB2Kinematic):
    def speed_scale(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return torch.exp(SPEED_LOG_RANGE * torch.tanh(0.5 * (z1.float() + z2.float())))

    def steps_and_scale(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor):
        u = B2.mask_status_accel(u, self.mask_accel)
        r1, z1 = self.head.forward_speed(a.float(), u)
        r2, z2 = self.head.forward_speed(b.float(), MT.mirror_status(u))
        ds = 0.5 * (F.softplus(r1[..., 0].float()) + F.softplus(r2[..., 0].float()))
        dpsi = 0.5 * (r1[..., 1].float() - r2[..., 1].float())
        g = self.speed_scale(z1, z2)
        return ds, dpsi, g

    def tied_steps(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ds, dpsi, g = self.steps_and_scale(a, b, u)
        with torch.autocast(device_type=ds.device.type, enabled=False):
            return retime_steps(ds, dpsi, g)
