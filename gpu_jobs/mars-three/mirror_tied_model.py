"""B1 mirror-tied planner: the model classes, shared by adapters/mirror_tied.py (Range lap) and kaggle_b1/train_b1.py (training).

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
