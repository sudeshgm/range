"""DEL-S v1 (r25): frozen DINOv2 ViT-S/14 ego-lift with a spatial readout.

Spec: Idea Creator's range_iter/r25_dino_ego_lift_spatial_readout_20261231.md.
Prototype: audit_r25/r25_proto.py.

- Encoder: public timm vit_small_patch14_dinov2.lvd142m (Apache-2.0), frozen. Input 252 x 1008, patch tokens 18 x 72 x 384.
- 1 x 1 conv 384 -> 64, then the ELR ego ground lift (forward 0..32 m, lateral -12..12 m, step 1 m) plus visibility.
- BEV convs: 65 -> 64 3x3, 64 -> 64 3x3, GroupNorm(8), GELU, no stride.
- Readout: adaptive average pool to 5 x 4, flatten 1280, Linear 128, GELU. Status MLP 64. Head input 192.
- Outputs ds (8), kap, ramp. No offset. Bounded odd command bias on kap. Mirror tie.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_elr_model as ELR

HEAD_FORMAT = "visual_dels-v1"
ARM = "DELSv1"
ENCODER_MODEL = MT.TRUNK_MODEL
ENCODER_LICENCE = "apache-2.0"
INPUT_ZOOM = 1.00
TOKEN_SHAPE = (384, 18, 72)
POOL_HW = (5, 4)


def disable_flash_attention() -> None:
    """Use SDPA math / mem-efficient kernels or eager attention, never FlashAttention."""
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)


class VisualDels(nn.Module):
    def __init__(self, pretrained: bool = True, pretrained_file: str | None = None, mask_accel: bool = True):
        super().__init__()
        import timm

        self.mask_accel = bool(mask_accel)
        self.symmetric = True
        overlay = {"file": str(pretrained_file)} if pretrained_file else {}
        self.vit = timm.create_model(
            ENCODER_MODEL,
            pretrained=bool(pretrained),
            pretrained_cfg_overlay=overlay,
            img_size=(MT.TRUNK_H, MT.TRUNK_W),
            num_classes=0,
        )
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()
        self.red = nn.Conv2d(384, 64, 1)
        self.bev = nn.Sequential(
            nn.Conv2d(65, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.spatial = nn.Sequential(nn.Linear(64 * POOL_HW[0] * POOL_HW[1], 128), nn.GELU())
        self.stat = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64))
        self.ds = nn.Linear(192, 8)
        nn.init.constant_(self.ds.bias, ELR.DS_INIT_BIAS)
        self.curv = nn.Linear(192, 2)
        nn.init.zeros_(self.curv.weight)
        nn.init.zeros_(self.curv.bias)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)
        self.register_buffer("sample_grid", ELR.SAMPLE_GRID.clone(), persistent=False)
        self.register_buffer("vis_mask", ELR.VIS_MASK.clone(), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vit.eval()
        return self

    def tokens(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: (B, 3, 256, 1024) in [0, 1] -> patch-token map (B, 384, 18, 72), no grad through the frozen backbone."""
        disable_flash_attention()
        x = MT.stitch_to_trunk_input(x01)
        with torch.no_grad():
            t = self.vit.forward_features(x)
        t = t[:, self.vit.num_prefix_tokens:, :]
        b = t.shape[0]
        return t.transpose(1, 2).reshape(b, 384, 18, 72)

    def bev_feats_from_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        f = self.red(tok.float())
        g = self.sample_grid.to(dtype=f.dtype, device=f.device).expand(f.shape[0], -1, -1, -1)
        s = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        v = self.vis_mask.to(dtype=s.dtype, device=s.device).expand(f.shape[0], -1, -1, -1)
        return self.bev(torch.cat([s, v], 1))

    def bev_vec_from_tokens(self, tok: torch.Tensor) -> torch.Tensor:
        b = self.bev_feats_from_tokens(tok)
        return self.spatial(F.adaptive_avg_pool2d(b, POOL_HW).flatten(1)).float()

    def bev_feats(self, x01: torch.Tensor) -> torch.Tensor:
        return self.bev_feats_from_tokens(self.tokens(x01))

    def bev_vec(self, x01: torch.Tensor) -> torch.Tensor:
        return self.bev_vec_from_tokens(self.tokens(x01))

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        u = u.float()
        um = MT.mirror_status(u)
        vx = u[..., 4:5] / 10.0
        z = torch.cat([u[..., :3], vx, torch.zeros_like(vx)], -1)
        zm = torch.cat([um[..., :3], vx, torch.zeros_like(vx)], -1)
        return ELR.BIAS_MAX * torch.tanh(0.5 * (self.cmd_bias(z) - self.cmd_bias(zm)))

    def _one_from_bev(self, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = B2.mask_status_accel(u.float(), self.mask_accel)
        h = torch.cat([b.float(), self.stat(u[:, 4:8])], -1)
        ds = F.softplus(self.ds(h))
        c = ELR.K_SCALE * self.curv(h)
        return ds, c[:, :1], c[:, 1:]

    def parts_from_bev(self, b_a, b_b, u, use_bias: bool = True):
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

    def forward(self, x01: torch.Tensor, u: torch.Tensor, use_bias: bool = True) -> torch.Tensor:
        b_a = self.bev_vec(x01)
        b_b = self.bev_vec(torch.flip(x01, dims=[-1]))
        ds, kap, ramp = self.parts_from_bev(b_a, b_b, u, use_bias=use_bias)
        return ELR.plan(ds, kap, ramp)

    def forward_from_tokens(self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, use_bias: bool = True) -> torch.Tensor:
        ds, kap, ramp = self.parts_from_bev(self.bev_vec_from_tokens(tok_a), self.bev_vec_from_tokens(tok_b), u, use_bias=use_bias)
        return ELR.plan(ds, kap, ramp)


curve_target = ELR.curve_target
plan = ELR.plan
wrapped_jump_deg = ELR.wrapped_jump_deg
