"""V63-BEV-KIN v1 (r33): Metric ground-plane lifting on frozen B2 v6.3 DINOv2 ViT-S/14 trunk.
Idea Creator's range_iter/r33_v63_bev_kin_v1_20260101.md; prototype: audit_r33/r33_v63_bev_kin_proto.py.

Zero Mars-chosen constants, augmentations, or rescales. Uses only exact vehicle camera calibration
(ELR.SAMPLE_GRID / ELR.VIS_MASK, 33x25 ego ground grid X in [0..32] m, Y in [-12..12] m, 0 learnable lift params).

Architecture (893,450 trainable head params; 0 trainable trunk or lift params):
  - Frozen B2 v6.3 DINOv2 ViT-S/14 trunk (174 tensors bit-identical) outputting 18x72 patch tokens (C=384)
    at train_zoom = input_zoom = 1.00.
  - Metric ground-plane lift via ELR.SAMPLE_GRID bilinear homography + ELR.VIS_MASK -> (B, 385, 33, 25).
  - BEV tokeniser: 1x1 Conv 385->128 + two 3x3 Conv/GroupNorm(8)/GELU blocks (second stride 3, pad (0, 1))
    -> 11x9 = 99 metric BEV tokens of dim 128 + linear projection of analytic metric coordinates
    (X_m/32, Y_m/12, (Y_m/12)^2, 1/(X_m+4)).
  - Command-neutral, mirror-tied, 2-layer Transformer cross-attention decoder (d=128, 4 heads, ff=512),
    status MLP conditioned ONLY on (vx, vy) (command and accel slots ignored).
  - Readout: ds (8), kap (1), ramp (1) integrated via differentiable unicycle (offset 0, w = 1, no shrinkage).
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

HEAD_FORMAT = "visual_v63bevkin-v1"
ARM = "V63BEVKINv1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
DROPOUT = 0.1
RAMP_SCALE = 0.005
SIGMA_SMOOTH = math.radians(1.0)
EXPECTED_HEAD_PARAMS = 893_450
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


def unicycle_plan(ds: torch.Tensor, kap: torch.Tensor, ramp: torch.Tensor) -> torch.Tensor:
    """Differentiable kinematic unicycle integrator (offset 0, w = 1).
    ds: (B, 8) positive step arc lengths [m]
    kap: (B, 1) base curvature [rad/m]
    ramp: (B, 1) curvature ramp [rad/m^2]
    Returns: plan (B, 8, 3) [x, y, heading]."""
    ds, kap, ramp = ds.float(), kap.float(), ramp.float()
    s_end = torch.cumsum(ds, dim=1)
    s_prev = F.pad(s_end[:, :-1], (1, 0), value=0.0)
    s_mid = 0.5 * (s_prev + s_end)
    th_mid = kap * s_mid + 0.5 * ramp * (s_mid ** 2)
    th_end = kap * s_end + 0.5 * ramp * (s_end ** 2)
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


class V63BevKinHead(nn.Module):
    """Metric ground-plane lifted kinematic head (893,450 trainable params; 0 learnable lift params).
    Exact fp32 mirror symmetry, command neutrality, and accel invariance by construction."""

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

    def _single_pass(self, tok_grid: torch.Tensor, vx_vy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return ds, kap, ramp

    def parts(
        self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied dual forward.
        u: (B, 8) standard repo ego status [cmd(4), vx, vy, ax, ay]. Command & accel are ignored.
        Returns (ds (B,8), kap (B,1), ramp (B,1)) in fp32."""
        u = B2.mask_status_accel(u.float(), mask_accel)
        vx_vy = u[:, 4:6]
        vx_vy_m = torch.stack([u[:, 4], -u[:, 5]], dim=1)
        ds_a, kap_a, ramp_a = self._single_pass(tok_a, vx_vy)
        ds_b, kap_b, ramp_b = self._single_pass(tok_b, vx_vy_m)
        ds = 0.5 * (ds_a + ds_b)
        kap = 0.5 * (kap_a - kap_b)
        ramp = 0.5 * (ramp_a - ramp_b)
        return ds, kap, ramp

    def combine(self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        ds, kap, ramp = self.parts(tok_a, tok_b, u, mask_accel=mask_accel)
        return unicycle_plan(ds, kap, ramp)

    def forward(self, tok_a: torch.Tensor, tok_b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        return self.combine(tok_a, tok_b, u, mask_accel=mask_accel)


class VisualV63BevKin(nn.Module):
    """Frozen B2 v6.3 DINOv2 trunk (18x72 tokens) + V63BevKinHead (metric ground-plane lifted kinematic planner)."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module, head: V63BevKinHead, mask_accel: bool = True):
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
