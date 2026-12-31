"""V63-BEV-KIN v1.1 (r33b): r33 V63-BEV-KIN v1 + r31 command-odd bias + SCR/CNCB lateral offset term.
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
