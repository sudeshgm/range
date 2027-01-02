"""r40 BEV-KIN-REC v1 (Branch A): Frozen B2 v6.3 DINOv2 ViT-S/14 trunk +
two-query metric-BEV decoder + differentiable cubic Hermite lateral recovery.

Preregistration: gpu_jobs/mars-three/r40/PREREG_r40.md.
All constants are derived from public OpenScene training data or kinematics:
  - K_SCALE = 0.135 rad/m (public train moving max |kap4| = 0.135355 rad/m)
  - RAMP_SCALE = 0.005 rad/m^2
  - E_LAT_MAX = 3.0 m (max |dlat| in PERTURB_R40)
  - E_YAW_MAX = radians(10.0) (max |dyaw| in PERTURB_R40)
  - T_REC = 3.0 s (Hermite recovery horizon, step index 5 at dt = 0.5 s)
  - L_FLOOR = 4.5 m (T_REC * move_vx_min = 3.0 * 1.5 m/s)

Exact fp32 mirror symmetry, mask_accel = True, zero scene-specific constants.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_v63bevkin11_model as BEVKIN11

HEAD_FORMAT = "visual_r40bevkinrec-v1"
ARM = "R40BEVKINREC_v1_A"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
DROPOUT = 0.1

K_SCALE = 0.135               # rad/m, public train moving max |kap4|
RAMP_SCALE = 0.005            # rad/m^2
E_LAT_MAX = 3.0               # m, max |dlat| in PERTURB_R40
E_YAW_MAX = math.radians(10.0)  # rad, max |dyaw| in PERTURB_R40
T_REC = 3.0                   # s, recovery horizon (step index 5 at dt = 0.5 s)
T_REC_IDX = 5                 # 0-based index for t = 3.0 s (steps at 0.5..4.0 s)
L_FLOOR = 4.5                 # m, T_REC * move_vx_min (3.0 * 1.5)
BIAS_STEP_MAX = math.radians(10.0)
SIGMA_SMOOTH = math.radians(1.0)
CALIBRATION_SOURCE = BEVKIN11.CALIBRATION_SOURCE
CALIBRATION_CONSTANTS = dict(BEVKIN11.CALIBRATION_CONSTANTS)


def build_query_memory_mask(H: int = 11, W: int = 9) -> torch.Tensor:
    """Boolean mask (2, H*W) for TransformerDecoder memory_mask (True = masked out).
    Grid xs = linspace(1, 31, 11):
      - q_road (row 0): attends to forward BEV X = 4..32 m (rows 1..10, i.e., x >= 4 m).
      - q_ego  (row 1): attends to near-field BEV X = 0..16 m (rows 0..5, i.e., x <= 16 m).
    Both masks are symmetric across Y (columns), preserving exact mirror symmetry."""
    xs = torch.linspace(1.0, 31.0, H)
    mask = torch.zeros((2, H, W), dtype=torch.bool)
    mask[0, xs < 4.0, :] = True
    mask[1, xs > 16.0, :] = True
    return mask.reshape(2, H * W)


def hermite_heading_recovery(
    s: torch.Tensor,
    L: torch.Tensor,
    e_lat: torch.Tensor,
    e_yaw: torch.Tensor,
) -> torch.Tensor:
    """Differentiable cubic Hermite heading profile cancelling initial offset (e_lat, e_yaw)
    over arc length L:
      u = clamp(s / L, 0, 1)
      w1(u) = 3u^2 - 2u^3         (smoothstep: 0 -> 1, turns out heading error)
      w2(u) = 6u(1 - u)           (derivative of smoothstep: 0 -> 1.5 -> 0, lateral return)
      dpsi_rec(s) = -e_yaw * w1(u) - (e_lat / L) * w2(u).
    """
    u = (s / L).clamp(0.0, 1.0)
    w1 = u * u * (3.0 - 2.0 * u)
    w2 = 6.0 * u * (1.0 - u)
    return -e_yaw * w1 - (e_lat / L) * w2


def integrate_hermite_unicycle(
    ds: torch.Tensor,
    kap_road: torch.Tensor,
    ramp_road: torch.Tensor,
    e_lat: torch.Tensor | None = None,
    e_yaw: torch.Tensor | None = None,
    dpsi_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Midpoint unicycle integration of road curvature + cubic Hermite lateral recovery + command bias.
    Inputs:
      ds: (B, 8) positive arc lengths
      kap_road, ramp_road: (B,)
      e_lat, e_yaw: optional (B,) ego offset estimates in m and rad
      dpsi_bias: optional (B, 8) per-step heading bias increments in rad
    Returns: (B, 8, 3) plan [x, y, psi]."""
    ds = ds.float()
    kap = kap_road.float().unsqueeze(1)
    ramp = ramp_road.float().unsqueeze(1)
    s_end = torch.cumsum(ds, dim=1)
    s_prev = F.pad(s_end[:, :-1], (1, 0), value=0.0)
    s_mid = 0.5 * (s_prev + s_end)

    th_end = kap * s_end + 0.5 * ramp * (s_end * s_end)
    th_mid = kap * s_mid + 0.5 * ramp * (s_mid * s_mid)

    if e_lat is not None and e_yaw is not None:
        L = s_end[:, T_REC_IDX:T_REC_IDX + 1].clamp(min=L_FLOOR)
        el = e_lat.float().unsqueeze(1)
        ey = e_yaw.float().unsqueeze(1)
        th_end = th_end + hermite_heading_recovery(s_end, L, el, ey)
        th_mid = th_mid + hermite_heading_recovery(s_mid, L, el, ey)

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


class R40BevKinRecHead(nn.Module):
    """BEV-KIN-REC v1 head: calibration-only metric BEV lift with optional valid-warp VIS_MASK gating,
    two command-neutral cross-attention queries (q_road, q_ego), factored road-curvature and ego-offset
    readouts, additive command-odd bias, and cubic Hermite lateral-recovery integration."""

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

        # Fixed calibration-only lift & analytic metric coordinates (0 learnable lift params)
        self.register_buffer("sample_grid", ELR.SAMPLE_GRID.clone(), persistent=False)        # (1, 33, 25, 2)
        self.register_buffer("vis_mask", ELR.VIS_MASK.clone(), persistent=False)              # (1, 1, 33, 25)
        self.register_buffer("bev_coords", BEVKIN11.build_metric_bev_coords(11, 9), persistent=False)
        self.register_buffer("query_mem_mask", build_query_memory_mask(11, 9), persistent=False)

        # BEV tokeniser: 1x1 385->128 + two 3x3 Conv/GN(8)/GELU blocks -> 11x9 = 99 metric BEV tokens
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

        # Ego status (vx, vy only; command and accel masked out) + two dedicated queries
        self.ego_enc = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.query_emb = nn.Parameter(torch.zeros(1, 2, self.d_model))
        nn.init.normal_(self.query_emb, mean=0.0, std=0.02)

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
        self.out_norm = nn.LayerNorm(self.d_model)

        # Factored readouts
        self.ds_head = nn.Linear(self.d_model, 8)
        self.curv_head = nn.Linear(self.d_model, 2)        # raw_k, raw_r from h_road
        self.ego_offset_head = nn.Linear(self.d_model, 2)  # raw_elat, raw_eyaw from h_ego
        nn.init.zeros_(self.ego_offset_head.weight)
        nn.init.zeros_(self.ego_offset_head.bias)

        # Additive command-odd heading bias (456 params, 0 on STRAIGHT)
        self.cmd_bias = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 8),
        )
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

    def _lift_tokens(
        self,
        patch_grid: torch.Tensor,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Lift (B, 384, 18, 72) patch grid to 99 metric BEV tokens (B, 99, D_MODEL)."""
        B = patch_grid.shape[0]
        grid = self.sample_grid.expand(B, -1, -1, -1)
        vis = self.vis_mask.expand(B, -1, -1, -1)
        if bev_valid_mask is not None:
            vis = vis * bev_valid_mask.float().clamp(0.0, 1.0)
        bev = F.grid_sample(
            patch_grid.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        bev = bev * vis
        x = torch.cat([bev, vis], dim=1)
        h = self.bev_conv(self.in_proj(x))  # (B, D, 11, 9)
        tokens = h.flatten(2).transpose(1, 2)  # (B, 99, D)
        coords = self.bev_coords.flatten(2).transpose(1, 2)  # (1, 99, 4)
        return tokens + self.coord_proj(coords)

    def _decode(
        self,
        patch_grid: torch.Tensor,
        vx_vy: torch.Tensor,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (h_road, h_ego), each (B, D_MODEL)."""
        mem = self._lift_tokens(patch_grid, bev_valid_mask=bev_valid_mask)
        ego = self.ego_enc(vx_vy.float() / 10.0).unsqueeze(1)  # (B, 1, D)
        tgt = ego + self.query_emb.expand(patch_grid.shape[0], -1, -1)  # (B, 2, D)
        h = self.out_norm(self.decoder(tgt, mem, memory_mask=self.query_mem_mask))
        return h[:, 0], h[:, 1]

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
        self,
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        u: torch.Tensor,
        mask_accel: bool = True,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact mirror-tied factored outputs."""
        _ = mask_accel  # accel is never read by this head
        u = u.float()
        vx_vy_a = u[:, 4:6]
        vx_vy_b = torch.stack([u[:, 4], -u[:, 5]], dim=1)
        vm_b = None if bev_valid_mask is None else torch.flip(bev_valid_mask, dims=[-1])

        h_road_a, h_ego_a = self._decode(tok_a, vx_vy_a, bev_valid_mask=bev_valid_mask)
        h_road_b, h_ego_b = self._decode(tok_b, vx_vy_b, bev_valid_mask=vm_b)

        ds = F.softplus(0.5 * (self.ds_head(h_road_a) + self.ds_head(h_road_b))) + 1e-4

        c_a = self.curv_head(h_road_a)
        c_b = self.curv_head(h_road_b)
        kap_road = K_SCALE * torch.tanh(0.5 * (c_a[:, 0] - c_b[:, 0]))
        ramp_road = RAMP_SCALE * torch.tanh(0.5 * (c_a[:, 1] - c_b[:, 1]))

        e_a = self.ego_offset_head(h_ego_a)
        e_b = self.ego_offset_head(h_ego_b)
        e_lat = E_LAT_MAX * torch.tanh(0.5 * (e_a[:, 0] - e_b[:, 0]))
        e_yaw = E_YAW_MAX * torch.tanh(0.5 * (e_a[:, 1] - e_b[:, 1]))

        dpsi_bias = self.bias(u)
        return {
            "ds": ds,
            "kap_road": kap_road,
            "ramp_road": ramp_road,
            "e_lat": e_lat,
            "e_yaw": e_yaw,
            "dpsi_bias": dpsi_bias,
        }

    def combine(
        self,
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        u: torch.Tensor,
        mask_accel: bool = True,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = self.parts(tok_a, tok_b, u, mask_accel=mask_accel, bev_valid_mask=bev_valid_mask)
        return integrate_hermite_unicycle(
            p["ds"], p["kap_road"], p["ramp_road"], p["e_lat"], p["e_yaw"], p["dpsi_bias"]
        )

    def forward(
        self,
        tok_a: torch.Tensor,
        tok_b: torch.Tensor,
        u: torch.Tensor,
        mask_accel: bool = True,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.combine(tok_a, tok_b, u, mask_accel=mask_accel, bev_valid_mask=bev_valid_mask)


class VisualR40BevKinRec(nn.Module):
    """Frozen B2 v6.3 DINOv2 ViT-S/14 trunk + R40BevKinRecHead (exact fp32 mirror tie)."""

    def __init__(self, trunk: nn.Module, head: R40BevKinRecHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return BEVKIN11.extract_v63_patch_grid(self.trunk, x)

    def combine(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        u: torch.Tensor,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel, bev_valid_mask=bev_valid_mask)

    def forward(
        self,
        stitch: torch.Tensor,
        u: torch.Tensor,
        bev_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.combine(
            self.tokens(stitch),
            self.tokens(torch.flip(stitch, dims=[-1])),
            u,
            bev_valid_mask=bev_valid_mask,
        )
