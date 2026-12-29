"""Azimuth-Field Planner (AFP) v1 (Idea Creator range_iter/r19_azimuth_field_planner_20261229.md, 29 Dec 2026).

Shared by adapters/visual_afp.py (Range lap / probe_grid) and kaggle_b2_v6/kernel_afp_v1/train_afp_v1.py (training).

Architecture:
  - Unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk -> 9 x 36 = 324 patch tokens of dim 384 (train_zoom = input_zoom = 1.00).
  - Fixed rig-geometry azimuth table mapping the 36 token columns (l0 | f0 | r0, symmetrised side yaw +-55.18 deg, f0 0.0 deg,
    OpenScene fx = 1545 / 4 = 386.25 at quarter scale) onto 72 symmetric azimuth bins spanning [-100, +100] deg
    (1 deg spacing within +-20 deg, 5 deg outside; exact oddness under horizontal stitch flip).
  - Learned per-row attention collapses the 9 vertical rows per column -> (B, 36, 384), then linear interpolation -> (B, 72, 384).
  - Shift-equivariant 1-D transformer over the 72 azimuth bins (2 layers, d = 256, relative bin-offset bias within a local
    window only, no absolute positional encoding) with FiLM conditioning from accel-masked ego status u = [cmd4, vx, vy, 0, 0].
  - 8 FiLM-conditioned time queries score the 72 bin features by dot product -> azimuth logits (B, 8, 72).
  - Range head MLP on pooled field + status -> positive step lengths ds_t (softplus), cumulative range r_t = cumsum(ds).
  - Exact mirror tie: average logits with reversed-bin logits of the flipped stitch & mirrored status; average softplus(ds).
  - Peak-preserving readout: local soft-argmax over +-3 bins around the argmax bin -> theta_t;
    polar plan xy_t = r_t (cos theta_t, sin theta_t); headings from polyline tangent (same as unicycle_target).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_afp-v1"
ARM = "AFPv1"
INPUT_ZOOM = 1.00

N_ROWS = MT.GRID_H          # 9
N_COLS = MT.GRID_W          # 36
N_BINS = 72
N_POSE = 8
TRUNK_DIM = MT.TRUNK_DIM    # 384

# Symmetrised OpenScene rig geometry (registry.py NAVSIM_RIG + train_b1.py K_FULL / CROP)
RIG_L0_YAW_DEG = 54.90
RIG_R0_YAW_DEG = -55.46
SIDE_YAW_DEG = 0.5 * (RIG_L0_YAW_DEG - RIG_R0_YAW_DEG)  # 55.18 deg
FX_QUARTER = 1545.0 / 4.0                                # 386.25 px at 480x270 quarter scale
L0_W, F0_W, R0_W = 272, 480, 272                         # stitch layout: 272 + 480 + 272 = 1024
STITCH_W = L0_W + F0_W + R0_W

# Local self-attention window half-width (in bins): 2 layers -> receptive field +-16 bins,
# leaving 40 exact shift-equivariant interior bins [16, 56).
ATTN_WINDOW = 8
READOUT_HALF_WIN = 3


def column_azimuths_deg() -> np.ndarray:
    """Fixed ego-frame azimuth (deg, left +) for each of the 36 token columns in the [l0 | f0 | r0] stitch.
    Exactly odd under horizontal flip: az[35 - j] == -az[j]."""
    az = np.empty(N_COLS, dtype=np.float64)
    col_w = STITCH_W / float(N_COLS)
    for j in range(N_COLS):
        u = (j + 0.5) * col_w
        if u < L0_W:
            cam_yaw = SIDE_YAW_DEG
            du = u - 0.5 * L0_W
        elif u < L0_W + F0_W:
            cam_yaw = 0.0
            du = (u - L0_W) - 0.5 * F0_W
        else:
            cam_yaw = -SIDE_YAW_DEG
            du = (u - L0_W - F0_W) - 0.5 * R0_W
        # Moving right in image (du > 0) turns right -> decreases left-positive ego azimuth
        az[j] = cam_yaw - math.degrees(math.atan2(du, FX_QUARTER))
    # Enforce exact floating-point oddness
    az = 0.5 * (az - az[::-1])
    return az


def azimuth_bins_deg() -> np.ndarray:
    """72 symmetric azimuth bin centres (deg, left +, monotonically increasing from right to left) partitioning [-100, +100]:
      - 16 bins of width 5 deg on [-100, -20]  (centres -97.5, -92.5, ..., -22.5)
      - 40 bins of width 1 deg on [-20,  +20]  (centres -19.5, -18.5, ..., +19.5)
      - 16 bins of width 5 deg on [+20, +100]  (centres +22.5, +27.5, ..., +97.5)
    Exactly odd under bin reversal: bins[71 - k] == -bins[k]."""
    neg_out = np.linspace(-97.5, -22.5, 16, dtype=np.float64)
    inner = np.linspace(-19.5, 19.5, 40, dtype=np.float64)
    pos_out = np.linspace(22.5, 97.5, 16, dtype=np.float64)
    bins = np.concatenate([neg_out, inner, pos_out])
    assert bins.shape == (N_BINS,)
    bins = 0.5 * (bins - bins[::-1])
    return bins


def column_to_bin_matrix(az_col_deg: np.ndarray | None = None, az_bin_deg: np.ndarray | None = None) -> np.ndarray:
    """(72, 36) linear interpolation matrix mapping 36 column features onto the 72 azimuth bins.
    Bins outside the camera column FOV [min(az_col), max(az_col)] receive weight 0.
    Exact mirror symmetry: W[71 - k, 35 - j] == W[k, j]."""
    if az_col_deg is None:
        az_col_deg = column_azimuths_deg()
    if az_bin_deg is None:
        az_bin_deg = azimuth_bins_deg()
    # az_col_deg is strictly decreasing (+72.7 -> -72.7)
    assert np.all(np.diff(az_col_deg) < 0), "column azimuths must be strictly decreasing"
    w = np.zeros((len(az_bin_deg), len(az_col_deg)), dtype=np.float64)
    az_max, az_min = float(az_col_deg[0]), float(az_col_deg[-1])
    for k, th in enumerate(az_bin_deg):
        if th > az_max or th < az_min:
            continue
        # Find j such that az_col[j] >= th >= az_col[j + 1]
        for j in range(len(az_col_deg) - 1):
            if az_col_deg[j] >= th >= az_col_deg[j + 1]:
                t = (az_col_deg[j] - th) / (az_col_deg[j] - az_col_deg[j + 1])
                w[k, j] = 1.0 - t
                w[k, j + 1] = t
                break
    # Enforce exact symmetry in float64 before any float32 cast
    w = 0.5 * (w + w[::-1, ::-1])
    return w


def unwrap_from_zero(theta: torch.Tensor) -> torch.Tensor:
    """Unwrap angles (..., 8) along the last axis; theta_0 is kept in (-pi, pi] (continues from start heading 0)."""
    out = [theta[..., :1]]
    for t in range(1, theta.shape[-1]):
        d = theta[..., t:t + 1] - theta[..., t - 1:t]
        d = torch.atan2(torch.sin(d), torch.cos(d))
        out.append(out[-1] + d)
    return torch.cat(out, -1)


def polyline_headings(xy: torch.Tensor) -> torch.Tensor:
    """Unwrapped polyline tangent headings (B, 8) from xy (B, 8, 2) with q_0 = (0, 0), matching unicycle_target.
    Exact mirror oddness: negating y negates psi."""
    prev = torch.cat([torch.zeros_like(xy[:, :1]), xy[:, :-1]], dim=1)
    d = xy - prev
    norm2 = d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]
    dx = torch.where(norm2 < 1e-12, d[..., 0] + 1e-6, d[..., 0])
    theta = torch.atan2(d[..., 1], dx)
    return unwrap_from_zero(theta)


def _local_soft_argmax_raw(logits: torch.Tensor, az_bin_rad: torch.Tensor, half_window: int = READOUT_HALF_WIN) -> torch.Tensor:
    """Local soft-argmax over [peak - half_window, peak + half_window] around the argmax bin.
    logits: (..., N_BINS), az_bin_rad: (N_BINS,) -> theta: (...) in radians."""
    n = logits.shape[-1]
    peak = logits.argmax(dim=-1)
    offsets = torch.arange(-half_window, half_window + 1, device=logits.device, dtype=torch.long)
    raw_idx = peak.unsqueeze(-1) + offsets
    valid = (raw_idx >= 0) & (raw_idx < n)
    idx = raw_idx.clamp(0, n - 1)
    win_logits = logits.gather(-1, idx).masked_fill(~valid, -1e9)
    win_probs = F.softmax(win_logits, dim=-1)
    win_az = az_bin_rad[idx]
    return (win_probs * win_az).sum(dim=-1)


def local_soft_argmax(logits: torch.Tensor, az_bin_rad: torch.Tensor, half_window: int = READOUT_HALF_WIN) -> torch.Tensor:
    """Mirror-exact local soft-argmax over +-half_window bins around the peak.
    Identical to _local_soft_argmax_raw whenever the argmax bin is unique, and guarantees exact oddness
    local_soft_argmax(flip(logits)) == -local_soft_argmax(logits) even on exact ties."""
    a = _local_soft_argmax_raw(logits, az_bin_rad, half_window)
    b = _local_soft_argmax_raw(torch.flip(logits, dims=[-1]), az_bin_rad, half_window)
    return 0.5 * (a - b)


def polar_to_plan(r: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Build (B, 8, 3) = (x, y, heading) from cumulative range r (B, 8) and azimuth theta (B, 8) in radians."""
    r = r.float()
    theta = theta.float()
    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    xy = torch.stack([x, y], dim=-1)
    psi = polyline_headings(xy)
    return torch.cat([xy, psi.unsqueeze(-1)], dim=-1)


def azimuth_to_bin_index(theta_rad: torch.Tensor, az_bin_rad: torch.Tensor) -> torch.Tensor:
    """Map target azimuth theta_rad (...) -> continuous bin index in [0, N_BINS - 1] by piecewise linear interpolation.
    Exact oddness: azimuth_to_bin_index(-theta) == (N_BINS - 1) - azimuth_to_bin_index(theta)."""
    n = az_bin_rad.shape[0]
    th = theta_rad.clamp(az_bin_rad[0], az_bin_rad[-1])
    hi = torch.searchsorted(az_bin_rad, th).clamp(1, n - 1)
    lo = hi - 1
    a_lo = az_bin_rad[lo]
    a_hi = az_bin_rad[hi]
    frac = (th - a_lo) / (a_hi - a_lo).clamp_min(1e-9)
    return lo.to(theta_rad.dtype) + frac


def azimuth_ce_loss(logits: torch.Tensor, theta_gt: torch.Tensor, az_bin_rad: torch.Tensor, sigma_bins: float = 1.0) -> torch.Tensor:
    """Cross-entropy on azimuth bins with a Gaussian-smoothed target (sigma = sigma_bins bins)."""
    c_gt = azimuth_to_bin_index(theta_gt.float(), az_bin_rad.float())
    k = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    diff = (k - c_gt.unsqueeze(-1)) / float(sigma_bins)
    target_probs = F.softmax(-0.5 * diff * diff, dim=-1)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


def range_log_l1_loss(r_pred: torch.Tensor, r_gt: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """L1 loss on log range."""
    return (torch.log(r_pred.float().clamp_min(eps)) - torch.log(r_gt.float().clamp_min(eps))).abs().mean()


class RelPosTransformerLayer(nn.Module):
    """1-D shift-equivariant transformer layer over azimuth bins with local windowed relative position bias and FiLM."""

    def __init__(self, d: int = 256, nhead: int = 4, dim_ff: int = 512, window: int = ATTN_WINDOW):
        super().__init__()
        assert d % nhead == 0
        self.d = d
        self.nhead = nhead
        self.dh = d // nhead
        self.window = int(window)
        self.norm1 = nn.LayerNorm(d)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(nhead, 2 * self.window + 1))
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Linear(dim_ff, d))

    def _window_rel_bias(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(n, device=device)
        diff = idx[:, None] - idx[None, :]  # (n, n)
        in_win = diff.abs() <= self.window
        clipped = diff.clamp(-self.window, self.window) + self.window
        bias = self.rel_bias[:, clipped].to(dtype)  # (nhead, n, n)
        return bias.masked_fill(~in_win.unsqueeze(0), float("-inf"))

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d), s: (B, d)
        b, n, d = x.shape
        gamma, beta = self.film(s).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        qkv = self.qkv(h).reshape(b, n, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nhead, N, dh)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        attn = attn + self._window_rel_bias(n, x.device, attn.dtype).unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class AzimuthFieldHead(nn.Module):
    """Shift-equivariant azimuth-field decoder + polar range head (~1.6M trainable parameters)."""

    def __init__(self, c_in: int = TRUNK_DIM, d: int = 256, nhead: int = 4, dim_ff: int = 512,
                 layers: int = 2, n_pose: int = N_POSE, window: int = ATTN_WINDOW):
        super().__init__()
        self.d = d
        self.n_pose = n_pose
        self.window = int(window)

        az_col = column_azimuths_deg()
        az_bin = azimuth_bins_deg()
        w_interp = column_to_bin_matrix(az_col, az_bin)
        self.register_buffer("az_col_deg", torch.tensor(az_col, dtype=torch.float32))
        self.register_buffer("az_bin_deg", torch.tensor(az_bin, dtype=torch.float32))
        self.register_buffer("az_bin_rad", torch.tensor(np.deg2rad(az_bin), dtype=torch.float32))
        self.register_buffer("w_interp", torch.tensor(w_interp, dtype=torch.float32))

        # Learned per-row attention over the 9 vertical rows (no row-to-azimuth assumption)
        self.row_attn = nn.Linear(c_in, 1)
        self.row_bias = nn.Parameter(torch.zeros(1, N_ROWS, 1, 1))

        # Bin projection & status encoder (FiLM only)
        self.in_proj = nn.Linear(c_in, d)
        self.status_enc = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))

        # 2-layer shift-equivariant 1-D transformer over the 72 azimuth bins
        self.layers = nn.ModuleList([RelPosTransformerLayer(d, nhead, dim_ff, window=window) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d)

        # 8 FiLM-conditioned time queries scoring the 72 bin features by dot product (shift-equivariant)
        self.time_q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        self.time_film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.time_film.weight)
        nn.init.zeros_(self.time_film.bias)
        self.field_proj = nn.Linear(d, d)

        # Range head: MLP on pooled field + status -> raw step lengths ds_t
        self.range_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, n_pose))

    def tokens_to_bins(self, tok: torch.Tensor) -> torch.Tensor:
        """tok: (B, 324, 384) -> bin_feat: (B, 72, 384)."""
        b, _, c = tok.shape
        grid = tok.reshape(b, N_ROWS, N_COLS, c)
        w_row = F.softmax(self.row_attn(grid) + self.row_bias, dim=1)  # (B, 9, 36, 1)
        col_feat = (w_row * grid).sum(dim=1)                            # (B, 36, 384)
        return torch.einsum("kc,bcd->bkd", self.w_interp, col_feat)     # (B, 72, 384)

    def decode_field(self, bin_feat: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift-equivariant decoder on bin_feat (B, 72, 384) and accel-masked status u (B, 8).
        Returns: logits (B, 8, 72), ds_raw (B, 8)."""
        b = bin_feat.shape[0]
        s = self.status_enc(u)
        h = self.in_proj(bin_feat)
        for layer in self.layers:
            h = layer(h, s)
        h = self.final_norm(h)
        qg, qb = self.time_film(s).chunk(2, dim=-1)
        q_u = self.time_q.expand(b, -1, -1) * (1.0 + qg.unsqueeze(1)) + qb.unsqueeze(1)
        logits = torch.einsum("btd,bkd->btk", q_u, self.field_proj(h)) / math.sqrt(self.d)
        pooled = h.mean(dim=1)
        ds_raw = self.range_head(torch.cat([pooled, s], dim=-1))
        return logits, ds_raw

    def forward(self, tok: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bin_feat = self.tokens_to_bins(tok)
        return self.decode_field(bin_feat, u)


class VisualAfp(nn.Module):
    """Mirror-tied Azimuth-Field Planner (AFP v1).
    Ties logits by reversing bins on the flipped branch and averaging; ties step lengths by averaging softplus(ds_raw).
    Exact mirror oddness (0.0) for any weights by construction."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module | None, head: AzimuthFieldHead, mask_accel: bool = True):
        super().__init__()
        self.trunk = trunk
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tied_outputs(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """From trunk tokens of S (a) and F S (b), and status u (B, 8):
        returns (logits (B,8,72), ds (B,8), r (B,8), theta (B,8), plan (B,8,3))."""
        u = B2.mask_status_accel(u, self.mask_accel)
        l1, ds1 = self.head(a.float(), u)
        l2, ds2 = self.head(b.float(), MT.mirror_status(u))
        logits = 0.5 * (l1.float() + torch.flip(l2.float(), dims=[-1]))
        ds = 0.5 * (F.softplus(ds1.float()) + F.softplus(ds2.float()))
        r = torch.cumsum(ds, dim=1)
        theta = local_soft_argmax(logits, self.head.az_bin_rad)
        plan = polar_to_plan(r, theta)
        return logits, ds, r, theta, plan

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.tied_outputs(a, b, u)[4]

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)
