"""Azimuth-Field Planner (AFP) v1.1 (Idea Creator range_iter/r19b_azimuth_field_planner_v1_1_20261229.md, 29 Dec 2026).

Shared by adapters/visual_afp.py (Range lap / probe_grid) and kaggle_b2_v6/kernel_afp_v1_1/train_afp_v1_1.py (training).

Architecture (v1.1):
  - Unchanged frozen B2 v6.3 DINOv2 ViT-S/14 trunk -> 9 x 36 = 324 patch tokens of dim 384 (train_zoom = input_zoom = 1.00).
  - Fixed rig-geometry azimuth table mapping the 36 token columns (l0 | f0 | r0, symmetrised side yaw +-55.18 deg, f0 0.0 deg,
    OpenScene fx = 1545 / 4 = 386.25 at quarter scale) onto 140 uniform 1 deg azimuth bins from -69.5 to +69.5 deg
    (all inside the +-72.7 deg column span; exact oddness under horizontal stitch flip).
  - Learned per-row attention collapses the 9 vertical rows per column -> (B, 36, 384), then linear interpolation -> (B, 140, 384).
  - 1-D transformer over all 140 azimuth bins (2 layers, d = 256, full attention with relative bin-offset bias clamped to +-70,
    no absolute positional encoding) with FiLM conditioning from accel-masked ego status u = [cmd4, vx, vy, 0, 0].
  - 8 FiLM-conditioned time queries score the 140 bin features by dot product + zero-initialised ego-frame command prior
    Linear(d, 8 * 140)(s) added to logits before the mirror average.
  - Range head MLP on pooled field + status -> positive step lengths ds_t (softplus), cumulative range r_t = cumsum(ds).
  - Exact mirror tie: average logits with reversed-bin logits of the flipped stitch & mirrored status; average softplus(ds).
  - Coupled readout (fp32 / float64, autocast off):
      theta_pk = local_soft_argmax(logits, az_bin_rad, half_window=3)
      s = r / r[:, -1:].clamp_min(1e-3); M = stack([1, s, s^2], -1); w = r
      coef = solve(M^T W M + 1e-4 I, M^T W theta_pk) in float64; theta = M coef
      plan = polar_to_plan(r, theta)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_afp-v1.1"
ARM = "AFPv1.1"
INPUT_ZOOM = 1.00

N_ROWS = MT.GRID_H          # 9
N_COLS = MT.GRID_W          # 36
N_BINS = 140                # uniform 1 deg bins from -69.5 to +69.5 deg
N_POSE = 8
TRUNK_DIM = MT.TRUNK_DIM    # 384

# Symmetrised OpenScene rig geometry (registry.py NAVSIM_RIG + train_b1.py K_FULL / CROP)
RIG_L0_YAW_DEG = 54.90
RIG_R0_YAW_DEG = -55.46
SIDE_YAW_DEG = 0.5 * (RIG_L0_YAW_DEG - RIG_R0_YAW_DEG)  # 55.18 deg
FX_QUARTER = 1545.0 / 4.0                                # 386.25 px at 480x270 quarter scale
L0_W, F0_W, R0_W = 272, 480, 272                         # stitch layout: 272 + 480 + 272 = 1024
STITCH_W = L0_W + F0_W + R0_W

# Full attention over all 140 bins with relative offset clamped to +-70
REL_BIAS_MAX = 70
READOUT_HALF_WIN = 3
FIT_RIDGE = 1e-4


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
        az[j] = cam_yaw - math.degrees(math.atan2(du, FX_QUARTER))
    az = 0.5 * (az - az[::-1])
    return az


def azimuth_bins_deg() -> np.ndarray:
    """140 uniform 1 deg azimuth bin centres (deg, left +, monotonically increasing from -69.5 to +69.5 deg).
    All bins lie inside the +-72.7 deg camera column span. Exactly odd under bin reversal: bins[139 - k] == -bins[k]."""
    bins = np.arange(-69.5, 70.0, 1.0, dtype=np.float64)
    assert bins.shape == (N_BINS,)
    bins = 0.5 * (bins - bins[::-1])
    return bins


def column_to_bin_matrix(az_col_deg: np.ndarray | None = None, az_bin_deg: np.ndarray | None = None) -> np.ndarray:
    """(140, 36) linear interpolation matrix mapping 36 column features onto the 140 azimuth bins.
    Exact mirror symmetry: W[139 - k, 35 - j] == W[k, j]."""
    if az_col_deg is None:
        az_col_deg = column_azimuths_deg()
    if az_bin_deg is None:
        az_bin_deg = azimuth_bins_deg()
    assert np.all(np.diff(az_col_deg) < 0), "column azimuths must be strictly decreasing"
    w = np.zeros((len(az_bin_deg), len(az_col_deg)), dtype=np.float64)
    az_max, az_min = float(az_col_deg[0]), float(az_col_deg[-1])
    for k, th in enumerate(az_bin_deg):
        if th > az_max or th < az_min:
            continue
        for j in range(len(az_col_deg) - 1):
            if az_col_deg[j] >= th >= az_col_deg[j + 1]:
                t = (az_col_deg[j] - th) / (az_col_deg[j] - az_col_deg[j + 1])
                w[k, j] = 1.0 - t
                w[k, j + 1] = t
                break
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
    """Local soft-argmax over [peak - half_window, peak + half_window] around the argmax bin."""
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
    """Mirror-exact local soft-argmax over +-half_window bins around the peak."""
    a = _local_soft_argmax_raw(logits, az_bin_rad, half_window)
    b = _local_soft_argmax_raw(torch.flip(logits, dims=[-1]), az_bin_rad, half_window)
    return 0.5 * (a - b)


def coupled_quadratic_fit(r: torch.Tensor, theta_pk: torch.Tensor, ridge: float = FIT_RIDGE) -> torch.Tensor:
    """Coupled readout: weighted quadratic fit of peak azimuths against normalised range s = r / r_4, weighted by w = r.
    Computed in float64 with autocast off (matches audit_afp/oracle.py). Mirror-exact (negating theta_pk negates output).
    r, theta_pk: (B, 8) -> theta: (B, 8) float32."""
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        r64 = r.double()
        th64 = theta_pk.double()
        s = r64 / r64[:, -1:].clamp_min(1e-3)
        m = torch.stack([torch.ones_like(s), s, s * s], dim=-1)          # (B, 8, 3)
        mw = m * r64.unsqueeze(-1)                                        # (B, 8, 3)
        eye = torch.eye(3, dtype=torch.float64, device=r.device).unsqueeze(0)
        lhs = torch.matmul(mw.transpose(1, 2), m) + float(ridge) * eye    # (B, 3, 3)
        rhs = torch.matmul(mw.transpose(1, 2), th64.unsqueeze(-1))        # (B, 3, 1)
        coef = torch.linalg.solve(lhs, rhs)                               # (B, 3, 1)
        return torch.matmul(m, coef)[..., 0].float()


def polar_to_plan(r: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Build (B, 8, 3) = (x, y, heading) from cumulative range r (B, 8) and azimuth theta (B, 8) in radians."""
    r = r.float()
    theta = theta.float()
    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    xy = torch.stack([x, y], dim=-1)
    psi = polyline_headings(xy)
    return torch.cat([xy, psi.unsqueeze(-1)], dim=-1)


def coupled_readout(logits: torch.Tensor, r: torch.Tensor, az_bin_rad: torch.Tensor,
                    half_window: int = READOUT_HALF_WIN, ridge: float = FIT_RIDGE) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full AFP v1.1 readout in fp32/float64 (autocast off): returns (theta_pk, theta_fit, plan)."""
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        theta_pk = local_soft_argmax(logits.float(), az_bin_rad.float(), half_window=half_window)
        theta = coupled_quadratic_fit(r.float(), theta_pk, ridge=ridge)
        plan = polar_to_plan(r.float(), theta)
        return theta_pk, theta, plan


def oracle_readout_plan(y: torch.Tensor, az_bin_rad: torch.Tensor) -> torch.Tensor:
    """Pass ideal Gaussian logits of labels y (N, 8, 3) + label range through the v1.1 coupled readout (audit_afp/oracle.py)."""
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        y = y.float()
        az = az_bin_rad.to(device=y.device, dtype=torch.float32)
        th = torch.atan2(y[..., 1], y[..., 0])
        r = y[..., :2].norm(dim=-1)
        c = azimuth_to_bin_index(th, az)
        k = torch.arange(len(az), device=y.device, dtype=torch.float32)
        logits = -0.5 * (k - c.unsqueeze(-1)) ** 2
        _th_pk, _th, plan = coupled_readout(logits, r, az)
        return plan


def readout_jump_deg(p: torch.Tensor) -> dict:
    """Step-to-step heading jump |diff(step heading)| in deg: median and p95 (audit_afp/proto.py jm)."""
    p = p.float().cpu()
    if p.shape[0] == 0:
        return {"median_deg": None, "p95_deg": None}
    q = torch.cat([torch.zeros(p.shape[0], 1, 3), p], dim=1)
    d = q[:, 1:, :2] - q[:, :-1, :2]
    hd = torch.rad2deg(torch.atan2(d[..., 1], d[..., 0]))
    x = (hd[:, 1:] - hd[:, :-1]).abs().flatten()
    qv = torch.quantile(x, torch.tensor([0.5, 0.95]))
    return {"median_deg": float(qv[0]), "p95_deg": float(qv[1])}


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
    """1-D transformer layer over all 140 azimuth bins with full attention, clamped relative position bias (+-70), and FiLM."""

    def __init__(self, d: int = 256, nhead: int = 4, dim_ff: int = 512, max_rel: int = REL_BIAS_MAX):
        super().__init__()
        assert d % nhead == 0
        self.d = d
        self.nhead = nhead
        self.dh = d // nhead
        self.max_rel = int(max_rel)
        self.norm1 = nn.LayerNorm(d)
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(nhead, 2 * self.max_rel + 1))
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, dim_ff), nn.GELU(), nn.Linear(dim_ff, d))

    def _rel_bias(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(n, device=device)
        diff = (idx[:, None] - idx[None, :]).clamp(-self.max_rel, self.max_rel) + self.max_rel
        return self.rel_bias[:, diff].to(dtype)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        gamma, beta = self.film(s).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        qkv = self.qkv(h).reshape(b, n, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        attn = attn + self._rel_bias(n, x.device, attn.dtype).unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class AzimuthFieldHead(nn.Module):
    """AFP v1.1 head: 140 uniform 1 deg bins, full-attention relative-bias 1-D transformer, zero-init ego-frame command prior,
    and polar range head (~2.1 M trainable parameters)."""

    def __init__(self, c_in: int = TRUNK_DIM, d: int = 256, nhead: int = 4, dim_ff: int = 512,
                 layers: int = 2, n_pose: int = N_POSE, max_rel: int = REL_BIAS_MAX):
        super().__init__()
        self.d = d
        self.n_pose = n_pose
        self.max_rel = int(max_rel)

        az_col = column_azimuths_deg()
        az_bin = azimuth_bins_deg()
        w_interp = column_to_bin_matrix(az_col, az_bin)
        self.register_buffer("az_col_deg", torch.tensor(az_col, dtype=torch.float32))
        self.register_buffer("az_bin_deg", torch.tensor(az_bin, dtype=torch.float32))
        self.register_buffer("az_bin_rad", torch.tensor(np.deg2rad(az_bin), dtype=torch.float32))
        self.register_buffer("w_interp", torch.tensor(w_interp, dtype=torch.float32))

        self.row_attn = nn.Linear(c_in, 1)
        self.row_bias = nn.Parameter(torch.zeros(1, N_ROWS, 1, 1))

        self.in_proj = nn.Linear(c_in, d)
        self.status_enc = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))

        self.layers = nn.ModuleList([RelPosTransformerLayer(d, nhead, dim_ff, max_rel=max_rel) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d)

        self.time_q = nn.Parameter(torch.randn(1, n_pose, d) * 0.02)
        self.time_film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.time_film.weight)
        nn.init.zeros_(self.time_film.bias)
        self.field_proj = nn.Linear(d, d)

        # Zero-initialised ego-frame command prior: Linear(d, 8 * 140)(s) added to logits before mirror average
        self.cmd_prior = nn.Linear(d, n_pose * N_BINS)
        nn.init.zeros_(self.cmd_prior.weight)
        nn.init.zeros_(self.cmd_prior.bias)

        self.range_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, n_pose))

    def tokens_to_bins(self, tok: torch.Tensor) -> torch.Tensor:
        """tok: (B, 324, 384) -> bin_feat: (B, 140, 384)."""
        b, _, c = tok.shape
        grid = tok.reshape(b, N_ROWS, N_COLS, c)
        w_row = F.softmax(self.row_attn(grid) + self.row_bias, dim=1)
        col_feat = (w_row * grid).sum(dim=1)
        return torch.einsum("kc,bcd->bkd", self.w_interp, col_feat)

    def decode_field(self, bin_feat: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoder on bin_feat (B, 140, 384) and accel-masked status u (B, 8).
        Returns: logits (B, 8, 140), ds_raw (B, 8)."""
        b = bin_feat.shape[0]
        s = self.status_enc(u)
        h = self.in_proj(bin_feat)
        for layer in self.layers:
            h = layer(h, s)
        h = self.final_norm(h)
        qg, qb = self.time_film(s).chunk(2, dim=-1)
        q_u = self.time_q.expand(b, -1, -1) * (1.0 + qg.unsqueeze(1)) + qb.unsqueeze(1)
        logits = torch.einsum("btd,bkd->btk", q_u, self.field_proj(h)) / math.sqrt(self.d)
        prior = self.cmd_prior(s).reshape(b, self.n_pose, N_BINS)
        logits = logits + prior
        pooled = h.mean(dim=1)
        ds_raw = self.range_head(torch.cat([pooled, s], dim=-1))
        return logits, ds_raw

    def forward(self, tok: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bin_feat = self.tokens_to_bins(tok)
        return self.decode_field(bin_feat, u)


class VisualAfp(nn.Module):
    """Mirror-tied Azimuth-Field Planner (AFP v1.1).
    Ties logits by reversing bins on the flipped branch and averaging; ties step lengths by averaging softplus(ds_raw);
    runs the coupled quadratic readout in fp32/float64 with autocast off. Exact mirror oddness (0.0) for any weights."""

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
        returns (logits (B,8,140), ds (B,8), r (B,8), theta (B,8), plan (B,8,3)) in fp32 (autocast off)."""
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            u = B2.mask_status_accel(u.float(), self.mask_accel)
            l1, ds1 = self.head(a.float(), u)
            l2, ds2 = self.head(b.float(), MT.mirror_status(u))
            logits = 0.5 * (l1.float() + torch.flip(l2.float(), dims=[-1]))
            ds = 0.5 * (F.softplus(ds1.float()) + F.softplus(ds2.float()))
            r = torch.cumsum(ds, dim=1)
            _theta_pk, theta, plan = coupled_readout(logits, r, self.head.az_bin_rad)
            return logits, ds, r, theta, plan

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.tied_outputs(a, b, u)[4]

    def tokens(self, stitch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.trunk(stitch), self.trunk(torch.flip(stitch, dims=[-1]))

    def forward(self, stitch: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a, b = self.tokens(stitch)
        return self.combine(a, b, u)
