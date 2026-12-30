"""Ego-Lifted ResNet Planner (ELR) v1 (Idea Creator's range_iter/r23_ego_lifted_resnet_planner_v1_20261230.md).

A new visual path (no B2 or DINOv2 trunk, no distillation):
  - Encoder: timm resnet34.a1_in1k (public, apache-2.0), features_only, out_indices=(2,), stride 8, 128 channels,
    trained end to end (1,347,904 encoder params).
  - Input: stitched cameras 256 x 1024, ImageNet normalisation (NO resize to 252 x 1008).
  - Lift: ego ground grid forward 0..32 m step 1 (33), lateral -12..12 m step 1 (25), projected with the symmetric
    camera rig (front and side cameras) using geometry only (no edge, marking or boundary targets). Bilinear sample
    the stride-8 map (32 x 128), append the visibility flag (78.42% visible). Exact mirror symmetry (residual 0.0).
  - BEV convs: 1x1 128->64, then 65->64 3x3, 64->64 3x3, 64->64 3x3 stride 2, GroupNorm(8, 64), GELU, GlobalAvgPool.
  - Status: vx, vy only (accel masked), command slots not used. MLP 4 -> 64 -> 64.
  - Readout: ds (8), kap, ramp. No correction offset. plan = unicycle of kap * arc + ramp * ramp-basis.
  - Command: b = 0.02 * tanh(0.5 * (g(c, vx) - g(mirror(c), vx))), added to kap only. Zero-initialised.
  - Mirror tie: run image and horizontal flip with mirrored status, average ds, odd-combine kap and ramp. Oddness 0.0.
  - Total params: 1,473,899 (encoder 1,347,904; rest 125,995).
Reference prototype: /workspace/idea_creator/research/range_iter/audit_r23/elr_proto.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2

HEAD_FORMAT = "visual_elr-v1"
ARM = "ELRv1"
ENCODER_MODEL = "resnet34.a1_in1k"
ENCODER_LICENCE = "apache-2.0"
INPUT_ZOOM = 1.00

K_SCALE = 0.02
BIAS_MAX = 0.02
DS_INIT_M = 3.0
DS_INIT_BIAS = math.log(math.expm1(DS_INIT_M))

# Symmetric camera rig (quarter-scale stitch 256 x 1024), identical to elr_proto.py and PCR projection.
FWD, LEFT, UP, SIDE, PITCH = 1.64, 0.155, 1.523 + 0.35, 55.18, 0.9
FX, CX, CY = 1545 / 4, 960 / 4, 560 / 4
X0 = {"l": 0, "f": 272, "r": 752}
Wc = {"l": 272, "f": 480, "r": 272}
C0 = {"l": 104, "f": 0, "r": 104}
STRIDE = 8  # ResNet stage with reduction 8 (256x1024 -> 32x128)


def _cam(yaw: float, left: float) -> tuple[np.ndarray, np.ndarray]:
    y, p = math.radians(yaw), math.radians(PITCH)
    z = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)])
    x = np.array([math.sin(y), -math.cos(y), 0.0])
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    return R, np.array([FWD, left, UP])


CAMS = [("f", *_cam(0.0, 0.0)), ("l", *_cam(SIDE, LEFT)), ("r", *_cam(-SIDE, -LEFT))]


def project_ground_grid(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ground points (N, 2) [x_fwd, y_left] onto the 256 x 1024 stitch using camera geometry only."""
    P = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
    best = np.full(len(P), -1e9)
    U = np.zeros(len(P))
    V = np.zeros(len(P))
    vis = np.zeros(len(P))
    for n, R, t in CAMS:
        q = (P - t) @ R
        z = np.clip(q[:, 2], 1e-3, None)
        cu = FX * q[:, 0] / z + CX - C0[n]
        cv = FX * q[:, 1] / z + CY - 7
        marg = np.minimum(cu, Wc[n] - cu)
        marg = np.where(q[:, 2] > 0.5, marg, -1e8)
        take = marg > best
        vv = ((marg >= 0) & (cv >= 0) & (cv < 256) & (q[:, 2] > 0.5)).astype(float)
        best = np.where(take, marg, best)
        vis = np.where(take, vv, vis)
        U = np.where(take, X0[n] + np.clip(cu, 0, Wc[n]), U)
        V = np.where(take, np.clip(cv, 0, 256), V)
    return U, V, vis


def build_ego_grid() -> tuple[torch.Tensor, torch.Tensor, float]:
    """Ego ground grid: forward 0..32 m step 1 (33), lateral -12..12 m step 1 (25).
    Returns (sample_grid (1, 33, 25, 2) in [-1, 1], vis_mask (1, 1, 33, 25), visible_fraction)."""
    gx_m = np.arange(0.0, 32.0 + 1e-6, 1.0)
    gy_m = np.arange(-12.0, 12.0 + 1e-6, 1.0)
    grid = np.array([[x, y] for x in gx_m for y in gy_m])
    U, V, vis = project_ground_grid(grid)
    gx = U / 1024.0 * 2.0 - 1.0
    gy = V / 256.0 * 2.0 - 1.0
    sample = torch.tensor(np.stack([gx, gy], -1), dtype=torch.float32).reshape(1, len(gx_m), len(gy_m), 2)
    vis_t = torch.tensor(vis, dtype=torch.float32).reshape(1, 1, len(gx_m), len(gy_m))
    return sample, vis_t, float(vis.mean())


SAMPLE_GRID, VIS_MASK, GRID_VISIBLE_FRAC = build_ego_grid()


def stitch_to_elr_input(stitch01: torch.Tensor) -> torch.Tensor:
    """(B, 3, 256, 1024) in [0, 1] -> ImageNet mean / std (exact 256 x 1024, no resize). Commutes with horizontal flip."""
    if stitch01.shape[-2:] != (MT.STITCH_H, MT.STITCH_W):
        raise ValueError(f"ELR expects stitch (B, 3, {MT.STITCH_H}, {MT.STITCH_W}), got {tuple(stitch01.shape)}")
    mean = torch.tensor(MT.IMAGENET_MEAN, dtype=stitch01.dtype, device=stitch01.device).view(1, 3, 1, 1)
    std = torch.tensor(MT.IMAGENET_STD, dtype=stitch01.dtype, device=stitch01.device).view(1, 3, 1, 1)
    return (stitch01 - mean) / std


def bases(ds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = ds.cumsum(1)
    L = a[:, -1:].clamp_min(1e-3)
    um = (a - 0.5 * ds) / L
    return a, ((um - 0.5) * ds).cumsum(1)


def _d(psi: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros_like(psi[:, :1]), psi], 1).diff(dim=1)


def plan(ds: torch.Tensor, kap: torch.Tensor, ramp: torch.Tensor) -> torch.Tensor:
    """Curve-only unicycle plan (no correction offset): psi = kap * arc + ramp * ramp_basis."""
    a, r = bases(ds)
    return B2.unicycle_integrate(ds, _d(kap * a + ramp * r))


def curve_target(y_clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sustained curvature and ramp fitted to the clean human label only."""
    ds = B2.plan_step_lengths(y_clean)
    d = _d(y_clean[..., 2])
    psi = torch.atan2(d.sin(), d.cos()).cumsum(1)
    M = torch.stack(bases(ds), -1).double()
    Mt = M.transpose(1, 2)
    eye = torch.eye(2, dtype=torch.double, device=ds.device)
    co = torch.linalg.solve(Mt @ M + 1e-6 * eye, Mt @ psi.double()[..., None])[..., 0].float()
    return co[:, :1], co[:, 1:]


def wrapped_jump_deg(p: torch.Tensor) -> dict:
    """Wrapped step-to-step heading jump |wrap(diff(step heading))| in deg: median and p95."""
    p = p.float().cpu()
    if p.shape[0] == 0:
        return {"median_deg": None, "p95_deg": None}
    q = torch.cat([torch.zeros(p.shape[0], 1, 3), p], dim=1)
    d = q[:, 1:, :2] - q[:, :-1, :2]
    hd = torch.atan2(d[..., 1], d[..., 0])
    dh = hd[:, 1:] - hd[:, :-1]
    w = torch.rad2deg(torch.atan2(dh.sin(), dh.cos())).abs().flatten()
    qv = torch.quantile(w, torch.tensor([0.5, 0.95]))
    return {"median_deg": float(qv[0]), "p95_deg": float(qv[1])}


class VisualElr(nn.Module):
    """Ego-Lifted ResNet planner v1 (1,473,899 params: encoder 1,347,904; rest 125,995)."""

    def __init__(
        self,
        pretrained: bool = True,
        pretrained_file: str | None = None,
        mask_accel: bool = True,
        symmetric: bool = True,
    ):
        super().__init__()
        import timm

        if not symmetric:
            raise ValueError("VisualElr requires symmetric=True")
        self.mask_accel = bool(mask_accel)
        self.symmetric = True

        overlay = {"file": str(pretrained_file)} if pretrained_file else {}
        self.enc = timm.create_model(
            ENCODER_MODEL,
            pretrained=bool(pretrained),
            pretrained_cfg_overlay=overlay,
            features_only=True,
            out_indices=(2,),
        )
        self.red = nn.Conv2d(128, 64, 1)
        self.bev = nn.Sequential(
            nn.Conv2d(65, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.stat = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.ds = nn.Linear(128, 8)
        nn.init.constant_(self.ds.bias, DS_INIT_BIAS)
        self.curv = nn.Linear(128, 2)  # kap, ramp
        nn.init.zeros_(self.curv.weight)
        nn.init.zeros_(self.curv.bias)
        self.cmd_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cmd_bias[-1].weight)
        nn.init.zeros_(self.cmd_bias[-1].bias)

        self.register_buffer("sample_grid", SAMPLE_GRID.clone(), persistent=False)
        self.register_buffer("vis_mask", VIS_MASK.clone(), persistent=False)

    def bev_feats(self, x: torch.Tensor) -> torch.Tensor:
        f = self.enc(x)[0]
        f = self.red(f)
        g = self.sample_grid.to(dtype=f.dtype, device=f.device).expand(f.shape[0], -1, -1, -1)
        s = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        v = self.vis_mask.to(dtype=s.dtype, device=s.device).expand(f.shape[0], -1, -1, -1)
        s = torch.cat([s, v], 1)
        return self.bev(s)

    def bev_vec(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled 64-d BEV feature vector (image-only, independent of status and command)."""
        return self.pool(self.bev_feats(x)).flatten(1).float()

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """Scene-independent odd command curvature bias (rad/m), added to kap only. Zero at init."""
        u = u.float()
        um = MT.mirror_status(u)
        vx = u[..., 4:5] / 10.0
        z = torch.cat([u[..., :3], vx, torch.zeros_like(vx)], -1)
        zm = torch.cat([um[..., :3], vx, torch.zeros_like(vx)], -1)
        return BIAS_MAX * torch.tanh(0.5 * (self.cmd_bias(z) - self.cmd_bias(zm)))

    def _one_from_bev(self, b: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = B2.mask_status_accel(u.float(), self.mask_accel)
        st = self.stat(u[:, 4:8])  # vx, vy, ax(=0), ay(=0); command slots not used
        h = torch.cat([b.float(), st], -1)
        ds = F.softplus(self.ds(h))
        c = K_SCALE * self.curv(h)
        return ds, c[:, :1], c[:, 1:]

    def parts_from_bev(
        self,
        b_a: torch.Tensor,
        b_b: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied (ds, kap, ramp) from pooled BEV vectors of S (b_a) and F(S) (b_b)."""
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

    def parts(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mirror-tied (ds, kap, ramp) from normalised 256 x 1024 stitch x and status u."""
        b_a = self.bev_vec(x)
        b_b = self.bev_vec(torch.flip(x, dims=[-1]))
        return self.parts_from_bev(b_a, b_b, u, use_bias=use_bias)

    def forward_with_parts(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        use_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ds, kap, ramp = self.parts(x, u, use_bias=use_bias)
        return plan(ds, kap, ramp), ds, kap, ramp

    def forward(self, x: torch.Tensor, u: torch.Tensor, use_bias: bool = True) -> torch.Tensor:
        """x: (B, 3, 256, 1024) ImageNet-normalised stitch; u: (B, 8) status -> (B, 8, 3) plan."""
        ds, kap, ramp = self.parts(x, u, use_bias=use_bias)
        return plan(ds, kap, ramp)
