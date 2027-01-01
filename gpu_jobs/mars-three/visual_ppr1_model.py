"""PPR v1 (r36): 8 public-trajectory proposals + learned fusion on the frozen v6.3 metric BEV tokeniser.

Spec: Idea Creator range_iter/r36_ppr_v1_20270101.md. Base: r33b V63-BEV-KIN v1.1 (visual_v63bevkin11, ba4f3dc).

Kept from r33b up to the decoder memory: frozen B2 v6.3 DINOv2 ViT-S/14 trunk, ELR.SAMPLE_GRID lift,
1x1 + two 3x3 conv/GN/GELU to 11x9 = 99 tokens, analytic metric coordinates, command-neutral status (vx, vy).
The single zero query is replaced by 4 learned queries (seed 36, N(0, 0.02)). Each query reads ds (8), kap,
ramp and off_raw with the r33b bounds. The per-proposal offset is off = 12 deg * tanh(off_raw); the r33b
cross-view odd offset combination is not used inside a proposal.

Proposal set in the input ego frame (K = 8):
  P_a,i = integrate(decode(view a, query i), bias(u))
  P_b,i = mirror_plan(integrate(decode(view b, query i), -bias(u)))
bias is the r31 CNCB odd command bias, integrated into every proposal.
Score: zero-init Linear(128, 1) on each proposal's decoder output, shared by both views.
Fusion: softmax over the 8 scores in float64, cast back to float32. Final plan = sum_k w_k P_k.

Params: r33b head 894,035 + 4*128 queries + 129 score = 894,676, matching the prototype. The unused r33b zero
query stays in the state dict and receives no gradient.
FP32, except the float64 fusion softmax.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_elr_model as ELR
import visual_v63bevkin11_model as V11

HEAD_FORMAT = "visual_ppr1-v1"
ARM = "PPRv1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
SEED = 36
K_HALF = 4
K = 8
QUERY_STD = 0.02
D_MODEL = V11.D_MODEL
N_HEAD = V11.N_HEAD
N_LAYERS = V11.N_LAYERS
EXPECTED_BASE_PARAMS = V11.EXPECTED_HEAD_PARAMS  # 894,035
EXPECTED_BIAS_PARAMS = V11.EXPECTED_BIAS_PARAMS
EXPECTED_OFF_PARAMS = V11.EXPECTED_OFF_PARAMS
build_metric_bev_coords = V11.build_metric_bev_coords
EXPECTED_QUERY_PARAMS = K_HALF * D_MODEL  # 512
EXPECTED_SCORE_PARAMS = D_MODEL + 1  # 129
EXPECTED_HEAD_PARAMS = 894_676
EXPECTED_FROZEN_QUERY_PARAMS = D_MODEL  # unused r33b zero query
CALIBRATION_SOURCE = V11.CALIBRATION_SOURCE
CALIBRATION_CONSTANTS = V11.CALIBRATION_CONSTANTS
OFF_MAX = V11.OFF_MAX
BIAS_STEP_MAX = V11.BIAS_STEP_MAX
RAMP_SCALE = V11.RAMP_SCALE

unicycle_plan = V11.unicycle_plan
plan_dpsi = V11.plan_dpsi
clean_curv_loss = V11.clean_curv_loss
smoothness_loss = V11.smoothness_loss
extract_v63_patch_grid = V11.extract_v63_patch_grid
offset_profile = V11.offset_profile


class PPRHead(nn.Module):
    """4 command-neutral queries decoded on the input view and the mirrored view, fused by a learned score."""

    def __init__(self):
        super().__init__()
        self.base = V11.V63BevKin11Head()
        d = self.base.d_model
        self.queries = nn.Parameter(torch.randn(K_HALF, d) * QUERY_STD)
        self.score = nn.Linear(d, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        # The r33b single zero query is unused; it stays counted, as in the prototype.

    def memory(self, tok_grid: torch.Tensor) -> torch.Tensor:
        b = self.base
        tok_grid = tok_grid.float()
        B = tok_grid.shape[0]
        g = b.sample_grid.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        vis = b.vis_mask.to(device=tok_grid.device, dtype=torch.float32).expand(B, -1, -1, -1)
        lifted = F.grid_sample(tok_grid, g, mode="bilinear", padding_mode="zeros", align_corners=False) * vis
        x = b.bev_conv(b.in_proj(torch.cat([lifted, vis], dim=1)))
        c = b.bev_coords.to(device=x.device, dtype=torch.float32).expand(B, -1, -1, -1)
        pos = b.coord_proj(c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return (x + pos).flatten(2).transpose(1, 2)

    def decode_view(self, mem: torch.Tensor, vx_vy: torch.Tensor):
        b = self.base
        B = mem.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1) + b.stat_mlp(vx_vy.float()).unsqueeze(1)
        h = b.norm(b.decoder(q, mem))
        ds = F.softplus(b.ds_head(h)) + 1e-4
        curv = b.curv_head(h)
        kap = ELR.K_SCALE * torch.tanh(curv[..., 0:1])
        ramp = RAMP_SCALE * torch.tanh(curv[..., 1:2])
        off = OFF_MAX * torch.tanh(b.off_head(h))
        return ds, kap, ramp, off, h

    def integrate(self, ds, kap, ramp, off, bias=None):
        B, Kq = ds.shape[:2]
        flat = lambda t: t.reshape(B * Kq, t.shape[-1])
        bb = None if bias is None else bias.repeat_interleave(Kq, dim=0)
        plan = unicycle_plan(flat(ds), flat(kap), flat(ramp), flat(off), bb)
        return plan.reshape(B, Kq, 8, 3)

    def proposals_and_logits(self, tok_a, tok_b, u, bias=None):
        u = u.float()
        vx_vy = u[:, 4:6]
        vx_vy_m = torch.stack([u[:, 4], -u[:, 5]], dim=1)
        ds_a, kap_a, ramp_a, off_a, h_a = self.decode_view(self.memory(tok_a), vx_vy)
        ds_b, kap_b, ramp_b, off_b, h_b = self.decode_view(self.memory(tok_b), vx_vy_m)
        bias_b = None if bias is None else -bias
        pa = self.integrate(ds_a, kap_a, ramp_a, off_a, bias)
        pb = MT.mirror_plan(self.integrate(ds_b, kap_b, ramp_b, off_b, bias_b))
        props = torch.cat([pa, pb], dim=1)
        logits = torch.cat([self.score(h_a).squeeze(-1), self.score(h_b).squeeze(-1)], dim=1)
        return props, logits

    def fuse(self, props: torch.Tensor, logits: torch.Tensor):
        w = torch.softmax(logits.double(), dim=1).to(props.dtype)
        fused = (w[:, :, None, None] * props).sum(dim=1)
        return fused, w

    def forward_all(self, tok_a, tok_b, u, mask_accel: bool = True):
        u = B2.mask_status_accel(u.float(), mask_accel)
        bias = self.base.bias(u)
        props, logits = self.proposals_and_logits(tok_a, tok_b, u, bias)
        fused, w = self.fuse(props, logits)
        return fused, props, w, logits

    def combine(self, tok_a, tok_b, u, mask_accel: bool = True) -> torch.Tensor:
        return self.forward_all(tok_a, tok_b, u, mask_accel=mask_accel)[0]

    def forward(self, tok_a, tok_b, u, mask_accel: bool = True) -> torch.Tensor:
        return self.combine(tok_a, tok_b, u, mask_accel=mask_accel)

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        return self.base.bias(u)


def ade_xy(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (p[..., :2] - y[..., :2]).norm(dim=-1).mean(dim=-1)


def winner_index(props: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """k* = argmin_k ADE(P_k, Y). torch.argmin keeps the lowest index on ties."""
    d = ade_xy(props, y[:, None])
    return d.argmin(dim=1)


def proposal_losses(props: torch.Tensor, logits: torch.Tensor, y: torch.Tensor):
    """Hard winner-takes-all ADE and score cross-entropy against the detached winner."""
    k = winner_index(props, y)
    win = props[torch.arange(props.shape[0], device=props.device), k]
    l_prop = ade_xy(win, y).mean()
    l_score = F.cross_entropy(logits, k.detach())
    return l_prop, l_score, k


class VisualPPR1(nn.Module):
    """Frozen B2 v6.3 DINOv2 trunk + PPRHead."""

    format = HEAD_FORMAT

    def __init__(self, trunk: nn.Module, head: PPRHead, mask_accel: bool = True):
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
