"""CNCB63-HET v1 (r29b): K=4 heteroscedastic curve ensemble with public-prior shrinkage.
Idea Creator's range_iter/r29b_cncb63_het_ensemble_20261231.md. Prototype: audit_r29/r29_het_proto.py.

Frozen v6.3 DINOv2 trunk (shared tokens) + K=4 independent CNCB63-HET members. Each member is the r28b CNCB63-SN head
(speed-neutral curve branch: curve readout sees the frozen public train-split median vx, ds sees the true vx; odd command
bias) plus one nn.Linear(192, 1) log_var_kap readout (1,007,661 params per member, 4,030,644 total).

Per member: kap_vis odd, bias odd, log_var_kap = 0.5 * (lv(A[:, 0]) + lv(B[:, 0])) clamped to [-14, -2], even.
Deployed ensemble:
  s2_ale = mean_k exp(lv_k); s2_epi = var_k(kap_vis_k) (population); w = s2_prior / (s2_prior + s2_ale + s2_epi)
  kap = w * mean_k(kap_vis_k) + mean_k(bias_k); ds, ramp, off = mean over members.
s2_prior is the command-neutral variance of the clean-label curve target kap over all moving clean public training rows,
computed by the training kernel and frozen before epoch 1. It is stored as checkpoint metadata, not in the state_dict.
Members are trained on their own raw plans (kap_k = kap_vis_k + bias_k), so no gradient flows through w into lv_k.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import mirror_tied_model as MT
import visual_b2_model as B2
import visual_cncb63sn_model as SN
import visual_scr_cncb_model as CN

HEAD_FORMAT = "visual_cncb63het-v1"
ARM = "CNCB63HETv1"
INPUT_ZOOM = CN.INPUT_ZOOM
D_MODEL = CN.D_MODEL
K_SCALE = CN.K_SCALE
OFF_MAX = CN.OFF_MAX
BIAS_MAX = CN.BIAS_MAX
K_MEMBERS = 4
LOG_VAR_MIN = -14.0
LOG_VAR_MAX = -2.0
LOG_VAR_INIT = -9.0
MEMBER_SEED_STRIDE = 1000

plan = CN.plan
curve_target = CN.curve_target
wrapped_jump_deg = CN.wrapped_jump_deg
neutral_status = CN.neutral_status
curve_status = SN.curve_status


class CNCB63HetMember(SN.CNCB63SNHead):
    """One mirror-tied speed-neutral CNCB head with an even log-variance readout for visual kap."""

    def __init__(self, d: int = D_MODEL, curve_vx_constant: float | None = None):
        super().__init__(d=d, curve_vx_constant=curve_vx_constant)
        self.log_var_kap = nn.Linear(d, 1)
        nn.init.zeros_(self.log_var_kap.weight)
        nn.init.constant_(self.log_var_kap.bias, LOG_VAR_INIT)

    def parts_with_var(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        """Returns (ds, kap_vis, bias, ramp, off, lv)."""
        if self.curve_vx_constant is None or not self.curve_vx_frozen:
            raise RuntimeError("CNCB63-HET: curve vx constant is not set/frozen")
        u_m = B2.mask_status_accel(u.float(), mask_accel)
        un_ds = CN.neutral_status(u_m)
        A_ds = self.enc(a.float(), un_ds)
        B_ds = self.enc(b.float(), MT.mirror_status(un_ds))
        ds = 0.5 * (F.softplus(self.ds(A_ds.mean(1))) + F.softplus(self.ds(B_ds.mean(1))))
        uc = SN.curve_status(u_m, self.curve_vx_constant)
        un_c = CN.neutral_status(uc)
        A_c = self.enc(a.float(), un_c)
        B_c = self.enc(b.float(), MT.mirror_status(un_c))
        c = CN.K_SCALE * 0.5 * (self.curv(A_c[:, 0]) - self.curv(B_c[:, 0]))
        off = CN.OFF_MAX * torch.tanh(0.5 * (self.off(A_c[:, 1]) - self.off(B_c[:, 1])))
        lv = 0.5 * (self.log_var_kap(A_c[:, 0]) + self.log_var_kap(B_c[:, 0]))
        lv = lv.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        return ds, c[:, :1], self.bias(uc), c[:, 1:], off, lv

    def raw_parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        """Member's own raw outputs (ds, kap_raw = kap_vis + bias, ramp, off, lv); used for training."""
        ds, kap_vis, bias, ramp, off, lv = self.parts_with_var(a, b, u, mask_accel=mask_accel)
        return ds, kap_vis + bias, ramp, off, lv

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        ds, kap, ramp, off, _ = self.raw_parts(a, b, u, mask_accel=mask_accel)
        return ds, kap, ramp, off


class CNCB63HetEnsemble(nn.Module):
    """K independent heteroscedastic members with public-prior shrinkage of the visual curvature."""

    def __init__(self, k_members: int = K_MEMBERS, d: int = D_MODEL, curve_vx_constant: float | None = None,
                 s2_prior: float | None = None, seed: int | None = None):
        super().__init__()
        self.k_members = int(k_members)
        members = []
        for k in range(self.k_members):
            if seed is not None:
                torch.manual_seed(int(seed) + MEMBER_SEED_STRIDE * k)
            members.append(CNCB63HetMember(d=d, curve_vx_constant=curve_vx_constant))
        self.members = nn.ModuleList(members)
        self.s2_prior: float | None = None
        self.s2_prior_frozen = False
        if s2_prior is not None:
            self.freeze_s2_prior(s2_prior)

    @property
    def curve_vx_constant(self):
        return self.members[0].curve_vx_constant

    @property
    def curve_vx_frozen(self):
        return all(m.curve_vx_frozen for m in self.members)

    def freeze_curve_vx(self, v: float) -> None:
        for m in self.members:
            m.freeze_curve_vx(v)

    def freeze_s2_prior(self, s2: float) -> None:
        s2 = float(s2)
        if not math.isfinite(s2) or s2 <= 0.0:
            raise ValueError(f"s2_prior must be finite > 0, got {s2}")
        if self.s2_prior_frozen and self.s2_prior != s2:
            raise RuntimeError(f"s2_prior already frozen at {self.s2_prior}; refusing {s2}")
        self.s2_prior = s2
        self.s2_prior_frozen = True

    def bias(self, u: torch.Tensor) -> torch.Tensor:
        """Mean odd command bias over members, evaluated at the frozen curve vx (diagnostic)."""
        uc = SN.curve_status(u.float(), self.curve_vx_constant)
        return torch.stack([m.bias(uc) for m in self.members], 0).mean(0)

    def member_outputs(self, a, b, u, mask_accel: bool = True):
        return [m.parts_with_var(a, b, u, mask_accel=mask_accel) for m in self.members]

    def parts_full(self, a, b, u, mask_accel: bool = True):
        if self.s2_prior is None or not self.s2_prior_frozen:
            raise RuntimeError("CNCB63-HET: s2_prior not frozen")
        outs = self.member_outputs(a, b, u, mask_accel=mask_accel)
        ds = torch.stack([o[0] for o in outs], 0).mean(0)
        kap_vis_k = torch.stack([o[1] for o in outs], 0)
        bias_k = torch.stack([o[2] for o in outs], 0)
        ramp = torch.stack([o[3] for o in outs], 0).mean(0)
        off = torch.stack([o[4] for o in outs], 0).mean(0)
        lv_k = torch.stack([o[5] for o in outs], 0)
        s2_ale = torch.exp(lv_k).mean(0)
        s2_epi = kap_vis_k.var(0, unbiased=False)
        # Deploy-time shrinkage weight is detached (spec: no grad through w); forward values are unchanged.
        w = (self.s2_prior / (self.s2_prior + s2_ale + s2_epi)).detach()
        kap = w * kap_vis_k.mean(0) + bias_k.mean(0)
        return ds, kap, ramp, off, s2_ale, s2_epi, w

    def parts(self, a, b, u, mask_accel: bool = True):
        ds, kap, ramp, off, *_ = self.parts_full(a, b, u, mask_accel=mask_accel)
        return ds, kap, ramp, off

    def combine(self, a, b, u, mask_accel: bool = True) -> torch.Tensor:
        return plan(*self.parts(a, b, u, mask_accel=mask_accel))


class VisualCncb63het(CN.VisualScrCncb):
    """Frozen v6.3 DINOv2 trunk + CNCB63-HET ensemble head."""


def shifted_gaussian_nll(kap_p, lv_p, kap_t, clean_mask) -> torch.Tensor:
    """0.5 * ((lv - (-14)) + (kap - kap_t)^2 * exp(-lv)) averaged over clean rows; 0 if no clean row."""
    m = clean_mask.reshape(-1).bool()
    if int(m.sum()) == 0:
        return (kap_p * 0.0).sum() + (lv_p * 0.0).sum()
    kp = kap_p.reshape(m.shape[0], -1)[m]
    lv = lv_p.reshape(m.shape[0], -1)[m]
    kt = kap_t.reshape(m.shape[0], -1)[m]
    return 0.5 * ((lv - LOG_VAR_MIN) + (kp - kt).pow(2) * torch.exp(-lv)).mean()
