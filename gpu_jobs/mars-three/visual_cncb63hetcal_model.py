"""CNCB63-HET-CAL v1 (r30): r29b CNCB63-HET ensemble with a frozen public-held NLL temperature tau_cal on s2_ale.
Idea Creator's range_iter/r30_cncb63_het_nll_cal_20261231.md. Prototype: audit_r30/r30_het_cal_proto.py.

Only change vs r29b (visual_cncb63het_model.py, unchanged, so r29b stays reproducible):
  w = (s2_prior / (s2_prior + tau_cal * s2_ale + s2_epi)).detach()
  kap = w * mean_k(kap_vis_k) + mean_k(bias_k)          (w on kap_vis only, never off or ramp)
tau_cal is one frozen scalar stored as checkpoint metadata (like s2_prior), not in the state_dict, so the state_dict keys
are identical to r29b. Default tau_cal = 1.0 reproduces r29b exactly. tau_cal is the closed-form Gaussian NLL MLE
  tau_cal = clamp(mean((kap_raw - kap_t)^2 / max(s2_ale, 1e-12)), 0.05, 5.0)
on all moving clean public held OpenScene rows of the r29b held split; never set from Mars or sim data.
"""

from __future__ import annotations

import math

import torch

import visual_cncb63het_model as HET

HEAD_FORMAT = "visual_cncb63hetcal-v1"
ARM = "CNCB63HETCALv1"
SOURCE_FORMAT = HET.HEAD_FORMAT
SOURCE_ARM = HET.ARM
TAU_CAL_DEFAULT = 1.0
TAU_MIN = 0.05
TAU_MAX = 5.0
TAU_CAL_SOURCE_TAG = "public_held_moving_clean_nll_mle"

plan = HET.plan
curve_target = HET.curve_target


class CNCB63HetCalEnsemble(HET.CNCB63HetEnsemble):
    """CNCB63HetEnsemble + frozen tau_cal on s2_ale. Zero extra trainable parameters."""

    def __init__(self, k_members: int = HET.K_MEMBERS, d: int = HET.D_MODEL,
                 curve_vx_constant: float | None = None, s2_prior: float | None = None,
                 tau_cal: float | None = TAU_CAL_DEFAULT):
        super().__init__(k_members=k_members, d=d, curve_vx_constant=curve_vx_constant, s2_prior=s2_prior)
        self.tau_cal: float | None = None
        self.tau_cal_frozen = False
        if tau_cal is not None:
            # default 1.0 = r29b; not yet frozen, so a checkpoint's frozen tau_cal can be set once afterwards
            tau_cal = float(tau_cal)
            if not math.isfinite(tau_cal) or tau_cal <= 0.0:
                raise ValueError(f"tau_cal must be finite > 0, got {tau_cal}")
            self.tau_cal = tau_cal

    def freeze_tau_cal(self, tau: float) -> None:
        tau = float(tau)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"tau_cal must be finite > 0, got {tau}")
        if self.tau_cal_frozen and self.tau_cal != tau:
            raise RuntimeError(f"tau_cal already frozen at {self.tau_cal}; refusing {tau}")
        self.tau_cal = tau
        self.tau_cal_frozen = True

    def parts_full(self, a, b, u, mask_accel: bool = True):
        if self.s2_prior is None or not self.s2_prior_frozen:
            raise RuntimeError("CNCB63-HET-CAL: s2_prior not frozen")
        if self.tau_cal is None or not self.tau_cal_frozen:
            raise RuntimeError("CNCB63-HET-CAL: tau_cal not frozen")
        outs = self.member_outputs(a, b, u, mask_accel=mask_accel)
        ds = torch.stack([o[0] for o in outs], 0).mean(0)
        kap_vis_k = torch.stack([o[1] for o in outs], 0)
        bias_k = torch.stack([o[2] for o in outs], 0)
        ramp = torch.stack([o[3] for o in outs], 0).mean(0)
        off = torch.stack([o[4] for o in outs], 0).mean(0)
        lv_k = torch.stack([o[5] for o in outs], 0)
        s2_ale = torch.exp(lv_k).mean(0)
        s2_epi = kap_vis_k.var(0, unbiased=False)
        # tau_cal is a frozen python float; .detach() keeps the r29b property that no gradient flows through w into lv.
        w = (self.s2_prior / (self.s2_prior + self.tau_cal * s2_ale + s2_epi)).detach()
        kap = w * kap_vis_k.mean(0) + bias_k.mean(0)
        return ds, kap, ramp, off, s2_ale, s2_epi, w


def fit_tau_mle(kap_raw: torch.Tensor, kap_t: torch.Tensor, s2_ale: torch.Tensor) -> dict:
    """Closed-form Gaussian NLL MLE temperature (FP64 accumulation), clamped to [TAU_MIN, TAU_MAX]."""
    kr = kap_raw.detach().reshape(-1).double()
    kt = kap_t.detach().reshape(-1).double()
    s2 = s2_ale.detach().reshape(-1).double()
    if not (kr.numel() == kt.numel() == s2.numel()) or kr.numel() == 0:
        raise ValueError("fit_tau_mle: empty or mismatched inputs")
    ratio = (kr - kt).pow(2) / s2.clamp(min=1e-12)
    raw = float(ratio.mean())
    tau = max(TAU_MIN, min(TAU_MAX, raw))
    return {"tau_cal": tau, "tau_mle_unclamped": raw, "tau_ratio_median": float(ratio.median()),
            "n_rows": int(kr.numel()), "clamped": bool(tau != raw)}
