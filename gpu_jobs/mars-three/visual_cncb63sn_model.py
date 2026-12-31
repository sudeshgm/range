"""CNCB63-SN v1 (r28b): CNCB63 v1 with speed-neutral visual curvature.
Idea Creator's range_iter/r28b_cncb63_speed_neutral_kap_20261231.md.

r27 (CNCB63 v1, visual_scr_cncb_model.CNCBHead) unchanged except ONE internal change:
in the status that feeds the curve readout (kap, ramp, offset), vx (status slot 4) is replaced by one constant,
the median vx of the public OpenScene training split, computed once by the training kernel from public labels and
frozen before epoch 1. The ds branch still sees the true vx.

Implemented exactly like the spec's diagnostic (audit_r28/speed_neutral.py): the CNCB parts are evaluated twice,
once with the true status (ds taken from it) and once with vx set to the constant (kap, ramp, off taken from it).
The odd command bias is part of kap, so it sees the constant vx too, as in the diagnostic.
No parameters or buffers are added: the state_dict keys are identical to CNCB63 v1 (1,007,468 params).
The constant is a plain float attribute, saved in the checkpoint metadata (curve_vx_constant), not in the state_dict.
Mirror does not change vx, so the substitution is mirror-symmetric.
"""

from __future__ import annotations

import torch

import visual_scr_cncb_model as CN

HEAD_FORMAT = "visual_cncb63sn-v1"
ARM = "CNCB63SNv1"
INPUT_ZOOM = CN.INPUT_ZOOM
D_MODEL = CN.D_MODEL
K_SCALE = CN.K_SCALE
OFF_MAX = CN.OFF_MAX
BIAS_MAX = CN.BIAS_MAX
VX_SLOT = 4

plan = CN.plan
curve_target = CN.curve_target
wrapped_jump_deg = CN.wrapped_jump_deg
neutral_status = CN.neutral_status


def curve_status(u: torch.Tensor, vx_const: float) -> torch.Tensor:
    """Copy of the status with vx replaced by the frozen constant (command, vy, ax, ay unchanged)."""
    uc = u.clone()
    uc[..., VX_SLOT] = float(vx_const)
    return uc


class CNCB63SNHead(CN.CNCBHead):
    """CNCB head with speed-neutral curve readout. curve_vx_constant must be set (and frozen) before use."""

    def __init__(self, d: int = D_MODEL, curve_vx_constant: float | None = None):
        super().__init__(d)
        self.curve_vx_constant: float | None = None
        self.curve_vx_frozen = False
        if curve_vx_constant is not None:
            self.freeze_curve_vx(curve_vx_constant)

    def freeze_curve_vx(self, v: float) -> None:
        v = float(v)
        if not (v == v) or v in (float("inf"), float("-inf")) or v < 0.0:
            raise ValueError(f"curve vx constant must be a finite value >= 0, got {v}")
        if self.curve_vx_frozen and self.curve_vx_constant != v:
            raise RuntimeError(f"curve vx constant already frozen at {self.curve_vx_constant}; refusing {v}")
        self.curve_vx_constant = v
        self.curve_vx_frozen = True

    def parts(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True):
        if self.curve_vx_constant is None or not self.curve_vx_frozen:
            raise RuntimeError("CNCB63-SN: curve vx constant is not set/frozen")
        ds, _, _, _ = super().parts(a, b, u, mask_accel=mask_accel)
        _, kap, ramp, off = super().parts(a, b, curve_status(u, self.curve_vx_constant), mask_accel=mask_accel)
        return ds, kap, ramp, off

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor, mask_accel: bool = True) -> torch.Tensor:
        return plan(*self.parts(a, b, u, mask_accel=mask_accel))


class VisualCncb63sn(CN.VisualScrCncb):
    """Frozen v6.3 DINOv2 trunk + mirror-tied CNCB63-SN head."""
