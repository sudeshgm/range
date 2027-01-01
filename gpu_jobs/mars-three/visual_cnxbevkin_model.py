"""CNX-BEV-KIN v1 (r35): end-to-end local ConvNeXt-Tiny pre-lift metric-BEV planner.
Idea Creator's range_iter/r35_cnx_bev_kin_v1_20270101.md; prototype audit_r35/r35_cnx_bev_kin_proto.py.

- Encoder: public timm convnext_tiny.fb_in22k_ft_in1k (MIT), model.safetensors sha256
  77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a. features_only, out_indices=(1,): stages 0-1 only
  (stride 8, 192 ch, 32x128 on the 256x1024 stitch). No attention or global pooling before the lift.
  Input: (B, 3, 256, 1024) stitch in [0, 1], ImageNet-normalised, NO resize (ELR.stitch_to_elr_input), zoom 1.00.
  Trained end to end (encoder lr 1e-4).
- Lift: exact ELR.SAMPLE_GRID / ELR.VIS_MASK (inside the r33b head; 0 learnable lift params).
- Head: exact r33b V63BevKin11Head(in_dim=192): BEV tokeniser, command-neutral mirror-tied decoder, ds/kap/ramp,
  SCR offset off*smoothstep(t/2 s), r31 CNCB odd command bias, w = 1.
FP32 only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

import visual_elr_model as ELR
import visual_v63bevkin11_model as V11

HEAD_FORMAT = "visual_cnxbevkin-v1"
ARM = "CNXBEVKINv1"
TRAIN_ZOOM = 1.00
INPUT_ZOOM = 1.00
BACKBONE_ID = "convnext_tiny.fb_in22k_ft_in1k"
HF_REPO = "timm/convnext_tiny.fb_in22k_ft_in1k"
ENCODER_SHA256 = "77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a"
ENCODER_LICENCE = "MIT"
ENC_DIM = 192
EXPECTED_ENCODER_PARAMS = 1_235_040
EXPECTED_HEAD_PARAMS = 869_459
EXPECTED_TOTAL_PARAMS = 2_104_499
CALIBRATION_SOURCE = V11.CALIBRATION_SOURCE
CALIBRATION_CONSTANTS = V11.CALIBRATION_CONSTANTS
FORBIDDEN_MODULE_TOKENS = ("attention", "attn", "transformer", "adaptiveavgpool", "adaptivemaxpool", "globalpool")

build_metric_bev_coords = V11.build_metric_bev_coords
unicycle_plan = V11.unicycle_plan
plan_dpsi = V11.plan_dpsi
clean_curv_loss = V11.clean_curv_loss
smoothness_loss = V11.smoothness_loss
offset_profile = V11.offset_profile
V63BevKin11Head = V11.V63BevKin11Head
EXPECTED_BIAS_PARAMS = V11.EXPECTED_BIAS_PARAMS
EXPECTED_OFF_PARAMS = V11.EXPECTED_OFF_PARAMS
EXPECTED_BASE_PARAMS = V11.EXPECTED_BASE_PARAMS
D_MODEL = V11.D_MODEL
N_HEAD = V11.N_HEAD
N_LAYERS = V11.N_LAYERS
OFF_MAX = V11.OFF_MAX
BIAS_STEP_MAX = V11.BIAS_STEP_MAX


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def stitch_to_cnx_input(stitch01: torch.Tensor) -> torch.Tensor:
    """(B, 3, 256, 1024) in [0, 1] -> ImageNet normalised, exact 256x1024 (no resize). Same as ELR."""
    return ELR.stitch_to_elr_input(stitch01.float())


def build_encoder(weights_file: str | None = None, pretrained: bool = True) -> nn.Module:
    """timm ConvNeXt-Tiny features_only stages 0-1. If weights_file is given its sha256 must match ENCODER_SHA256."""
    import timm

    overlay = {}
    if weights_file:
        got = sha256_file(weights_file)
        if got != ENCODER_SHA256:
            raise RuntimeError(f"{weights_file}: sha256 {got} != expected {ENCODER_SHA256}")
        overlay = {"file": str(weights_file)}
    return timm.create_model(
        BACKBONE_ID,
        pretrained=bool(pretrained),
        pretrained_cfg_overlay=overlay,
        features_only=True,
        out_indices=(1,),
    )


def forbidden_modules(encoder: nn.Module) -> list[tuple[str, str]]:
    return [
        (n, type(m).__name__)
        for n, m in encoder.named_modules()
        if any(f in type(m).__name__.lower() for f in FORBIDDEN_MODULE_TOKENS)
    ]


class VisualCnxBevKin(nn.Module):
    """Local ConvNeXt-Tiny stages 0-1 encoder + r33b V63BevKin11Head(in_dim=192) with the ELR metric lift."""

    format = HEAD_FORMAT

    def __init__(self, encoder: nn.Module, head: V11.V63BevKin11Head, mask_accel: bool = True):
        super().__init__()
        self.encoder = encoder
        self.trunk = encoder  # alias so r33b-style trainer/checkpoint code paths keep working
        self.head = head
        self.symmetric = True
        self.mask_accel = bool(mask_accel)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """x: ImageNet-normalised 256x1024 input -> local stride-8 features (B, 192, 32, 128), fp32."""
        return self.encoder(x.float())[0].float()

    def combine(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.head.combine(a, b, u, mask_accel=self.mask_accel)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """x: ImageNet-normalised (B, 3, 256, 1024) input (see stitch_to_cnx_input)."""
        return self.combine(self.tokens(x), self.tokens(torch.flip(x, dims=[-1])), u)


def make_head() -> V11.V63BevKin11Head:
    return V11.V63BevKin11Head(in_dim=ENC_DIM)
