"""Pure-PyTorch DeformableAggregation for SparseDrive (no compiled op; CPU or GPU).

Replaces swc-17/SparseDrive projects/mmdet3d_plugin/ops/src/deformable_aggregation_cuda.cu (`deformable_aggregation_kernel`)
and `ops/deformable_aggregation.py::DeformableAggregationFunction.forward`, element for element:

  mc_ms_feat        [bs, num_feat, C]       every camera's every scale flattened to (h*w) rows, channels last
                                            (`feature_maps_format` of the official ops/__init__.py builds this)
  spatial_shape     [num_cams, num_scale, 2]   (h, w) of each camera / scale
  scale_start_index [num_cams, num_scale]   first row of that map inside num_feat
  sampling_location [bs, A, P, num_cams, 2]  (w, h) normalised to [0, 1]
  weights           [bs, A, P, num_cams, num_scale, G]   (G groups of C / G channels share one weight)
  output            [bs, A, C] = sum over (P, cams, scales) of weight * bilinear(feature, loc)

Kernel semantics kept exactly (they differ from F.grid_sample on purpose):
  * a sampling location with loc_w <= 0 or >= 1 or loc_h <= 0 or >= 1 contributes NOTHING to any scale of that camera
    (the kernel returns early; grid_sample would still blend the border pixels);
  * pixel centres at (i + 0.5) / size: h_im = loc_h * h - 0.5, w_im = loc_w * w - 0.5 (grid_sample align_corners=False);
  * bilinear corners outside the map read as 0 (zero padding), so a location in the outermost half pixel blends with 0;
  * channel c uses weight group c // (C / G); the sum is accumulated in float32.
A NaN location is treated as outside (the CUDA kernel's behaviour there is undefined).
`scalar_reference` is a line-by-line Python port of the kernel (test_sparsedrive.py checks the two agree).
"""

from __future__ import annotations

import torch
from torch.autograd.function import Function


def deformable_aggregation(mc_ms_feat: torch.Tensor, spatial_shape: torch.Tensor, scale_start_index: torch.Tensor,
                           sampling_location: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    feat = mc_ms_feat.float()
    loc = sampling_location.float()
    wts = weights.float()
    bs, _, c = feat.shape
    _, a, p, num_cams, _ = loc.shape
    num_scale = spatial_shape.shape[1]
    groups = wts.shape[-1]
    if c % groups:
        raise ValueError(f"channels {c} not divisible by groups {groups}")
    shapes = spatial_shape.cpu().tolist()
    starts = scale_start_index.cpu().tolist()
    out = feat.new_zeros(bs, a, p, groups, c // groups)
    for cam in range(num_cams):
        lw, lh = loc[:, :, :, cam, 0], loc[:, :, :, cam, 1]
        valid = (lw > 0) & (lw < 1) & (lh > 0) & (lh < 1)  # False for NaN, as for out of range
        lw = torch.where(valid, lw, torch.zeros_like(lw))
        lh = torch.where(valid, lh, torch.zeros_like(lh))
        for s in range(num_scale):
            h, w = shapes[cam][s]
            start = starts[cam][s]
            fmap = feat[:, start:start + h * w]  # [bs, h*w, C]
            h_im = lh * h - 0.5
            w_im = lw * w - 0.5
            h_low = torch.floor(h_im)
            w_low = torch.floor(w_im)
            fh, fw = h_im - h_low, w_im - w_low
            h0, w0 = h_low.long(), w_low.long()
            val = 0.0
            for dh, dw, wt in ((0, 0, (1 - fh) * (1 - fw)), (0, 1, (1 - fh) * fw), (1, 0, fh * (1 - fw)), (1, 1, fh * fw)):
                hh, ww = h0 + dh, w0 + dw
                ok = (hh >= 0) & (hh <= h - 1) & (ww >= 0) & (ww <= w - 1) & valid
                idx = (hh.clamp(0, h - 1) * w + ww.clamp(0, w - 1)).reshape(bs, -1, 1).expand(-1, -1, c)
                v = fmap.gather(1, idx).reshape(bs, a, p, c)
                val = val + (wt * ok)[..., None] * v
            val = val.reshape(bs, a, p, groups, c // groups) * wts[:, :, :, cam, s, :, None]
            out = out + val
    return out.sum(dim=2).reshape(bs, a, c)


class DeformableAggregationFunction(Function):
    """Same name / call shape as the official autograd Function (inference only here: autograd differentiates the torch ops)."""

    @staticmethod
    def forward(ctx, mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights):
        return deformable_aggregation(mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights)

    @staticmethod
    def backward(ctx, grad_output):  # pragma: no cover
        raise NotImplementedError("pure-torch DeformableAggregation is inference only (use deformable_aggregation())")


def apply(mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights) -> torch.Tensor:
    """What the official `DeformableAggregationFunction.apply` call becomes (autograd-capable, unlike the Function above)."""
    return deformable_aggregation(mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights)


def scalar_reference(mc_ms_feat, spatial_shape, scale_start_index, sampling_location, weights):
    """Port of deformable_aggregation_kernel + bilinear_sampling, one (batch, anchor, point, cam, scale, channel) at a time."""
    import math

    feat = mc_ms_feat.double().tolist()
    shape = spatial_shape.tolist()
    start = scale_start_index.tolist()
    loc = sampling_location.double().tolist()
    wts = weights.double().tolist()
    bs, num_feat, c = mc_ms_feat.shape
    _, a, p, num_cams, _ = sampling_location.shape
    num_scale = spatial_shape.shape[1]
    groups = weights.shape[-1]
    out = [[[0.0] * c for _ in range(a)] for _ in range(bs)]
    for b in range(bs):
        for ai in range(a):
            for pi in range(p):
                for cam in range(num_cams):
                    loc_w, loc_h = loc[b][ai][pi][cam]
                    if loc_w <= 0 or loc_w >= 1 or loc_h <= 0 or loc_h >= 1:
                        continue
                    for s in range(num_scale):
                        h, w = shape[cam][s]
                        base = start[cam][s]
                        h_im, w_im = loc_h * h - 0.5, loc_w * w - 0.5
                        h_low, w_low = math.floor(h_im), math.floor(w_im)
                        h_high, w_high = h_low + 1, w_low + 1
                        lh, lw = h_im - h_low, w_im - w_low
                        hh, hw = 1 - lh, 1 - lw
                        for ch in range(c):
                            weight = wts[b][ai][pi][cam][s][ch // (c // groups)]

                            def at(y, x):
                                return feat[b][base + y * w + x][ch]

                            v1 = at(h_low, w_low) if (h_low >= 0 and w_low >= 0) else 0.0
                            v2 = at(h_low, w_high) if (h_low >= 0 and w_high <= w - 1) else 0.0
                            v3 = at(h_high, w_low) if (h_high <= h - 1 and w_low >= 0) else 0.0
                            v4 = at(h_high, w_high) if (h_high <= h - 1 and w_high <= w - 1) else 0.0
                            val = hh * hw * v1 + hh * lw * v2 + lh * hw * v3 + lh * lw * v4
                            out[b][ai][ch] += val * weight
    return torch.tensor(out, dtype=torch.float64)
