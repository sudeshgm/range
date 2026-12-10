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
Implementation: F.grid_sample (bilinear, zeros padding, align_corners=False: the kernel's corner rule) per scale, with cameras
of the same shape batched, then the kernel's early-out applied as a mask and the group weights applied with one einsum.
`scalar_reference` is a line-by-line Python port of the kernel (test_sparsedrive_ops.py checks the two agree, also with
mixed per-camera shapes).
"""

from __future__ import annotations

import torch
from torch.autograd.function import Function


def deformable_aggregation(mc_ms_feat: torch.Tensor, spatial_shape: torch.Tensor, scale_start_index: torch.Tensor,
                           sampling_location: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """F.grid_sample(align_corners=False, padding zeros) is exactly the kernel's bilinear_sampling (h_im = loc * h - 0.5,
    corners outside the map read 0); the kernel's early-out (loc outside the open interval (0, 1)) is applied as a mask.
    Cameras that share a spatial shape at a scale are sampled in one call."""
    import torch.nn.functional as F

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
    lw, lh = loc[..., 0], loc[..., 1]  # [bs, A, P, cams]
    valid = (lw > 0) & (lw < 1) & (lh > 0) & (lh < 1)  # False for NaN, as for out of range
    grid = torch.stack([torch.where(valid, lw, torch.zeros_like(lw)), torch.where(valid, lh, torch.zeros_like(lh))],
                       dim=-1) * 2 - 1  # [bs, A, P, cams, 2]
    out = feat.new_zeros(bs, a, groups, c // groups)
    for s in range(num_scale):
        cams_by_shape: dict = {}
        for cam in range(num_cams):
            cams_by_shape.setdefault(tuple(shapes[cam][s]), []).append(cam)
        for (h, w), cams in cams_by_shape.items():
            n = len(cams)
            fm = torch.stack([feat[:, starts[cam][s]:starts[cam][s] + h * w] for cam in cams], dim=1)  # [bs, n, hw, C]
            fm = fm.reshape(bs * n, h, w, c).permute(0, 3, 1, 2)
            g = grid[:, :, :, cams].permute(0, 3, 1, 2, 4).reshape(bs * n, a, p, 2)
            samp = F.grid_sample(fm, g, mode="bilinear", padding_mode="zeros", align_corners=False)  # [bs*n, C, A, P]
            samp = samp.reshape(bs, n, groups, c // groups, a, p)
            wv = wts[:, :, :, cams, s, :] * valid[:, :, :, cams, None]  # [bs, A, P, n, G]
            out = out + torch.einsum("bngdap,bapng->bagd", samp, wv)
    return out.reshape(bs, a, c)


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


# ---------------------------------------------------------------- flash_attn stand-in
"""SparseDrive's models/attention.py imports flash_attn (a CUDA-only fp16 package) at module level and its FlashAttention
runs `flash_attn_unpadded_kvpacked_func` (varlen, kv packed). The stand-in below provides the same three names with the
plain softmax(q k^T * scale) v they compute, in float32, on any device:

  flash_attn.flash_attn_interface.flash_attn_unpadded_kvpacked_func / flash_attn_varlen_kvpacked_func
      q [total_q, H, D], kv [total_k, 2, H, D], cu_seqlens_q / cu_seqlens_k (int32 prefix sums), max lengths, dropout_p
      (must be 0: inference), softmax_scale (None -> 1 / sqrt(D)), causal (must be False here) -> [total_q, H, D];
      a query whose sequence has no key gets 0 (flash's empty-row output).
  flash_attn.bert_padding.unpad_input(x [B, S, ...], mask [B, S] bool, True = KEEP) -> (x_unpad, indices, cu_seqlens,
      max_seqlen), pad_input, index_first_axis.
Note the mask polarity: flash's key_padding_mask keeps the True positions (the opposite of nn.MultiheadAttention). In the
stage-2 config every MultiheadFlashAttention is called without a key_padding_mask (the one masked attention, the motion
head's temporal one, is mmcv's MultiheadAttention), so the polarity is documented and tested but not exercised.
`plain_flash_forward` replaces FlashAttention.forward (no parameters, so no checkpoint key changes): the official body
minus its `assert dtype in (fp16, bf16)` / `assert is_cuda`, i.e. float32 instead of fp16 (the official GPU run is fp16, so
a tiny numerical difference to a real flash run is expected; no checkpoint tensor is involved).
"""
import math as _math
import types as _types


def index_first_axis(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return x[indices]


def unpad_input(hidden_states: torch.Tensor, attention_mask: torch.Tensor):
    mask = attention_mask.bool()
    seqlens = mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()
    cu = torch.nn.functional.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    flat = hidden_states.reshape(-1, *hidden_states.shape[2:])
    return flat[indices], indices, cu, int(seqlens.max().item()) if seqlens.numel() else 0


def pad_input(hidden_states: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    out = hidden_states.new_zeros(batch * seqlen, *hidden_states.shape[1:])
    out[indices] = hidden_states
    return out.reshape(batch, seqlen, *hidden_states.shape[1:])


def flash_attn_unpadded_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                                      softmax_scale=None, causal=False, **_):
    if dropout_p:
        raise NotImplementedError("flash_attn stand-in: inference only (dropout_p must be 0)")
    if causal:
        raise NotImplementedError("flash_attn stand-in: causal attention is not used by SparseDrive")
    scale = softmax_scale if softmax_scale is not None else 1.0 / _math.sqrt(q.shape[-1])
    qf, kf, vf = q.float(), kv[:, 0].float(), kv[:, 1].float()
    out = qf.new_zeros(qf.shape)
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for b in range(len(cq) - 1):
        q0, q1, k0, k1 = cq[b], cq[b + 1], ck[b], ck[b + 1]
        if q1 == q0 or k1 == k0:
            continue  # no key: flash returns 0 for these rows
        qs, ks, vs = qf[q0:q1].transpose(0, 1), kf[k0:k1].transpose(0, 1), vf[k0:k1].transpose(0, 1)  # [H, T, D]
        att = torch.softmax(torch.matmul(qs, ks.transpose(-1, -2)) * scale, dim=-1)
        out[q0:q1] = torch.matmul(att, vs).transpose(0, 1)
    return out


def flash_modules() -> dict:
    """The sys.modules entries that stand in for flash_attn (installed by adapters/sparsedrive.import_official)."""
    pkg = _types.ModuleType("flash_attn")
    pkg.__path__ = []
    pkg.__range_standin__ = True
    iface = _types.ModuleType("flash_attn.flash_attn_interface")
    iface.flash_attn_unpadded_kvpacked_func = flash_attn_unpadded_kvpacked_func
    iface.flash_attn_varlen_kvpacked_func = flash_attn_unpadded_kvpacked_func
    bp = _types.ModuleType("flash_attn.bert_padding")
    bp.unpad_input, bp.pad_input, bp.index_first_axis = unpad_input, pad_input, index_first_axis
    pkg.flash_attn_interface, pkg.bert_padding = iface, bp
    return {"flash_attn": pkg, "flash_attn.flash_attn_interface": iface, "flash_attn.bert_padding": bp}


def plain_flash_forward(self, q, kv, causal=False, key_padding_mask=None):
    """FlashAttention.forward of SparseDrive's attention.py, same data flow, float32 (q [B, T, H, D], kv [B, S, 2, H, D])."""
    from einops import rearrange

    batch_size, seqlen_q, seqlen_k = q.shape[0], q.shape[1], kv.shape[1]
    q, kv = q.float(), kv.float()
    dropout = self.dropout_p if self.training else 0.0
    cu_q = torch.arange(0, (batch_size + 1) * seqlen_q, step=seqlen_q, dtype=torch.int32, device=q.device)
    if key_padding_mask is None:
        qf, kvf = rearrange(q, "b s ... -> (b s) ..."), rearrange(kv, "b s ... -> (b s) ...")
        cu_k = torch.arange(0, (batch_size + 1) * seqlen_k, step=seqlen_k, dtype=torch.int32, device=kv.device)
        out = flash_attn_unpadded_kvpacked_func(qf, kvf, cu_q, cu_k, seqlen_q, seqlen_k, dropout,
                                                softmax_scale=self.softmax_scale, causal=causal)
    else:
        nheads = kv.shape[-2]
        qf = rearrange(q, "b s ... -> (b s) ...")
        x = rearrange(kv, "b s two h d -> b s (two h d)")
        x_unpad, _, cu_k, max_sk = unpad_input(x, key_padding_mask)
        x_unpad = rearrange(x_unpad, "nnz (two h d) -> nnz two h d", two=2, h=nheads)
        out = flash_attn_unpadded_kvpacked_func(qf, x_unpad, cu_q, cu_k, seqlen_q, max_sk, dropout,
                                                softmax_scale=self.softmax_scale, causal=causal)
    return rearrange(out, "(b s) ... -> b s ...", b=batch_size), None
