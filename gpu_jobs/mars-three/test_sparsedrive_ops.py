#!/usr/bin/env python3
"""Checks for adapters/sparsedrive_ops.py (pure-torch DeformableAggregation, no compiled op, no checkpoint).

  python3 gpu_jobs/mars-three/test_sparsedrive_ops.py

1. vs the line-by-line scalar port of the CUDA kernel (adapters.sparsedrive_ops.scalar_reference): random features, mixed
   per-camera spatial shapes, groups, locations spread over [-0.2, 1.2] including exactly 0, 1, outermost half pixels and NaN
   (treated as outside) -> max error < 1e-5.
2. vs the official pure-PyTorch path (grid_sample, DeformableFeatureAggregation.feature_sampling / multi_view_level_fusion
   from the pinned checkout, when cache/SparseDrive exists) for locations in the interior: identical to 1e-5. The two differ
   only for locations at the border, where the CUDA kernel (and so this op) drops the sample and grid_sample blends.
3. the kernel's early-out is kept: a location with loc <= 0 or >= 1 contributes nothing for every scale of that camera.
4. the official `feature_maps_format` layout (col_feats, spatial_shape, scale_start_index) round-trips into the op.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

from adapters import sparsedrive_ops as O  # noqa: E402

OPS_INIT = None
for c in (JOB / "cache", Path("/workspace/range-generic/gpu_jobs/mars-three/cache")):
    f = c / "SparseDrive" / "projects" / "mmdet3d_plugin" / "ops" / "__init__.py"
    if f.exists():
        OPS_INIT = f
        break


def make(bs=2, a=5, p=3, cams=3, c=16, g=4, shapes=((6, 8), (3, 4)), seed=0, lo=-0.2, hi=1.2):
    gen = torch.Generator().manual_seed(seed)
    maps = [[torch.randn(bs, c, h, w, generator=gen) for (h, w) in shapes] for _ in range(cams)]
    spatial = torch.tensor([list(shapes)] * cams, dtype=torch.int64)
    rows = [sum(h * w for h, w in shapes)] * cams
    feat = torch.cat([torch.cat([m.flatten(2).permute(0, 2, 1) for m in cam], dim=1) for cam in maps], dim=1)
    ssi = torch.zeros(cams, len(shapes), dtype=torch.int64)
    off = 0
    for i in range(cams):
        for j, (h, w) in enumerate(shapes):
            ssi[i, j] = off
            off += h * w
    loc = torch.rand(bs, a, p, cams, 2, generator=gen) * (hi - lo) + lo
    wts = torch.rand(bs, a, p, cams, len(shapes), g, generator=gen)
    return maps, feat, spatial, ssi, loc, wts


def test_matches_scalar_kernel():
    for seed, (c, g, shapes) in enumerate(((16, 4, ((6, 8), (3, 4))), (8, 8, ((5, 7),)), (12, 3, ((4, 4), (2, 2), (1, 1))))):
        _, feat, spatial, ssi, loc, wts = make(c=c, g=g, shapes=shapes, seed=seed)
        # exact edges, outermost half pixels and a NaN
        loc[0, 0, 0, 0] = torch.tensor([0.0, 0.5])
        loc[0, 0, 1, 0] = torch.tensor([1.0, 0.5])
        loc[0, 1, 0, 0] = torch.tensor([0.5 / shapes[0][1] * 0.5, 0.3])
        loc[0, 1, 1, 0] = torch.tensor([1 - 0.5 / shapes[0][1] * 0.5, 0.7])
        loc[1, 2, 0, 1] = torch.tensor([float("nan"), 0.4])
        got = O.deformable_aggregation(feat, spatial, ssi, loc, wts)
        want = O.scalar_reference(feat, spatial, ssi, torch.nan_to_num(loc, nan=-1.0), wts).float()  # NaN -> outside
        err = float((got - want).abs().max())
        assert got.shape == (2, 5, c) and torch.isfinite(got).all() and err < 1e-5, err
    # cameras with different spatial shapes (the per-shape batching path), built by hand
    gen = torch.Generator().manual_seed(11)
    per_cam = (((6, 8), (3, 4)), ((5, 7), (2, 3)), ((6, 8), (3, 4)))
    c, g, bs = 8, 2, 2
    feat = torch.cat([torch.randn(bs, h * w, c, generator=gen) for cam in per_cam for h, w in cam], dim=1)
    spatial = torch.tensor([list(cam) for cam in per_cam], dtype=torch.int64)
    ssi, off = torch.zeros(3, 2, dtype=torch.int64), 0
    for i, cam in enumerate(per_cam):
        for j, (h, w) in enumerate(cam):
            ssi[i, j], off = off, off + h * w
    loc = torch.rand(bs, 4, 3, 3, 2, generator=gen) * 1.4 - 0.2
    wts = torch.rand(bs, 4, 3, 3, 2, g, generator=gen)
    got = O.deformable_aggregation(feat, spatial, ssi, loc, wts)
    mixed = float((got - O.scalar_reference(feat, spatial, ssi, loc, wts).float()).abs().max())
    assert mixed < 1e-5, mixed
    err = max(err, mixed)
    print(f"  pure-torch DeformableAggregation == scalar port of the CUDA kernel (max abs err {err:.1e}, edges / half pixels / NaN, "
          "mixed per-camera shapes)")


def test_border_rule():
    _, feat, spatial, ssi, loc, wts = make(a=2, p=1, cams=1, shapes=((4, 4), (2, 2)), seed=3, lo=0.2, hi=0.8)
    inside = O.deformable_aggregation(feat, spatial, ssi, loc, wts)
    for bad in ([0.0, 0.5], [1.0, 0.5], [0.5, 0.0], [0.5, 1.0], [-0.3, 0.5], [0.5, 1.4]):
        l2 = loc.clone()
        l2[:, 0, 0, 0] = torch.tensor(bad)
        out = O.deformable_aggregation(feat, spatial, ssi, l2, wts)
        assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0])), bad  # the only sample of anchor 0 is dropped
        assert torch.equal(out[:, 1], inside[:, 1])
    print("  border rule: a location with loc <= 0 or >= 1 (either axis) contributes nothing for every scale; others unchanged")


def test_matches_official_grid_sample_path():
    if OPS_INIT is None:
        print("  (skipped: cache/SparseDrive not checked out; grid_sample cross-check)")
        return
    import importlib.util
    import types

    path = OPS_INIT.parent.parent / "models" / "blocks.py"
    src = path.read_text()
    # the two official static methods + the fusion, extracted from the pinned file (no mmcv needed)
    ns: dict = {"torch": torch, "List": list, "Optional": type(None)}
    import typing

    ns.update({"List": typing.List, "Optional": typing.Optional})
    start = src.index("    @staticmethod\n    def project_points")
    end = src.index("@PLUGIN_LAYERS.register_module()\nclass DenseDepthNet")
    body = src[start:end]
    cls_src = "class D:\n    num_groups = 4\n    group_dims = 4\n    num_pts = 3\n    embed_dims = 16\n" + body
    exec(compile(cls_src.replace("DeformableFeatureAggregation.", "D."), "official_blocks_excerpt", "exec"), ns)
    D = ns["D"]
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    bs, a, p, cams, c, g, shapes = 2, 6, 3, 3, 16, 4, ((8, 12), (4, 6))
    maps, feat, spatial, ssi, loc, wts = make(bs, a, p, cams, c, g, shapes, seed=5, lo=0.1, hi=0.9)
    # official path: fm per level [bs, cams, C, h, w]; key points projected by an identity-like camera: build 3D points whose
    # projection is `loc` by using projection_mat = [[W,0,0,0],[0,H,0,0],[0,0,0,1]] with image_wh = (W, H)
    W, H = 100.0, 50.0
    pm = torch.zeros(bs, cams, 4, 4)
    pm[..., 0, 0], pm[..., 1, 1], pm[..., 2, 3], pm[..., 3, 3] = W, H, 1.0, 1.0
    kp = torch.zeros(bs, a, p, 3)
    # point = (x, y, 1) -> (W x, H y, 1) / 1 -> / (W, H) = (x, y): one location per cam, so use one cam's loc for all cams
    loc_one = loc[:, :, :, :1].expand(-1, -1, -1, cams, -1).contiguous()
    kp[..., 0], kp[..., 1], kp[..., 2] = loc_one[:, :, :, 0, 0], loc_one[:, :, :, 0, 1], 1.0
    fm = [torch.stack([maps[i][j] for i in range(cams)], dim=1) for j in range(len(shapes))]  # [bs, cams, C, h, w]
    feats = D.feature_sampling(fm, kp, pm, torch.tensor([[W, H]] * cams).expand(bs, -1, -1))
    w_off = wts.permute(0, 1, 3, 4, 2, 5)  # official order [bs, A, cams, levels, P, G]
    off = D().multi_view_level_fusion(feats, w_off).sum(dim=2)  # [bs, A, C]
    ours = O.deformable_aggregation(feat, spatial, ssi, loc_one, wts)
    err = float((off - ours).abs().max())
    assert err < 1e-5, err
    print(f"  interior locations: equal to the official grid_sample path (max abs err {err:.1e})")


def test_feature_maps_format_layout():
    if OPS_INIT is None:
        print("  (skipped: cache/SparseDrive not checked out; feature_maps_format layout)")
        return
    src = OPS_INIT.read_text().replace("from .deformable_aggregation import DeformableAggregationFunction\n", "")
    ns: dict = {"torch": torch}
    exec(compile(src.replace("import torch\n", "", 1), "official_ops_init", "exec"), {**ns, "DeformableAggregationFunction": None}, ns)
    maps, feat, spatial, ssi, loc, wts = make(seed=7, lo=0.1, hi=0.9)
    fm = [torch.stack([maps[i][j] for i in range(3)], dim=1) for j in range(2)]
    col, sp, si = ns["feature_maps_format"](fm)
    assert torch.equal(col, feat) and torch.equal(sp, spatial) and torch.equal(si, ssi)
    assert torch.equal(O.apply(col, sp, si, loc, wts), O.deformable_aggregation(feat, spatial, ssi, loc, wts))
    print("  official feature_maps_format output (col_feats, spatial_shape, scale_start_index) feeds the op unchanged")


def main() -> int:
    test_matches_scalar_kernel()
    test_border_rule()
    test_matches_official_grid_sample_path()
    test_feature_maps_format_layout()
    print("test_sparsedrive_ops OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
