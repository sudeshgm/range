#!/usr/bin/env python3
"""Build the private Visual-Only B2 v6.7 checkpoint (Idea Creator r13_visual_b2_v6_7_20261227.md, "B2 v6.7 change").

No training. Copies head_B2v6_6.pt (sha256 8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f) and changes ONLY the
checkpoint metadata input_zoom 1.30 -> 1.00. Head (state_dict, 46) and trunk (trunk_state_dict, 174) tensors and every other
metadata field stay identical. The output must stay private (never inside the git repo).

Usage:
  python make_head_v67.py --src /workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt \
      --dst /workspace/gpubot/b2-v6-7/head_B2v6_7.pt [--sums /workspace/gpubot/b2-v6-7/SHA256SUMS.txt]
Exit 0 on success, 2 if any assertion fails.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

V66_SHA = "8ae0c9c4eece73919e6fffd50cc2581506f25e5d47cfe4b96fd94a0aec87132f"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def _equal(a, b) -> bool:
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def compare(src: dict, dst: dict) -> dict:
    """Tensor diffs over state_dict + trunk_state_dict, and metadata keys that differ."""
    out = {}
    for grp in ("state_dict", "trunk_state_dict"):
        a, b = src[grp], dst[grp]
        changed, mx = [], 0.0
        same_keys = set(a) == set(b)
        if same_keys:
            for k in a:
                if not (a[k].dtype == b[k].dtype and torch.equal(a[k], b[k])):
                    changed.append(k)
                if a[k].is_floating_point() and a[k].numel():
                    mx = max(mx, float((a[k].double() - b[k].double()).abs().max()))
        out[grp] = {"same_keys": same_keys, "tensors": len(a), "changed_tensors": len(changed), "changed": changed[:20],
                    "max_abs_diff": mx}
    meta_keys = sorted((set(src) | set(dst)) - {"state_dict", "trunk_state_dict"})
    out["metadata_changed"] = {k: {"v66": src.get(k), "v67": dst.get(k)} for k in meta_keys
                               if k not in src or k not in dst or not _equal(src[k], dst[k])}
    out["metadata_keys"] = meta_keys
    return out


def build(src: Path, dst: Path) -> dict:
    src_sha = sha256_file(src)
    if src_sha != V66_SHA:
        raise AssertionError(f"{src}: sha256 {src_sha}, expected head_B2v6_6.pt {V66_SHA}")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck.get("format") == "visual_b2-v6" and ck.get("arm") == "B2v6", (ck.get("format"), ck.get("arm"))
    assert abs(float(ck["input_zoom"]) - 1.30) < 1e-9, ck["input_zoom"]
    assert ck.get("mask_accel") is True and ck.get("symmetric") is True
    new = dict(ck)
    new["input_zoom"] = 1.00
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, dst)
    back = torch.load(dst, map_location="cpu", weights_only=True)
    cmp = compare(ck, back)
    assert cmp["state_dict"]["changed_tensors"] == 0 and cmp["state_dict"]["max_abs_diff"] == 0.0, cmp["state_dict"]
    assert cmp["trunk_state_dict"]["changed_tensors"] == 0 and cmp["trunk_state_dict"]["max_abs_diff"] == 0.0, cmp["trunk_state_dict"]
    assert set(cmp["metadata_changed"]) == {"input_zoom"}, cmp["metadata_changed"]
    assert back["input_zoom"] == 1.00
    return {"src": str(src), "src_sha256": src_sha, "dst": str(dst), "dst_sha256": sha256_file(dst),
            "dst_bytes": dst.stat().st_size, "compare": cmp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/workspace/gpubot/b2-v6-6/train/kout/head_B2v6_6.pt")
    ap.add_argument("--dst", default="/workspace/gpubot/b2-v6-7/head_B2v6_7.pt")
    ap.add_argument("--sums", default=None, help="write SHA256SUMS.txt (sha256  filename) next to the output")
    a = ap.parse_args()
    dst = Path(a.dst).resolve()
    for parent in [dst] + list(dst.parents):
        if (parent / ".git").exists():
            print(f"refusing to write the private checkpoint inside a git repo: {dst}", file=sys.stderr)
            return 2
    try:
        r = build(Path(a.src), dst)
    except AssertionError as e:
        print("FAIL", e, file=sys.stderr)
        return 2
    if a.sums:
        Path(a.sums).write_text(f"{r['dst_sha256']}  {dst.name}\n")
    c = r["compare"]
    print(f"wrote {dst} ({r['dst_bytes']} B) sha256 {r['dst_sha256']}")
    print(f"head tensors changed {c['state_dict']['changed_tensors']}/{c['state_dict']['tensors']}, trunk tensors changed "
          f"{c['trunk_state_dict']['changed_tensors']}/{c['trunk_state_dict']['tensors']}, metadata changed {c['metadata_changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
