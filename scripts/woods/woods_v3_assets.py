#!/usr/bin/env python3
"""woods_v3 ground textures (public/assets/woods/v3/): the same five CC0 Poly Haven scans woods_v2 uses, at 2k with their
own scanned AO and roughness instead of 1k + derived maps. CPU only, no model.

  python3 scripts/woods/woods_v3_assets.py --src /workspace/range-graphics-scratch/v3/tex [--only floor,mud,stone,bed,moss]

Inputs  SRC/<slug>_{diff,nor_gl,rough,ao}_2k.jpg   (https://api.polyhaven.com/files/<slug>, CC0)
Outputs v3/<set>_diff.jpg   2048 px sRGB albedo (q85)
        v3/<set>_nor.jpg    2048 px OpenGL tangent normal (q80)
        v3/<set>_orm.jpg    1024 px, R = scanned ambient occlusion, G = scanned roughness (q85)
  mud = muddy_tracks, stone = rocky_trail, bed = river_small_rocks, moss = brown_mud_leaves_01: the 2k scan as is (same
  scan area per tile as the 1k set, so the tile sizes in woods.ts WOODS_V2.sets still hold, at twice the texel density).
  floor = forest_leaves_04: a non-repeating 2048 px / 2.0 m tile (1024 px/m, v2: 683 px/m) quilted (Efros-Freeman, min-error
  cuts, texlib.quilt) from the 2k scan with colour, normal, AO and roughness cut together, then made exactly periodic
  (Moisan).
  models = the 2k Poly Haven textures of the five glTF props woods_v2 already uses (dead_tree_trunk{,_02}, tree_stump_01,
  rock_moss_set_01, dry_branches_medium_01; same UVs as the simplified .glb, whose textures are 512 px), resized to 1024 px:
  v3/models/<slug>_{diff,nor,arm}.jpg (arm: R = AO, G = roughness, B = metalness).
Real-ESRGAN was evaluated for the 1k -> 2k step (BSD-3-Clause code and weights, but trained on DF2K; see ASSETS.md) and is not
used: the 2k scans exist, are CC0 and carry real detail instead of invented detail.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from texlib import flatten_light, moisan_periodic, quilt, seam_error, to8  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "assets" / "woods" / "v3"
SETS = {"mud": "muddy_tracks", "stone": "rocky_trail", "bed": "river_small_rocks", "moss": "brown_mud_leaves_01"}


def rd(p: Path, gray: bool = False) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return (im if gray else im[..., ::-1]).astype(np.float32) / 255.0


def wr(p: Path, a01: np.ndarray, q: int) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    a = to8(a01)
    if a.ndim == 3:
        a = a[..., ::-1]
    cv2.imwrite(str(p), a, [cv2.IMWRITE_JPEG_QUALITY, q])
    print(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB")


def orm(ao: np.ndarray, rough: np.ndarray, px: int = 1024) -> np.ndarray:
    a = cv2.resize(ao, (px, px), interpolation=cv2.INTER_AREA)
    r = cv2.resize(rough, (px, px), interpolation=cv2.INTER_AREA)
    return np.dstack([a, r, np.zeros_like(a)])


def build_set(src: Path, name: str, slug: str) -> None:
    print(name, slug)
    wr(OUT / f"{name}_diff.jpg", rd(src / f"{slug}_diff_2k.jpg"), 85)
    wr(OUT / f"{name}_nor.jpg", rd(src / f"{slug}_nor_gl_2k.jpg"), 80)
    wr(OUT / f"{name}_orm.jpg", orm(rd(src / f"{slug}_ao_2k.jpg", True), rd(src / f"{slug}_rough_2k.jpg", True)), 85)


def build_floor(src: Path) -> None:
    t = time.time()
    slug = "forest_leaves_04"
    size = 1536  # 2k scan (1.5 m) resampled to 1024 px/m
    rs = lambda a: cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)  # noqa: E731
    diff = flatten_light(to8(rd(src / f"{slug}_diff_2k.jpg")), sigma=135).astype(np.float32)
    nor = rd(src / f"{slug}_nor_gl_2k.jpg")
    ao = rd(src / f"{slug}_ao_2k.jpg", True)
    rough = rd(src / f"{slug}_rough_2k.jpg", True)
    stack = np.dstack([rs(diff), rs(nor), rs(ao)[..., None], rs(rough)[..., None]]).astype(np.float32)  # 3 + 3 + 1 + 1
    tile = quilt(stack, 2048, block=192, ov=48, tol=0.3, seed=7)
    per = np.clip(moisan_periodic(tile), 0, 1).astype(np.float32)
    print("floor quilt", per.shape, "seam/interior", seam_error(per[..., :3]), f"{time.time() - t:.0f}s")
    n = per[..., 3:6] * 2 - 1
    n[..., 2] = np.maximum(n[..., 2], 0.2)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    wr(OUT / "floor_diff.jpg", per[..., :3], 85)
    wr(OUT / "floor_nor.jpg", n * 0.5 + 0.5, 80)
    wr(OUT / "floor_orm.jpg", orm(per[..., 6], per[..., 7]), 85)


MODELS = ["dead_tree_trunk", "dead_tree_trunk_02", "tree_stump_01", "rock_moss_set_01", "dry_branches_medium_01"]


def build_models(src: Path, px: int = 1024) -> None:
    for slug in MODELS:
        print("model", slug)
        for tag, name, q in (("diff", "diff", 85), ("nor_gl", "nor", 80), ("arm", "arm", 85)):
            a = cv2.resize(rd(src / f"{slug}_{tag}_2k.jpg"), (px, px), interpolation=cv2.INTER_AREA)
            wr(OUT / "models" / f"{slug}_{name}.jpg", a, q)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--only", default="floor,mud,stone,bed,moss,models")
    ap.add_argument("--models-src", default=None, help="dir with the model textures (default: SRC/../mdl)")
    a = ap.parse_args()
    src = Path(a.src)
    for k in a.only.split(","):
        if k == "floor":
            build_floor(src)
        elif k == "models":
            build_models(Path(a.models_src) if a.models_src else src.parent / "mdl")
        else:
            build_set(src, k, SETS[k])


if __name__ == "__main__":
    main()
