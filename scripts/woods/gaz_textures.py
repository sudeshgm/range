#!/usr/bin/env python3
"""Builds public/assets/cars/gaz/*.jpg for suv_v4 (GAZ-67): python3 scripts/woods/gaz_textures.py SCRATCH_DIR
SCRATCH_DIR holds the unzipped ambientCG 1K-JPG downloads (CC0, https://ambientcg.com/get?file=<Id>_1K-JPG.zip) of
PaintedMetal004, PaintedMetal006, PaintedMetal013, Leather037; they are not committed. The tyre tread normal map is procedural (ours, CC0).
Outputs
  paint_wear.jpg (1024) R = scratch mask (PaintedMetal004 colour: grey scratches over red paint),
                        G = paint-chip mask (PaintedMetal006 colour: rust brown over green),
                        B = low-frequency roughness variation (PaintedMetal013 roughness)
  paint_nor.jpg  (1024) PaintedMetal004 NormalGL (scratch relief)
  leather_diff.jpg / leather_nor.jpg (512) Leather037 colour / NormalGL (seats)
  tread_nor.jpg  (256 x 512) tyre tread: 32 x 64 px lug cell, tile around the circumference, sidewall bands at both edges"""
import sys, numpy as np
from pathlib import Path
from PIL import Image
S = Path(sys.argv[1]); O = Path(__file__).resolve().parents[2] / "public/assets/cars/gaz"; O.mkdir(parents=True, exist_ok=True)
def ld(i, k): return Image.open(S / i / f"{i}_1K-JPG_{k}.jpg").convert("RGB")
def sm(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
c4 = np.asarray(ld("PaintedMetal004", "Color")).astype(np.float32) / 255
c6 = np.asarray(ld("PaintedMetal006", "Color")).astype(np.float32) / 255
r13 = np.asarray(ld("PaintedMetal013", "Roughness")).astype(np.float32)[..., 0] / 255
scratch = sm(c4[..., 1], 0.22, 0.65)
chip = sm(c6[..., 0] - c6[..., 1], -0.02, 0.22)
rough = (r13 - r13.min()) / (r13.max() - r13.min() + 1e-6)
Image.fromarray((np.stack([scratch, chip, rough], -1) * 255 + 0.5).astype(np.uint8)).save(O / "paint_wear.jpg", quality=86)
ld("PaintedMetal004", "NormalGL").save(O / "paint_nor.jpg", quality=86)
ld("Leather037", "Color").resize((512, 512), Image.LANCZOS).save(O / "leather_diff.jpg", quality=86)
ld("Leather037", "NormalGL").resize((512, 512), Image.LANCZOS).save(O / "leather_nor.jpg", quality=86)
# tyre tread: height field -> tangent-space normal (OpenGL, +y up). u = around the tyre (256 px, one tile = 8 lugs of 32 px), v = across (512 px)
W, H = 256, 512
y, x = np.mgrid[0:H, 0:W].astype(np.float32)
v = y / H; u = (x % 32) / 32
shoulder = sm(v, 0.10, 0.16) * (1 - sm(v, 0.84, 0.90))                  # sidewall bands are flat
lug_u = sm(u, 0.06, 0.16) * (1 - sm(u, 0.62, 0.72))                      # lug blocks with gaps
half = (np.floor(x / 32) % 2) * 0.5                                      # staggered rows
vc = (v * 4 + 0.5 * ((x // 32) % 2)) % 1.0
lug_v = sm(vc, 0.04, 0.12) * (1 - sm(vc, 0.80, 0.88))
bar = sm(np.abs(v - 0.5), 0.0, 0.03)                                     # central rib groove
h = (0.2 + 0.8 * lug_u * lug_v) * shoulder + 0.35 * (1 - shoulder)
h = h * (0.85 + 0.15 * bar)
rng = np.random.default_rng(7); g = rng.normal(0, 1, (H, W)).astype(np.float32)
h = h + 0.02 * g
dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 10.0; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 10.0
n = np.stack([-dx, -dy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
Image.fromarray(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)).save(O / "tread_nor.jpg", quality=92)
for p in sorted(O.glob("*.jpg")): print(p.name, p.stat().st_size // 1024, "KB")
