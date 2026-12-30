#!/usr/bin/env python3
"""Build 1k/512 surface textures for Venus (public/assets/atmo/) from CC0 Poly Haven Earth-analogue scans
plus optional NASA/JPL Magellan SAR structural normal modulation (never used as visible albedo).

Sources:
- Venus basalt plains & slabs: Poly Haven CC0 'rocks_ground_02' and 'rock_boulder_cracked'
  (https://polyhaven.com/a/rocks_ground_02, https://polyhaven.com/a/rock_boulder_cracked), recoloured to warm
  ochre soil and lighter yellow-brown basalt slabs under warm Venusian atmospheric light. Normal map includes a subtle 12% large-scale
  structural lineation from NASA/JPL Magellan SAR PIA00085 (public domain; height/normal only, never albedo).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "assets" / "atmo"
PH = Path("/workspace/rg-worlds-scratch/polyhaven")
REF_PIA00085 = Path("/workspace/rg-worlds-scratch/refs/venus_plains_PIA00085.jpg")


def load_rgb(path: Path, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb(arr: np.ndarray, path: Path, quality: int = 86) -> None:
    Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).save(path, quality=quality)


def to_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def make_seamless_gray(img_gray: np.ndarray, size: int) -> np.ndarray:
    h, w = img_gray.shape
    s = min(h, w)
    im = Image.fromarray(np.clip(img_gray[:s, :s] * 255, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    t = np.linspace(0, 2 * np.pi, size, endpoint=False, dtype=np.float32)
    wx = 0.5 - 0.5 * np.cos(t)
    wy = 0.5 - 0.5 * np.cos(t)
    w2 = wy[:, None] * wx[None, :]
    b = np.roll(np.roll(a, size // 2, axis=0), size // 2, axis=1)
    out = a * w2 + b * (1.0 - w2)
    lo, hi = np.percentile(out, [2, 98])
    return np.clip((out - lo) / max(hi - lo, 1e-4), 0.0, 1.0)


def height_to_normal_arr(h: np.ndarray, strength: float) -> np.ndarray:
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + nz * nz)
    return np.stack([(-dx * inv) * 0.5 + 0.5, (-dy * inv) * 0.5 + 0.5, (nz * inv) * 0.5 + 0.5], axis=-1)


def build_venus() -> None:
    d = OUT / "venus"
    d.mkdir(parents=True, exist_ok=True)
    n = 1024

    rock_diff = load_rgb(PH / "rocks_ground_02" / "Diffuse.jpg", n)
    rock_nor = load_rgb(PH / "rocks_ground_02" / "nor_gl.jpg", n)
    rock_rough = load_rgb(PH / "rocks_ground_02" / "Rough.jpg", n)

    # Low-contrast warm ochre fine soil with slightly lighter scanned rock plates.
    rl = to_luma(rock_diff)
    rr = to_luma(rock_rough)
    detail = np.tanh((rl - np.median(rl)) / max(float(np.std(rl)), 1e-4) * 0.65)
    plates = np.clip((rl - np.percentile(rl, 45)) / max(float(np.percentile(rl, 85) - np.percentile(rl, 45)), 1e-4), 0, 1)
    soil = np.array([0.55, 0.445, 0.275], dtype=np.float32)
    rock = np.array([0.66, 0.545, 0.355], dtype=np.float32)
    blend = (0.35 * plates)[..., None]
    rgb = (soil * (1 - blend) + rock * blend) * (1 + 0.10 * detail[..., None] - 0.04 * (rr[..., None] - rr.mean()))
    save_rgb(rgb, d / "basalt_diff.jpg", quality=86)

    # Combine CC0 fractured basalt normal map with subtle 12% NASA/JPL Magellan PIA00085 lineation normal (height/structure only)
    nor = rock_nor.copy()
    if REF_PIA00085.exists():
        sar = np.asarray(Image.open(REF_PIA00085).convert("L"), dtype=np.float32) / 255.0
        mag = make_seamless_gray(sar[80:760, 420:820], n)
        mag_nor = height_to_normal_arr(mag, 3.0)
        nor = rock_nor * 0.88 + mag_nor * 0.12
    save_rgb(nor, d / "basalt_nor.jpg", quality=86)

    # 3D Venus platy basalt slabs: lighter warm yellow-brown rock than the surrounding fine soil.
    m5 = 512
    sd = load_rgb(PH / "rock_boulder_cracked" / "Diffuse.jpg", m5)
    sn = load_rgb(PH / "rock_boulder_cracked" / "nor_gl.jpg", m5)
    sl = to_luma(sd)
    detail = np.tanh((sl - np.median(sl)) / max(float(np.std(sl)), 1e-4) * 0.65)
    slab = np.array([0.73, 0.605, 0.395], dtype=np.float32)
    save_rgb(slab * (1 + 0.085 * detail[..., None]), d / "slab_diff.jpg", quality=86)
    flat = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    save_rgb(flat * 0.35 + sn * 0.65, d / "slab_nor.jpg", quality=86)
    print("Built Venus CC0-derived assets in", d)


if __name__ == "__main__":
    build_venus()
