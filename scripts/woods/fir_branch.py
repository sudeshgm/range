#!/usr/bin/env python3
"""Fir branch-spray card atlas for the 3D conifer crowns (woods_v2): public/assets/woods/trees/fir_branch_{diff,alpha}.jpg.

Procedural (this repo, CC0): two flat fir sprays (a main twig, alternating side twigs, two-ranked needles), drawn at 2x
and box-downsampled. Needle colours are taken from the fir_sapling_medium impostor atlas (fir_diff.jpg, Poly Haven
CC0 model by Rob Tuytel / Rico Cilliers): its 25 / 50 / 95th-percentile opaque colours set the shadowed, mid and tip
tones, so the 3D crowns keep the colour of the scanned model. Card layout: u = 0 at the twig base, u = 1 at the tip;
the top half of the atlas is spray A, the bottom half spray B.

  python3 scripts/woods/fir_branch.py
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
TREES = ROOT / "public" / "assets" / "woods" / "trees"
W, H = 1024, 512  # output atlas
S = 2  # supersampling


def palette() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(Image.open(TREES / "fir_diff.jpg").convert("RGB"), np.float64) / 255
    a = np.asarray(Image.open(TREES / "fir_alpha.jpg").convert("L"), np.float64) / 255
    px = d[a > 0.7]
    return tuple(np.percentile(px, q, axis=0) for q in (25, 50, 95))  # type: ignore[return-value]


def spray(draw_c: ImageDraw.ImageDraw, draw_a: ImageDraw.ImageDraw, x0: float, y0: float, w: float, h: float, seed: int,
          dark: np.ndarray, mid: np.ndarray, tip: np.ndarray) -> None:
    rng = random.Random(seed)

    def col(t: float, shade: float) -> tuple[int, int, int]:
        base = dark + (mid - dark) * shade
        c = base + (tip - base) * max(0.0, t) ** 1.6 * 0.9
        c = c * (0.85 + 0.3 * rng.random())
        return tuple(int(max(0, min(255, v * 255))) for v in c)  # type: ignore[return-value]

    def twig(px: float, py: float, ang: float, length: float, width: float, depth: int, t0: float) -> None:
        steps = max(4, int(length / (5 * S)))
        bend = (rng.random() - 0.5) * (0.08 if depth == 0 else 0.3)
        pts = []
        for i in range(steps + 1):
            t = i / steps
            a = ang + bend * t
            pts.append((px + math.cos(a) * length * t, py + math.sin(a) * length * t, a, t))
        # stem
        stem = (64, 50, 34)
        for (xa, ya, _, _), (xb, yb, _, _) in zip(pts, pts[1:]):
            draw_c.line([(xa, ya), (xb, yb)], fill=stem, width=max(1, int(width)))
            draw_a.line([(xa, ya), (xb, yb)], fill=255, width=max(1, int(width)))
        # needles: two-ranked, both sides, shorter toward the tip
        n = int(length / (2.2 * S))
        for k in range(n):
            t = (k + rng.random() * 0.5) / n
            i = min(steps - 1, int(t * steps))
            xa, ya, a, _ = pts[i]
            xb, yb, _, _ = pts[i + 1]
            f = t * steps - i
            cx, cy = xa + (xb - xa) * f, ya + (yb - ya) * f
            nl = (17 + rng.random() * 7) * S * (1.0 - 0.4 * t) * (1.0, 0.85, 0.7)[depth]
            for side in (-1, 1):
                na = a + side * (math.radians(62 + rng.random() * 22)) - side * 0.15 * t
                ex, ey = cx + math.cos(na) * nl, cy + math.sin(na) * nl
                shade = 0.35 + 0.65 * rng.random()
                c = col(t0 + (1 - t0) * t, shade)
                draw_c.line([(cx, cy), (ex, ey)], fill=c, width=int(2.0 * S))
                draw_a.line([(cx, cy), (ex, ey)], fill=255, width=int(2.0 * S))
        if depth < 2:
            # alternating side twigs, longest in the middle third (ovate spray); small sub-twigs on those
            m = 22 if depth == 0 else 6
            for k in range(1, m):
                t = k / m + (rng.random() - 0.5) * 0.03
                i = min(steps - 1, int(t * steps))
                xa, ya, a, _ = pts[i]
                side = 1 if k % 2 else -1
                env = math.sin(math.pi * min(1.0, t * 1.08)) ** 0.8
                sl = (h * 0.5 if depth == 0 else length * 0.42) * env * (0.8 + 0.35 * rng.random())
                if sl < 10 * S:
                    continue
                twig(xa, ya, a + side * math.radians(45 + rng.random() * 18), sl, width * 0.6, depth + 1, t if depth == 0 else t0)

    twig(x0, y0 + h / 2, (rng.random() - 0.5) * 0.08, w * 0.97, 3.2 * S, 0, 0.0)


def main() -> None:
    dark, mid, tip = palette()
    cimg = Image.new("RGB", (W * S, H * S), tuple(int(v * 255) for v in dark))
    aimg = Image.new("L", (W * S, H * S), 0)
    dc, da = ImageDraw.Draw(cimg), ImageDraw.Draw(aimg)
    half = H * S // 2
    spray(dc, da, 6 * S, 0, W * S - 12 * S, half, 11, dark, mid, tip)
    spray(dc, da, 6 * S, half, W * S - 12 * S, half, 23, dark, mid, tip)
    cimg = cimg.resize((W, H), Image.BOX)
    aimg = aimg.resize((W, H), Image.BOX)
    TREES.mkdir(parents=True, exist_ok=True)
    cimg.save(TREES / "fir_branch_diff.jpg", quality=90)
    aimg.save(TREES / "fir_branch_alpha.jpg", quality=92)
    a = np.asarray(aimg, np.float64) / 255
    print("coverage", round(float((a > 0.45).mean()), 3), "->", TREES)


if __name__ == "__main__":
    main()
