#!/usr/bin/env python3
"""Moon / Europa textures for the airless worlds (src/range/space.ts), from NASA public-domain imagery.

  python3 scripts/space/make_space_assets.py SRC_DIR        # needs numpy, scipy, opencv (headless), pillow

SRC_DIR holds the downloaded originals (URLs in ASSETS.md, all NASA, public domain):
  Moon_-_Apollo_Astronaut_Bootprint.jpg   nasa/NASA-3D-Resources "Images and Textures/Moon - Apollo Astronaut Bootprint"
                                           (the Apollo 11 bootprint Hasselblad frame, AS11-40-5878 series, NASA/JSC)
  as17_earth_1280.jpg                      AS17-148-22727 "The Blue Marble" (NASA/JSC), 1280 px copy from Wikimedia Commons
  PIA07782.jpg                             Cassini ISS global map of Jupiter (NASA/JPL/Space Science Institute)
  PIA01127.jpg                             Galileo SSI enhanced-colour Conamara Chaos, Europa (NASA/JPL/Univ. of Arizona)
Writes public/assets/space/{moon,europa}/... The regolith normal map is derived from photo luminance (shape-from-
shading proxy, not a measurement); the craterlet normal map is generated from the lunar equilibrium crater
size-frequency law; Europa's metre-scale frost texture is procedural (no imagery of Europa finer than ~6 m/px exists)
and only its large-scale ice / non-ice pattern comes from Galileo. No model weights, no AI generation."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "woods"))
import texlib  # noqa: E402  (quilting, Moisan periodic, normal_from_height)

OUT = ROOT / "public" / "assets" / "space"


def save(path: Path, img01: np.ndarray, q: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = texlib.to8(img01)
    if a.ndim == 3:
        a = a[..., ::-1]
    cv2.imwrite(str(path), a, [cv2.IMWRITE_JPEG_QUALITY, q] if path.suffix == ".jpg" else [])
    print(f"{path.relative_to(ROOT)}  {path.stat().st_size // 1024} KB")


def normal_rgb(n: np.ndarray) -> np.ndarray:
    return n * 0.5 + 0.5


def periodic_blur(a: np.ndarray, s: float) -> np.ndarray:
    pad = int(s * 4) + 1
    b = np.pad(a, pad, mode="wrap")
    return cv2.GaussianBlur(b, (0, 0), s)[pad:-pad, pad:-pad]


def regolith(src: Path) -> None:
    """Apollo 11 bootprint frame: remove the reseau crosses, flatten the light, quilt a 1024 px tile (~0.45 m), periodic."""
    im = cv2.imread(str(src / "Moon_-_Apollo_Astronaut_Bootprint.jpg"))[..., ::-1]
    h, w = im.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for i in range(-1, 6):  # reseau grid measured on this scan: pitch 353 px, origin (229, 212), drift 1 px per row
        for j in range(-1, 6):
            y, x = 229 + 353 * i, 212 + 353 * j + i
            cv2.rectangle(mask, (x - 17, y - 17), (x + 17, y + 17), 255, -1)
    clean = cv2.inpaint(np.ascontiguousarray(im[..., ::-1]), mask, 7, cv2.INPAINT_TELEA)[..., ::-1]
    # lower-left quarter: near-nadir view of undisturbed regolith, away from the bootprint (x > 880, y > 900)
    crop = clean[960:1840, 20:880].astype(np.float32) / 255.0
    crop = texlib.flatten_light(texlib.to8(crop), sigma=70)
    grey = crop.mean(2, keepdims=True)
    crop = grey + (crop - grey) * 0.3  # the scan's colour cast (film + reproduction) is not the soil colour: keep 30 %
    crop, frac = texlib.suppress_bright_outliers(crop, z=3.2, grow=4, blur=1.5)
    tile = texlib.quilt(crop, out=1024, block=104, ov=26, tol=0.3, seed=5)
    tile = np.clip(texlib.moisan_periodic(tile), 0, 1)
    lum = tile.mean(2)
    tile = np.clip(tile * (0.5 / lum.mean()), 0, 1)  # normalised; space.ts sets the albedo through the material colour
    save(OUT / "moon" / "regolith_diff.jpg", tile, 88)
    # luminance as a relief proxy (photo shading under a low sun): high-passed, periodic
    hgt = periodic_blur(lum, 1.2) - periodic_blur(lum, 24)
    save(OUT / "moon" / "regolith_nor.jpg", normal_rgb(texlib.normal_from_height(hgt / (hgt.std() + 1e-6), 0.9)), 92)
    print("seam error", texlib.seam_error(tile), "outlier frac", round(frac, 4))


def craterlets(size: int = 1024, metres: float = 8.0, seed: int = 3) -> None:
    """Periodic 8 m tile of sub-metre craters: N(>D) = 0.079 D^-2 per m^2 (equilibrium, Gault 1970), D 4 cm-1 m,
    depth/diameter 0.04-0.2, rim 0.12-0.42 of depth, as worlds.ts reliefOne (bowl + rim + ejecta)."""
    rng = np.random.default_rng(seed)
    d0, d1 = 0.04, 1.0
    n = int(0.079 * metres * metres * (d0 ** -2 - d1 ** -2))
    D = (d0 ** -2 - rng.random(n) * (d0 ** -2 - d1 ** -2)) ** -0.5
    px = metres / size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) * px
    hgt = np.zeros((size, size), np.float32)
    for k in np.argsort(-D):
        r = D[k] / 2
        cx, cz = rng.random(2) * metres
        fresh = rng.random() ** 3
        d = (0.04 + 0.16 * fresh) * D[k]
        rim = d * (0.12 + 0.3 * fresh)
        ext = 2.2 * r
        i0, i1 = int((cz - ext) / px) - 1, int((cz + ext) / px) + 2
        j0, j1 = int((cx - ext) / px) - 1, int((cx + ext) / px) + 2
        ii = np.arange(i0, i1) % size
        jj = np.arange(j0, j1) % size
        dz = (np.arange(i0, i1) * px - cz)[:, None]
        dx = (np.arange(j0, j1) * px - cx)[None, :]
        u = np.sqrt(dx * dx + dz * dz) / r
        kk = 1 / 2.2 ** 3
        prof = np.where(u < 1, -d + (d + rim) * u * u, rim * (1 / np.maximum(u, 1e-6) ** 3 - kk) / (1 - kk))
        prof = np.where(u >= 2.2, 0, prof)
        hgt[np.ix_(ii, jj)] += prof.astype(np.float32)
    # normal in tangent space: slope = dh/dx (metres per metre)
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) / (2 * px)
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) / (2 * px)
    nn = np.dstack([-gx, gy, np.ones_like(hgt)])
    nn /= np.linalg.norm(nn, axis=2, keepdims=True)
    save(OUT / "moon" / "craterlets_nor.jpg", normal_rgb(nn), 92)
    print("craterlets", n, "rms slope deg", round(float(np.degrees(np.arctan(np.sqrt((gx ** 2 + gy ** 2).mean())))), 1))


def earth(src: Path) -> None:
    im = cv2.imread(str(src / "as17_earth_1280.jpg"))[..., ::-1].astype(np.float32) / 255
    m = im.max(2) > 0.08
    ys, xs = np.where(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    r = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2
    S = 512
    M = np.float32([[S / (2 * r), 0, S / 2 - cx * S / (2 * r)], [0, S / (2 * r), S / 2 - cy * S / (2 * r)]])
    disc = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA)
    save(OUT / "moon" / "earth_disc.jpg", disc, 92)


def jupiter(src: Path) -> None:
    im = cv2.imread(str(src / "PIA07782.jpg"))[..., ::-1].astype(np.float32) / 255
    im = cv2.resize(im, (2048, 1024), interpolation=cv2.INTER_AREA)
    save(OUT / "europa" / "jupiter.jpg", im, 90)


def europa(src: Path) -> None:
    """Ice / non-ice mask from the Galileo enhanced-colour Conamara frame (redness = the reddish-brown non-ice
    material), a periodic 1024 px tile; plus a procedural frost micro-texture and its normal map."""
    im = cv2.imread(str(src / "PIA01127.jpg"))[..., ::-1].astype(np.float32) / 255
    red = im[..., 0] - 0.5 * (im[..., 1] + im[..., 2])
    red = (red - np.percentile(red, 35)) / (np.percentile(red, 97) - np.percentile(red, 35) + 1e-6)
    lum = im.mean(2)
    lum = (lum - lum.mean()) / (lum.std() + 1e-6)
    h, w = red.shape
    crop = np.dstack([np.clip(red, 0, 1), np.clip(0.5 + 0.18 * lum, 0, 1), np.zeros_like(red)])[:, : min(w, 1100)]
    crop = cv2.resize(crop, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    tile = texlib.quilt(crop, out=1024, block=128, ov=32, tol=0.3, seed=2)
    tile = np.clip(texlib.moisan_periodic(tile), 0, 1)
    tile[..., 2] = 0
    save(OUT / "europa" / "lineae_mask.jpg", tile, 90)
    rng = np.random.default_rng(9)
    S = 1024
    acc = np.zeros((S, S), np.float32)
    for sc, amp in ((2, 0.5), (6, 0.8), (18, 1.0), (60, 0.7)):
        n = rng.standard_normal((S, S)).astype(np.float32)
        acc += amp * periodic_blur(n, sc) * sc ** 0.5
    acc = (acc - acc.mean()) / acc.std()
    grains = periodic_blur(rng.standard_normal((S, S)).astype(np.float32), 0.8)
    grains = (grains - grains.mean()) / grains.std()
    frost = np.clip(0.55 + 0.06 * acc + 0.03 * grains, 0, 1)
    save(OUT / "europa" / "frost_diff.jpg", np.dstack([frost * 0.99, frost * 1.0, frost * 1.02]).clip(0, 1), 88)
    save(OUT / "europa" / "frost_nor.jpg", normal_rgb(texlib.normal_from_height(acc * 0.6 + grains * 0.25, 1.2)), 92)


def lrv_mesh() -> None:
    """LRV tyre: zinc-coated woven steel wire (0.083 cm strands) with titanium chevrons over 50 % of the tread."""
    S = 256
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    weave = 0.5 + 0.25 * np.sin(xx / S * 2 * math.pi * 24) * np.sin(yy / S * 2 * math.pi * 24)
    weave += 0.2 * (np.sin((xx + yy) / S * 2 * math.pi * 48) > 0.6)
    t = np.clip(weave, 0, 1) * 0.55
    # chevrons: V shapes across the tread (u = across, v = around), 0.5 coverage
    u = xx / S - 0.5
    v = yy / S
    chev = ((v * 12 + np.abs(u) * 2.2) % 1.0) < 0.5
    out = np.dstack([t, t, t * 0.97])
    out[chev] = np.array([0.62, 0.62, 0.6])
    # three.js CylinderGeometry: texture x runs around the tyre, y across it
    save(OUT / "moon" / "lrv_tyre.png", np.ascontiguousarray(out.transpose(1, 0, 2)))


def main() -> None:
    src = Path(sys.argv[1])
    if len(sys.argv) > 2:  # one part only: tyre | europa
        return {"tyre": lrv_mesh, "europa": lambda: europa(src)}[sys.argv[2]]()
    regolith(src)
    craterlets()
    earth(src)
    jupiter(src)
    europa(src)
    lrv_mesh()


if __name__ == "__main__":
    main()
