#!/usr/bin/env python3
"""Bake the material weights (splat) and the macro albedo of the Mars "nasa_v2" look over the Hellas terrain.

Inputs: the Hellas world (gpu_jobs/mars-three/mars/hellas.json, heights through mars_scene.World), its dressing props
(rock / stone positions), and one HiRISE RED browse image of the Jezero crater floor (ESP_045994_1985, credit
NASA/JPL-Caltech/UArizona) cropped at its true scale (3.36 m per browse pixel) over the terrain footprint.
Per 0.5 m texel:
  M  = HiRISE brightness, low-passed (~5 m) and standardised     -> macro albedo (+-15 %) and dust vs. dark sand
  Rg = HiRISE local texture energy (rough, blocky ground)         -> bedrock / pebble lag vs. smooth fines
  rel = height minus its 15 m blur (crest > 0, trough < 0), slope -> sand in troughs, bedrock on crests / slopes
  apron = falloff around the baked scenery rocks                  -> pebble lag and bedrock near rocks
  two seeded noise fields (30 m, 9 m) break the patches up.
Scores go through a softmax with a constant score for the default terrain set (mars_rocky), so the four weights
(dust, sand, bedrock, pebble) plus the remainder sum to 1.
Outputs (committed): public/assets/ground/mars_v2_splat_a.png (RGB = dust, sand, bedrock weights),
mars_v2_splat_b.png (R = pebble weight, G = macro value, macro factor = lo + (hi - lo) * G, B = 0) and
mars_v2_splat.json (layout + provenance). RGB only: browsers premultiply decoded RGBA images, which would wipe the
colour channels wherever an alpha weight is 0.
Texel (i, j) covers world x = x0 + 0.5 i, z = z1 - 0.5 j (image row 0 = largest z, three.js flipY), where
x0 / z0 = samples min - 70 m (view.ts terrain(), mars_scene.py Renderer grid).

  python3 scripts/mars-world/make_mars_v2_splat.py [--hirise PATH] [--cache DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "gpu_jobs" / "mars-three"
sys.path.insert(0, str(JOB))
GROUND = ROOT / "public" / "assets" / "ground"
HIRISE_ID = "ESP_045994_1985"
HIRISE_URL = ("https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/ESP/ORB_045900_045999/"
              f"{HIRISE_ID}/{HIRISE_ID}_RED.browse.jpg")
HIRISE_MPP = 27505 * 0.25 / 2048  # RED map-projected: 27505 samples at 0.25 m, browse 2048 px wide -> 3.357 m/px
HIRISE_XY = (1060, 2480)  # crop origin (x, y) in browse pixels: crater floor, rough light / smooth dark patches
RES = 0.5
MACRO = (0.8, 1.2)
SEED = 20261211


def fbm(shape, scale_px, seed, octaves=4):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape)
    amp, s, tot = 1.0, scale_px, 0.0
    for _ in range(octaves):
        g = ndi.gaussian_filter(rng.standard_normal(shape), s, mode="reflect")
        out += amp * g / (g.std() + 1e-9)
        tot += amp
        amp *= 0.5
        s /= 2.0
    out /= tot
    return (out - out.mean()) / (out.std() + 1e-9)


def z(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hirise", type=Path, default=Path("/workspace/rg-mars-scratch/hirise") / f"{HIRISE_ID}.jpg")
    ap.add_argument("--cache", type=Path, default=JOB / "cache" / "mars")
    a = ap.parse_args()
    import mars_scene as ms

    world = ms.World()
    s = world.s
    pad = 70.0
    x0, x1 = s["x"].min() - pad, s["x"].max() + pad
    z0, z1 = s["z"].min() - pad, s["z"].max() + pad
    gres = 0.25
    nx = int(math.ceil((x1 - x0) / gres)) + 1
    nz = int(math.ceil((z1 - z0) / gres)) + 1
    grid = a.cache / f"hellas_grid_{world.digest}_{gres}.npz"
    if grid.exists():
        blob = np.load(grid)
        h, lat = blob["h"].astype(np.float64), blob["lateral"].astype(np.float64)
    else:
        X, Z = np.meshgrid(x0 + np.arange(nx) * gres, z0 + np.arange(nz) * gres)
        h = np.empty((nz, nx))
        lat = np.empty((nz, nx))
        for j in range(0, nz, 256):
            f = world.fields_v(X[j:j + 256], Z[j:j + 256])
            h[j:j + 256], lat[j:j + 256] = f["h"], f["lateral"]
    h = h[::2, ::2]
    lat = np.abs(lat[::2, ::2])  # 0.5 m texels at the grid nodes x0 + 0.5 i, z0 + 0.5 j (row j = z, flipped on save)
    H, W = h.shape
    xs = x0 + np.arange(W) * RES
    zs = z0 + np.arange(H) * RES
    # orbital: HiRISE crop at true scale, resampled onto the texel grid
    if not a.hirise.exists():
        a.hirise.parent.mkdir(parents=True, exist_ok=True)
        a.hirise.write_bytes(urllib.request.urlopen(HIRISE_URL, timeout=120).read())
    Image.MAX_IMAGE_PIXELS = None
    img = np.asarray(Image.open(a.hirise).convert("L")).astype(np.float64)
    cw = int(math.ceil(W * RES / HIRISE_MPP)) + 4
    ch = int(math.ceil(H * RES / HIRISE_MPP)) + 4
    cx, cy = HIRISE_XY
    crop = img[cy:cy + ch, cx:cx + cw]
    # image x -> world +x, image down -> world +z (any fixed orientation is as plausible as another)
    u = (xs - x0) / HIRISE_MPP + 1.5
    v = (zs - z0) / HIRISE_MPP + 1.5
    V, U = np.meshgrid(v, u, indexing="ij")
    hi = ndi.map_coordinates(crop, [V, U], order=3, mode="nearest")
    M = z(ndi.gaussian_filter(hi, 5.0 / RES))
    hp = hi - ndi.gaussian_filter(hi, 6.0 / RES)
    Rg = z(ndi.gaussian_filter(np.sqrt(ndi.gaussian_filter(hp * hp, 6.0 / RES)), 4.0 / RES))
    # terrain. The road corridor is graded and bermed: its relief is man-made, so the height terms fade out towards
    # the road (full weight from 15 m past the corridor), and no material band follows the road edge.
    reach = world.half + world.shoulder + 8
    t = np.clip((lat - reach - 2.0) / 13.0, 0, 1)
    nat = t * t * (3 - 2 * t)
    hs = ndi.gaussian_filter(h, 2.0 / RES)
    gz, gx = np.gradient(hs, RES)
    slope = z(np.hypot(gx, gz)) * nat
    rel = z(ndi.gaussian_filter(h, 2.5 / RES) - ndi.gaussian_filter(h, 15.0 / RES)) * nat
    hz = z(h) * nat
    # rocks: debris aprons around the baked scenery rocks (viewer GLB rocks / port ellipsoids)
    occ = np.zeros((H, W), bool)
    rad = np.zeros((H, W))
    for p in world.props:
        if p["kind"] != "rock":  # off-road scenery rocks only; the road stones are hazards and get no apron
            continue
        i = int(round((p["x"] - x0) / RES))
        j = int(round((p["z"] - z0) / RES))
        if 0 <= i < W and 0 <= j < H:
            occ[j, i] = True
            rad[j, i] = max(p["rx"], p["rz"])
    dist, (jj, ii) = ndi.distance_transform_edt(~occ, return_indices=True)
    n1 = fbm((H, W), 30.0 / RES, SEED)
    n2 = fbm((H, W), 9.0 / RES, SEED + 1)
    apron = np.exp(-(dist * RES) / (2.5 * np.maximum(rad[jj, ii], 0.4) + 1.5)) * np.clip(0.65 + 0.35 * n2, 0, 1)
    n3 = fbm((H, W), 18.0 / RES, SEED + 2)
    n4 = fbm((H, W), 3.0 / RES, SEED + 3)  # metre-scale edge break-up so patch borders are ragged, not blurred
    scores = np.stack([
        0.9 * M - 0.7 * Rg + 0.7 * n1 - 0.6 * slope - 0.3 * hz + 0.25 * n2 + 0.3 * n4 - 0.15,  # dust: bright, smooth, flat, low
        -0.9 * M - 0.5 * Rg - 1.1 * rel - 0.5 * slope - 0.6 * n1 + 0.35 * n2 - 0.3 * n4 - 0.7,  # dark sand: dark, smooth, troughs
        0.8 * Rg + 1.0 * slope + 0.9 * rel + 0.9 * apron + 0.5 * n3 - 0.9,            # light-toned bedrock: rough, crests
        0.6 * Rg + 1.2 * apron + 0.3 * slope + 0.7 * n3 * -1 + 0.4 * n2 + 0.3 * n4 - 0.3,  # pebble lag: rough, near rocks
        np.full((H, W), 0.55),                                                         # default terrain set (mars_rocky)
    ])
    k = 3.5
    e = np.exp(k * (scores - scores.max(0, keepdims=True)))
    w = e / e.sum(0, keepdims=True)
    q = np.clip(np.round(w[:4] * 255), 0, 255).astype(np.uint8)
    over = q.astype(int).sum(0) > 255  # 8-bit rounding: keep dust + sand + bedrock + pebble <= 255
    while over.any():
        kmax = q.argmax(0)
        for c in range(4):
            m = over & (kmax == c)
            q[c][m] -= 1
        over = q.astype(int).sum(0) > 255
    mac = np.round(np.clip(0.5 + M / 5.0, 0, 1) * 255).astype(np.uint8)  # +-2.5 sigma -> full macro range
    a_img = np.flipud(np.moveaxis(q[:3], 0, -1))  # row 0 = largest z (three.js flipY: v = 1 at the top row)
    b_img = np.flipud(np.dstack([q[3], mac, np.zeros_like(mac)]))
    Image.fromarray(np.ascontiguousarray(a_img), "RGB").save(GROUND / "mars_v2_splat_a.png", optimize=True)
    Image.fromarray(np.ascontiguousarray(b_img), "RGB").save(GROUND / "mars_v2_splat_b.png", optimize=True)
    cover = {n: round(float(w[i].mean()), 3) for i, n in enumerate(["dust", "sand", "bedrock", "pebble", "base"])}
    meta = {
        "note": "Generated by scripts/mars-world/make_mars_v2_splat.py. Do not edit by hand.",
        "world": "hellas", "world_digest": world.digest,
        "res_m": RES, "size": [W, H], "x0": x0, "z0": z0,
        "layout": "texel (i, j) at world x = x0 + res * i, z = z0 + res * (size[1] - 1 - j); image row 0 = largest z",
        "splat": "mars_v2_splat_a.png RGB = dust, sand, bedrock weights; mars_v2_splat_b.png R = pebble weight (0..255); default set = 255 - sum",
        "macro": f"mars_v2_splat_b.png G: albedo factor = {MACRO[0]} + {MACRO[1] - MACRO[0]:.2f} * value / 255",
        "macro_range": list(MACRO),
        "hirise": {"id": HIRISE_ID, "url": HIRISE_URL, "credit": "NASA/JPL-Caltech/UArizona",
                   "browse_m_per_px": HIRISE_MPP, "crop_xy": list(HIRISE_XY), "crop_wh": [cw, ch]},
        "coverage": cover,
    }
    (GROUND / "mars_v2_splat.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))
    for p in ("mars_v2_splat_a.png", "mars_v2_splat_b.png"):
        print(p, f"{(GROUND / p).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
