#!/usr/bin/env python3
"""Build the woods_v2 asset set (public/assets/woods/) from CC0 Poly Haven sources. CPU only.

The method is the Mars one (gpu_jobs/mars-three NASA look, /workspace/mars-textures): Efros-Freeman quilting +
Moisan periodic decomposition for tileable photo patches, Depth Anything V2 Small (ONNX, Apache-2.0, CPU) for
relative depth -> height / normal / roughness, and a photographic 360 deg horizon (sky + far tree line) composited
behind the scene like the Navcam horizon band. texlib.py is a copy of that prototype's tex.py.

Inputs (SRC, a scratch dir; nothing here is committed, see ASSETS.md for the download URLs):
  SRC/tex/<name>_{diff,nor_gl,rough,disp}_1k.jpg   Poly Haven textures (forest_leaves_04, brown_mud_leaves_01,
                                                   muddy_tracks, rocky_trail, river_small_rocks)
  SRC/niederwihl_4k.hdr                            Poly Haven HDRI "Niederwihl Forest" (4k .hdr)
  SRC/imp/                                         scripts/woods/bake.mjs output (fir_sapling_medium impostor views)
  SRC/out_mdl/*.glb                                Poly Haven models, decimated with gltf-transform (see ASSETS.md)
Outputs: public/assets/woods/{ground,trees,sky,models}/...  and public/assets/woods/woods.json

  python3 scripts/woods/woods_assets.py --src /workspace/range-graphics-scratch/woods \
      --model /workspace/mars-textures/models/da2s-onnx/onnx/model.onnx [--only floor,track,sky,trees,copy]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from texlib import DA2, depth_torus, flatten_light, moisan_periodic, normal_from_height, quilt, seam_error, to8  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "assets" / "woods"
META: dict = {}


def rd(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return im[..., ::-1].astype(np.float32) / 255.0


def wr(p: Path, rgb01: np.ndarray, q: int = 90) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    a = to8(rgb01)
    if a.ndim == 3:
        a = a[..., ::-1]
    cv2.imwrite(str(p), a, [cv2.IMWRITE_JPEG_QUALITY, q])


# ---------------------------------------------------------------------------------------------------------------- floor
def build_floor(src: Path, model: DA2) -> None:
    """Forest floor: one 2048 px non-repeating tile (3 m) quilted from needle litter (forest_leaves_04, 1.5 m / 1k; the
    mossy brown_mud_leaves_01 set is mixed in by the shader instead), made periodic, then height /
    normal / roughness from Depth Anything V2 exactly like the Mars sets (fine torus windows + coarse whole-tile pass +
    luminance micro-relief)."""
    t = time.time()
    litter = flatten_light(to8(rd(src / "tex/forest_leaves_04_diff_1k.jpg")), sigma=90).astype(np.float32)
    tile = quilt(litter, 2048, block=128, ov=32, tol=0.3, seed=7)
    per = np.clip(moisan_periodic(tile), 0, 1).astype(np.float32)
    print("floor quilt", tile.shape, "seam/interior", seam_error(per), f"{time.time() - t:.0f}s")
    d_fine = depth_torus(model, per, 518, 384)
    d_fine = d_fine - ndi.gaussian_filter(d_fine, 14, mode="wrap")
    d_fine /= d_fine.std() + 1e-6
    d_c = depth_torus(model, per, 1024, 768, resize_to=518)
    d_c = d_c - ndi.gaussian_filter(d_c, 120, mode="wrap")
    d_c /= d_c.std() + 1e-6
    lum = per.mean(2)
    lh = lum - ndi.gaussian_filter(lum, 5, mode="wrap")
    lh /= lh.std() + 1e-6
    hgt = 0.45 * d_fine + 0.25 * d_c + 0.3 * lh
    hgt = ndi.gaussian_filter(hgt, 1.0, mode="wrap")
    lo, hi = np.percentile(hgt, [0.5, 99.5])
    hgt = np.clip((hgt - lo) / (hi - lo), 0, 1)
    nrm = normal_from_height(hgt * 20, strength=4.0 / 20 * 3)
    gh = np.hypot(*np.gradient(ndi.gaussian_filter(hgt, 2, mode="wrap")))
    gh /= gh.max()
    rough = np.clip(0.93 - 0.12 * (1 - hgt) * (lum < lum.mean()) + 0.05 * gh, 0.6, 1)
    g = OUT / "ground"
    wr(g / "floor_diff.jpg", per, 85)
    wr(g / "floor_nor.jpg", nrm * 0.5 + 0.5, 85)
    wr(g / "floor_rough.jpg", np.dstack([cv2.resize(rough, (512, 512), interpolation=cv2.INTER_AREA)] * 3), 85)
    META["floor"] = {"tile_m": 3.0, "px": 2048}
    print("floor done", f"{time.time() - t:.0f}s")


# ---------------------------------------------------------------------------------------------------------------- track
TRACK_W_M, TRACK_L_M = 12.0, 24.0  # atlas spans lateral -6..+6 m (u) and 24 m along the road (v, periodic)


def build_track(src: Path) -> None:
    """Macro atlas for the forest track (1024 x 2048 = 12 m x 24 m, 8.5 cm/px... detail comes from the photo sets at
    native scale in the shader). Painted wheel ruts (four wandering tracks, two per lane, varying depth, small berms),
    low-frequency lumps and puddle basins. Writes:
      track_nor.jpg   macro normal (ruts, berms, lumps; OpenGL +Y = image up = along the road)
      track_mask.jpg  R = puddle depth (0 dry .. 1 deepest; the shader floods to a threshold, lower in mud zones),
                      G = rut / wet-mud mask, B = verge mask (leaf litter and moss creeping in from the road edge)
      track_tint.jpg  albedo multiplier around 0.5 (x2 in the shader): darker wet ruts, tyre streaks, verges."""
    W, H = 1024, 2048
    lat = (np.arange(W) + 0.5) / W * TRACK_W_M - TRACK_W_M / 2
    s = (np.arange(H) + 0.5) / H * TRACK_L_M
    LAT, S = np.meshgrid(lat, s)
    rng = np.random.default_rng(11)
    ph = lambda: rng.uniform(0, 2 * np.pi)  # noqa: E731
    per = lambda n, p: np.sin(2 * np.pi * n * S / TRACK_L_M + p)  # noqa: E731  periodic along the tile

    def pnoise(sig_px: float, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed).standard_normal((H, W)).astype(np.float32)
        r = ndi.gaussian_filter(r, sig_px, mode=("wrap", "reflect"))
        return r / (r.std() + 1e-6)

    hgt = np.zeros((H, W), np.float32)
    rut = np.zeros((H, W), np.float32)
    # wheel tracks of the vehicles using either lane (cars run at about +-2.1 m; track width ~1.7 m)
    for base in (-2.95, -1.3, 1.25, 2.9):
        c = base + 0.16 * per(1, ph()) + 0.09 * per(3, ph()) + 0.04 * per(7, ph())
        depth = 0.07 * (0.55 + 0.45 * per(2, ph())) * (0.7 + 0.3 * per(5, ph()))
        sig = 0.13 + 0.03 * per(4, ph())
        d = LAT - c
        g = np.exp(-((d / sig) ** 2))
        hgt -= depth * g
        hgt += 0.35 * depth * np.exp(-(((np.abs(d) - sig * 2.1) / (sig * 0.8)) ** 2))  # pushed-up berms
        rut = np.maximum(rut, g * (depth / 0.07))
    lumps = pnoise(40, 1) * 0.025 + pnoise(12, 2) * 0.008
    hgt += lumps
    # verge: the track surface rolls off into the forest floor past ~4.4 m
    edge = np.clip((np.abs(LAT) - 4.4) / 1.2, 0, 1)
    hgt += 0.06 * edge**2
    # puddles: basins in the ruts and in low spots of the lumps
    basin = (-hgt).copy()
    basin = ndi.gaussian_filter(basin, 3, mode=("wrap", "reflect"))
    basin = (basin - np.percentile(basin, 55)) / (np.percentile(basin, 99.7) - np.percentile(basin, 55))
    puddle = np.clip(basin, 0, 1) * (1 - edge)
    # tyre streaks inside the ruts and a little colour variation
    streak = pnoise(0.8, 3)
    streak = ndi.gaussian_filter(streak, (6, 0.6), mode=("wrap", "reflect"))
    verge_noise = pnoise(18, 4) * 0.35 + pnoise(5, 5) * 0.15
    verge = np.clip((np.abs(LAT) - 4.2 + verge_noise) / 0.9, 0, 1)
    tint = 0.5 * (1 - 0.22 * np.clip(rut, 0, 1) - 0.05 * streak * rut + 0.06 * pnoise(60, 6) + 0.1 * np.clip(lumps * 20, -1, 1) * 0.3)
    px_m = W / TRACK_W_M
    nrm = normal_from_height(ndi.gaussian_filter(hgt, 1.2, mode=("wrap", "reflect")) * px_m, strength=1.6)
    g = OUT / "ground"
    wr(g / "track_nor.jpg", nrm * 0.5 + 0.5, 92)
    wr(g / "track_mask.jpg", np.dstack([puddle, np.clip(rut, 0, 1), verge]), 92)
    wr(g / "track_tint.jpg", np.dstack([tint] * 3) * np.array([1.0, 0.98, 0.95]), 92)
    META["track"] = {"width_m": TRACK_W_M, "length_m": TRACK_L_M, "px": [W, H]}
    print("track done")


# ------------------------------------------------------------------------------------------------------------------ sky
def aces(x: np.ndarray) -> np.ndarray:
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def srgb(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(np.clip(a, 0, 1), 1 / 2.4) - 0.055)


def build_sky(src: Path, model: DA2) -> None:
    """360 deg backdrop from the Niederwihl Forest HDRI (a clearing ringed by a tall conifer stand), the way the Navcam
    band is used on Mars: tone-mapped to display values, sky / tree mask from luminance, Depth Anything V2 relative
    depth over the tree ring so farther trees get more haze, the tree ring hazed towards the scene fog colour, and the
    ground below the tree line (the clearing floor, too close to work as a backdrop) replaced by fog.
    woods_sky.jpg 2048x1024 equirect (dome), woods_env.jpg 1024x512 (un-hazed, for the PMREM light probe)."""
    hdr = cv2.imread(str(src / "niederwihl_4k.hdr"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    hdr = cv2.resize(hdr, (2048, 1024), interpolation=cv2.INTER_AREA)
    lum = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    expo = 0.18 * 1.6 / float(np.percentile(lum, 50))
    disp = srgb(aces(hdr * expo)).astype(np.float32)
    H, W = lum.shape
    el = 90 - (np.arange(H) + 0.5) / H * 180
    EL = np.repeat(el[:, None], W, 1)
    sky = (lum > 0.45) & (EL > -2)
    sky = ndi.binary_opening(sky, iterations=1)
    skyf = ndi.gaussian_filter(sky.astype(np.float32), 1.2)
    # relative depth over the tree ring (el -8..+52): rows 211..557, run DA2 on 518 windows wrapping in azimuth
    r0, r1 = int((90 - 52) / 180 * H), int((90 + 8) / 180 * H)
    ring = disp[r0:r1]
    hh = ring.shape[0]
    acc = np.zeros(ring.shape[:2], np.float32)
    wt = np.zeros_like(acc)
    win = hh
    w1 = np.hanning(win + 2)[1:-1].astype(np.float32)
    for x0 in range(0, W, win // 3):
        xs = (np.arange(win) + x0) % W
        d = model(ring[:, xs], 518)
        d = (d - d.mean()) / (d.std() + 1e-6)
        acc[:, xs] += d * w1[None]
        wt[:, xs] += w1[None]
    rel = acc / np.maximum(wt, 1e-6)
    tree = 1 - skyf[r0:r1]
    vals = rel[tree > 0.5]
    lo, hi = np.percentile(vals, [5, 95])
    near = np.zeros((H, W), np.float32)
    near[r0:r1] = np.clip((rel - lo) / (hi - lo), 0, 1)
    near = ndi.gaussian_filter(near, 2)
    # fog colour: the hazed tree ring at the horizon
    haze_k = (0.42 + 0.33 * (1 - near))[..., None]
    horizon_rows = (EL > -1) & (EL < 6) & (~sky)
    fog_raw = disp[horizon_rows].mean(0)
    sky_mean = disp[sky & (EL > 15) & (EL < 40)].mean(0)
    fog = 0.55 * fog_raw + 0.45 * sky_mean
    fog = fog * 0.92
    out = disp * (1 - haze_k) + fog * haze_k
    out = np.where(skyf[..., None] > 0.5, disp * 0.85 + fog * 0.15, out * (1 - skyf[..., None]) + (disp * 0.85 + fog * 0.15) * skyf[..., None])
    # below the tree line: fade to fog (terrain + FogExp2 cover this in the scene anyway)
    below = np.clip((-1.5 - EL) / 4.0, 0, 1)[..., None]
    out = out * (1 - below) + fog * below
    wr(OUT / "sky/woods_sky.jpg", out, 90)
    wr(OUT / "sky/woods_env.jpg", cv2.resize(disp, (1024, 512), interpolation=cv2.INTER_AREA), 90)
    zen = disp[EL > 70].mean(0)
    META["sky"] = {
        "source": "polyhaven niederwihl_forest 4k hdr",
        "exposure": expo,
        "fog": [round(float(v), 4) for v in fog],
        "zenith": [round(float(v), 4) for v in zen],
        "skyMean": [round(float(v), 4) for v in sky_mean],
    }
    print("sky done fog", META["sky"]["fog"])


# ---------------------------------------------------------------------------------------------------------------- trees
def build_trees(src: Path) -> None:
    """Conifer impostor atlas from the bake.mjs views of Poly Haven fir_sapling_medium (variants a, b): 2048x2048 =
    4 azimuths (0/45/90/135 deg, 512 px columns) x 2 variants (1024 px rows). Albedo is the unlit base colour times a
    soft occlusion from the depth pass (inner needles darker), colour bled into the transparent texels so mips do not
    fringe; alpha is a separate greyscale map (three.js alphaMap, green channel)."""
    imp = src / "imp"
    frames = json.loads((imp / "frames.json").read_text())
    nodes = ["fir_sapling_medium_a_LOD0", "fir_sapling_medium_b_LOD0"]
    A = np.zeros((2048, 2048, 3), np.float32)
    N = np.zeros((2048, 2048, 3), np.float32)
    AL = np.zeros((2048, 2048), np.float32)
    for j, node in enumerate(nodes):
        for k in range(4):
            al = cv2.imread(str(imp / f"{node}_albedo_{k}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
            nm = cv2.imread(str(imp / f"{node}_normal_{k}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
            dp = cv2.imread(str(imp / f"{node}_depth_{k}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
            a = al[..., 3]
            rgb = al[..., :3][..., ::-1]
            close = dp[..., 2]  # MeshDepthMaterial basic packing: 1 - z (brighter = nearer the camera)
            m = a > 0.5
            if m.any():
                lo, hi = np.percentile(close[m], [5, 95])
                occ = np.clip((close - lo) / max(hi - lo, 1e-3), 0, 1)
            else:
                occ = np.ones_like(close)
            rgb = rgb * (0.55 + 0.45 * occ[..., None])
            nrm = nm[..., :3][..., ::-1]
            # bleed colour / normal into empty texels (pull-push via normalized blur)
            for arr in (rgb, nrm):
                acc = arr * a[..., None]
                for sig in (2, 6, 18):
                    b = ndi.gaussian_filter(acc, (sig, sig, 0))
                    bw = ndi.gaussian_filter(a, sig)[..., None]
                    fill = b / np.maximum(bw, 1e-4)
                    arr[:] = np.where(a[..., None] > 0.02, arr, np.where(bw > 1e-3, fill, arr))
            ys, xs = slice(j * 1024, (j + 1) * 1024), slice(k * 512, (k + 1) * 512)
            A[ys, xs] = rgb
            N[ys, xs] = nrm
            AL[ys, xs] = a
    t = OUT / "trees"
    wr(t / "fir_diff.jpg", A, 90)
    wr(t / "fir_nor.jpg", N, 90)
    wr(t / "fir_alpha.jpg", AL, 92)
    META["trees"] = {
        "atlas": [2048, 2048],
        "tile": [512, 1024],
        "views_deg": [0, 45, 90, 135],
        "variants": [{"node": n, **frames[n]} for n in nodes],
    }
    print("trees done")


def copy_sets(src: Path) -> None:
    """Photo detail sets used as-is (Poly Haven 1k, already tileable, measured normals); re-encoded to save space,
    roughness as a 512 px greyscale map and only for the sets the shader reads it from."""
    g = OUT / "ground"
    g.mkdir(parents=True, exist_ok=True)
    pairs = {
        "mud": "muddy_tracks",
        "stone": "rocky_trail",
        "bed": "river_small_rocks",
        "moss": "brown_mud_leaves_01",
    }
    for dst, name in pairs.items():
        wr(g / f"{dst}_diff.jpg", rd(src / f"tex/{name}_diff_1k.jpg"), 85)
        wr(g / f"{dst}_nor.jpg", rd(src / f"tex/{name}_nor_gl_1k.jpg"), 88)
        if dst in ("mud", "stone"):
            r = cv2.resize(rd(src / f"tex/{name}_rough_1k.jpg"), (512, 512), interpolation=cv2.INTER_AREA)
            wr(g / f"{dst}_rough.jpg", np.dstack([r.mean(2)] * 3), 85)
    META["sets_m"] = {"mud": 2.25, "stone": 2.0, "bed": 2.9, "moss": 1.3}
    m = OUT / "models"
    m.mkdir(parents=True, exist_ok=True)
    for p in sorted((src / "out_mdl").glob("*.glb")):
        shutil.copy(p, m / p.name)
    print("copied sets + models")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path("/workspace/mars-textures/models/da2s-onnx/onnx/model.onnx"))
    ap.add_argument("--only", default="floor,track,sky,trees,copy")
    a = ap.parse_args()
    only = set(a.only.split(","))
    meta_p = OUT / "woods.json"
    if meta_p.exists():
        META.update(json.loads(meta_p.read_text()))
    model = DA2(str(a.model)) if only & {"floor", "sky"} else None
    if "copy" in only:
        copy_sets(a.src)
    if "track" in only:
        build_track(a.src)
    if "trees" in only:
        build_trees(a.src)
    if "sky" in only:
        build_sky(a.src, model)
    if "floor" in only:
        build_floor(a.src, model)
    OUT.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(META, indent=1) + "\n")


if __name__ == "__main__":
    main()
