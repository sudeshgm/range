#!/usr/bin/env python3
"""Build the four extra Hellas ground materials of the Mars "nasa_v2" look from Perseverance Mastcam-Z frames.

Every layer is made from one raw colour frame (ZL0 ...EBY, Mastcam-Z left, debayered colour) of the public raw-image
archive (credit NASA/JPL-Caltech/ASU). Pipeline per layer, CPU only (numpy, opencv, onnxruntime):
  crop -> undo the oblique foreshortening (1 / sin|mast el|) -> downscale -> flatten slow illumination -> remove
  isolated outliers -> Efros-Freeman quilting to 1024 px -> Moisan periodic component (seamless tile) ->
  colour: keep the frame's own Mastcam-Z chroma relative to the soil frames (damped, sqrt), mapped onto the
  chroma of the default nasa ground, and set the layer's mean luminance relative to that ground (MATERIALS below;
  the dark-sand : light-bedrock ratio is measured in one frame that shows both, ZL0_0215_0686024572, which is
  also the bedrock source) ->
  relief: monocular depth from depth-anything-v2-small (Apache-2.0, ONNX; not shipped) on a torus, plus image
  micro-relief -> tangent-space normal map (OpenGL, +Y up) and a roughness map.
The dark-sand layer adds a procedural impact-ripple relief to its normal map only (no colour): asymmetric ripples,
wavelength ~0.3 m at the 4.5 m tile, crests meandering by a low-frequency periodic phase. The rippled frames found in
the archive (e.g. sol 320, 651) turned out to be the rover's own wheel tracks, so no image-derived ripples are used.

Outputs, stacked top to bottom in MATERIALS order (dust, sand, bedrock, pebble), each layer 1024 x 1024:
  public/assets/ground/mars_v2_diff.jpg   sRGB albedo, 1024 x 4096
  public/assets/ground/mars_v2_nor.png    tangent-space normal (OpenGL, +Y up), RGB, 1024 x 4096
  public/assets/ground/mars_v2_rough.jpg  roughness, L, 1024 x 4096
No alpha channels: browsers premultiply decoded RGBA images, which would corrupt data stored in alpha.

  python3 scripts/mars-world/make_mars_v2_ground.py --src DIR [--fetch] [--model PATH] [--only dust,sand]
DIR holds the raw frames (DIR/<key>.png); --fetch downloads them from SOURCES first.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
GROUND = ROOT / "public" / "assets" / "ground"
RAW = "https://mars.nasa.gov/mars2020-raw-images/pub/ods/surface/sol/{sol:05d}/ids/edr/browse/zcam/{iid}01.png"
# key: (imageid, sol, mast elevation deg)  -- all Mastcam-Z left colour, credit NASA/JPL-Caltech/ASU
SOURCES = {
    "dust": ("ZL0_1102_0764775992_943EBY_N0511590ZCAM07114_1100LMJ", 1102, -49.34),
    "sand": ("ZL0_0215_0686025405_535EBY_N0072050ZCAM08255_1100LMJ", 215, -43.69),
    "bedrock": ("ZL0_0215_0686024572_534EBY_N0072050ZCAM08255_1100LMJ", 215, -47.17),
    "pebble": ("ZL0_1326_0784664614_864EBY_N0620000ZCAM07125_1100LMJ", 1326, -49.35),
}
# layer: source, crop (y0, y1, x0, x1 fractions), downscale, quilt block, relative luminance, normal strength, roughness
MATERIALS = {
    "dust": dict(src="dust", crop=(0.02, 0.98, 0.02, 0.98), down=0.75, block=96, lum=1.05, strength=5.5, rough=0.97),
    "sand": dict(src="sand", crop=(0.02, 0.98, 0.02, 0.98), down=0.75, block=96, lum=0.62, strength=7.0, rough=0.93),
    # light-toned slab with its fracture network and the dark sand in the cracks (upper-left two thirds of the frame)
    "bedrock": dict(src="bedrock", crop=(0.03, 0.68, 0.03, 0.78), down=0.7, block=144, lum=1.18, strength=8.0, rough=0.82),
    "pebble": dict(src="pebble", crop=(0.02, 0.98, 0.02, 0.98), down=0.6, block=112, lum=0.95, strength=8.0, rough=0.9),
}
ORDER = ["dust", "sand", "bedrock", "pebble"]
SOIL_KEYS = ("dust", "sand", "pebble")  # their mean Mastcam-Z chroma = the chroma of the default nasa ground
N = 1024


def srgb_to_lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def load(src: Path, key: str) -> np.ndarray:
    return cv2.imread(str(src / f"{key}.png"), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255.0


def flatten_light(img, sigma):
    lum = img.mean(2)
    low = cv2.GaussianBlur(lum, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return np.clip(img * (lum.mean() / np.maximum(low, 1e-3))[..., None], 0, 1)


def suppress_outliers(img, z=2.8, grow=5):
    lum = cv2.GaussianBlur(img.mean(2), (0, 0), 2.0)
    m = ((lum > lum.mean() + z * lum.std()) | (lum < lum.mean() - z * lum.std())).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    out = cv2.inpaint(u8[..., ::-1].copy(), m, 5, cv2.INPAINT_TELEA)[..., ::-1]
    return out.astype(np.float32) / 255.0, float(m.mean())


def quilt(src, out=N, block=96, seed=0, tol=0.3):
    """Efros-Freeman image quilting with minimum-error boundary cuts (overlap = block / 4)."""
    ov = block // 4
    rng = np.random.default_rng(seed)
    H, W, _ = src.shape
    step = block - ov
    n = int(np.ceil((out - ov) / step))
    size = n * step + ov
    res = np.zeros((size, size, 3), np.float32)
    used = np.zeros((H - block + 1, W - block + 1), np.float32)

    def mincut(e):
        h, w = e.shape
        E = e.copy()
        for i in range(1, h):
            m = np.minimum(np.minimum(np.roll(E[i - 1], 1), E[i - 1]), np.roll(E[i - 1], -1))
            m[0] = min(E[i - 1][0], E[i - 1][1])
            m[-1] = min(E[i - 1][-1], E[i - 1][-2])
            E[i] += m
        mask = np.zeros((h, w), bool)
        j = int(np.argmin(E[-1]))
        for i in range(h - 1, -1, -1):
            mask[i, j:] = True
            if i > 0:
                lo, hi = max(j - 1, 0), min(j + 2, w)
                j = lo + int(np.argmin(E[i - 1][lo:hi]))
        return mask

    s2 = None
    for bi in range(n):
        for bj in range(n):
            y, x = bi * step, bj * step
            if bi == 0 and bj == 0:
                sy, sx = rng.integers(0, H - block), rng.integers(0, W - block)
                res[y:y + block, x:x + block] = src[sy:sy + block, sx:sx + block]
                continue
            tpl = np.zeros((block, block, 3), np.float32)
            msk = np.zeros((block, block), np.float32)
            if bj > 0:
                tpl[:, :ov] = res[y:y + block, x:x + ov]
                msk[:, :ov] = 1
            if bi > 0:
                tpl[:ov, :] = res[y:y + ov, x:x + block]
                msk[:ov, :] = 1
            s2 = sum(cv2.matchTemplate(src[..., c] ** 2, msk, cv2.TM_CCORR) for c in range(3))
            cr = sum(cv2.matchTemplate(src[..., c], tpl[..., c] * msk, cv2.TM_CCORR) for c in range(3))
            ssd = np.maximum(s2 - 2 * cr + (tpl ** 2 * msk[..., None]).sum(), 0)
            ssd = ssd * (1 + 3.0 * cv2.GaussianBlur(used, (0, 0), block * 0.6))
            ys, xs = np.where(ssd <= ssd.min() * (1 + tol) + 1e-6)
            k = rng.integers(len(ys))
            sy, sx = ys[k], xs[k]
            used[sy, sx] += 1.0
            new = src[sy:sy + block, sx:sx + block].copy()
            take = np.ones((block, block), bool)
            if bj > 0:
                take[:, :ov] &= mincut(((new[:, :ov] - tpl[:, :ov]) ** 2).sum(-1))
            if bi > 0:
                take[:ov, :] &= mincut(((new[:ov, :] - tpl[:ov, :]) ** 2).sum(-1).T).T
            dst = res[y:y + block, x:x + block]
            res[y:y + block, x:x + block] = np.where(take[..., None], new, np.where(msk[..., None] > 0, dst, new))
    return res[:out, :out]


def periodic(img):
    """Moisan (2011) periodic + smooth decomposition: the periodic component tiles seamlessly."""
    out = np.empty_like(img, dtype=np.float64)
    M, Nn = img.shape[:2]
    q = np.arange(M).reshape(-1, 1)
    r = np.arange(Nn).reshape(1, -1)
    den = 2 * np.cos(2 * np.pi * q / M) + 2 * np.cos(2 * np.pi * r / Nn) - 4
    den[0, 0] = 1
    for c in range(img.shape[2]):
        u = img[..., c].astype(np.float64)
        v = np.zeros_like(u)
        d = u[-1, :] - u[0, :]
        v[0, :] += d
        v[-1, :] -= d
        d = u[:, -1] - u[:, 0]
        v[:, 0] += d
        v[:, -1] -= d
        S = np.fft.fft2(v) / den
        S[0, 0] = 0
        out[..., c] = u - np.real(np.fft.ifft2(S))
    return out.astype(np.float32)


class DA2:
    """depth-anything-v2-small, ONNX (onnx-community/depth-anything-v2-small, Apache-2.0). Relative inverse depth."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, rgb01, side=518):
        h, w = rgb01.shape[:2]
        x = cv2.resize(rgb01, (side, side), interpolation=cv2.INTER_AREA if side < w else cv2.INTER_CUBIC)
        x = ((x - self.mean) / self.std).transpose(2, 0, 1)[None].astype(np.float32)
        o = self.s.run(None, {self.s.get_inputs()[0].name: x})[0][0]
        return cv2.resize(o, (w, h), interpolation=cv2.INTER_CUBIC)


def depth_torus(model, tile, win=518, stride=256, resize_to=None):
    """Periodic relative depth: Hann-blended windows placed on a torus (indices wrap)."""
    n = tile.shape[0]
    out = np.zeros((n, n), np.float32)
    wt = np.zeros_like(out)
    w1 = np.hanning(win + 2)[1:-1]
    W2 = np.outer(w1, w1).astype(np.float32)
    for y0 in range(0, n, stride):
        for x0 in range(0, n, stride):
            ys = (np.arange(win) + y0) % n
            xs = (np.arange(win) + x0) % n
            d = model(tile[np.ix_(ys, xs)], resize_to or win)
            d = (d - d.mean()) / (d.std() + 1e-6)
            np.add.at(out, np.ix_(ys, xs), d * W2)
            np.add.at(wt, np.ix_(ys, xs), W2)
    return out / np.maximum(wt, 1e-6)


def relief(model, alb, hp=12, hp_c=90, wc=0.4, micro=0.35):
    dfine = depth_torus(model, alb, 518, 256)
    dfine = dfine - ndi.gaussian_filter(dfine, hp, mode="wrap")
    dfine /= dfine.std() + 1e-6
    dc = depth_torus(model, alb, N, 512, resize_to=518)
    dc = dc - ndi.gaussian_filter(dc, hp_c, mode="wrap")
    dc /= dc.std() + 1e-6
    d = (1 - wc) * dfine + wc * dc
    d = (d - d.mean()) / (d.std() + 1e-6)
    lum = alb.mean(2)
    lh = lum - ndi.gaussian_filter(lum, 6, mode="wrap")
    lh = lh / (lh.std() + 1e-6)
    h = ndi.gaussian_filter((1 - micro) * d + micro * lh, 1.0, mode="wrap")
    return (h - h.mean()) / (h.std() + 1e-6)


def normal_from_height(h, strength):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    n = np.dstack([-gx * strength, gy * strength, np.ones_like(h)])  # OpenGL: +Y = image up
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def ripples(n, cycles=(14, 4), seed=2):
    """Periodic impact-ripple height field: integer cycles per tile (wavelength = tile / |cycles|), asymmetric
    profile (gentle stoss, steeper lee), crest lines meandering with a smooth periodic phase. Unit std."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    phase = np.zeros((n, n))
    for _ in range(6):  # low-frequency periodic meander (integer frequencies keep the tile seamless)
        fx, fy = rng.integers(-3, 4, 2)
        phase += rng.uniform(0.2, 0.6) * np.sin(2 * np.pi * (fx * x + fy * y) + rng.uniform(0, 2 * np.pi))
    t = (cycles[0] * x + cycles[1] * y + 0.35 * phase) % 1.0
    prof = np.where(t < 0.72, t / 0.72, (1 - t) / 0.28)  # saw-tooth: 72 % stoss, 28 % lee
    prof = ndi.gaussian_filter(prof, 1.5, mode="wrap")
    amp = 0.6 + 0.4 * np.cos(2 * np.pi * (2 * x - y) + 1.0) * np.cos(2 * np.pi * (x + 3 * y))
    h = prof * amp
    return (h - h.mean()) / (h.std() + 1e-6)


def prep(src: Path, key: str, crop, down, el):
    img = load(src, key)
    h, w = img.shape[:2]
    y0, y1, x0, x1 = crop
    img = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    h, w = img.shape[:2]
    fs = 1.0 / abs(np.sin(np.radians(el)))  # ground footprint of a row is fs times taller than a column is wide
    img = cv2.resize(img, (int(w * down), int(h * down * fs)), interpolation=cv2.INTER_AREA)
    img = flatten_light(img, sigma=img.shape[1] / 6)
    img, frac = suppress_outliers(img)
    return img, frac


def chroma(img_lin):
    m = img_lin.reshape(-1, 3).mean(0)
    return m / m[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--model", type=Path, default=Path("/workspace/mars-textures/models/da2s-onnx/onnx/model.onnx"))
    ap.add_argument("--work", type=Path, default=None, help="keep per-layer PNGs here (default SRC/work)")
    ap.add_argument("--only", default="")
    ap.add_argument("--pack", action="store_true", help="only stack the per-layer PNGs already in WORK")
    a = ap.parse_args()
    a.src.mkdir(parents=True, exist_ok=True)
    work = a.work or a.src / "work"
    work.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        for key, (iid, sol, _) in SOURCES.items():
            p = a.src / f"{key}.png"
            if not p.exists():
                p.write_bytes(urllib.request.urlopen(RAW.format(sol=sol, iid=iid), timeout=120).read())
    # reference: chroma + mean linear luminance of the default nasa terrain set (mars_rocky)
    ref = srgb_to_lin(cv2.imread(str(GROUND / "mars_rocky_diff.jpg"))[..., ::-1].astype(np.float64) / 255.0)
    ref_c = chroma(ref)
    lw = np.array([0.2126, 0.7152, 0.0722])
    ref_l = float(ref.reshape(-1, 3).mean(0) @ lw)
    only = [s for s in a.only.split(",") if s] if not a.pack else ["-"]
    soil_c = None if a.pack else np.mean([chroma(srgb_to_lin(load(a.src, MATERIALS[k]["src"]).astype(np.float64))) for k in SOIL_KEYS], 0)
    model = None if a.pack else DA2(a.model)
    info = {}
    for name in ORDER:
        if only and name not in only:
            continue
        m = MATERIALS[name]
        t0 = time.time()
        iid, sol, el = SOURCES[m["src"]]
        img, frac = prep(a.src, m["src"], m["crop"], m["down"], el)
        tile = periodic(quilt(img, N, block=m["block"], seed=11))
        lin = srgb_to_lin(np.clip(tile, 0, 1).astype(np.float64))
        c = ref_c * np.sqrt(chroma(lin) / soil_c)  # frame chroma relative to the soil frames, damped
        mean = lin.reshape(-1, 3).mean(0)
        target = c / float(c @ lw) * ref_l * m["lum"]
        lin = lin * (target / mean)
        alb = lin_to_srgb(lin).astype(np.float32)
        h = relief(model, alb)
        if name == "sand":
            h = 0.6 * h + 0.9 * ripples(N)
            h = (h - h.mean()) / (h.std() + 1e-6)
        n = normal_from_height(h, m["strength"] * 0.15)
        gh = np.hypot(*np.gradient(ndi.gaussian_filter(h, 2, mode="wrap")))
        gh = gh / (np.percentile(gh, 99) + 1e-6)
        rough = np.clip(m["rough"] - 0.06 + 0.08 * np.clip(gh, 0, 1), 0.55, 1.0)
        cv2.imwrite(str(work / f"{name}_diff.png"), np.clip(alb * 255 + 0.5, 0, 255).astype(np.uint8)[..., ::-1])
        cv2.imwrite(str(work / f"{name}_nor.png"), np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)[..., ::-1])
        cv2.imwrite(str(work / f"{name}_rough.png"), np.clip(rough * 255 + 0.5, 0, 255).astype(np.uint8))
        info[name] = dict(source=iid, sol=sol, mast_el=el, inpainted=round(frac, 4), mean_srgb=[round(float(v), 4) for v in alb.reshape(-1, 3).mean(0)],
                          rel_lum=m["lum"], seconds=round(time.time() - t0, 1))
        print(name, info[name], flush=True)
    if only and not a.pack:
        return
    diff = np.vstack([cv2.imread(str(work / f"{k}_diff.png"), cv2.IMREAD_COLOR) for k in ORDER])
    nor = np.vstack([cv2.imread(str(work / f"{k}_nor.png"), cv2.IMREAD_COLOR) for k in ORDER])
    rough = np.vstack([cv2.imread(str(work / f"{k}_rough.png"), cv2.IMREAD_GRAYSCALE) for k in ORDER])
    cv2.imwrite(str(GROUND / "mars_v2_diff.jpg"), diff, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(GROUND / "mars_v2_nor.png"), nor, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(GROUND / "mars_v2_rough.jpg"), rough, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if info:
        (work / "layers.json").write_text(json.dumps(dict(order=ORDER, layers=info), indent=1))
    for p in ("mars_v2_diff.jpg", "mars_v2_nor.png", "mars_v2_rough.jpg"):
        print(p, f"{(GROUND / p).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
