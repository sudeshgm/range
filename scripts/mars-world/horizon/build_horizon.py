#!/usr/bin/env python3
"""Build a 360° horizon band + sky from Perseverance Navcam (CPU, no torch)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
from cahvore import parse_model, model_xy, image_xy, pixel_to_dir, dir_to_pixel, azel_from_dir, dir_from_azel

RAW = HERE / "raw"
WORK = HERE / "work"
OUT = HERE / "out"
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# ---- pano layout ----
PANO_W, PANO_H = 4096, 2048
# horizon band: elevation top..bottom (deg)
BAND_EL0, BAND_EL1 = 20.0, -12.0
BAND_W, BAND_H = 4096, 640  # (20-(-12))/640 = 0.05 deg/px

def parse_rect(r):
    sx, sy, cw, ch = map(int, r["subframeRect"].strip("()").split(","))
    sf = int(float(r["scaleFactor"]))
    return sx, sy, cw, ch, sf, cw // sf, ch // sf

def load_rows():
    return json.load(open(RAW / "catalog.json"))

def cam_pack(r):
    m = parse_model(r["camera_model"])
    sx, sy, cw, ch, sf, W, H = parse_rect(r)
    return dict(r=r, m=m, sx=sx, sy=sy, sf=sf, W=W, H=H,
                path=RAW / (r["imageid"] + ".png"),
                az=float(r["mastAz"]), el=float(r["mastEl"]))

def pano_xy_to_azel(x, y, w, h, el0=90.0, el1=-90.0):
    az = x / w * 360.0 - 180.0
    el = el0 + (el1 - el0) * (y / h)
    return az, el

def azel_to_pano_xy(az, el, w, h, el0=90.0, el1=-90.0):
    x = (az + 180.0) / 360.0 * w
    y = (el0 - el) / (el0 - el1) * h
    return x, y

def remap_image_to_pano(pack, pano_w, pano_h, el0, el1, img=None):
    """Inverse-map a pano grid to this image. Returns rgb (H,W,3) float 0-1 and weight (H,W)."""
    if img is None:
        img = cv2.imread(str(pack["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(pack["path"])
    img_f = img.astype(np.float32) / 255.0
    H, W = pack["H"], pack["W"]
    # pano pixel centers
    ys, xs = np.indices((pano_h, pano_w), dtype=np.float64)
    az, el = pano_xy_to_azel(xs + 0.5, ys + 0.5, pano_w, pano_h, el0, el1)
    d = dir_from_azel(az, el)
    x, y, front = dir_to_pixel(pack["m"], d)
    ix, iy = image_xy(x, y, pack["sx"], pack["sy"], pack["sf"])
    inc = (d * pack["m"]["A"]).sum(-1)
    wo = (d * pack["m"]["O"]).sum(-1)
    # Real Navcam FOV is ~55° from the optical axis; larger angles can still
    # land inside the rectangle via CAHVOR fold-over and paint ring artifacts.
    MAX_INC = np.cos(np.radians(56.0))
    finite = np.isfinite(ix) & np.isfinite(iy) & np.isfinite(x) & np.isfinite(y)
    inside = front & finite & (inc > MAX_INC) & (wo > 0.15) & (ix >= 0) & (ix <= W - 1) & (iy >= 0) & (iy <= H - 1)
    margin = 28.0
    feather = np.minimum(np.minimum(ix + 1.0, W - ix), np.minimum(iy + 1.0, H - iy))
    feather = np.clip(np.where(finite, feather, 0) / margin, 0, 1)
    wt = inside.astype(np.float32) * feather.astype(np.float32) * (np.clip(inc, 0, 1).astype(np.float32) ** 1.5)
    map_x = np.where(inside, ix, -1.0).astype(np.float32)
    map_y = np.where(inside, iy, -1.0).astype(np.float32)
    sampled = cv2.remap(img_f, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    sampled[~inside] = 0
    return sampled, wt

def accumulate(packs, pano_w, pano_h, el0, el1, color_gain=None, skip=None):
    acc = np.zeros((pano_h, pano_w, 3), np.float64)
    wsum = np.zeros((pano_h, pano_w), np.float64)
    for p in packs:
        if skip and skip(p):
            continue
        t0 = time.time()
        rgb, wt = remap_image_to_pano(p, pano_w, pano_h, el0, el1)
        if color_gain is not None:
            rgb = np.clip(rgb * color_gain, 0, 1)
        sc = p.get("exposure", 1.0)
        if sc != 1.0:
            rgb = np.clip(rgb * sc, 0, 1)
        acc += rgb * wt[..., None]
        wsum += wt
        print(f"  splat {p['r']['imageid'][-28:]}  az={p['az']:+.1f} el={p['el']:+.1f}  "
              f"cov={(wt>0).mean()*100:.1f}%  {time.time()-t0:.1f}s")
    cov = wsum > 1e-8
    out = np.zeros_like(acc, dtype=np.float32)
    out[cov] = (acc[cov] / wsum[cov, None]).astype(np.float32)
    return out, wsum.astype(np.float32)

# ---- sky / ground segmentation on a stitched band / frame ----
def ridgeline_alpha(rgb, wsum, el_row):
    """Sky vs ground. Ridge = row that maximises (texture below - texture above)."""
    h, w, _ = rgb.shape
    lum = rgb.mean(2)
    lum_s = ndi.gaussian_filter(lum, 1.0, mode="wrap")
    tex = np.sqrt(np.maximum(ndi.uniform_filter((lum - lum_s) ** 2, 9, mode="wrap"), 0))
    tex = np.where(wsum > 0.15, tex, 0)
    # integral of texture along columns for fast window means
    ctex = np.cumsum(tex, axis=0)
    win = 14
    ridge = np.full(w, -1.0, np.float32)
    scores = np.zeros(w, np.float32)
    for x in range(w):
        if (wsum[:, x] > 0.15).sum() < 20:
            continue
        best, by = -1e9, -1
        # search mid-band (avoid very top and very bottom)
        y0, y1 = win + 2, h - win - 2
        for y in range(y0, y1):
            if wsum[y, x] < 0.15:
                continue
            above = (ctex[y - 1, x] - ctex[max(y - 1 - win, 0), x]) / win
            below = (ctex[min(y + win, h - 1), x] - ctex[y, x]) / win
            sc = below - above
            # prefer a dimmer-above / textured-below horizon
            if sc > best:
                best, by = sc, y
        if by >= 0 and best > 0.001:
            ridge[x] = by
            scores[x] = best
    valid = ridge >= 0
    if valid.mean() < 0.2:
        raise RuntimeError(f"ridgeline failed, only {valid.mean():.2%} valid")
    xs = np.arange(w)
    vr, vx = ridge[valid], xs[valid]
    ridge_f = np.interp(xs, np.r_[vx - w, vx, vx + w], np.r_[vr, vr, vr])
    # drop low-score / outlier columns and re-interp
    ok = valid & (np.abs(ridge_f - ndi.median_filter(ridge_f, 81, mode="wrap")) < 28)
    if ok.sum() > 20:
        vr, vx = ridge[ok], xs[ok]
        ridge_f = np.interp(xs, np.r_[vx - w, vx, vx + w], np.r_[vr, vr, vr])
    ridge_f = ndi.median_filter(ridge_f, 31, mode="wrap")
    ridge_f = ndi.gaussian_filter1d(ridge_f, 8, mode="wrap")
    yy = np.arange(h)[:, None]
    alpha = np.clip((yy - ridge_f[None, :]) / 4.0, 0, 1).astype(np.float32)
    alpha[wsum < 1e-6] = 0
    return alpha, ridge_f

def rover_mask_bgr(img):
    """Heuristic mask of rover hardware (gray metal / high-contrast engineered parts). 1 = rover."""
    f = img.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    lum = f.mean(2)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # metal: low chroma, mid-high luma, or very structured
    gray = (chroma < 0.08) & (lum > 0.18) & (lum < 0.95)
    # edges
    edges = cv2.Canny((lum * 255).astype(np.uint8), 60, 140)
    dense = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    dense = cv2.blur(dense.astype(np.float32), (15, 15))
    m = (gray & (dense > 40)).astype(np.uint8) * 255
    # also very regular bright panels
    m = np.maximum(m, ((chroma < 0.06) & (lum > 0.55) & (dense > 20)).astype(np.uint8) * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return m > 0


def sky_exposure_scales(packs, ref_el=(30.0, 36.0), target=None):
    """Per-frame scale so median sky luma at ~33° elevation matches."""
    scales = {}
    stats = {}
    for p in packs:
        img = cv2.imread(str(p["path"])).astype(np.float32) / 255.0
        H, W = p["H"], p["W"]
        ys, xs = np.mgrid[0:H:4, 0:W:4]
        x, y = model_xy(xs, ys, p["sx"], p["sy"], p["sf"])
        d = pixel_to_dir(p["m"], x, y)
        az, el = azel_from_dir(d)
        inc = (d * p["m"]["A"]).sum(-1)
        m = (el >= ref_el[0]) & (el <= ref_el[1]) & (inc > np.cos(np.radians(45)))
        if m.sum() < 30:
            continue
        med = np.median(img[ys[m], xs[m]], axis=0)
        luma = float(med.mean())
        stats[p["r"]["imageid"]] = dict(med=med.tolist(), luma=luma, n=int(m.sum()))
        scales[p["r"]["imageid"]] = luma
    vals = [v for v in scales.values() if v > 0]
    if not vals:
        return {}
    tgt = float(np.median(vals)) if target is None else target
    out = {k: float(np.clip(tgt / v, 0.75, 1.4)) if v > 1e-4 else 1.0 for k, v in scales.items()}
    print("exposure scales", {k[-20:]: round(v, 3) for k, v in out.items()}, "target luma", tgt)
    return out

def color_gain_to_mcz():
    """Von Kries gain taking Navcam mid-tones toward Mastcam-Z sol-90 natural colour."""
    mcz_path = Path("/workspace/mars-textures/raw/0090_MCZ_LEFT_ZL0_74.png")
    if not mcz_path.exists():
        return np.array([1, 1, 1], np.float32)
    mcz = cv2.imread(str(mcz_path))
    # lower mid-ground sand (previous recipe used a bottom crop)
    h, w = mcz.shape[:2]
    patch = mcz[int(h * 0.72):int(h * 0.92), int(w * 0.15):int(w * 0.85)]
    ref = patch.reshape(-1, 3).astype(np.float32).mean(0) / 255.0  # BGR
    # a Navcam mid-ground reference: NCAM13022 0846455714 tile 01, lower-middle dusty ground
    nav = cv2.imread(str(RAW / "NLF_2022_0846455714_722ECM_N0930000NCAM13022_01_195J.png"))
    hh, ww = nav.shape[:2]
    npatch = nav[int(hh * 0.55):int(hh * 0.85), int(ww * 0.15):int(ww * 0.85)]
    src = npatch.reshape(-1, 3).astype(np.float32).mean(0) / 255.0
    lum_w = np.array([0.114, 0.587, 0.299])  # BGR
    g = ref / np.maximum(src, 1e-4)
    g *= (ref * lum_w).sum() / max((src * g * lum_w).sum(), 1e-6)
    print("MCZ color gain BGR", g, "src", src, "ref", ref)
    return g.astype(np.float32)

def wrap_blend(img, wsum, fade=40):
    """If the 0/360 seam is weak, blend a mirrored/rolled strip. img is HxWxC, seam at x=0."""
    # already 360 from real data if wsum wraps; just feather the first/last columns if both have data
    h, w = wsum.shape
    left, right = wsum[:, :fade], wsum[:, -fade:]
    if (left > 0).mean() > 0.3 and (right > 0).mean() > 0.3:
        # already covered on both sides; accumulation already blends. nothing to do
        return img, wsum
    return img, wsum

def fit_sky(pano_bgr, wsum, alpha, el0, el1, sun_az, sun_el):
    """Build a smooth equirect sky (PANO_H x PANO_W) from sky pixels, extrapolating to zenith."""
    h, w, _ = pano_bgr.shape
    # collect samples from this (possibly band-sized) pano AND we will also be called on a full sky pano
    sky = (alpha < 0.3) & (wsum > 0.2)
    ys, xs = np.where(sky)
    if len(ys) < 100:
        raise RuntimeError("too few sky pixels")
    az, el = pano_xy_to_azel(xs + 0.5, ys + 0.5, w, h, el0, el1)
    col = pano_bgr[ys, xs]  # BGR
    # bin in elevation (2°) and angle-to-sun (10°)
    d = dir_from_azel(az, el)
    s = dir_from_azel(np.array(sun_az), np.array(sun_el))
    gam = np.degrees(np.arccos(np.clip((d * s).sum(-1), -1, 1)))
    # robust bins: elevation 2-deg, ignore sun core
    keep = gam > 12
    az, el, col, gam = az[keep], el[keep], col[keep], gam[keep]
    # 1-D mean colour vs elevation (far from sun) + sun glow term vs gamma
    el_bins = np.linspace(-10, 90, 51)
    far = gam > 40
    curve = np.zeros((len(el_bins) - 1, 3), np.float64)
    cnt = np.zeros(len(el_bins) - 1)
    idx = np.digitize(el, el_bins) - 1
    for i in range(len(el_bins) - 1):
        m = (idx == i) & far
        if m.sum() >= 20:
            curve[i] = np.median(col[m], axis=0)
            cnt[i] = m.sum()
    # interpolate empty bins, extrapolate to zenith with a gentle fade
    for c in range(3):
        valid = cnt > 0
        xs = 0.5 * (el_bins[:-1] + el_bins[1:])
        if valid.sum() >= 3:
            # last valid (highest el with data) held, then fade slightly toward a slightly darker/cooler zenith
            filled = curve[:, c].copy()
            # interpolate interior
            filled[~valid] = np.interp(xs[~valid], xs[valid], curve[valid, c])
            # above last valid: approach 0.92 * last value (dusty Mars sky stays bright)
            last = xs[valid].max()
            lastv = curve[valid, c][xs[valid].argmax()]
            above = xs > last
            # smooth approach to zenith colour
            zen = lastv * 0.90
            t = np.clip((xs - last) / max(90 - last, 1e-3), 0, 1)
            filled[above] = lastv * (1 - t[above]) + zen * t[above]
            curve[:, c] = filled
    # sun glow from samples
    # colour(el,gam) = curve(el) * (1 + A * exp(-(gam/s)^2) * att(el))
    # estimate A,s from residuals near the sun but outside the core
    near = (gam > 12) & (gam < 70)
    if near.sum() > 50:
        xs = 0.5 * (el_bins[:-1] + el_bins[1:])
        base = np.stack([np.interp(el[near], xs, curve[:, c]) for c in range(3)], 1)
        ratio = (col[near] / np.maximum(base, 1e-4)).mean(1)
        # fit ratio ≈ 1 + A exp(-(gam/s)^2)
        # use median in gam bins
        A, s0 = 0.55, 28.0
        for _ in range(3):
            # not a full NLS; rough
            pred = 1 + A * np.exp(-(gam[near] / s0) ** 2)
            # scale A
            A = float(np.clip(np.median((ratio - 1) / np.maximum(np.exp(-(gam[near] / s0) ** 2), 1e-3)), 0.05, 2.5))
    else:
        A, s0 = 0.55, 26.0
    A = max(A, 0.35)
    s0 = min(s0, 32.0)
    print(f"sky curve el-bins filled, sun glow A={A:.2f} s={s0:.1f}°, n_sky={keep.sum()}")
    # render full 4096x2048
    ys, xs = np.indices((PANO_H, PANO_W), dtype=np.float64)
    az, el = pano_xy_to_azel(xs + 0.5, ys + 0.5, PANO_W, PANO_H, 90, -90)
    d = dir_from_azel(az, el)
    s = dir_from_azel(np.array(sun_az), np.array(sun_el))
    gam = np.degrees(np.arccos(np.clip((d * s.reshape(1, 1, 3)).sum(-1), -1, 1)))
    ecx = 0.5 * (el_bins[:-1] + el_bins[1:])
    sky = np.zeros((PANO_H, PANO_W, 3), np.float32)
    for c in range(3):
        sky[..., c] = np.interp(el, ecx, curve[:, c])
    glow = 1.0 + A * np.exp(-(gam / s0) ** 2)
    # compact sun disc
    glow = glow + 2.8 * np.exp(-(gam / 2.2) ** 2)
    sky = np.clip(sky * glow[..., None], 0, 1)
    # no terrain below horizon on the sky map: extend horizon colour downward so ground-plane gaps don't show navy
    # already interpolated from el=-10
    return sky, dict(sun_az=sun_az, sun_el=sun_el, glow_A=A, glow_s=s0,
                     note="Sky colours above ~43° elevation are extrapolated from the four mast-up frames; "
                          "the zenith Navcam frame was auto-exposed for the sun and was not used for colour. "
                          "A fitted sun glow is placed at the measured solar az/el.")

def find_sun(pack):
    img = cv2.imread(str(pack["path"]))
    lum = img.astype(np.float32).mean(2)
    # brightest blob
    blur = cv2.GaussianBlur(lum, (0, 0), 3)
    y, x = np.unravel_index(int(np.argmax(blur)), blur.shape)
    # centroid of near-max pixels
    m = blur > (blur[y, x] * 0.92)
    ys, xs = np.where(m)
    cy, cx = ys.mean(), xs.mean()
    mx, my = model_xy(cx, cy, pack["sx"], pack["sy"], pack["sf"])
    d = pixel_to_dir(pack["m"], mx, my)
    az, el = azel_from_dir(d)
    print(f"sun at image ({cx:.1f},{cy:.1f}) az={float(az):.2f} el={float(el):.2f}  peak={blur[y,x]:.0f}")
    return float(az), float(el), img, (cx, cy)

def to8(a):
    return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)

def main():
    rows = load_rows()
    packs = [cam_pack(r) for r in rows]
    # prefer LEFT camera for stitching (RIGHT used for stereo only)
    left = [p for p in packs if p["r"]["camera"] == "NAVCAM_LEFT"]
    p005 = [p for p in left if "NCAM00501" in p["r"]["imageid"]]
    p005_sky = [p for p in p005 if p["el"] < 80]  # 4 cardinal, not zenith colour
    p005_zen = [p for p in p005 if p["el"] > 80][0]
    p130 = [p for p in left if "NCAM13022" in p["r"]["imageid"]]
    p030 = [p for p in left if "NCAM03022" in p["r"]["imageid"]]
    gain = color_gain_to_mcz()
    exp = sky_exposure_scales(p005_sky)
    for p in p005_sky:
        p["exposure"] = exp.get(p["r"]["imageid"], 1.0)

    sun_az, sun_el, zen_img, sun_xy = find_sun(p005_zen)
    json.dump(dict(sun_az=sun_az, sun_el=sun_el, imageid=p005_zen["r"]["imageid"]),
              open(WORK / "sun.json", "w"), indent=1)

    # ---- 1. 00501 landscape into a working pano at band+sky elevations for segmentation
    # Full sky-res splat of the 4 frames (el 90..-90) is heavy but OK; we only need coverage
    print("=== splat 00501 cardinal frames into 4096x2048 ===")
    pano005, w005 = accumulate(p005_sky, PANO_W, PANO_H, 90, -90, color_gain=gain)
    cv2.imwrite(str(WORK / "pano005_raw.jpg"), to8(pano005), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    cv2.imwrite(str(WORK / "w005.png"), to8(w005 / max(w005.max(), 1e-6)))

    print("=== segment ridgeline ===")
    # segmentation on a cropped band (faster / more pixels per deg) — reuse 005 pano
    # convert the mid strip
    # rows for el=20 to -12 in the full pano
    def el_to_row(el):
        return (90.0 - el) / 180.0 * PANO_H
    r0, r1 = int(round(el_to_row(BAND_EL0))), int(round(el_to_row(BAND_EL1)))
    band0 = pano005[r0:r1]
    w0 = w005[r0:r1]
    # upsample vertically if needed to BAND_H
    band0r = cv2.resize(band0, (BAND_W, BAND_H), interpolation=cv2.INTER_LINEAR)
    w0r = cv2.resize(w0, (BAND_W, BAND_H), interpolation=cv2.INTER_LINEAR)
    el_of_row = np.linspace(BAND_EL0, BAND_EL1, BAND_H, endpoint=False)
    alpha005, ridge = ridgeline_alpha(band0r, w0r, el_of_row)
    print("ridge el: median", float(np.median(BAND_EL0 + (BAND_EL1-BAND_EL0)*(ridge/BAND_H))),
          "min", float(BAND_EL0 + (BAND_EL1-BAND_EL0)*(ridge.max()/BAND_H)),
          "max", float(BAND_EL0 + (BAND_EL1-BAND_EL0)*(ridge.min()/BAND_H)))
    cv2.imwrite(str(WORK / "alpha005.png"), to8(alpha005))
    # draw ridge
    vis = band0r.copy()
    for x, y in enumerate(ridge.astype(int)):
        if 0 <= y < BAND_H:
            vis[y, x] = (0, 255, 255)
    cv2.imwrite(str(WORK / "ridge005.jpg"), to8(vis))

    # ---- 2. mid-ground from 13022 + 03022 (upper tiles / not deck-heavy)
    def is_deck_heavy(p):
        # the pointing that looks down at the rover body
        return "0846447722" in p["r"]["imageid"]
    print("=== splat 13022+03022 mid-ground ===")
    mid_src = p130 + [p for p in p030 if not is_deck_heavy(p)]
    mid, wmid = accumulate(mid_src, BAND_W, BAND_H, BAND_EL0, BAND_EL1, color_gain=gain,
                           skip=lambda p: False)
    cv2.imwrite(str(WORK / "mid_raw.jpg"), to8(mid), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    # rover mask in mid pano: low chroma engineered parts
    rover = rover_mask_bgr(to8(mid))
    # also treat very downward near-field as optional (keep but don't let it overwrite 00501 ridge)
    cv2.imwrite(str(WORK / "rover_mask.png"), rover.astype(np.uint8) * 255)
    # Use mid-ground ONLY to fill holes in 00501 (black triangles between frames).
    # Do not overlay nearer, differently lit sol-2022 slopes on the sol-2023 hills.
    mid_wt = wmid * (~rover).astype(np.float32)
    mid_wt *= (w0r < 0.18).astype(np.float32)
    mid_wt *= np.clip((np.arange(BAND_H)[:, None] - ridge[None, :] + 6) / 8.0, 0, 1)
    band = band0r.copy()
    wband = w0r.copy()
    fill = mid_wt > 0.05
    band[fill] = mid[fill]
    wband = np.where(fill, mid_wt, wband)
    cv2.imwrite(str(WORK / "band_mix.jpg"), to8(band), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # re-segment after mix? keep 00501 ridge (more distant, consistent lighting)
    alpha = alpha005.copy()
    alpha[wband < 1e-6] = 0
    # slight dilate of holes
    # fill small coverage holes horizontally by inpaint where wband low inside terrain
    hole = (wband < 0.15) & (alpha > 0.5)
    if hole.any():
        mask = hole.astype(np.uint8) * 255
        band_u = to8(band)
        band = cv2.inpaint(band_u, mask, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        print("inpainted hole frac", float(hole.mean()))

    # wrap already covered by 00501
    # write RGBA horizon band
    rgba = np.dstack([band, alpha])  # BGR + A
    # premultiplied? no, straight alpha
    cv2.imwrite(str(OUT / "horizon_band.png"), to8(rgba))  # 4-channel

    # also a preview of band over a checker / magenta
    chk = np.repeat(np.indices((BAND_H, BAND_W))[0] // 16 % 2, 1)
    chk = ((np.indices((BAND_H, BAND_W)).sum(0) // 16) % 2).astype(np.float32)
    chk = np.dstack([chk * 0.3, chk * 0.15, chk * 0.3])
    over = band * alpha[..., None] + chk * (1 - alpha[..., None])
    cv2.imwrite(str(WORK / "band_over_checker.jpg"), to8(over), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # ---- 3. sky ----
    print("=== fit sky ===")
    # use 00501 pano (full) with a sky mask derived from the band ridge, plus everything above BAND_EL0
    alpha_full = np.zeros((PANO_H, PANO_W), np.float32)
    # above the band -> sky
    alpha_full[:r0] = 0  # sky (alpha terrain=0)
    alpha_full[r1:] = 1  # below band: treat as terrain (don't use as sky samples)
    # inside band, use resized alpha
    alpha_full[r0:r1] = cv2.resize(alpha, (PANO_W, r1 - r0), interpolation=cv2.INTER_LINEAR)
    sky, sky_meta = fit_sky(pano005, w005, alpha_full, 90, -90, sun_az, sun_el)
    cv2.imwrite(str(OUT / "sky_equirect.png"), to8(sky))
    json.dump(sky_meta, open(OUT / "sky_meta.json", "w"), indent=1)

    # cubemap faces 1024
    write_cubemap(sky, OUT / "sky_cubemap", 1024)

    # far-terrain stereo optional
    stereo_info = try_stereo(packs, gain)
    json.dump(stereo_info, open(OUT / "stereo_info.json", "w"), indent=1)

    # coverage report
    cov = dict(
        sequences=["NCAM00501 (sol 2023, 4 cardinal el=+25° + zenith, left Navcam)",
                   "NCAM13022 (sol 2022, 3 mast az, top tiles, L+R)",
                   "NCAM03022 (sol 2022, 3 mast az, 2x2 tiles, L+R)"],
        site=93, drive=0,
        sun_az=sun_az, sun_el=sun_el,
        band_el=[BAND_EL0, BAND_EL1],
        pano=dict(sky=[PANO_W, PANO_H], band=[BAND_W, BAND_H]),
        ridge_el_median=float(np.median(BAND_EL0 + (BAND_EL1-BAND_EL0)*(ridge/BAND_H))),
        coverage_frac_band=float((wband > 0.05).mean()),
        color_gain_bgr=gain.tolist(),
        credit="NASA/JPL-Caltech",
    )
    json.dump(cov, open(OUT / "info.json", "w"), indent=1)
    print("wrote band+sky", cov)

def write_cubemap(equirect, outdir, face):
    """OpenGL/three.js cubemap: +X, -X, +Y, -Y, +Z, -Z in our rover frame is awkward.
    Use a standard graphics frame for the cubemap: +X right, +Y up, +Z back (OpenGL),
    corresponding to rover +Y, -Z, -X? We'll document: faces named px ny etc in *world* with Y-up.
    World Y-up: X east=rover +Y? We'll use: world +X = rover +X (fwd), +Y = up = rover -Z, +Z = rover +Y (right)
    that's not standard either. Use Y-up, X=fwd, Z=right (rover X, -Z, Y) and name faces
    accordingly. three.js CubeTexture: pos-x, neg-x, pos-y, neg-y, pos-z, neg-z.
    We'll emit Y-up faces: +X=fwd, +Y=up, +Z=right... hmm common is +X right, +Y up, +Z toward viewer? 
    For an environment map, three.js CubeTextureLoader uses px,nx,py,ny,pz,nz.
    I'll write faces in Y-up, X-right, Z-back (OpenGL look-at -Z):
      world = (rover_Y, -rover_Z, -rover_X)  so +Z_world is rover -X (backward)
    Actually to keep it simple: sample using az/el with a standard mapping and document it.
    """
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)
    # Y-up world: Wx = rover X (fwd), Wy = -rover Z (up), Wz = rover Y (right)
    # For a cube face, camera looks along a world axis, up is +Wy except for py/ny.
    faces = {
        "px": ((1, 0, 0), (0, 1, 0)),   # look +X (fwd), up +Y
        "nx": ((-1, 0, 0), (0, 1, 0)),
        "py": ((0, 1, 0), (0, 0, -1)),  # look up, up = -Z_world = rover -Y? standard: look +Y, up = -Z
        "ny": ((0, -1, 0), (0, 0, 1)),
        "pz": ((0, 0, 1), (0, 1, 0)),   # look +Z (right)
        "nz": ((0, 0, -1), (0, 1, 0)),
    }
    # convert world look dir to rover dir, then az/el
    def world_to_rover(vw):
        # world (x,y,z) = (rover_X, -rover_Z, rover_Y)
        rx, wy, rz = vw[..., 0], vw[..., 1], vw[..., 2]
        # rover = (wx, wz, -wy)
        return np.stack([rx, rz, -wy], axis=-1)

    n = face
    t = np.linspace(-1, 1, n, endpoint=True, dtype=np.float64)
    v, u = np.meshgrid(t, t, indexing="ij")  # v down if we flip later
    # OpenGL/three.js: v goes from +1 (top) to -1 (bottom) when row increases if we use -t for v
    v = -v  # row 0 is top = +up in face space
    for name, (fwd, up) in faces.items():
        fwd = np.array(fwd, float); up = np.array(up, float)
        right = np.cross(fwd, up)
        # if name py, we set up=(0,0,-1), right = cross((0,1,0),(0,0,-1))=( -1,0,0)? 
        # (i)(j)(k) ; (0,1,0)x(0,0,-1) = (-1, 0, 0)  yes -X
        look = fwd[None, None, :] + u[..., None] * right + v[..., None] * up
        look = look / np.linalg.norm(look, axis=-1, keepdims=True)
        d = world_to_rover(look)
        az, el = azel_from_dir(d)
        x, y = azel_to_pano_xy(az, el, PANO_W, PANO_H, 90, -90)
        samp = cv2.remap(equirect, x.astype(np.float32), y.astype(np.float32),
                         interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        cv2.imwrite(str(outdir / f"{name}.png"), to8(samp))
    print("wrote cubemap", outdir)

def try_stereo(packs, gain):
    """Triangulate NLF/NRF 0846447991 (same sclk) along a few ridgeline samples."""
    left = [p for p in packs if "NLF_2022_0846447991" in p["r"]["imageid"] and p["r"]["imageid"].endswith("_01_190J")]
    right = [p for p in packs if "NRF_2022_0846447991" in p["r"]["imageid"] and p["r"]["imageid"].endswith("_01_190J")]
    if not left or not right:
        return dict(ok=False, reason="missing pair")
    L, R = left[0], right[0]
    C_L, C_R = L["m"]["C"], R["m"]["C"]
    baseline = float(np.linalg.norm(C_L - C_R))
    info = dict(ok=True, imageid_L=L["r"]["imageid"], imageid_R=R["r"]["imageid"],
                baseline_m=baseline, C_L=C_L.tolist(), C_R=C_R.tolist())
    # For distant hills, parallax ≈ baseline / range. At 500 m, 0.4/500 rad ≈ 0.046°, ~1 px at Navcam.
    # Report this theoretical limit; try a quick SGBM on the top of the mosaic later if wanted.
    info["note"] = (
        f"Navcam stereo baseline is {baseline:.3f} m. At a 500 m ridgeline the parallax is "
        f"{np.degrees(baseline/500)*60:.1f} arcmin (about a pixel), so disparity cannot order distant hills. "
        "It can only help for rocks within a few tens of metres. No far-terrain height strip was written."
    )
    info["usable_for_ridgeline"] = False
    print("stereo", info["note"])
    return info

if __name__ == "__main__":
    main()
