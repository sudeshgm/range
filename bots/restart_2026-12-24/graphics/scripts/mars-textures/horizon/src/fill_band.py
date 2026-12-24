#!/usr/bin/env python3
"""Horizon band v2: fill the wedge gaps between the four cardinal NCAM00501 colour frames with the NCAM00500
five-frame 360 deg horizon strip (sol 2023, site 93 drive 0, same afternoon, Left Navcam, grayscale ECM), colourised
with a smooth chroma field from the colour band; mask the rover fixture (az ~ -172, bottom of the -166 frame); re-cut
the ridge with a 2 px alpha ramp and bleed hill colour above it (no light crest fringe). Writes
out/horizon_band_v2.png (RGBA) and out/horizon_band_v2_{rgb.jpg,alpha.png} + work/fill_*.jpg previews."""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
from cahvore import parse_model  # noqa: E402
from build_horizon import BAND_W, BAND_H, BAND_EL0, BAND_EL1, PANO_H, remap_image_to_pano, to8  # noqa: E402
from finish import ridgeline_from_sky_color  # noqa: E402

FILL, WORK, OUT = HERE / "fill", HERE / "work", HERE / "out"
FIXTURE = {"-166": (500, 278, 620, 352)}  # x0, y0, x1, y1 in the 1280x352 frame


def pack(i):
    sx, sy, cw, ch = map(int, i["extended"]["subframeRect"].strip("()").split(","))
    sf = int(float(i["extended"]["scaleFactor"]))
    # the API camera model is already in this (downsampled, subframed) image's pixels: no subframe offset
    return dict(r=dict(imageid=i["imageid"]), m=parse_model(i["camera"]["camera_model_component_list"]), sx=1, sy=1,
                sf=sf, W=cw // sf, H=ch // sf, path=FILL / (i["imageid"] + ".png"),
                az=float(i["extended"]["mastAz"]), el=float(i["extended"]["mastEl"]))


def norm_conv(img, w, sigma):
    """Normalised (weighted) Gaussian blur with horizontal wrap; fills holes."""
    num = ndi.gaussian_filter(img * w[..., None], (sigma, sigma, 0), mode=("nearest", "wrap", "nearest"))
    den = ndi.gaussian_filter(w, sigma, mode=("nearest", "wrap"))
    return num / np.maximum(den, 1e-6)[..., None], den


def ridge_gray(L5, cov5, drop=0.045, run=4, ref_n=10):
    """Per column: first covered row where the (smoothed) gray strip falls `drop` below the running sky level
    (median of the previous `ref_n` rows) for `run` rows. No sky seen -> top of coverage."""
    Ls = ndi.gaussian_filter(L5, (1.5, 1.0))
    H, W = L5.shape
    out = np.full(W, float(H))
    for x in range(W):
        rows = np.where(cov5[:, x] > 0.02)[0]
        if rows.size < ref_n + run + 2:
            continue
        y0 = rows[0] + 2
        out[x] = y0
        col = Ls[:, x]
        for y in range(y0 + ref_n, rows[-1] - run):
            ref = np.median(col[y - ref_n:y])
            if np.all(col[y:y + run] < ref - drop):
                out[x] = y
                break
    return out


def main():
    rows = json.load(open(FILL / "ncam00500.json"))
    grays, weights, azs = [], [], []
    for i in rows:
        p = pack(i)
        img = cv2.imread(str(p["path"]), cv2.IMREAD_COLOR)
        key = str(round(p["az"]))
        wmask = np.ones(img.shape[:2], np.float32)
        if key in FIXTURE:
            x0, y0, x1, y1 = FIXTURE[key]
            wmask[y0:y1, x0:x1] = 0
            img[y0:y1, x0:x1] = 0
        g, w = remap_image_to_pano(p, BAND_W, BAND_H, BAND_EL0, BAND_EL1, img=img)
        # carry the fixture mask through the same remap
        mm, _ = remap_image_to_pano(p, BAND_W, BAND_H, BAND_EL0, BAND_EL1, img=to8(np.dstack([wmask] * 3)))
        w = w * (mm[..., 0] > 0.99)
        # wide cross-fade: weight falls off with azimuth from the frame centre across the whole 18 deg overlap
        xs = (np.arange(BAND_W) + 0.5) / BAND_W * 360.0 - 180.0
        daz = np.abs((xs - p["az"] + 180.0) % 360.0 - 180.0)
        w = (w > 0) * np.clip(1.0 - daz / 47.0, 0, 1)[None, :] ** 2
        grays.append(g[..., 0].astype(np.float64))
        weights.append(w.astype(np.float64))
        azs.append(p["az"])
        print(f"NCAM00500 az {p['az']:+.1f} el {p['el']:+.1f} cov {(w > 0).mean():.1%}")
    n = len(grays)
    # per-frame exposure: log-gain least squares on pairwise overlaps, then a global gain to the colour band
    eqs, rhs = [], []
    for a in range(n):
        for b in range(a + 1, n):
            ov = (weights[a] > 0.3) & (weights[b] > 0.3) & (grays[a] > 0.05) & (grays[b] > 0.05)
            if ov.sum() < 500:
                continue
            r = np.log(np.median(grays[a][ov])) - np.log(np.median(grays[b][ov]))
            e = np.zeros(n); e[a], e[b] = -1, 1
            eqs.append(e); rhs.append(r)
            print(f"  overlap {azs[a]:+.0f}/{azs[b]:+.0f}: {ov.sum()} px, log ratio {r:+.3f}")
    eqs.append(np.ones(n)); rhs.append(0.0)
    lg = np.linalg.lstsq(np.array(eqs), np.array(rhs), rcond=None)[0]
    acc = np.zeros((BAND_H, BAND_W)); wsum = np.zeros((BAND_H, BAND_W))
    for g, w, k in zip(grays, weights, lg):
        acc += g * np.exp(k) * w; wsum += w
    L5 = np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), 0)
    cov5 = np.clip(wsum, 0, 1)

    band = cv2.imread(str(OUT / "horizon_band.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 255.0  # BGRA
    rgb_c, a_c = band[..., :3], band[..., 3]
    wfull = cv2.imread(str(WORK / "w005.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    r0 = int(round((90.0 - BAND_EL0) / 180.0 * PANO_H)); r1 = int(round((90.0 - BAND_EL1) / 180.0 * PANO_H))
    wcol = cv2.resize(wfull[r0:r1], (BAND_W, BAND_H), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    terr_c = (a_c > 0.9) & (wcol > 0.3)  # trusted colour terrain pixels
    Yc = rgb_c.mean(2)
    both = terr_c & (cov5 > 0.5) & (L5 > 0.05)
    gain = np.median(Yc[both] / L5[both])
    print(f"global gain gray->colour luminance {gain:.3f} over {both.sum()} px")
    # local gain field (colour luminance / gray) where both see terrain, smoothed and extrapolated over the gaps
    ratio = np.where(both, Yc / np.maximum(L5, 1e-3), gain)[..., None]
    g_s, g_den = norm_conv(ratio, both.astype(np.float64), 60)
    g_t = np.clip(g_den / 0.05, 0, 1)
    gfield = g_s[..., 0] * g_t + gain * (1 - g_t)
    # BAND_MODE=gray (default): one global gain, so the colour band's own frame-to-frame exposure seams are not
    # copied onto the (already exposure-matched) gray strip; BAND_MODE=mix: local gain + colour band where it covers
    L = L5 * (gfield if os.environ.get("BAND_MODE", "gray") == "mix" else gain)
    # chroma field from trusted colour terrain, smoothed + extrapolated over the gaps
    chroma = rgb_c / np.maximum(Yc, 1e-3)[..., None]
    ch_s, den = norm_conv(chroma, terr_c.astype(np.float64), 160)
    ch_w, _ = norm_conv(chroma, terr_c.astype(np.float64), 400)
    t = np.clip(den / 0.05, 0, 1)[..., None]
    ch = ch_s * t + ch_w * (1 - t)
    colourised = np.clip(L[..., None] * ch, 0, 1)
    yy = np.arange(BAND_H)[:, None].astype(np.float64)
    # ridge A: the colour band's own cut (first row with alpha > 0.5); ridge B: cut on the gray strip alone
    has_a = (a_c > 0.5).any(0)
    ridge_a = np.where(has_a, np.argmax(a_c > 0.5, axis=0), BAND_H).astype(np.float64)
    ridge_b = ridge_gray(L5, cov5)
    # trust the colour band in a column when it really covers the rows around its ridge
    cols = np.arange(BAND_W)
    ra = np.clip(ridge_a.astype(int), 0, BAND_H - 1)
    trust = np.array([wcol[max(0, r - 6):r + 20, x].min() if has_a[x] else 0.0 for x, r in zip(cols, ra)])
    trust = ndi.gaussian_filter1d(np.clip((trust - 0.25) / 0.35, 0, 1), 12, mode="wrap")
    ridge_a = np.where(has_a & (trust > 0.01), ridge_a, ridge_b)  # undefined colour cut: no pull in the blend
    if os.environ.get("BAND_MODE", "gray") == "gray":
        # cut where the gray strip itself shows the skyline, i.e. it reaches >= 10 rows of sky above its cut;
        # where a hill rises above the strip's top edge, use the colour band's cut (and its pixels, below)
        t5 = np.where((cov5 > 0.02).any(0), np.argmax(cov5 > 0.02, axis=0), BAND_H)
        sees_sky = (ridge_b - t5) >= 10
        sees_sky = ndi.binary_opening(sees_sky, iterations=6)
        trust = ndi.gaussian_filter1d((~sees_sky).astype(np.float64), 14, mode="wrap") * has_a
    ridge = ridge_a * trust + ridge_b * (1 - trust)
    # no narrow upward spikes (frame-edge artefacts in the gray strip): clamp to a wide running median
    med = ndi.median_filter(ridge, size=61, mode="wrap")
    ridge = ndi.gaussian_filter1d(np.clip(ridge, med - 6, med + 6), 1.5, mode="wrap")
    print(f"columns from colour band {trust.mean():.1%}, from NCAM00500 {(1 - trust).mean():.1%}")
    # colour: real colour band where it covers, colourised gray strip elsewhere (feathered)
    # rover deck / fixture blobs in the colour band (work/rover_mask.png, large components): never use colour there
    rm = cv2.imread(str(WORK / "rover_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    lab, nlab = ndi.label(rm)
    sizes = ndi.sum(rm, lab, index=np.arange(1, nlab + 1))
    big = np.isin(lab, 1 + np.where(sizes >= 500)[0])
    big = ndi.binary_dilation(big, iterations=8)
    cmask = (wcol > 0.3) & (a_c > 0.01) & ~big
    cmask = ndi.binary_erosion(cmask, iterations=3)
    cm2 = ndi.binary_erosion(cmask, iterations=12)
    wc = ndi.gaussian_filter(cm2.astype(np.float64), 8, mode=("nearest", "wrap")) * cmask
    wc = np.minimum(wc, np.clip(trust[None, :] * 1.5, 0, 1))
    if os.environ.get("BAND_MODE", "gray") == "gray":
        # gray strip wherever it has coverage (vertical feather at its top edge), colour band above it
        s5 = ndi.gaussian_filter(np.clip((cov5 - 0.01) / 0.04, 0, 1), (5, 1), mode=("nearest", "wrap"))
        wc = (1 - s5) * cmask
    rgb = rgb_c * wc[..., None] + colourised * (1 - wc[..., None])
    cov = np.maximum(cov5, wcol * (a_c > 0.01))
    # rover fixture hole (only the masked frame sees it) + uncovered bottom rows: inpaint
    low = yy > ridge[None, :] + 4
    hole = (((cov5 < 0.02) & (wc < 0.5)) | ((L5 < 0.03) & (wc < 0.5))) & low
    hole = ndi.binary_dilation(hole, iterations=2) & low
    if hole.any():
        rgb = cv2.inpaint(to8(rgb), to8(hole.astype(np.float64)), 7, cv2.INPAINT_TELEA).astype(np.float64) / 255.0
        cov = np.where(hole, 1.0, cov)
        print(f"inpainted {hole.mean():.2%} (fixture / bottom holes)")
    alpha = np.clip((yy - ridge[None, :] + 0.5) / 2.0, 0, 1)
    alpha = alpha * np.where(low, 1.0, np.clip(cov / 0.15, 0, 1))  # below the cut: opaque (holes are inpainted)
    # crest fringe: on and above the cut, use the hill colour from 3..8 px below the line
    out = rgb.copy()
    for x in range(BAND_W):
        y = int(np.clip(round(ridge[x]), 0, BAND_H - 10))
        ref = np.median(rgb[y + 3:y + 9, x], axis=0)
        out[:y + 3, x] = ref
    alpha8 = to8(alpha)
    cv2.imwrite(str(OUT / "horizon_band_v2.png"), np.dstack([to8(out), alpha8]))
    cv2.imwrite(str(OUT / "horizon_band_v2_rgb.jpg"), to8(out), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cv2.imwrite(str(OUT / "horizon_band_v2_alpha.png"), alpha8)
    chk = ((np.indices((BAND_H, BAND_W)).sum(0) // 16) % 2).astype(np.float64)
    chk = np.dstack([chk * 0.25, chk * 0.10, chk * 0.30])
    cv2.imwrite(str(WORK / "fill_band_checker.jpg"), to8(out * alpha[..., None] + chk * (1 - alpha[..., None])))
    cv2.imwrite(str(WORK / "fill_L5.jpg"), to8(L5))
    el_r = BAND_EL0 + (BAND_EL1 - BAND_EL0) * (ridge / BAND_H)
    info = dict(frames=[r["imageid"] for r in rows], log_gains=lg.tolist(), gain=float(gain),
                ridge_el_median=float(np.median(el_r)), alpha_cover=float((alpha > 0.5).mean()))
    json.dump(info, open(OUT / "horizon_band_v2.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
