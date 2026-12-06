#!/usr/bin/env python3
"""Recompute ridgeline, write final band/sky/preview from already-splatted panos."""
import json, sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))
from cahvore import azel_from_dir, dir_from_azel
from build_horizon import (
    PANO_W, PANO_H, BAND_W, BAND_H, BAND_EL0, BAND_EL1,
    pano_xy_to_azel, azel_to_pano_xy, to8, write_cubemap, fit_sky,
)

WORK, OUT = HERE / "work", HERE / "out"

def el_to_row_full(el):
    return (90.0 - el) / 180.0 * PANO_H

def ridgeline_from_sky_color(rgb, wsum):
    """Topmost departure from a per-column linear sky-colour fit (ignores smooth sky gradient)."""
    h, w, _ = rgb.shape
    ridge = np.full(w, -1.0, np.float32)
    rows = np.arange(h)[:, None].astype(np.float64)
    for x in range(w):
        cov = np.where(wsum[:, x] > 0.2)[0]
        if cov.size < 30:
            continue
        y_top = int(cov[0])
        nfit = min(36, cov.size // 2)
        ys = np.arange(y_top, y_top + nfit)
        # skip if this window already contains a strong step (short frame)
        Y = np.c_[np.ones(nfit), ys.astype(np.float64)]
        pred = np.zeros((h, 3))
        ok = True
        for c in range(3):
            try:
                coef, *_ = np.linalg.lstsq(Y, rgb[ys, x, c], rcond=None)
            except np.linalg.LinAlgError:
                ok = False
                break
            pred[:, c] = coef[0] + coef[1] * np.arange(h)
        if not ok:
            continue
        resid = np.linalg.norm(rgb[:, x, :] - pred, axis=1)
        resid[wsum[:, x] < 0.2] = 0
        # threshold from the fit-window scatter
        scatter = float(np.std(resid[ys]) + 1e-4)
        thresh = max(0.07, 5.0 * scatter)
        run, y0 = 0, -1
        for y in range(y_top + 8, h):  # start a little below the fit window
            if resid[y] > thresh and wsum[y, x] > 0.2:
                run += 1
                if run >= 5:
                    y0 = y - run + 1
                    break
            else:
                run = 0
        if y0 >= 0:
            ridge[x] = y0
    valid = ridge >= 0
    print(f"ridge valid {valid.mean():.1%}")
    xs = np.arange(w)
    vr, vx = ridge[valid], xs[valid]
    ridge_f = np.interp(xs, np.r_[vx - w, vx, vx + w], np.r_[vr, vr, vr])
    med = ndi.median_filter(ridge_f, 61, mode="wrap")
    ridge_f = np.where(np.abs(ridge_f - med) > 28, med, ridge_f)
    ridge_f = ndi.median_filter(ridge_f, 21, mode="wrap")
    ridge_f = ndi.gaussian_filter1d(ridge_f, 5, mode="wrap")
    # Snap downward through leftover sky (smooth, close to the colour just above the line).
    lum = rgb.mean(2)
    lum_s = ndi.gaussian_filter(lum, 1.2, mode="wrap")
    tex = np.sqrt(np.maximum(ndi.uniform_filter((lum - lum_s) ** 2, 9, mode="wrap"), 0))
    for x in range(w):
        y = int(np.clip(ridge_f[x], 0, h - 6))
        # local sky colour just above the current line
        y0 = max(int(ridge_f[x]) - 16, 0)
        y1 = max(int(ridge_f[x]) - 2, y0 + 1)
        if wsum[y0:y1, x].sum() < 1:
            continue
        sky = np.median(rgb[y0:y1, x, :], axis=0)
        sky_l = float(sky.mean())
        stepped = False
        while y < h - 4:
            win = rgb[y:y + 4, x, :]
            dist = float(np.linalg.norm(win.mean(0) - sky))
            t = float(tex[y:y + 4, x].mean())
            # still sky if smooth and close in colour / not much darker
            if t < 0.012 and dist < 0.08 and float(lum[y:y + 4, x].mean()) > sky_l - 0.06:
                y += 1
                stepped = True
                continue
            break
        if stepped:
            ridge_f[x] = y
    ridge_f = ndi.median_filter(ridge_f, 15, mode="wrap")
    ridge_f = ndi.gaussian_filter1d(ridge_f, 4, mode="wrap")
    return ridge_f

def main():
    pano = cv2.imread(str(WORK / "pano005_raw.jpg")).astype(np.float32) / 255.0
    # rebuild a crude wsum from luma (jpeg) — better: use w005.png
    wfull = cv2.imread(str(WORK / "w005.png"), cv2.IMREAD_GRAYSCALE)
    wfull = (wfull.astype(np.float32) / 255.0) if wfull is not None else (pano.mean(2) > 0.02).astype(np.float32)
    r0, r1 = int(round(el_to_row_full(BAND_EL0))), int(round(el_to_row_full(BAND_EL1)))
    band0 = cv2.resize(pano[r0:r1], (BAND_W, BAND_H), interpolation=cv2.INTER_LINEAR)
    w0 = cv2.resize(wfull[r0:r1], (BAND_W, BAND_H), interpolation=cv2.INTER_LINEAR)
    ridge = ridgeline_from_sky_color(band0, w0)
    el_ridge = BAND_EL0 + (BAND_EL1 - BAND_EL0) * (ridge / BAND_H)
    print("ridge el median/min/max", float(np.median(el_ridge)), float(el_ridge.min()), float(el_ridge.max()))
    yy = np.arange(BAND_H)[:, None]
    alpha = np.clip((yy - ridge[None, :]) / 4.0, 0, 1).astype(np.float32)
    alpha[w0 < 0.08] = 0

    # gap fill from mid, only where 00501 has no coverage, below the ridge
    mid = cv2.imread(str(WORK / "mid_raw.jpg"))
    rover = cv2.imread(str(WORK / "rover_mask.png"), cv2.IMREAD_GRAYSCALE)
    if mid is not None:
        mid = mid.astype(np.float32) / 255.0
        if mid.shape[1] != BAND_W:
            mid = cv2.resize(mid, (BAND_W, BAND_H))
        rmask = np.zeros((BAND_H, BAND_W), bool)
        if rover is not None:
            if rover.shape[1] != BAND_W:
                rover = cv2.resize(rover, (BAND_W, BAND_H))
            rmask = rover > 127
        gap = (w0 < 0.18) & (yy[..., 0][:, None] > ridge[None, :] - 4) & (~rmask) & (mid.mean(2) > 0.04)
        band = band0.copy()
        band[gap] = mid[gap]
        wband = np.where(gap, 1.0, w0)
        print("gap fill frac", float(gap.mean()))
    else:
        band, wband = band0, w0

    # light inpaint of tiny holes inside terrain
    hole = (wband < 0.12) & (alpha > 0.5)
    if hole.any():
        band = cv2.inpaint(to8(band), hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        print("inpaint", float(hole.mean()))

    vis = to8(band0)
    for x, y in enumerate(ridge.astype(int)):
        if 0 <= y < BAND_H:
            vis[max(0, y - 1):y + 2, x] = (0, 255, 255)
    cv2.imwrite(str(WORK / "ridge005.jpg"), vis)

    rgba = np.dstack([band, alpha])
    cv2.imwrite(str(OUT / "horizon_band.png"), to8(rgba))
    chk = ((np.indices((BAND_H, BAND_W)).sum(0) // 16) % 2).astype(np.float32)
    chk = np.dstack([chk * 0.25, chk * 0.10, chk * 0.30])
    over = band * alpha[..., None] + chk * (1 - alpha[..., None])
    cv2.imwrite(str(WORK / "look_band_checker.jpg"), to8(over), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # sky
    sun = json.load(open(WORK / "sun.json"))
    alpha_full = np.zeros((PANO_H, PANO_W), np.float32)
    alpha_full[r1:] = 1
    alpha_full[r0:r1] = cv2.resize(alpha, (PANO_W, r1 - r0), interpolation=cv2.INTER_LINEAR)
    sky_fit, sky_meta = fit_sky(pano, wfull, alpha_full, 90, -90, sun["sun_az"], sun["sun_el"])
    # Prefer real Navcam sky pixels above the ridgeline; use the fit to fill
    # the zenith, the frame-to-frame gaps, and elevations the photos don't reach.
    photo = pano
    wr = cv2.resize(wfull, (PANO_W, PANO_H)) if wfull.shape != (PANO_H, PANO_W) else wfull
    a_full = alpha_full  # 1 = terrain
    # weight: coverage and not terrain, with a soft 6 px blend at the ridge
    use = np.clip(wr * 2.0, 0, 1) * (1.0 - np.clip((a_full - 0.05) / 0.3, 0, 1))
    # only trust photo at el >= -2 (don't bake in ground as "sky")
    ys = np.arange(PANO_H)[:, None]
    el_of = 90.0 - ys / PANO_H * 180.0
    use = use * (el_of[:, 0][:, None] > -2.0)
    sky = photo * use[..., None] + sky_fit * (1.0 - use[..., None])
    # mild horizontal/vertical blur only on the fit-only region to hide seams? skip, keep photo sharp
    sky_meta["photo_sky_frac"] = float((use > 0.5).mean())
    cv2.imwrite(str(OUT / "sky_equirect.png"), to8(sky))
    json.dump(sky_meta, open(OUT / "sky_meta.json", "w"), indent=1)
    write_cubemap(sky, OUT / "sky_cubemap", 1024)

    info = json.load(open(OUT / "info.json"))
    info["ridge_el_median"] = float(np.median(el_ridge))
    info["ridge_el_min"] = float(el_ridge.min())
    info["ridge_el_max"] = float(el_ridge.max())
    json.dump(info, open(OUT / "info.json", "w"), indent=1)

    render_previews(sky, rgba)
    print("done", info["ridge_el_median"])

def sample_equirect(img, az, el, el0=90, el1=-90):
    h, w = img.shape[:2]
    x, y = azel_to_pano_xy(az, el, w, h, el0, el1)
    img = np.ascontiguousarray(img)
    if img.dtype != np.float32 and img.dtype != np.uint8:
        img = img.astype(np.float32)
    return cv2.remap(img, np.ascontiguousarray(x, np.float32), np.ascontiguousarray(y, np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

def render_previews(sky, band_rgba):
    """Rover-camera-like 60° FOV views, cam height 1.5 m, Y-up world."""
    ground_path = Path("/workspace/mars-textures/out/rocky_regolith/albedo_marscolor.png")
    if not ground_path.exists():
        ground_path = Path("/workspace/mars-textures/out/rocky_regolith/albedo.png")
    ground = cv2.imread(str(ground_path))
    if ground is None:
        raise FileNotFoundError(ground_path)
    ground_f = ground.astype(np.float32) / 255.0
    gh, gw = ground_f.shape[:2]
    # 1 tex = 7 m (matches mars_scene off-road tile)
    TILE_M = 7.0

    def render(look_az_deg, W=960, H=540, fov=60.0, pitch_deg=-4.0, cam_h=1.5):
        # use a local uint8/float copy
        # camera in Y-up: pos (0, cam_h, 0); look_az 0 = +X (rover forward)
        f = 0.5 * W / np.tan(np.radians(fov) / 2)
        ys, xs = np.indices((H, W), dtype=np.float64)
        px = (xs + 0.5 - 0.5 * W) / f
        py = -(ys + 0.5 - 0.5 * H) / f  # up
        pz = np.ones_like(px)
        v = np.stack([pz, py, px], axis=-1)  # cam: +Z fwd, +Y up, +X right before yaw
        # pitch then yaw into world
        pr = np.radians(pitch_deg)
        cp, sp = np.cos(pr), np.sin(pr)
        # pitch about X: (z,y) -> (z c - y s, z s + y c) wait
        vx, vy, vz = v[..., 2], v[..., 1], v[..., 0]  # right, up, fwd
        # pitch: rotate up/fwd
        fwd = vz * cp + vy * sp
        up = -vz * sp + vy * cp
        right = vx
        yaw = np.radians(look_az_deg)
        cy, sy = np.cos(yaw), np.sin(yaw)
        # world X = fwd*cos - right*sin? look_az 0 -> +X; right is +Z (rover +Y)
        # world: X forward, Y up, Z right
        wX = fwd * cy - right * sy
        wY = up
        wZ = fwd * sy + right * cy
        d = np.stack([wX, wY, wZ], axis=-1)
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        d = d / np.maximum(n, 1e-12)
        # az/el in rover frame: rover X=wX, Y=wZ, Z=-wY
        rover_d = np.stack([d[..., 0], d[..., 2], -d[..., 1]], axis=-1)
        az, el = azel_from_dir(rover_d)
        # sky
        col = sample_equirect(sky, az, el, 90, -90)
        # horizon band
        bgr, ba = band_rgba[..., :3], band_rgba[..., 3]
        # map el to band y
        xband, yband = azel_to_pano_xy(az, el, BAND_W, BAND_H, BAND_EL0, BAND_EL1)
        in_band = (el <= BAND_EL0) & (el >= BAND_EL1)
        samp_b = cv2.remap(bgr, xband.astype(np.float32), yband.astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        samp_a = cv2.remap(ba, xband.astype(np.float32), yband.astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        samp_a = np.clip(samp_a, 0, 1) * in_band
        col = samp_b * samp_a[..., None] + col * (1 - samp_a[..., None])
        # ground plane Y=0
        hit = (d[..., 1] < -1e-4)  # looking down
        t = np.where(hit, cam_h / np.maximum(-d[..., 1], 1e-8), np.inf)
        gx = 0 + t * d[..., 0]
        gz = 0 + t * d[..., 2]
        # only use ground if closer than a far clip and not covered by the hill band
        # hills are at infinity on the cylinder; ground should show only in the foreground
        # Use ground where the ray hits the plane AND (no horizon alpha OR the hit is near)
        near = t < 80.0
        u = np.mod(np.nan_to_num(gx / TILE_M, nan=0.0, posinf=0.0, neginf=0.0), 1.0) * gw
        v = np.mod(np.nan_to_num(gz / TILE_M, nan=0.0, posinf=0.0, neginf=0.0), 1.0) * gh
        tex = cv2.remap(ground_f, u.astype(np.float32), v.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        # simple Lambert with a sun
        sun = json.load(open(WORK / "sun.json"))
        # sun dir in world Y-up
        sd = dir_from_azel(np.array(sun["sun_az"]), np.array(sun["sun_el"]))
        # rover d -> world: sun world = (sx, -sz, sy)
        sun_w = np.array([sd[0], -sd[2], sd[1]], np.float32)
        # plane normal +Y
        ndl = float(max(sun_w[1], 0.0))
        shade = 0.22 + 0.85 * ndl
        # fade ground in only where horizon alpha is low (in front of the hills)
        # also fade near the horizon (large t) so we don't fight the band
        guse = hit & near & (samp_a < 0.5)
        fade = np.clip((25.0 - t) / 15.0, 0, 1) * (1 - np.clip(samp_a, 0, 1))
        fade = np.where(guse, fade, 0)
        tex = np.clip(tex * shade, 0, 1)
        col = tex * fade[..., None] + col * (1 - fade[..., None])
        return to8(np.nan_to_num(np.clip(col, 0, 1), nan=0.0))

    views = []
    labels = []
    for az in (0, 40, 90, 180, -90):
        im = render(az)
        cv2.putText(im, f"az {az:+d}  FOV 60  h=1.5m", (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        views.append(im)
        cv2.imwrite(str(OUT / f"preview_az{az:+d}.png"), im)
        labels.append(az)
    # contact: 3 views on top, sky+band below
    row1 = np.hstack(views[:3])
    row2 = np.hstack([cv2.resize(views[3], (views[0].shape[1], views[0].shape[0])),
                      cv2.resize(views[4], (views[0].shape[1], views[0].shape[0])),
                      np.zeros_like(views[0])])
    # sky and band strips
    sky_s = cv2.resize(to8(sky), (row1.shape[1], 240))
    band = cv2.imread(str(OUT / "horizon_band.png"), cv2.IMREAD_UNCHANGED)
    bvis = cv2.imread(str(WORK / "look_band_checker.jpg"))
    bvis = cv2.resize(bvis, (row1.shape[1], 200))
    cv2.putText(sky_s, "sky equirect 4096x2048  (above ~43 deg el is extrapolated)", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(bvis, "horizon band 4096x640  el +20..-12  alpha over checker", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    credit = np.zeros((40, row1.shape[1], 3), np.uint8)
    cv2.putText(credit, "NASA/JPL-Caltech  Perseverance Navcam  sols 2022-2023  site 93",
                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
    sheet = np.vstack([sky_s, bvis, row1, row2, credit])
    cv2.imwrite(str(OUT / "contact_sheet.png"), sheet)
    print("previews", sheet.shape)

if __name__ == "__main__":
    main()
