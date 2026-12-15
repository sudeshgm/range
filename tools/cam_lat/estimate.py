"""Step 3: lateral offset and heading from road edges seen in ONE front-camera image (flat-ground pinhole geometry).

Inputs to the estimator: the image-derived edge pixels, the camera intrinsics / mounting from the rig (common.rig_numbers) and two
world constants: the road half width (hellas.json halfWidth, 7.4 m) and the painted edge line inset (0.55 m, view.ts). Nothing else.
No centreline, road polygon, pose, pitch or roll reaches it (the body is assumed level on flat ground).

Edge pixel -> ground point: the pixel ray (rig yaw / pitch / mounting, height of the camera above the ground at the ego origin) is
intersected with the plane z = 0 of the ego frame. The centre curve is y = a + b x + c x^2 / 2 (ego frame, x forward, y left);
left edge points sit at +w and right edge points at -w from it (signed normal distance), so ONE visible edge is enough and two edges
are fitted jointly (shared a, b, c; the width is the constant above, not fitted). Robust (soft-L1) Gauss-Newton with a weak prior on
the curvature c. Then
    foot point x* = argmin x^2 + f(x)^2,   lat = -sign(f) * |(x*, f(x*))|,   head = -atan(f'(x*)).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from common import ground_points, row_for_depth

LINE_INSET = 0.55
C_PRIOR_SIGMA = 0.01  # 1/m, weak prior on the centre-curve curvature (road max |kappa| is ~0.0075 1/m)


N_EFF = 8  # an edge seen over its whole span carries about this many independent samples (neighbouring pixels are correlated)
WIDTH_SIGMA = 0.0  # fraction; 0 = the road width is the known constant, > 0 = the width is fitted with this relative prior


def fit_centre(left_xy, right_xy, w: float, c_sigma: float = C_PRIOR_SIGMA, n_eff: float = N_EFF, width_sigma: float = WIDTH_SIGMA):
    """Robust fit of the centre curve from ground points of the left / right edge. Returns (a, b, c, n_used, w_fit) or None.
    Each side's residuals are weighted sqrt(n_eff / n) so a long edge does not drown the curvature prior."""
    pts = []
    if left_xy is not None and len(left_xy) >= 4:
        pts.append((np.asarray(left_xy), +1.0))
    if right_xy is not None and len(right_xy) >= 4:
        pts.append((np.asarray(right_xy), -1.0))
    if not pts:
        return None
    xs = np.concatenate([p[:, 0] for p, _ in pts]); ys = np.concatenate([p[:, 1] - o * w for p, o in pts])
    A = np.stack([np.ones_like(xs), xs], 1)
    a0, b0 = np.linalg.lstsq(A, ys, rcond=None)[0]
    free_w = width_sigma > 0 and len(pts) == 2

    def resid(th):
        a, b, c = th[:3]
        ww = w * th[3] if free_w else w
        r = []
        for p, o in pts:
            x, y = p[:, 0], p[:, 1]
            f = a + b * x + 0.5 * c * x * x
            fp = b + c * x
            r.append(((y - f) / np.sqrt(1 + fp * fp) - o * ww) * math.sqrt(min(1.0, n_eff / len(p))))
        pr = [c / c_sigma * 0.15]
        if free_w:
            pr.append((th[3] - 1.0) / width_sigma * 0.15)
        r.append(np.array(pr))
        return np.concatenate(r)

    x0 = [a0, b0, 0.0] + ([1.0] if free_w else [])
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=0.25)
    a, b, c = sol.x[:3]
    return a, b, c, int(sum(len(p) for p, _ in pts)), (w * sol.x[3] if free_w else w)


def lat_head_from_centre(a: float, b: float, c: float) -> tuple[float, float]:
    """lat (m, + = car left of the centreline) and heading (deg, + = turned left) at the foot of the ego origin."""
    x = 0.0
    for _ in range(30):
        f = a + b * x + 0.5 * c * x * x
        fp = b + c * x
        g = x + f * fp
        gp = 1 + fp * fp + f * c
        step = g / gp if abs(gp) > 1e-9 else 0.0
        x -= max(-5.0, min(5.0, step))
        if abs(step) < 1e-9:
            break
    f = a + b * x + 0.5 * c * x * x
    fp = b + c * x
    dist = math.hypot(x, f)
    lat = -math.copysign(dist, f) if abs(f) > 1e-12 else 0.0
    head = -math.degrees(math.atan(fp))
    return lat, head


# ------------------------------------------------------------------ edge pixels from a road probability map

def edges_from_mask(prob: np.ndarray, rig: dict, d_near: float, d_far: float, thr: float = 0.5):
    """Road mask (any resolution, 0..1) -> left / right boundary pixels (full-res index coordinates) on the rows whose flat-ground
    depth from the camera is d_near..d_far. The road region is the connected component that reaches the bottom of the image nearest
    the image centre (the rover is always on the road). A boundary that touches the image border is dropped (the edge is outside the
    field of view, not found)."""
    H, W = prob.shape
    sc = rig["width"] / W
    m = (prob > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n <= 1:
        return None, None
    bottom = lab[H - 6:H - 1]
    ids = [i for i in np.unique(bottom) if i != 0]
    if not ids:
        return None, None
    cen = W / 2
    # the component with most bottom-row pixels within the central half of the image, else the largest at the bottom
    score = {i: (bottom[:, int(W * .25):int(W * .75)] == i).sum() * 1000 + (bottom == i).sum() for i in ids}
    comp = max(score, key=score.get)
    reg = lab == comp
    v_near = (row_for_depth(rig, d_near) + 0.5) / sc
    v_far = (row_for_depth(rig, d_far) + 0.5) / sc
    L, R = [], []
    for v in range(int(math.ceil(v_far)), min(H - 1, int(v_near)) + 1):
        cols = np.nonzero(reg[v])[0]
        if len(cols) == 0:
            continue
        lo, hi = cols.min(), cols.max()
        if lo > 1:
            L.append((lo, v))
        if hi < W - 2:
            R.append((hi + 1, v))
    def to_full(pts):
        if len(pts) < 4:
            return None
        pts = np.array(pts, float)
        u = pts[:, 0] * sc - 0.5
        vv = (pts[:, 1] + 0.5) * sc - 0.5
        return np.stack([u, vv], 1)
    return to_full(L), to_full(R)


# ------------------------------------------------------------------ painted edge line (colour threshold)

def line_mask(img_bgr: np.ndarray, thr_white: float, thr_tophat: float) -> np.ndarray:
    """Pixels that are white paint: bright blue channel (tan regolith is low in blue) AND brighter than their surroundings."""
    b = img_bgr[..., 0].astype(np.float32)
    bg = cv2.blur(b, (31, 9))
    return ((b > thr_white) & (b - bg > thr_tophat)).astype(np.uint8)


def edges_from_lines(mask: np.ndarray, rig: dict, d_near: float, d_far: float):
    """Painted-line mask -> centre pixels per row (rows in the depth band) per connected component, then split left / right by the
    sign of the ground-plane y of the component (the line left of the car is at y > 0)."""
    H, W = mask.shape
    v_near = row_for_depth(rig, d_near); v_far = row_for_depth(rig, d_far)
    v0, v1 = int(math.ceil(v_far)), min(H - 1, int(v_near))
    m = mask.copy(); m[:v0] = 0; m[v1 + 1:] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    L, R = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        ys, xs = np.nonzero(lab == i)
        us, vs = [], []
        for v in np.unique(ys):
            cx = xs[ys == v]
            us.append(cx.mean()); vs.append(float(v))
        pts = np.stack([us, vs], 1)
        if len(pts) < 4:
            continue
        g, ok = ground_points(rig, pts[:, 0], pts[:, 1])
        if ok.sum() < 4:
            continue
        (L if np.median(g[ok, 1]) > 0 else R).append(pts[ok])
    cat = lambda lst: np.concatenate(lst) if lst else None  # noqa: E731
    return cat(L), cat(R)


def _estimate_calib(left_uv, right_uv, rig, w, c_sigma, sig_pitch=1.0, sig_roll=0.5):
    """As estimate() but the ground plane's tilt relative to the body (pitch dp, roll dr, degrees) is fitted with the edges, with
    zero-mean priors (sigma 1.0 / 0.5 deg). Only observable when both edges (or a long curved edge) are in view."""
    sets = []
    for uv, off in ((left_uv, +w), (right_uv, -w)):
        if uv is not None and len(uv) >= 4:
            sets.append((uv, off))
    if not sets:
        return dict(ok=False, n_left=0, n_right=0)
    g0 = [ground_points(rig, uv[:, 0], uv[:, 1])[0] for uv, _ in sets]
    base = fit_centre(*( [g0[0], None] if sets[0][1] > 0 else [None, g0[0]] ), w, c_sigma)
    if len(sets) == 2:
        base = fit_centre(g0[0], g0[1], w, c_sigma)
    if base is None:
        return dict(ok=False, n_left=0, n_right=0)
    a0, b0, c0 = base[:3]

    def resid(th):
        a, b, c, dp, dr = th
        r = []
        for uv, off in sets:
            g, ok = ground_points(rig, uv[:, 0], uv[:, 1], dp, dr)
            x = np.where(ok, g[:, 0], 1e3); y = np.where(ok, g[:, 1], 1e3)
            f = a + b * x + 0.5 * c * x * x
            fp = b + c * x
            r.append(((y - f) / np.sqrt(1 + fp * fp) - off) * math.sqrt(min(1.0, N_EFF / len(uv))))
        r.append(np.array([c / c_sigma * 0.15, 0.3 * dp / sig_pitch, 0.3 * dr / sig_roll]))
        return np.concatenate(r)

    sol = least_squares(resid, [a0, b0, c0, 0.0, 0.0], loss="soft_l1", f_scale=0.25)
    a, b, c, dp, dr = sol.x
    lat, head = lat_head_from_centre(a, b, c)
    nl = sum(len(uv) for uv, o in sets if o > 0); nr = sum(len(uv) for uv, o in sets if o < 0)
    return dict(ok=True, lat=lat, head=head, a=a, b=b, c=c, n_left=nl, n_right=nr, dpitch=dp, droll=dr)


def estimate(left_uv, right_uv, rig: dict, w: float, c_sigma: float = C_PRIOR_SIGMA, calib: bool = False,
             width_sigma: float = WIDTH_SIGMA, side_check: bool = False) -> dict:
    """side_check: when only ONE edge is seen, its side (left / right) is ambiguous far ahead on a curve, so both are tried and the
    one that puts the rover nearer the road centre wins (the rover is on the road: a prior, not a pose input)."""
    e = _estimate(left_uv, right_uv, rig, w, c_sigma, calib, width_sigma)
    one = (left_uv is None) != (right_uv is None)
    if side_check and one:
        uv = left_uv if left_uv is not None else right_uv
        alt = _estimate(None, uv, rig, w, c_sigma, calib, width_sigma) if left_uv is not None else _estimate(uv, None, rig, w, c_sigma, calib, width_sigma)
        if alt["ok"] and (not e["ok"] or abs(alt["lat"]) < abs(e["lat"])):
            alt["side_swapped"] = True
            return alt
    return e


def _estimate(left_uv, right_uv, rig: dict, w: float, c_sigma: float, calib: bool, width_sigma: float) -> dict:
    if calib:
        return _estimate_calib(left_uv, right_uv, rig, w, c_sigma)
    gl = ground_points(rig, left_uv[:, 0], left_uv[:, 1])[0] if left_uv is not None else None
    gr = ground_points(rig, right_uv[:, 0], right_uv[:, 1])[0] if right_uv is not None else None
    sol = fit_centre(gl, gr, w, c_sigma, width_sigma=width_sigma)
    if sol is None:
        return dict(ok=False, n_left=0 if gl is None else len(gl), n_right=0 if gr is None else len(gr))
    a, b, c, n, wf = sol
    lat, head = lat_head_from_centre(a, b, c)
    return dict(ok=True, lat=lat, head=head, a=a, b=b, c=c, w_fit=wf, n_left=0 if gl is None else len(gl), n_right=0 if gr is None else len(gr))
