"""Overlay PNGs for the test frames (called by evaluate.py --overlays N).

Colours (BGR drawn, RGB described): green fill = TRUE road (label, evaluation only); cyan / magenta dots = left / right edge pixels
the estimator used; yellow = the estimated left edge, centre and right edge reprojected through the same flat-ground camera model;
white dashed = the TRUE centreline and edges (from the sim's centreline samples) reprojected through the same flat-ground model.
So yellow vs white is the estimate against the truth as the camera model would draw it; any gap is estimation error."""
from __future__ import annotations

import cv2
import numpy as np

from common import DATA, OUT, project_ground

FONT = cv2.FONT_HERSHEY_SIMPLEX


def true_curves(world, ms, row, half: float, line_off: float):
    """True centre / left / right-line curves in the ego frame (x fwd, y left), nearest samples within 8..40 m ahead."""
    fx, fz, lx, lz = ms.basis(row["yaw"])
    s = world.s
    n = world.n
    i0 = row["i"]
    idx = [(i0 + d) % n for d in range(-6, 26)]
    out = {"c": [], "l": [], "r": []}
    for i in idx:
        dx, dz = s["x"][i] - row["x"], s["z"][i] - row["z"]
        nl = (s["lx"][i], s["lz"][i])
        for key, off in (("c", 0.0), ("l", line_off), ("r", -line_off)):
            px, pz = dx + nl[0] * off, dz + nl[1] * off
            out[key].append((px * fx + pz * fz, px * lx + pz * lz))
    return {k: np.array(v) for k, v in out.items()}


def curve_pts(a, b, c, w, xs):
    f = a + b * xs + 0.5 * c * xs * xs
    fp = b + c * xs
    nrm = np.sqrt(1 + fp * fp)
    # offset along the curve normal (-fp, 1)/nrm
    cen = np.stack([xs, f], 1)
    nx, ny = -fp / nrm, 1 / nrm
    return {"c": cen, "l": cen + w * np.stack([nx, ny], 1), "r": cen - w * np.stack([nx, ny], 1)}


def poly(img, uv, ok, colour, thick=2, dashed=False):
    pts = [tuple(np.round(p).astype(int)) for p, o in zip(uv, ok) if o and -2000 < p[0] < 3000 and -2000 < p[1] < 3000]
    for j in range(len(pts) - 1):
        if dashed and j % 2:
            continue
        cv2.line(img, pts[j], pts[j + 1], colour, thick, cv2.LINE_AA)


def make(n, tag, per_frame, keep, rows, world, ms, rig, method=None, which=None):
    folder = OUT / "overlays"
    folder.mkdir(parents=True, exist_ok=True)
    rmap = {r["k"]: r for r in rows}
    methods = sorted({r["method"] for r in per_frame})
    method = method or ("E_paint_line" if "E_paint_line" in methods else methods[0])
    pf = [r for r in per_frame if r["method"] == method]
    pf_ok = [r for r in pf if r["ok"]]
    pf_ok.sort(key=lambda r: abs(r["lat_err"]), reverse=True)
    chosen = which or [r["k"] for r in pf_ok[:n]]
    for k in chosen:
        row = rmap[k]
        pfr = [r for r in pf if r["k"] == k][0]
        L, R, e, w = keep[(method, k)]
        img = cv2.imread(str(DATA / "test" / f"f{k:03d}.png"))
        lab = cv2.imread(str(DATA / "test" / f"l{k:03d}.png"), 0)
        lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov = img.copy()
        road = (lab == 1) | (lab == 2)
        ov[road] = (0.65 * ov[road] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
        tc = true_curves(world, ms, row, world.half, w)
        for key, dashed in (("c", True), ("l", False), ("r", False)):
            uv, ok = project_ground(rig, tc[key])
            poly(ov, uv, ok, (255, 255, 255), 2, dashed=True)
        for pts, col in ((L, (255, 255, 0)), (R, (255, 0, 255))):
            if pts is not None:
                for p in pts[::2]:
                    cv2.circle(ov, tuple(np.round(p).astype(int)), 2, col, -1)
        if e["ok"]:
            xs = np.linspace(3.0, 40.0, 60)
            cc = curve_pts(e["a"], e["b"], e["c"], w, xs)
            for key in ("c", "l", "r"):
                uv, ok = project_ground(rig, cc[key], e.get('dpitch', 0.0), e.get('droll', 0.0))
                poly(ov, uv, ok, (0, 255, 255), 2)
            msg = (f"{method} k={k} s={row['s']:.0f}  true lat {row['lat']:+.1f} head {row['head']:+.1f} | est lat {e['lat']:+.1f} head {e['head']:+.1f}"
                   f" | err {pfr['lat_err']:+.2f} m {pfr['head_err']:+.1f} deg | edges L{e['n_left']} R{e['n_right']}")
        else:
            msg = f"{method} k={k} s={row['s']:.0f} true lat {row['lat']:+.1f} head {row['head']:+.1f} | NO ESTIMATE (L{e['n_left']} R{e['n_right']})"
        cv2.rectangle(ov, (0, 0), (ov.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(ov, msg, (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        sub = f"pitch {row['pitch_deg']:+.1f} roll {row['roll_deg']:+.1f} deg | curvature {row['kappa_deg_per_m']:+.2f} deg/m | green=true road, white=true centre/edges, yellow=estimate"
        cv2.putText(ov, sub, (6, ov.shape[0] - 8), FONT, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(ov, sub, (6, ov.shape[0] - 8), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        out = folder / f"{tag}_{method}_k{k:03d}.png"
        cv2.imwrite(str(out), ov)
        print("overlay", out)
