"""R1.3 oracle edge-line overlay (ORACLE_EDGES=1): DIAGNOSTIC ONLY, it feeds the model privileged road geometry.

The Hellas road's painted edge lines sit at |lat| = halfWidth - 0.55 m from the centreline (mars_scene.Renderer, view.ts
offsetStrip: 0.16 m wide, colour #e6e0d6, which the models may not pick out on regolith). OracleEdgeRenderer wraps the
lap's renderer: after each camera image is rendered, both edge lines are drawn on it again, at their true positions
from the world's centreline samples (x, z + the left normal lx, lz) and ground height (World.height), as pure white
ground-plane strips ORACLE_EDGE_W metres wide (default 0.25), projected through the same pinhole camera the renderer
uses (mars_scene.cam_frame + the Cam intrinsics, as in Renderer.rays). Strips are cut into 0.5 m pieces, drawn from
0.3 m to MAX_RANGE_M (90 m) in front of the camera, anti-aliased by 2x supersampling. There is no occlusion test
(terrain or rocks in front of a line do not hide it): an upper bound on how visible the cue can be.

This uses the road geometry, so a lap with it is never a fair result: round1.py tags it "_oracleedges_diag" and the
result JSON carries diagnostic: true and privileged_input. Only the camera images change; ego status, the command
and the control path are those of SETUP=v3.
"""

from __future__ import annotations

import math

import numpy as np

PIECE_M = 0.5
MAX_RANGE_M = 90.0
NEAR_M = 0.3
LINE_INSET_M = 0.55  # |lat| = half - 0.55 (mars_scene.Renderer / view.ts)
COLOUR = (255, 255, 255)
SUPERSAMPLE = 2


class EdgeGeometry:
    """Both edge lines of the loop, resampled every PIECE_M along s: left / right (x, h, z) with the strip's two sides."""

    def __init__(self, world, width_m: float) -> None:
        s = world.s
        sv = np.asarray(s["s"], dtype=np.float64)
        n = len(sv)
        idx = np.arange(n + 1) % n
        ss = np.concatenate([sv, [world.length]])
        fine = np.arange(0.0, world.length, PIECE_M)

        def interp(key: str) -> np.ndarray:
            v = np.asarray(s[key], dtype=np.float64)[idx]
            return np.interp(fine, ss, v)

        x, z, lx, lz = interp("x"), interp("z"), interp("lx"), interp("lz")
        norm = np.hypot(lx, lz)
        lx, lz = lx / norm, lz / norm
        off = world.half - LINE_INSET_M
        self.width = width_m
        self.sides = []
        for sign in (1.0, -1.0):
            pts = []
            for d in (off * sign - width_m / 2, off * sign + width_m / 2):
                px, pz = x + lx * d, z + lz * d
                ph = np.array([world.height(float(a), float(b)) for a, b in zip(px, pz)]) + 0.01
                pts.append(np.stack([px, ph, pz], axis=1))
            self.sides.append(pts)  # [inner (n, 3), outer (n, 3)]
        self.centre = np.stack([x, z], axis=1)


def project(points: np.ndarray, car, cam) -> tuple[np.ndarray, np.ndarray]:
    """World (x, h, z) -> pixel (u, v) and depth along the optical axis, the inverse of Renderer.rays."""
    import mars_scene as ms

    origin, cf, cl, up3 = ms.cam_frame(car, cam)
    rel = points - origin[None]
    depth = rel @ cf
    xc = rel @ (-cl)
    yc = rel @ up3
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.cx + cam.fx * xc / depth - 0.5
        v = cam.cy - cam.fy * yc / depth - 0.5
    return np.stack([u, v], axis=1), depth


def overlay(img: np.ndarray, geom: EdgeGeometry, car, cam) -> np.ndarray:
    from PIL import Image, ImageDraw

    near = np.hypot(geom.centre[:, 0] - car.x, geom.centre[:, 1] - car.z) < MAX_RANGE_M + 10.0
    h, w = img.shape[:2]
    k = SUPERSAMPLE
    mask = Image.new("L", (w * k, h * k), 0)
    draw = ImageDraw.Draw(mask)
    n = len(near)
    drawn = 0
    for inner, outer in geom.sides:
        uv_i, d_i = project(inner, car, cam)
        uv_o, d_o = project(outer, car, cam)
        for a in np.nonzero(near)[0]:
            b = (a + 1) % n
            if not near[b]:
                continue
            ds = (d_i[a], d_i[b], d_o[b], d_o[a])
            if min(ds) < NEAR_M or max(ds) > MAX_RANGE_M:
                continue
            quad = [uv_i[a], uv_i[b], uv_o[b], uv_o[a]]
            xs = [q[0] for q in quad]
            ys = [q[1] for q in quad]
            if max(xs) < -1 or min(xs) > w or max(ys) < -1 or min(ys) > h:
                continue
            draw.polygon([((q[0] + 0.5) * k, (q[1] + 0.5) * k) for q in quad], fill=255)
            drawn += 1
    if not drawn:
        return img
    alpha = np.asarray(mask.resize((w, h), Image.BOX), dtype=np.float32)[..., None] / 255.0
    out = img.astype(np.float32) * (1.0 - alpha) + np.array(COLOUR, dtype=np.float32) * alpha
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class OracleEdgeRenderer:
    """Wraps a Hellas renderer: render(car, cam) = the renderer's image with the oracle edge lines drawn on it. Every
    other attribute (device, look, scan_lidar ...) is the wrapped renderer's."""

    oracle_edges = True

    def __init__(self, renderer, world, width_m: float) -> None:
        if hasattr(renderer, "render_cams"):
            raise SystemExit("ORACLE_EDGES=1: the woods renderer is not supported (Hellas only)")
        self._inner = renderer
        self._geom = EdgeGeometry(world, width_m)

    def render(self, car, cam) -> np.ndarray:
        return overlay(self._inner.render(car, cam), self._geom, car, cam)

    def __getattr__(self, name):
        return getattr(self._inner, name)
