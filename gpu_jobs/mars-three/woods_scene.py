#!/usr/bin/env python3
"""Underwood (woods) world for the headless camera renderer: the viewer's woods_v2 look, ported to mars_scene's
ray-marched torch renderer so the rovers can drive the forest.

Camera images come from woods_three.py by default (WOODS_RENDERER=three): the viewer's own three.js scene in headless
Chrome, identical to the app's rover eye camera at the same pose. This torch port (WOODS_RENDERER=torch) remains the
fallback camera path and always provides the LiDAR geometry.

Select it with RANGE_WORLD=underwood (mars_scene.World then loads mars/underwood.json, baked by
scripts/mars-world/export.ts underwood from worlds.ts / plant.ts / woods-layout.ts; mars_scene.Renderer(...) returns a
WoodsRenderer for that world). Unset RANGE_WORLD keeps Hellas and every Hellas look exactly as before. The physics is
mars_scene's plant port, checked against the TypeScript reference values in underwood.json (--check), exactly as for
Hellas. WOODS_LOOK selects the look: woods_v2 (default; torch port or three.js scene) or woods_v3 (three.js scene only).

What the cameras see (view.ts + woods.ts woods_v2, same layout via the baked woods-layout.ts output):
  - ground: the worlds.ts height field (same grid as Hellas), shaded with woods.ts's GLSL ported line for line: forest
    floor (quilted needle litter at two scales, moss, stony patches), the track atlas (wheel ruts, berms, puddle basins
    flooding further in the physics mud zones, river-stone bed and water at the physics fords), the verge;
  - streams: the woods-layout stream centrelines as bed + water (env reflections) on the ground;
  - conifers: woods-crown.ts crowns as tiered cones whose surface is cut into branch sprays (stochastic alpha), bark
    trunks; fallen logs, stumps and mossy rocks as capsules / frusta / ellipsoids sized from the glb bounding boxes;
    ferns and shrubs as ragged foliage ellipsoids; the physics stones, bushes and logs at their hazard footprints;
  - light: overcast sun + hemisphere + the Niederwihl HDRI as ambient / reflection probe, canopy shadows from a baked
    sun-projected crown density map, ACES (exposure 0.95), FogExp2 0.017 in display space, the woods_sky dome.
Not in the torch port (woods_three has everything): dead branches (<0.35 m, verge only), the finish posts, per-needle detail and the shadow-map penumbrae.
Objects are traced only where their projected bounding sphere covers the pixel, so the cost scales with what is in view.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

import mars_scene as ms

WOODS_DIR = ms.ROOT / "public" / "assets" / "woods"
LOOK = os.environ.get("WOODS_LOOK", "woods_v2")
# camera images: "three" = the viewer's own three.js scene in headless Chrome (woods_three.py, parity with the app eye
# camera by construction); "torch" = this module's ray-marched port. LiDAR always uses the torch port's geometry.
BACKEND = os.environ.get("WOODS_RENDERER", "three")
# woods.ts WOODS_V2 + view.ts, number for number where the port uses them
WOODS = {
    "fog": (0.6441, 0.6416, 0.5795),  # display values (three applies fog after tone mapping + sRGB)
    "fog_density": 0.017,
    "exposure": 0.95,
    "sun": ("#fff0dc", 2.1),
    "hemi": ("#cfd6d2", "#3a3020", 0.55),
    "env_ground": 0.35,  # ground envMapIntensity
    "floor_tile": 3.0,
    "sets": {"mud": 2.25, "stone": 2.0, "bed": 2.9, "moss": 1.3},
    "track": (12.0, 24.0),
}
# woods-crown.ts CROWNS radius (unit-height crown) and the stem / bark colours (view.ts / woods.ts materials)
CROWN_R = (0.34, 0.31)
CROWN_TIERS = 7
CULL = 165.0  # m: FogExp2 0.017 leaves < 0.1 % of an object's colour past this
PAIR_BATCH = 3_000_000


def _smooth(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class WoodsRenderer(ms.Renderer):
    """mars_scene.Renderer for RANGE_WORLD=underwood (woods_v2). Reuses the height grid, ray-march and sampling helpers."""

    def __init__(self, world: "ms.World", cache: Path, device: str | None = None, res: float = 0.25,
                 look: str | None = None) -> None:
        import torch

        self.torch = torch
        self.world = world
        self.look = look or LOOK
        if self.look not in ("woods_v2", "woods_v3"):
            raise ValueError(f"WOODS_LOOK must be woods_v2 or woods_v3, not {self.look!r}")
        if "woods" not in world.data:
            raise ValueError("underwood.json has no woods layout: rerun scripts/mars-world/export.ts underwood")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        spec = world.spec
        sun = np.asarray(spec["sun"], dtype=np.float64)
        self.sun_dir = sun / np.linalg.norm(sun)
        self.sun_color = ms.hex_linear(WOODS["sun"][0]) * WOODS["sun"][1]
        self.horizon = ms.hex_linear(spec["horizon"])
        self.zenith = ms.hex_linear(spec["zenith"])
        self.exposure = WOODS["exposure"]
        self.fog = WOODS["fog_density"]
        self.fog_color = np.asarray(WOODS["fog"])
        self.res = res
        self.reach = world.half + world.shoulder + 8
        self.props = []
        self.woods = world.data["woods"]
        self.fords = self.woods.get("fords", [])
        self.water_time = 0.0  # river ripple clock (s); set it from the sim time to animate, like view.ts sync(time)
        self.backend = BACKEND
        if self.backend not in ("three", "torch"):
            raise ValueError(f"WOODS_RENDERER must be three or torch, not {self.backend!r}")
        if self.look == "woods_v3" and self.backend != "three":
            raise ValueError("WOODS_LOOK=woods_v3 is drawn by the three.js scene only (WOODS_RENDERER=three); the torch port has woods_v2")
        self.three = None  # woods_three.ThreeWoods, started on the first camera image
        n_l = max(1, round(world.length / WOODS["track"][1]))
        self.track_l = world.length / n_l
        self._grid(cache)
        self._grid_woods(cache)
        self._textures()
        self._objects()
        self._canopy()

    # ------------------------------------------------------------------ baked grids
    def _grid_woods(self, cache: Path) -> None:
        """Per-cell along-track phase (cos, sin of 2 pi s / trackL), track lateral axis, mud weight (view.ts corridor
        aMud), stream gap and stream half-width; same lattice as the height grid."""
        torch = self.torch
        w = self.world
        path = cache / f"underwood_woods_{w.digest}_{self.res}.npz"
        if path.exists():
            blob = dict(np.load(path))
        else:
            t0 = time.time()
            xs = self.x0 + np.arange(self.nx) * self.res
            zs = self.z0 + np.arange(self.nz) * self.res
            X, Z = np.meshgrid(xs, zs)
            pts = np.stack([X.ravel(), Z.ravel()], 1)
            idx = ms._nearest(np.stack([w.s["x"], w.s["z"]], 1), pts).reshape(X.shape)
            s = w.s
            along = s["s"][idx] + (X - s["x"][idx]) * s["tx"][idx] + (Z - s["z"][idx]) * s["tz"][idx]
            ph = 2 * math.pi * along / self.track_l
            g = s["ground"][idx]
            mud = np.where(g == 1, 1.0, np.where(g == 2, 0.45, 0.0))
            sp = np.array([p for line in self.woods["streams"] for p in line], np.float64)
            spf = self._stream_flow()
            gap = np.empty(len(pts))
            hw = np.empty(len(pts))
            fl = np.empty((len(pts), 2))
            for a in range(0, len(pts), 32768):  # exact min over every stream point of (distance - half-width)
                p = pts[a:a + 32768]
                g = np.sqrt(((p[:, None, :] - sp[None, :, :2]) ** 2).sum(-1)) - sp[None, :, 2]
                j = g.argmin(1)
                gap[a:a + 32768] = g[np.arange(len(p)), j]
                hw[a:a + 32768] = sp[j, 2]
                fl[a:a + 32768] = spf[j]
            gap, hw = gap.reshape(X.shape), hw.reshape(X.shape)
            blob = {"pc": np.cos(ph), "ps": np.sin(ph), "lx": s["lx"][idx], "lz": s["lz"][idx], "mud": mud,
                    "gap": gap, "hw": hw, "fx": fl[:, 0].reshape(X.shape), "fz": fl[:, 1].reshape(X.shape)}
            blob = {k: v.astype(np.float32) for k, v in blob.items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **blob)
            print(f"[woods] baked track / stream grids in {time.time() - t0:.1f}s -> {path}", flush=True)
        T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(self.device)  # noqa: E731
        self.PC, self.PS, self.LX, self.LZ = T(blob["pc"]), T(blob["ps"]), T(blob["lx"]), T(blob["lz"])
        self.MUD, self.GAP, self.HW = T(blob["mud"]), T(blob["gap"]), T(blob["hw"])
        self.FX, self.FZ = T(blob["fx"]), T(blob["fz"])

    def _stream_flow(self) -> np.ndarray:
        """Unit flow direction at every stream point (flattened like the streams list): the centreline tangent, signed so
        it points from the high end of the stream to the low end (woods-layout fordWaters `flow`), as woods.ts addStreams."""
        out = []
        fords = self.woods.get("fords", [])
        for k, line in enumerate(self.woods["streams"]):
            p = np.asarray(line, np.float64)[:, :2]
            f = fords[k] if k < len(fords) else None
            nb = np.concatenate([p[1:], p[-1:]])
            pb = np.concatenate([p[:1], p[:-1]])
            t = nb - pb
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            if f is not None:
                lat = (p[:, 0] - f["x"]) * f["lx"] + (p[:, 1] - f["z"]) * f["lz"]
                dl = np.concatenate([lat[1:], lat[-1:]]) - np.concatenate([lat[:1], lat[:-1]])
                t *= (np.where(dl < 0, -1.0, 1.0) * f["flow"])[:, None]
            out.append(t)
        return np.concatenate(out)
    def _ground_h(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Rendered ground height (bilinear in the height grid), numpy."""
        gx = np.clip((x - self.x0) / self.res, 0, self.nx - 1.001)
        gz = np.clip((z - self.z0) / self.res, 0, self.nz - 1.001)
        i, j = np.floor(gx).astype(int), np.floor(gz).astype(int)
        fx, fz = gx - i, gz - j
        H = self._Hnp
        return (H[j, i] * (1 - fx) + H[j, i + 1] * fx) * (1 - fz) + (H[j + 1, i] * (1 - fx) + H[j + 1, i + 1] * fx) * fz

    # ------------------------------------------------------------------ textures
    def _textures(self) -> None:
        from PIL import Image

        torch = self.torch

        def load(path: Path, mode: str = "RGB") -> np.ndarray:
            a = np.asarray(Image.open(path).convert(mode), dtype=np.float64) / 255.0
            return a if a.ndim == 3 else a[..., None]

        g = WOODS_DIR / "ground"
        srgb = lambda p: self._pyramid(ms.srgb_to_linear(load(p)))  # noqa: E731
        raw = lambda p, m="RGB": self._pyramid(load(p, m))  # noqa: E731
        self.tx = {
            "floor": srgb(g / "floor_diff.jpg"), "floor_n": raw(g / "floor_nor.jpg"), "floor_r": raw(g / "floor_rough.jpg", "L"),
            "moss": srgb(g / "moss_diff.jpg"), "moss_n": raw(g / "moss_nor.jpg"),
            "stone": srgb(g / "stone_diff.jpg"), "stone_n": raw(g / "stone_nor.jpg"), "stone_r": raw(g / "stone_rough.jpg", "L"),
            "mud": srgb(g / "mud_diff.jpg"), "mud_n": raw(g / "mud_nor.jpg"), "mud_r": raw(g / "mud_rough.jpg", "L"),
            "bed": srgb(g / "bed_diff.jpg"), "bed_n": raw(g / "bed_nor.jpg"),
            "bark": srgb(ms.GROUND_DIR / "bark_diff.jpg"),
        }
        # track atlas: clamp in u, repeat in v; non-colour data (woods.ts loads them with colour = false)
        self.track = {k: torch.from_numpy(load(g / f"track_{k}.jpg").astype(np.float32)).to(self.device) for k in ("mask", "tint", "nor")}
        sky = load(WOODS_DIR / "sky" / "woods_sky.jpg")
        self.sky_img = torch.from_numpy(sky.astype(np.float32)).to(self.device)
        env = ms.srgb_to_linear(load(WOODS_DIR / "sky" / "woods_env.jpg"))
        # reflection probe: equirect mip chain (roughness -> level), irradiance: upper / lower hemisphere means
        self.env = self._pyramid_rect(env)
        h = env.shape[0]
        wgt = np.cos((np.arange(h) + 0.5) / h * math.pi - math.pi / 2)[:, None, None]
        self.env_up = torch.tensor((env[: h // 2] * wgt[: h // 2]).sum((0, 1)) / (wgt[: h // 2].sum() * env.shape[1]), device=self.device, dtype=torch.float32)
        self.env_dn = torch.tensor((env[h // 2:] * wgt[h // 2:]).sum((0, 1)) / (wgt[h // 2:].sum() * env.shape[1]), device=self.device, dtype=torch.float32)
        # fir spray colour (woods-crown.ts cards): mean opaque texel of the branch atlas, linear
        d = ms.srgb_to_linear(load(WOODS_DIR / "trees" / "fir_branch_diff.jpg"))
        a = load(WOODS_DIR / "trees" / "fir_branch_alpha.jpg", "L")[..., 0]
        self.fir_col = torch.tensor(d[a > 0.42].mean(0), device=self.device, dtype=torch.float32)
        L = lambda hx: torch.tensor(ms.hex_linear(hx), device=self.device, dtype=torch.float32)  # noqa: E731
        self.col = {"bed": L("#5e564a"), "water": L("#5a5440"), "bark": L("#b8b0a4"), "stone": torch.tensor([0.42, 0.36, 0.3], device=self.device), "stone_mat": L("#6a5a4e"),
                    "hemi_sky": L(WOODS["hemi"][0]), "hemi_gnd": L(WOODS["hemi"][1])}

    def _pyramid_rect(self, lin: np.ndarray) -> list:
        levels = [lin.astype(np.float32)]
        while min(levels[-1].shape[:2]) > 4:
            a = levels[-1]
            levels.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
        return [self.torch.from_numpy(np.ascontiguousarray(t)).to(self.device) for t in levels]

    def _t(self, key: str, u, v, footprint, tile: float):
        pyr = self.tx[key]
        lv = self.torch.log2((footprint * pyr[0].shape[0] / tile).clamp(min=1.0))
        return self._tex(u / tile, v / tile, lv, pyr)

    def _atlas(self, t, u, v):
        """track atlas lookup: u clamped, v repeating, bilinear, flipY (v = 0 bottom row)."""
        h, w = t.shape[0], t.shape[1]
        px = u.clamp(0, 1) * w - 0.5
        py = (1 - (v - v.floor())) * h - 0.5
        i, j = px.floor().long(), py.floor().long()
        fx, fy = (px - i)[:, None], (py - j)[:, None]
        i0, i1 = i.clamp(0, w - 1), (i + 1).clamp(0, w - 1)
        j0, j1 = j % h, (j + 1) % h
        return (t[j0, i0] * (1 - fx) + t[j0, i1] * fx) * (1 - fy) + (t[j1, i0] * (1 - fx) + t[j1, i1] * fx) * fy

    def _env(self, dirs, rough):
        """Reflection probe radiance along dirs, blurred by roughness (mip level ~ rough * levels)."""
        torch = self.torch
        el = torch.asin(dirs[:, 1].clamp(-1, 1))
        u = (torch.atan2(dirs[:, 2], dirs[:, 0]) / (2 * math.pi)) + 0.5
        v = 0.5 + el / math.pi
        nl = len(self.env)
        lv = (rough.clamp(0, 1) ** 0.5 * (nl - 1)).clamp(0, nl - 1.001)
        l0 = lv.floor().long()
        f = (lv - l0)[:, None]
        out = torch.zeros(dirs.shape[0], 3, device=self.device)
        for L in range(nl - 1):
            m = l0 == L
            if m.any():
                a = self._equirect(self.env[L], u[m], v[m])
                b = self._equirect(self.env[L + 1], u[m], v[m])
                out[m] = a * (1 - f[m]) + b * f[m]
        return out

    # ------------------------------------------------------------------ noise (woods.ts GLSL wHash / wNoise)
    def _vn(self, x, y):
        torch = self.torch
        x = x.double()
        y = y.double()
        ix, iy = x.floor(), y.floor()
        fx, fy = x - ix, y - iy
        ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

        def h(a, b):
            s = torch.sin(a * 127.1 + b * 311.7) * 43758.5453
            return s - s.floor()

        a, b, c, d = h(ix, iy), h(ix + 1, iy), h(ix, iy + 1), h(ix + 1, iy + 1)
        return (a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy).float()

    # ------------------------------------------------------------------ ground shading (woods.ts GLSL port)
    @staticmethod
    def _unpack(t):
        return t * 2 - 1

    def _nmix(self, a, b, w):
        n = a * (1 - w) + b * w
        return n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def _floor(self, x, z, fp):
        torch = self.torch
        ft = WOODS["floor_tile"]
        n1 = self._vn(x * 0.06, z * 0.06)
        n2 = self._vn(x * 0.23 + 3.1, z * 0.23 + 3.1)
        rx, rz = 0.8 * x + 0.6 * z, -0.6 * x + 0.8 * z
        t2 = ft * 2.37
        fa = self._t("floor", x, z, fp, ft)
        fb = self._t("floor", rx + 0.31 * t2, rz + 0.31 * t2, fp, t2)
        ab = (_smooth(0.3, 0.7, self._vn(x * 0.11 + 9.0, z * 0.11 + 9.0)) * 0.6)[:, None]
        col = fa * (1 - ab) + fb * ab
        na = self._unpack(self._t("floor_n", x, z, fp, ft))
        nb = self._unpack(self._t("floor_n", rx + 0.31 * t2, rz + 0.31 * t2, fp, t2))
        nrm = self._nmix(na, nb, ab)
        rough = self._t("floor_r", x, z, fp, ft)[:, 0] * 0.7 + 0.92 * 0.3
        mw = (_smooth(0.38, 0.62, n1 * 0.7 + n2 * 0.3) * 0.85)[:, None]
        mt = WOODS["sets"]["moss"]
        moss = self._t("moss", x, z, fp, mt) * torch.tensor([0.85, 1.0, 0.8], device=self.device)
        col = col * (1 - mw) + moss * mw
        nrm = self._nmix(nrm, self._unpack(self._t("moss_n", x, z, fp, mt)), mw)
        sw = self._stone_mask(x, z)[:, None]
        st = WOODS["sets"]["stone"]
        stone = self._t("stone", x, z, fp, st) * torch.tensor([0.9, 0.92, 0.9], device=self.device)
        col = col * (1 - sw) + stone * sw
        nrm = self._nmix(nrm, self._unpack(self._t("stone_n", x, z, fp, st)), sw)
        rough = rough * (1 - sw[:, 0]) + self._t("stone_r", x, z, fp, st)[:, 0] * sw[:, 0]
        col = col * (0.82 + 0.3 * n2)[:, None]
        lum = (col * torch.tensor([0.3, 0.55, 0.15], device=self.device)).sum(1, keepdim=True)
        col = (lum * 0.15 + col * 0.85) * torch.tensor([0.44, 0.45, 0.38], device=self.device)
        return col, nrm, rough

    def _stone_mask(self, x, z):
        n = self._vn(x * 0.045 + 17.0, z * 0.045 - 5.0) * 0.75 + self._vn(x * 0.19, z * 0.19) * 0.25
        return ((n - 0.66) / 0.08).clamp(0, 1)

    def _track(self, x, z, lat, fp):
        """woods.ts corridor fragment: returns colour, tangent-space normal, roughness (before the verge)."""
        torch = self.torch
        dev = self.device
        tw, _ = WOODS["track"]
        half = self.world.half
        pc, ps = self._bilinear(self.PC, x, z), self._bilinear(self.PS, x, z)
        along = torch.atan2(ps, pc) / (2 * math.pi)  # = s / trackL (mod 1)
        tu = (lat / tw + 0.5).clamp(0.002, 0.998)
        mk = self._atlas(self.track["mask"], tu, along)
        tint = self._atlas(self.track["tint"], tu, along) * 2.0
        tn = self._unpack(self._atlas(self.track["nor"], tu, along))
        lx, lz = self._bilinear(self.LX, x, z), self._bilinear(self.LZ, x, z)
        tn = torch.stack([tn[:, 0] * lx + tn[:, 1] * (-lz), tn[:, 0] * lz + tn[:, 1] * lx, tn[:, 2]], 1)
        tn = tn / tn.norm(dim=1, keepdim=True).clamp(min=1e-6)
        vmud = self._bilinear(self.MUD, x, z)
        mud_w = _smooth(0.35, 1.0, vmud + (self._vn(x * 0.35, z * 0.35) - 0.5) * 0.5)
        ford_w = 1 - _smooth(0.0, 0.14, (vmud - 0.45).abs())
        n3 = self._vn(x * 0.13 + 5.0, z * 0.13 + 5.0)
        S = WOODS["sets"]
        mud_c = self._t("mud", x, z, fp, S["mud"])
        mud_n = self._unpack(self._t("mud_n", x, z, fp, S["mud"]))
        mud_r = self._t("mud_r", x, z, fp, S["mud"])[:, 0]
        st_c = self._t("stone", x, z, fp, S["stone"])
        st_n = self._unpack(self._t("stone_n", x, z, fp, S["stone"]))
        dry = (_smooth(0.35, 0.65, self._vn(x * 0.09 + 2.0, z * 0.09 + 2.0)) * 0.55 + 0.2)[:, None]
        dry_c = st_c * torch.tensor([0.95, 0.9, 0.85], device=dev) * (1 - dry) + mud_c * 1.25 * dry
        dry_n = self._nmix(st_n, mud_n, dry)
        bed_c = self._t("bed", x, z, fp, S["bed"]) * 0.7
        bed_n = self._unpack(self._t("bed_n", x, z, fp, S["bed"]))
        mw = mud_w[:, None]
        col = dry_c * (1 - mw) + mud_c * 0.85 * mw
        dn = self._nmix(dry_n, mud_n, mw)
        rgh = (0.9 * 0.5 + mud_r * 0.5) * (1 - mud_w) + mud_r * 0.8 * mud_w
        col = col * tint
        rut = mk[:, 1]
        col = col * (1 - 0.28 * rut * (0.35 + 0.65 * mud_w))[:, None]
        thr = 0.78 * (1 - mud_w) + 0.42 * mud_w + (n3 - 0.5) * 0.25
        water = _smooth(thr, thr + 0.07, mk[:, 0])
        wet = torch.maximum(rut * (0.25 + 0.5 * mud_w), _smooth(thr - 0.2, thr, mk[:, 0]) * 0.6)
        fw = (ford_w * 0.75)[:, None]
        col = col * (1 - fw) + bed_c * fw
        dn = self._nmix(dn, bed_n, fw)
        wet = torch.maximum(wet, ford_w)
        water = torch.maximum(water, ford_w * _smooth(half + 0.4, half - 1.2, lat.abs()) * 0.85)
        col = col * (1 - 0.38 * wet)[:, None]
        rgh = rgh * (1 - wet) + 0.35 * wet
        col = col * (1 - water * 0.8)[:, None] + torch.tensor([0.11, 0.095, 0.07], device=dev) * (water * 0.8)[:, None]
        rgh = rgh * (1 - water) + 0.05 * water
        bl = torch.stack([tn[:, 0] + dn[:, 0], tn[:, 1] + dn[:, 1], tn[:, 2] * dn[:, 2]], 1)
        bl = bl / bl.norm(dim=1, keepdim=True).clamp(min=1e-6)
        up = torch.zeros_like(bl)
        up[:, 2] = 1
        dn = self._nmix(bl, up, (water * 0.9)[:, None])
        verge = torch.maximum(mk[:, 2], _smooth(half + 0.2, half + 1.4, lat.abs()))
        verge = torch.maximum(verge * (1 - ford_w * 0.6), (lat.abs() >= tw * 0.5 - 0.05).float())
        return col, dn, rgh, verge

    def _ground(self, x, z, lat, fp, geo_n):
        """Albedo, world normal and roughness of the ground at hit points (terrain = floor; corridor = track + verge)."""
        torch = self.torch
        col, tn, rough = self._floor(x, z, fp)
        corr = lat.abs() < self.reach
        if corr.any():
            c = corr
            tcol, ttn, trgh, verge = self._track(x[c], z[c], lat[c], fp[c])
            v = verge[:, None]
            col, tn, rough = col.clone(), tn.clone(), rough.clone()
            col[c] = tcol * (1 - v) + col[c] * v
            tn[c] = self._nmix(ttn, tn[c], v)
            rough[c] = trgh * (1 - verge) + rough[c] * verge
        # tangent space (u = +x, v = +z, the corridor / terrain uv = world xz / tile) -> world, as _ground_nasa
        ex = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        ez = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        T = ex[None] - geo_n[:, 0:1] * geo_n
        B = ez[None] - geo_n[:, 2:3] * geo_n
        k = torch.maximum((T * T).sum(1, keepdim=True), (B * B).sum(1, keepdim=True)).rsqrt()
        n = (T * k) * tn[:, 0:1] + (B * k) * tn[:, 1:2] + geo_n * tn[:, 2:3]
        n = n / n.norm(dim=1, keepdim=True)
        return col, n, rough

    # ------------------------------------------------------------------ objects
    def _objects(self) -> None:
        """Flatten the woods layout into primitive tables (numpy, then torch): crowns, vertical frusta (trunks,
        stumps), horizontal cylinders (logs), ellipsoids (rocks, stones, plants)."""
        torch = self.torch
        w = self.world
        wd = self.woods
        self._Hnp = self.H.cpu().numpy().astype(np.float64)
        gy = lambda x, z: float(self._ground_h(np.array([x]), np.array([z]))[0])  # noqa: E731
        crowns, frusta, logs, ells = [], [], [], []
        srgb = lambda c: ms.srgb_to_linear(np.asarray(c))  # noqa: E731
        for t in wd["trees"]:
            y = gy(t["x"], t["z"])
            tint = srgb(t["tint"])
            crowns.append([t["x"], t["z"], y + t["crownY"], t["crownH"], CROWN_R[t["variant"]] * t["crownH"], t["ry"], *tint, t["variant"]])
            if "trunk" in t and t["trunk"]:
                tr = t["trunk"]
                frusta.append([t["x"], t["z"], y - 0.2, tr["h"], tr["r"] * 1.15, tr["r"] * 0.85, 0])
        parts = wd["modelParts"]

        def size(name, i):
            p = parts[name][i]
            return [p["max"][k] - p["min"][k] for k in range(3)]

        for key, plist in wd["models"].items():
            name = "dead_tree_trunk" if key == "dead_tree_trunk_phys" else key
            for part, places in enumerate(plist or []):
                if not places or name == "dry_branches_medium_01":
                    continue
                sx, sy, sz = size(name, part)
                for q in places:
                    y = q["yOff"] if q.get("exact") else gy(q["x"], q["z"]) + q["yOff"]
                    s = q["s"]
                    wide, flat, deep = q.get("wide", 1) * s, q.get("flat", 1) * s, q.get("deep", 1) * s
                    if name.startswith("dead_tree_trunk"):
                        # long axis = local x; three rotation.y = ry maps it to (cos ry, 0, -sin ry)
                        r = min(sy * flat, sz * deep) * (0.5 if name == "dead_tree_trunk" else 0.36)
                        hl = sx * wide * 0.5 * 0.94
                        logs.append([q["x"], y + r, q["z"], math.cos(q["ry"]), -math.sin(q["ry"]), hl, r])
                    elif name == "tree_stump_01":
                        r = 0.5 * min(sx, sz) * s * 0.8
                        frusta.append([q["x"], q["z"], y, sy * s * 0.9, r * 1.08, r * 0.92, 1])
                    else:  # mossy rocks
                        ells.append([q["x"], y + sy * flat * 0.42, q["z"], sx * s * 0.45, sy * flat * 0.45, sz * s * 0.45, 1, 1.0, 1.0, 1.0])
        # undergrowth: view.ts baked() normalises each model to max dimension 1 (instance scale = metres); aspect
        # (w, h, d) of shrub_03 (bush), fern_02, shrub_02 from their glTF bounds
        asp = {"bush": (0.5, 1.0, 0.37), "fern": (0.9, 0.47, 1.0), "shrub": (0.9, 1.0, 0.75)}
        pl = wd["plants"]
        for kind, key, tint in (("bush", "phys", None), ("fern", "ferns", None), ("bush", "shrubs", ms.hex_linear("#d8e0c8")), ("shrub", "extra", None)):
            ax, ay, az = asp[kind]
            for q in pl[key]:
                y = q["yOff"] if q.get("exact") else gy(q["x"], q["z"]) + q["yOff"]
                s = q["s"]
                tt = np.asarray(q["tint"]) if q.get("tint") else (tint if tint is not None else np.ones(3))
                mat = {"fern": 3, "bush": 2, "shrub": 2}[kind]
                ells.append([q["x"], y + 0.5 * ay * s * 0.9, q["z"], 0.5 * ax * s, 0.5 * ay * s * 0.9, 0.5 * az * s, mat, *tt])
        # wet stones along the streams (woods-layout layoutPebbles): icosahedron r 0.5, bottom flattened at -0.2
        for q in wd.get("pebbles", []):
            s, fl, wi = q["s"], q.get("flat", 1.0), q.get("wide", 1.0)
            y = gy(q["x"], q["z"]) + q["yOff"]
            tt = np.asarray(q.get("tint", [1.0, 1.0, 1.0]))
            ells.append([q["x"], y + 0.15 * s * fl, q["z"], 0.5 * s * wi, 0.35 * s * fl, 0.5 * s, 4, *tt])
        # physics stones (view.ts addHazards, woods colour) and bushes are above; physics logs come with the models
        for h in w.hazards:
            if h["kind"] == "stone":
                r = h["radius"]
                ells.append([h["x"], gy(h["x"], h["z"]) + 0.35 * r, h["z"], r, 0.7 * r, r, 0, 1.0, 1.0, 1.0])
        F = lambda a, n: torch.tensor(np.asarray(a, np.float64).reshape(-1, n), device=self.device, dtype=torch.float32)  # noqa: E731
        self.crowns, self.frusta, self.logs, self.ells = F(crowns, 10), F(frusta, 7), F(logs, 7), F(ells, 10)
        # bounding spheres (x, y, z, r) per table
        c = self.crowns
        self.bs = {
            "crown": torch.stack([c[:, 0], c[:, 2] + c[:, 3] * 0.5, c[:, 1], torch.sqrt((c[:, 3] * 0.55) ** 2 + c[:, 4] ** 2)], 1),
            "frustum": torch.stack([self.frusta[:, 0], self.frusta[:, 2] + self.frusta[:, 3] * 0.5, self.frusta[:, 1], torch.sqrt((self.frusta[:, 3] * 0.5) ** 2 + self.frusta[:, 4] ** 2)], 1),
            "log": torch.stack([self.logs[:, 0], self.logs[:, 1], self.logs[:, 2], self.logs[:, 5] + self.logs[:, 6]], 1),
            "ell": torch.stack([self.ells[:, 0], self.ells[:, 1], self.ells[:, 2], self.ells[:, 3:6].max(1).values], 1),
        }
        print(f"[woods] {len(crowns)} crowns, {len(frusta)} trunks / stumps, {len(logs)} logs, {len(ells)} rocks / plants", flush=True)

    def _canopy(self) -> None:
        """Sun shadow of the canopy on the ground: each crown's disc, shifted along the sun direction by its height,
        splatted into a 1 m grid as optical depth; transmittance = exp(-depth). Also darkens low objects."""
        torch = self.torch
        res = 1.0
        nx = int((self.nx - 1) * self.res / res) + 1
        nz = int((self.nz - 1) * self.res / res) + 1
        dep = np.zeros((nz, nx))
        sd = self.sun_dir
        c = self.crowns.cpu().numpy().astype(np.float64)
        yy, xx = np.mgrid[-12:13, -12:13]
        for x, z, y0, h, R, *_ in c:
            gy = self._ground_h(np.array([x]), np.array([z]))[0]
            for f, rr in ((0.25, 0.8), (0.55, 0.55), (0.85, 0.25)):
                hy = y0 + h * f - gy
                cx = (x + sd[0] / sd[1] * hy - self.x0) / res
                cz = (z + sd[2] / sd[1] * hy - self.z0) / res
                r = R * rr / res + 0.5
                i0, j0 = int(round(cx)), int(round(cz))
                m = (xx ** 2 + yy ** 2) <= r * r
                ii, jj = i0 + xx[m], j0 + yy[m]
                ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < nz)
                dep[jj[ok], ii[ok]] += 0.55
        from PIL import Image, ImageFilter

        img = Image.fromarray((np.clip(dep, 0, 6) / 6 * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
        dep = np.asarray(img, np.float64) / 255 * 6
        self.shadow_res = res
        self.SH = torch.from_numpy(np.exp(-dep).astype(np.float32)).to(self.device)

    def _shadow(self, x, z, y):
        torch = self.torch
        gx = ((x - self.x0) / self.shadow_res).clamp(0, self.SH.shape[1] - 1.001)
        gz = ((z - self.z0) / self.shadow_res).clamp(0, self.SH.shape[0] - 1.001)
        i, j = gx.floor().long(), gz.floor().long()
        fx, fz = gx - i, gz - j
        S = self.SH
        v = (S[j, i] * (1 - fx) + S[j, i + 1] * fx) * (1 - fz) + (S[j + 1, i] * (1 - fx) + S[j + 1, i + 1] * fx) * fz
        return v

    # ------------------------------------------------------------------ ray / primitive tests (pairs: ray i, object j)
    def _hit_crowns(self, o, d, ri, oj):
        """Tiered fir crown: CROWN_TIERS nested cones (apex up), each cut into branch sprays by a stochastic mask."""
        torch = self.torch
        c = self.crowns[oj]
        dd = d[ri]
        cx, cz, y0, H, R, ry = c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4], c[:, 5]
        ox, oy, oz = o[0] - cx, o[1] - y0, o[2] - cz
        best = torch.full_like(cx, float("inf"))
        bv = torch.zeros_like(cx)
        btier = torch.zeros_like(cx)
        for k in range(CROWN_TIERS):
            hb = 0.03 + k * 0.125
            ht = min(1.0, hb + 0.27)
            rb = R * (1 - hb) ** 0.92 * min(1.0, 0.55 + hb * 6)  # woods-crown.ts env()
            yb = (hb - 0.035 * (1 - hb)) * H
            yt = ht * H
            kk = rb / (yt - yb)  # radius per metre below the apex
            # (ox + t dx)^2 + (oz + t dz)^2 = kk^2 (yt - oy - t dy)^2
            a_y = yt - oy
            A = dd[:, 0] ** 2 + dd[:, 2] ** 2 - kk * kk * dd[:, 1] ** 2
            B = 2 * (ox * dd[:, 0] + oz * dd[:, 2] + kk * kk * a_y * dd[:, 1])
            C = ox * ox + oz * oz - kk * kk * a_y * a_y
            disc = B * B - 4 * A * C
            ok = disc > 0
            sq = disc.clamp(min=0).sqrt()
            A_s = torch.where(A.abs() < 1e-8, torch.full_like(A, 1e-8), A)
            for sgn in (-1.0, 1.0):
                t = (-B + sgn * sq) / (2 * A_s)
                py = oy + t * dd[:, 1]
                px, pz = ox + t * dd[:, 0], oz + t * dd[:, 2]
                v = (yt - py) / (yt - yb)  # 0 at the tier apex, 1 at the rim
                valid = ok & (t > 0.05) & (v >= 0) & (v <= 1.0) & (t < best)
                if not valid.any():
                    continue
                phi = torch.atan2(pz, px) + ry
                nb = 7.0
                f = (phi * nb / (2 * math.pi) + 0.37 * k + ry * 3.1) % 1.0
                b = (f - 0.5).abs() * 2  # 0 = branch centre line
                n1 = self._vn(phi * 9.0 + k * 3.7, py / H.clamp(min=1) * 12.0 + ry)
                n2 = self._vn(phi * 23.0 + ry * 5, v * 6.0 + k)
                keep = (b < 0.5 + 0.45 * v) & (n1 > 0.3 - 0.15 * v) & (v < 1.0 - 0.16 * n2) & (n2 > 0.18)
                valid = valid & keep
                best = torch.where(valid, t, best)
                bv = torch.where(valid, v, bv)
                btier = torch.where(valid, torch.full_like(bv, hb), btier)
        hit = torch.isfinite(best)
        p = o[None] + best[:, None].clamp(max=1e6) * dd
        rad = torch.stack([p[:, 0] - cx, torch.zeros_like(cx), p[:, 2] - cz], 1)
        rad = rad / rad.norm(dim=1, keepdim=True).clamp(min=1e-6)
        n = rad * 0.85 + torch.tensor([0.0, 0.55, 0.0], device=self.device)
        n = n / n.norm(dim=1, keepdim=True)
        shade = (0.62 + 0.38 * btier) * (0.4 + 0.75 * bv.clamp(0, 1) ** 0.75)
        clump = 0.8 + 0.4 * self._vn(p[:, 0] * 1.7, p[:, 2] * 1.7 + p[:, 1])
        alb = self.fir_col[None] * c[:, 6:9] * (shade * clump)[:, None]
        return best, n, alb, hit

    def _hit_frusta(self, o, d, ri, oj):
        """Vertical cone frustum (trunk: bark, cylindrical uv like woods.ts; stump: bark), open sides + top cap."""
        torch = self.torch
        c = self.frusta[oj]
        dd = d[ri]
        cx, cz, y0, h, r0, r1 = c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4], c[:, 5]
        ox, oy, oz = o[0] - cx, o[1] - y0, o[2] - cz
        kk = (r0 - r1) / h  # radius = r0 - kk * y
        ry = r0 - kk * oy  # radius at the ray origin height
        A = dd[:, 0] ** 2 + dd[:, 2] ** 2 - kk * kk * dd[:, 1] ** 2
        B = 2 * (ox * dd[:, 0] + oz * dd[:, 2] + kk * ry * dd[:, 1])
        C = ox * ox + oz * oz - ry * ry
        disc = B * B - 4 * A * C
        sq = disc.clamp(min=0).sqrt()
        A_s = torch.where(A.abs() < 1e-8, torch.full_like(A, 1e-8), A)
        best = torch.full_like(cx, float("inf"))
        for sgn in (-1.0, 1.0):
            t = (-B + sgn * sq) / (2 * A_s)
            py = oy + t * dd[:, 1]
            ok = (disc > 0) & (t > 0.05) & (py >= 0) & (py <= h) & (t < best)
            best = torch.where(ok, t, best)
        # top cap (stumps)
        tc = (h - oy) / torch.where(dd[:, 1].abs() < 1e-6, torch.full_like(oy, -1e-6), dd[:, 1])
        qx, qz = ox + tc * dd[:, 0], oz + tc * dd[:, 2]
        cap = (c[:, 6] > 0.5) & (tc > 0.05) & (qx * qx + qz * qz <= r1 * r1) & (tc < best)
        best = torch.where(cap, tc, best)
        hit = torch.isfinite(best)
        t = best.clamp(max=1e6)
        p = o[None] + t[:, None] * dd
        rad = torch.stack([p[:, 0] - cx, kk * (r0 - kk * (p[:, 1] - y0)), p[:, 2] - cz], 1)
        n = rad / rad.norm(dim=1, keepdim=True).clamp(min=1e-6)
        n = torch.where(cap[:, None], torch.tensor([0.0, 1.0, 0.0], device=self.device).expand_as(n), n)
        u = (torch.atan2(p[:, 2] - cz, p[:, 0] - cx) / (2 * math.pi)) * 2
        v = (p[:, 1] - y0) / h * 6 * (h / 12).clamp(min=0.15)
        fp = (t / 400).clamp(min=1e-3)
        bark = self._tex(u, v, torch.log2((fp * 1024 * 4).clamp(min=1.0)), self.tx["bark"]) * self.col["bark"]
        stump_top = torch.tensor([0.32, 0.24, 0.16], device=self.device)
        alb = torch.where(cap[:, None], stump_top.expand_as(bark), bark)
        return best, n, alb, hit

    def _hit_logs(self, o, d, ri, oj):
        torch = self.torch
        c = self.logs[oj]
        dd = d[ri]
        cx, cy, cz, ax, az, hl, r = c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4], c[:, 5], c[:, 6]
        rel = torch.stack([o[0] - cx, o[1] - cy, o[2] - cz], 1)
        # local frame: a = log axis (ax, 0, az), y = up, b = a x y
        da = dd[:, 0] * ax + dd[:, 2] * az
        db = dd[:, 0] * (-az) + dd[:, 2] * ax
        ra = rel[:, 0] * ax + rel[:, 2] * az
        rb = rel[:, 0] * (-az) + rel[:, 2] * ax
        A = dd[:, 1] ** 2 + db * db
        B = 2 * (rel[:, 1] * dd[:, 1] + rb * db)
        C = rel[:, 1] ** 2 + rb * rb - r * r
        disc = B * B - 4 * A * C
        t = (-B - disc.clamp(min=0).sqrt()) / (2 * A.clamp(min=1e-8))
        along = ra + t * da
        ok = (disc > 0) & (t > 0.05) & (along.abs() <= hl)
        best = torch.where(ok, t, torch.full_like(t, float("inf")))
        hit = torch.isfinite(best)
        tt = best.clamp(max=1e6)
        p = rel + tt[:, None] * dd
        pa = p[:, 0] * ax + p[:, 2] * az
        n = p - torch.stack([pa * ax, torch.zeros_like(pa), pa * az], 1)
        n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
        ang = torch.atan2(n[:, 1], n[:, 0] * (-az) + n[:, 2] * ax)
        fp = (tt / 400).clamp(min=1e-3)
        bark = self._tex(ang / (2 * math.pi) * 1.5, pa / 1.6, torch.log2((fp * 1024 * 3).clamp(min=1.0)), self.tx["bark"])
        moss = torch.tensor([0.06, 0.075, 0.03], device=self.device)
        mw = (n[:, 1].clamp(0, 1) ** 2 * 0.6)[:, None]
        alb = bark * self.col["bark"] * 0.85 * (1 - mw) + moss * mw
        return best, n, alb, hit

    def _hit_ells(self, o, d, ri, oj):
        torch = self.torch
        c = self.ells[oj]
        dd = d[ri]
        cen, rad = c[:, 0:3], c[:, 3:6]
        oo = (o[None] - cen) / rad
        dl = dd / rad
        A = (dl * dl).sum(1)
        B = 2 * (dl * oo).sum(1)
        C = (oo * oo).sum(1) - 1
        disc = B * B - 4 * A * C
        sq = disc.clamp(min=0).sqrt()
        mat = c[:, 6]
        foliage = (mat >= 2) & (mat <= 3)
        best = torch.full_like(A, float("inf"))
        for sgn in (-1.0, 1.0):
            t = (-B + sgn * sq) / (2 * A)
            ok = (disc > 0) & (t > 0.05) & (t < best)
            p = o[None] + t[:, None] * dd
            # ragged foliage: cut the shell with noise (sprays / fronds), the inner shell shows through the gaps
            n = 0.65 * self._vn(p[:, 0] * 5.1 + p[:, 1] * 3.3, p[:, 2] * 5.1 - p[:, 1] * 2.7) \
                + 0.35 * self._vn(p[:, 0] * 13.7 - p[:, 1] * 6.1, p[:, 2] * 13.7 + p[:, 1] * 5.3)
            keep = ~foliage | (n > 0.5) | (sgn > 0)
            ok = ok & keep
            best = torch.where(ok, t, best)
        hit = torch.isfinite(best)
        tt = best.clamp(max=1e6)
        p = o[None] + tt[:, None] * dd
        g = (p - cen) / (rad * rad)
        nrm = g / g.norm(dim=1, keepdim=True).clamp(min=1e-6)
        noise = self._vn(p[:, 0] * 3.0, p[:, 2] * 3.0 + p[:, 1] * 2.0)
        dev = self.device
        rock = torch.tensor([0.16, 0.15, 0.13], device=dev) * (0.75 + 0.5 * noise)[:, None]
        moss = torch.tensor([0.07, 0.09, 0.035], device=dev) * (0.8 + 0.4 * noise)[:, None]
        mw = _smooth(0.25, 0.75, nrm[:, 1] + (noise - 0.5) * 0.6)[:, None]
        alb = rock * (1 - mw) + moss * mw
        # view.ts addHazards: instance colour (0.42, 0.36, 0.3) x material 0x6a5a4e
        stone = self.col["stone"] * self.col["stone_mat"] * (0.8 + 0.4 * noise)[:, None]
        # self-shadowed sprays: dark at the base, lighter at the tips (the viewer's leaf cards read about this dark)
        ao = (0.35 + 0.65 * _smooth(-0.9, 0.9, (p[:, 1] - cen[:, 1]) / rad[:, 1]))[:, None]
        leaf = torch.tensor([0.03, 0.048, 0.017], device=dev) * (0.5 + 0.9 * noise)[:, None] * c[:, 7:10] * ao
        fern = torch.tensor([0.04, 0.066, 0.02], device=dev) * (0.5 + 0.9 * noise)[:, None] * c[:, 7:10] * ao
        alb = torch.where((mat == 0)[:, None], stone, alb)
        alb = torch.where((mat == 2)[:, None], leaf, alb)
        alb = torch.where((mat == 3)[:, None], fern, alb)
        # wet stream stones (woods.ts addStreams pebbles: 0x6d675d x bed_diff, roughness 0.38)
        peb = torch.tensor([0.065, 0.06, 0.052], device=dev) * (0.7 + 0.6 * noise)[:, None] * c[:, 7:10]
        alb = torch.where((mat == 4)[:, None], peb, alb)
        inner = (tt > 0) & foliage
        # back shell of foliage = inside of the bush: darker
        alb = torch.where(inner[:, None] & ((p - cen) * dd).sum(1, keepdim=True).gt(0), alb * 0.4, alb)
        return best, nrm, alb, hit

    def _objects_trace(self, o, d, pairs_fn, t_limit):
        """Closest object hit per ray. pairs_fn(table) -> (ray idx, object idx) candidate pairs. Returns t, normal,
        albedo, is-foliage."""
        torch = self.torch
        n = d.shape[0]
        best = torch.full((n,), float("inf"), device=self.device)
        nrm = torch.zeros(n, 3, device=self.device)
        alb = torch.zeros(n, 3, device=self.device)
        fol = torch.zeros(n, dtype=torch.bool, device=self.device)
        for name, fn in (("crown", self._hit_crowns), ("frustum", self._hit_frusta), ("log", self._hit_logs), ("ell", self._hit_ells)):
            for ri, oj in pairs_fn(name):
                if ri.numel() == 0:
                    continue
                # objects entirely behind the terrain hit are skipped
                t, nn, aa, hit = fn(o, d, ri, oj)
                lim = torch.minimum(best[ri], t_limit[ri])
                hit = hit & (t < lim)
                if not hit.any():
                    continue
                ri, t, nn, aa, oj = ri[hit], t[hit], nn[hit], aa[hit], oj[hit]
                nb = best.clone()
                nb.scatter_reduce_(0, ri, t, reduce="amin")
                win = t <= nb[ri]
                best = nb
                nrm[ri[win]] = nn[win]
                alb[ri[win]] = aa[win]
                if name == "ell":  # plants (materials 2, 3) are foliage; rocks, stones and pebbles are not
                    m = self.ells[oj[win], 6]
                    fol[ri[win]] = (m >= 2) & (m <= 3)
                else:
                    fol[ri[win]] = name == "crown"
        return best, nrm, alb, fol

    def _screen_pairs(self, car: "ms.Car", cam: "ms.Cam", t_hit):
        """pairs_fn for camera rays: every pixel inside each object's projected bounding sphere."""
        torch = self.torch
        origin, cf, cl, up3 = ms.cam_frame(car, cam)
        T = lambda a: torch.tensor(np.asarray(a), device=self.device, dtype=torch.float32)  # noqa: E731
        O, F, Lf, U = T(origin), T(cf), T(cl), T(up3)
        W, Hh = cam.width, cam.height
        def gen(name):
            bs = self.bs[name]
            rel = bs[:, :3] - O
            zc = rel @ F
            r = bs[:, 3]
            keep = (zc + r > 0.3) & (zc - r < CULL) & (rel.norm(dim=1) - r < CULL)
            idx = torch.nonzero(keep).squeeze(1)
            if idx.numel() == 0:
                return
            rel, zc, r = rel[idx], zc[idx], r[idx]
            xc = rel @ (-Lf)
            yc = rel @ U
            near = zc - r < 0.35
            zz = (zc - r).clamp(min=0.35)
            u = cam.cx + cam.fx * xc / zc.clamp(min=0.35)
            v = cam.cy - cam.fy * yc / zc.clamp(min=0.35)
            hu = cam.fx * r / zz
            hv = cam.fy * r / zz
            u0 = torch.where(near, torch.zeros_like(u), (u - hu).floor()).clamp(0, W).long()
            u1 = torch.where(near, torch.full_like(u, W), (u + hu).ceil() + 1).clamp(0, W).long()
            v0 = torch.where(near, torch.zeros_like(v), (v - hv).floor()).clamp(0, Hh).long()
            v1 = torch.where(near, torch.full_like(v, Hh), (v + hv).ceil() + 1).clamp(0, Hh).long()
            bw, bh = u1 - u0, v1 - v0
            cnt = bw * bh
            ok = cnt > 0
            idx, u0, v0, bw, cnt = idx[ok], u0[ok], v0[ok], bw[ok], cnt[ok]
            if idx.numel() == 0:
                return
            csum = torch.cumsum(cnt, 0)
            start = 0
            while start < idx.numel():
                base = csum[start - 1] if start > 0 else torch.zeros((), dtype=csum.dtype, device=csum.device)
                end = int(torch.searchsorted(csum, base + PAIR_BATCH, right=True))
                end = max(end, start + 1)
                c = cnt[start:end]
                oj = torch.repeat_interleave(idx[start:end], c)
                off = torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
                k = torch.arange(int(c.sum()), device=self.device) - off
                bwr = torch.repeat_interleave(bw[start:end], c)
                pu = torch.repeat_interleave(u0[start:end], c) + k % bwr
                pv = torch.repeat_interleave(v0[start:end], c) + k // bwr
                ri = pv * W + pu
                yield ri, oj
                start = end
        return gen

    def _sphere_pairs(self, o, d, t_limit):
        """pairs_fn for arbitrary rays (LiDAR): ray x bounding-sphere test, in chunks."""
        torch = self.torch

        def gen(name):
            bs = self.bs[name]
            rel = bs[:, :3] - o
            keep = torch.nonzero(rel.norm(dim=1) - bs[:, 3] < 90.0).squeeze(1)
            if keep.numel() == 0:
                return
            step = max(1, PAIR_BATCH // max(1, keep.numel()))
            for a in range(0, d.shape[0], step):
                dd = d[a:a + step]
                proj = dd @ rel[keep].T  # (n, m)
                perp2 = (rel[keep] ** 2).sum(1)[None] - proj ** 2
                m = (perp2 <= bs[keep, 3][None] ** 2) & (proj + bs[keep, 3][None] > 0)
                ri, mj = torch.nonzero(m, as_tuple=True)
                yield ri + a, keep[mj]
        return gen

    # ------------------------------------------------------------------ shading + render
    def _light(self, alb, n, view, rough, pos, env_i, foliage, shadow: bool = True):
        torch = self.torch
        sund = torch.tensor(self.sun_dir, device=self.device, dtype=torch.float32)
        sunc = torch.tensor(self.sun_color, device=self.device, dtype=torch.float32)
        ndl = (n @ sund)
        # foliage: wrapped diffuse (light through the sprays), others: Lambert
        ndl = torch.where(foliage, ((ndl + 0.35) / 1.35).clamp(min=0), ndl.clamp(min=0))
        hgt = (pos[:, 1] - self._bilinear(self.H, pos[:, 0], pos[:, 2])).clamp(min=0)
        sh = self._shadow(pos[:, 0], pos[:, 2], pos[:, 1]) if shadow else torch.ones(pos.shape[0], device=self.device)
        sh = sh + (1 - sh) * (hgt / 18).clamp(0, 1)  # crowns high up are shaded less by the canopy
        wsky = (0.5 * n[:, 1] + 0.5)[:, None]
        hemi = (self.col["hemi_gnd"] * (1 - wsky) + self.col["hemi_sky"] * wsky) * WOODS["hemi"][2]
        env_d = (self.env_dn * (1 - wsky) + self.env_up * wsky) * env_i[:, None]
        occl = (0.55 + 0.45 * sh)[:, None]  # sky occlusion under the canopy
        diffuse = alb * ((sunc * (ndl * sh)[:, None] + hemi * occl) / math.pi + env_d * occl)
        # specular: env reflection (three DFGApprox) + GGX sun
        nv = (n * view).sum(1).clamp(1e-4, 1.0)
        r4 = rough[:, None] * torch.tensor([-1.0, -0.0275, -0.572, 0.022], device=self.device) + torch.tensor([1.0, 0.0425, 1.04, -0.04], device=self.device)
        a004 = torch.minimum(r4[:, 0] ** 2, torch.exp2(-9.28 * nv)) * r4[:, 0] + r4[:, 1]
        fab_x = -1.04 * a004 + r4[:, 2]
        fab_y = 1.04 * a004 + r4[:, 3]
        spec_k = 0.04 * fab_x + fab_y
        refl = -view + 2 * (n * view).sum(1, keepdim=True) * n
        env_s = self._env(refl, rough) * (spec_k * env_i)[:, None] * occl
        hv = sund[None] + view
        hv = hv / hv.norm(dim=1, keepdim=True)
        nh = (n * hv).sum(1).clamp(0, 1)
        a = rough.clamp(min=0.045) ** 2
        a2 = a * a
        D = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
        F = 0.04 + 0.96 * (1 - (view * hv).sum(1).clamp(0, 1)) ** 5
        spec_sun = (F * D * 0.25 * ndl.clamp(min=0) * sh)[:, None] * sunc
        return diffuse + env_s + torch.where(foliage[:, None], torch.zeros_like(spec_sun), spec_sun)

    def _display(self, radiance, depth):
        torch = self.torch
        ldr = self._aces(radiance)
        srgb = torch.where(ldr <= 0.0031308, ldr * 12.92, 1.055 * ldr.clamp(min=1e-8) ** (1 / 2.4) - 0.055)
        fogf = (1 - torch.exp(-((self.fog * depth) ** 2)))[:, None]
        fogc = torch.tensor(self.fog_color, device=self.device, dtype=torch.float32)
        return srgb * (1 - fogf) + fogc * fogf

    # ------------------------------------------------------------------ river water (woods.ts riverMaterial port)
    def _water(self, o, d, t, p, gap, hw):
        """Water over terrain hits: (mask, depth, surface x, y, z, flow x, z). Off the road: the running ribbon (0.85 hw,
        coverage fading from 0.55 to 1 of it, depth 3-20 cm). At a ford (woods-layout fordWaters box): the same ribbon
        or the still pool filling the physics dip; where the ground lies under the pool level the surface is the
        level plane, hit by the ray before the ground."""
        torch = self.torch
        x, z = p[:, 0], p[:, 2]
        kk = (gap + hw) / (0.85 * hw)
        rib = 1 - _smooth(0.55, 1.0, kk)
        res = torch.zeros(p.shape[0], 7, device=self.device)
        res[:, 0] = rib
        res[:, 1] = 0.03 + 0.17 * (1 - kk.clamp(0, 1) ** 2)
        res[:, 2:5] = p
        res[:, 5] = self._bilinear(self.FX, x, z)
        res[:, 6] = self._bilinear(self.FZ, x, z)
        for f in self.fords:
            a = (x - f["x"]) * f["tx"] + (z - f["z"]) * f["tz"]
            lt = (x - f["x"]) * f["lx"] + (z - f["z"]) * f["lz"]
            box = (a >= f["a0"]) & (a <= f["a1"]) & (lt.abs() <= f["lat"])
            if not box.any():
                continue
            lev = f["level"]
            g = p[:, 1]
            ends = _smooth(0.0, 2.5, a - f["a0"]) * _smooth(0.0, 2.5, f["a1"] - a)
            dip = _smooth(0.0, 0.04, lev - g) * ends
            fade = 1 - _smooth(f["lat"] - 1, f["lat"], lt.abs())
            mask = torch.maximum(rib, dip) * fade
            # the pool surface: ray / level-plane intersection in front of the ground hit
            dy = torch.where(d[:, 1] < -1e-6, d[:, 1], torch.full_like(d[:, 1], -1e-6))
            tp = (lev - o[1]) / dy
            under = box & (g < lev) & (d[:, 1] < -1e-6) & (tp > 0) & (tp < t)
            pw = o[None] + tp[:, None] * d
            res[:, 0] = torch.where(box, mask, res[:, 0])
            res[:, 1] = torch.where(box, (lev - g).clamp(min=0.04), res[:, 1])
            res[:, 2:5] = torch.where(under[:, None], pw, res[:, 2:5])
            res[:, 5] = torch.where(box, torch.full_like(x, f["lx"] * f["flow"]), res[:, 5])
            res[:, 6] = torch.where(box, torch.full_like(x, f["lz"] * f["flow"]), res[:, 6])
        return res

    def _rip(self, qa, qc):
        tt = self.water_time
        v = self._vn
        return (v(qa * 2.2 - tt * 1.6, qc * 0.7) * 0.5 + v(qa * 5.5 - tt * 2.7, qc * 1.6 + 3.7) * 0.32
                + v(qa * 12.0 - tt * 4.2, qc * 4.0 - 1.3) * 0.18)

    def _water_shade(self, under, wt, view, o, cfz):
        """Blend the water surface over the already displayed ground: advected ripple normal, depth-tinted body,
        Fresnel alpha (grazing views mirror the env, pulled towards the fog colour), foam lines on the shallow lip;
        roughness 0.04, env 0.75, no shadow map (woods.ts water does not receive shadows)."""
        torch = self.torch
        dev = self.device
        mask, dep, pos = wt[:, 0], wt[:, 1], wt[:, 2:5]
        fd = wt[:, 5:7]
        nf = fd.norm(dim=1, keepdim=True)
        fd = torch.where(nf > 0.5, fd / nf.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=dev).expand_as(fd))
        fpp = torch.stack([-fd[:, 1], fd[:, 0]], 1)
        xz = pos[:, [0, 2]]
        qa, qc = (xz * fd).sum(1), (xz * fpp).sum(1)
        e = 0.05
        h0 = self._rip(qa, qc)
        ga = (self._rip(qa + e, qc) - h0) / e * 0.03
        gc = (self._rip(qa, qc + e) - h0) / e * 0.03
        gw = fd * ga[:, None] + fpp * gc[:, None]
        wn = torch.stack([-gw[:, 0], torch.ones_like(ga), -gw[:, 1]], 1)
        wn = wn / wn.norm(dim=1, keepdim=True)
        deep = _smooth(0.0, 0.25, dep)[:, None]
        col = torch.tensor([0.09, 0.1, 0.07], device=dev) * (1 - deep) + torch.tensor([0.018, 0.028, 0.024], device=dev) * deep
        fres = (1 - (wn * view).sum(1).clamp(0, 1)) ** 5
        body = 0.55 + 0.37 * _smooth(0.02, 0.2, dep)
        foam = _smooth(0.82, 0.95, self._vn(qa * 0.3 - self.water_time * 0.9, qc * 5.0)) * (1 - _smooth(0.03, 0.09, dep))
        col = col * (1 - foam * 0.4)[:, None] + 0.4 * foam[:, None] * torch.tensor([0.42, 0.42, 0.39], device=dev)
        alpha = (mask * torch.maximum(body * (1 - fres) + fres, foam * 0.5).clamp(0, 1))[:, None]
        n = pos.shape[0]
        rad = self._light(col, wn, view, torch.full((n,), 0.04, device=dev), pos, torch.full((n,), 0.75, device=dev),
                          torch.zeros(n, dtype=torch.bool, device=dev), shadow=False)
        # woods.ts: grazing reflections pulled towards the fog colour (the env probe is un-hazed)
        rad = rad + torch.tensor(self.fog_color, device=dev, dtype=torch.float32)[None] * (fres * 0.2)[:, None]
        depth = ((pos - o[None]) @ cfz).clamp(min=0.05)
        return under * (1 - alpha) + self._display(rad, depth) * alpha

    def render_cams(self, car: "ms.Car", cams: list) -> dict:
        """Every camera image of one frame (mars_scene.render_frame), at race time self.water_time."""
        if self.backend == "three":
            if self.three is None:
                import woods_three

                self.three = woods_three.ThreeWoods(woods_look=self.look)
                print(f"woods cameras: {self.three.describe()}", flush=True)
            return dict(zip([c.name for c in cams], self.three.render_many(car, cams, self.water_time)))
        return {cam.name: self.render_torch(car, cam) for cam in cams}

    def render(self, car: "ms.Car", cam: "ms.Cam") -> np.ndarray:
        return self.render_cams(car, [cam])[cam.name]

    def render_torch(self, car: "ms.Car", cam: "ms.Cam") -> np.ndarray:
        torch = self.torch
        o, d = self.rays(car, cam)
        n = d.shape[0]
        t_ter = self._march(o, d)
        t_obj, n_obj, a_obj, fol = self._objects_trace(o, d, self._screen_pairs(car, cam, t_ter), t_ter)
        use_obj = t_obj < t_ter
        t = torch.where(use_obj, t_obj, t_ter)
        hit = torch.isfinite(t)
        color = torch.zeros(n, 3, device=self.device)
        sky = ~hit
        if sky.any():  # view.ts dome (useSky, azOff 0 for woods): raw display values, no fog, no tone mapping
            ds = d[sky]
            el = torch.rad2deg(torch.asin(ds[:, 1].clamp(-1, 1)))
            u = (torch.rad2deg(torch.atan2(ds[:, 2], ds[:, 0])) + 180.0) / 360.0
            color[sky] = self._equirect(self.sky_img, u, 0.5 + el / 180.0).clamp(0, 1)
        if hit.any():
            _, cf, _, _ = ms.cam_frame(car, cam)
            cfz = torch.tensor(cf, device=self.device, dtype=torch.float32)
            th, dh = t[hit], d[hit]
            p = o + th[:, None] * dh
            m = hit.nonzero().squeeze(1)
            terr = ~use_obj[hit]
            albedo = torch.zeros_like(p)
            normal = torch.zeros_like(p)
            rough = torch.full((p.shape[0],), 0.85, device=self.device)
            env_i = torch.ones(p.shape[0], device=self.device)
            foliage = torch.zeros(p.shape[0], dtype=torch.bool, device=self.device)
            # river water per hit: mask, depth, surface point (x, y, z), flow (x, z)
            water = torch.zeros(p.shape[0], 7, device=self.device)
            if terr.any():
                pt = p[terr]
                x, z = pt[:, 0], pt[:, 2]
                gx, gz = self._bilinear(self.GX, x, z), self._bilinear(self.GZ, x, z)
                geo = torch.stack([-gx, torch.ones_like(gx), -gz], 1)
                geo = geo / geo.norm(dim=1, keepdim=True)
                lat = self._bilinear(self.L, x, z)
                shade = self._bilinear(self.S, x, z)
                fp = th[terr] / min(cam.fx, cam.fy) / (dh[terr] * geo).sum(1).abs().clamp(min=0.12)
                alb, nrm, rgh = self._ground(x, z, lat, fp, geo)
                alb = alb * shade[:, None]
                # wet banks (woods.ts addStreams bank ribbon, Lambert, dark soaked soil): alpha 0.85 out to 0.9 hw,
                # 0.75 at 1.3 hw, 0 at 1.8 hw
                gap = self._bilinear(self.GAP, x, z)
                hw = self._bilinear(self.HW, x, z).clamp(min=0.1)
                kb = (gap + hw) / hw
                ba = torch.where(kb < 0.9, torch.full_like(kb, 0.85),
                                 torch.where(kb < 1.3, 0.85 - 0.25 * (kb - 0.9), (0.75 * (1.8 - kb) / 0.5).clamp(min=0)))
                alb = alb * (1 - ba[:, None]) + torch.tensor([0.05, 0.04, 0.03], device=self.device) * ba[:, None]
                rgh = rgh * (1 - ba) + ba
                # stream bed (woods.ts addStreams: bed mesh, colour 0x5e564a x bed_diff, roughness 0.42) inside the half-width
                bed = _smooth(0.15, -0.15, gap)[:, None]
                bed_c = self._t("bed", x, z, fp, 2.9) * self.col["bed"]
                alb = alb * (1 - bed) + bed_c * bed
                bed_n = self._unpack(self._t("bed_n", x, z, fp, 2.9))
                bn = torch.stack([bed_n[:, 0], bed_n[:, 2], bed_n[:, 1]], 1)
                nrm = self._nmix(nrm, bn / bn.norm(dim=1, keepdim=True), bed * 0.6)
                rgh = rgh * (1 - bed[:, 0]) + 0.42 * bed[:, 0]
                water[terr] = self._water(o, dh[terr], th[terr], pt, gap, hw)
                albedo[terr], normal[terr], rough[terr] = alb, nrm, rgh
                env_i[terr] = WOODS["env_ground"]
            if (~terr).any():
                mo = m[~terr]
                albedo[~terr], normal[~terr], foliage[~terr] = a_obj[mo], n_obj[mo], fol[mo]
            view = -dh
            radiance = self._light(albedo, normal, view, rough, p, env_i, foliage)
            depth = th * (dh @ cfz).clamp(min=0.05)
            out = self._display(radiance, depth)
            wm = water[:, 0] > 0.001
            if wm.any():
                out[wm] = self._water_shade(out[wm], water[wm], view[wm], o, cfz)
            color[hit] = out
        img = (color.clamp(0, 1) * 255 + 0.5).to(torch.uint8).reshape(cam.height, cam.width, 3)
        return img.cpu().numpy()

    # LiDAR (lidar.scan): terrain march + every object, same primitives
    def _props(self, o, d, car, t_terrain):
        best, nrm, alb, _ = self._objects_trace(o, d, self._sphere_pairs(o, d, t_terrain), t_terrain)
        return best, nrm, alb
