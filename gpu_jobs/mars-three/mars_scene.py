#!/usr/bin/env python3
"""Headless Hellas (Mars) scene for the closed-loop rovers: world, plant and camera renderer.

The world is the viewer's own: scripts/mars-world/export.ts runs src/range/worlds.ts + plant.ts under node and bakes
the track samples, hazards, spawn poses and dressing props into mars/hellas.json. This file ports, line for line,
worlds.ts heightAt/projectGeom and plant.ts stepCar/resolveSolids/updateProgress (checked against reference values stored in that
JSON), and renders camera frames by ray-marching the same height function, with exp2 fog and ACES tone mapping.
Three looks, as in view.ts (MARS_LOOK env, default "nasa"):
  nasa    - Perseverance-derived ground (public/assets/ground/mars_{rocky,bedrock}_{diff,nor,rough}: map, normal
            map, roughness; no tint) shaded with the viewer's measured MeshStandardMaterial response
            (mars/viewer_shading.json) + GGX sun specular, and the Navcam sky equirect + horizon band
            (public/assets/sky/) for rays that miss the world, sampled in the viewer's order (sky, then band over it).
  classic - public/assets/ground/slabs_diff.jpg + its Mars "rust" shader tint and the gradient sky dome with sun.
  nasa_v2 - the nasa look plus four more Mastcam-Z ground materials (dust, dark sand, light-toned bedrock, pebble lag;
            public/assets/ground/mars_v2_{diff,nor}) blended over the terrain by a baked splat map (mars_v2_splat.png,
            from terrain height / slope, HiRISE orbital brightness and the scenery rocks) and a macro albedo
            (mars_v2_macro.png). Opt-in; nasa stays the default and renders byte for byte as before.
Rendering is plain torch (CUDA if present, else CPU): no OpenGL, EGL or OSMesa needed on Kaggle.

  SAME_START=1 places every rover on the centreline 16 m before the finish posts (SGDrive's slot),
  with the same heading; unset (the default) keeps the baked per-rover slots.

  python3 gpu_jobs/mars-three/mars_scene.py --check            # port vs. TypeScript reference values
  python3 gpu_jobs/mars-three/mars_scene.py --sample DIR        # render every rover's cameras at spawn
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

JOB = Path(__file__).resolve().parent
ROOT = JOB.parents[1]
# RANGE_WORLD selects the baked world: "hellas" (default, Mars), "underwood" (the woods; woods_scene.py renders it
# with the woods_v2 look, WOODS_LOOK env), or the airless worlds "moon" / "europa" (space_scene.py: cameras from the
# viewer's three.js scene, docs/WORLDS_MOON_EUROPA.md). Unset = Hellas, byte for byte as before.
WORLD_ID = os.environ.get("RANGE_WORLD", "hellas").strip() or "hellas"
WORLD_IDS = ("hellas", "underwood", "moon", "europa", "titan", "venus", "hillclimb")
if WORLD_ID not in WORLD_IDS:
    raise SystemExit(f"RANGE_WORLD must be one of {', '.join(WORLD_IDS)}, not {WORLD_ID!r}")
RELIEF_CELL = 16  # worlds.ts RELIEF_CELL
WORLD_JSON = JOB / "mars" / f"{WORLD_ID}.json"
TEXTURE = ROOT / "public" / "assets" / "ground" / "slabs_diff.jpg"  # view.ts dress(), classic look: ground = road = "slabs"
GROUND_DIR = ROOT / "public" / "assets" / "ground"
SKY_DIR = ROOT / "public" / "assets" / "sky"
# Viewer MeshStandardMaterial response under the Hellas lights, measured by scripts/mars-world/parity/probe.mjs.
SHADING_JSON = JOB / "mars" / "viewer_shading.json"
# view.ts MARS_LOOK_DEFAULT / ?marslook=: "nasa" = Perseverance-derived ground, sky and horizon band (default);
# "classic" = slabs + rust tint + gradient dome with the procedural sun. MARS_LOOK=classic switches the port back.
LOOK = os.environ.get("MARS_LOOK", "nasa")
LOOKS = ("nasa", "classic", "nasa_v2")
# view.ts MARS_NASA, number for number.
NASA = {
    "terrain": "mars_rocky",  # terrain mesh, tile 7 m
    "road": "mars_bedrock",  # corridor mesh, tile 6 m, fading into the terrain set past the road edge
    "env_intensity": 0.4,  # ground envMapIntensity: scales the measured env diffuse + specular tables
    "albedo_gain": (0.17, 0.2, 0.245),  # MeshStandardMaterial.color: exposure + white balance (see view.ts)
    "normal_scale": 1.0,
    "road_blend": (0.6, 2.6),  # metres past halfWidth where the corridor goes from bedrock to the terrain set
    "sun_az_photo": 164.0,  # Navcam-measured sun azimuth in the sky photo; rotated onto world.sun
    "band_el": (20.0, -12.0),  # mars_horizon.jpg / _a.png top / bottom elevation, degrees
    "fog": (0.4044, 0.3487, 0.2851),  # fog colour = mean opaque band colour at el -1..+1, display values
}
# view.ts MARS_NASA_V2, number for number. Layers are stacked top to bottom in the two atlases (1024 px each).
NASA_V2 = {
    "layers": ("dust", "sand", "bedrock", "pebble"),
    "tiles": (8.0, 9.0, 8.0, 5.0),  # metres per texture repeat, per layer (world xz / tile)
    "splat_res": 0.5,  # metres per splat / macro texel; texel 0 sits on the terrain grid origin (samples min - 70 m)
    "macro": (0.8, 1.2),  # albedo factor = lo + (hi - lo) * mars_v2_macro.png
    "detail": 0.7,  # terrain-set normal relief kept on top of the layers: mapN.xy += detail * S * w_terr * terrain normal
    "road_k": 0.55,  # the corridor's road set takes the layers at road_k x their splat weight (drifted fines on the road)
}
CELL = 28
WHEELBASE = 2.8
TRACK = 1.6
BODY = 2.05
SKIN = 0.9
TICK = 1.0 / 60.0  # game.ts STEP
# plant.ts spawnCars + updateProgress, view.ts addFinish: the finish posts sit at s = 48 m on the loop.
# Each rover starts SPAWN_BACK metres before that line. Since 57d4cb9 (plant.ts spawnCars, three cars) all three
# start on the centreline 16 m back with the same heading (before: djepa/ipad 9 m at lat +-2.2). A lap is done when
# traveled >= need, with need = SPAWN_BACK + world.length — the same test the viewer HUD uses. SAME_START=1 is kept
# (older replays and logs set it): it uses the centreline, 16 m back, which is now also the baked slot, so it
# changes nothing. test_generic_pipeline.py checks these numbers against the slots in plant.ts.
FINISH_S = 48.0
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry  # noqa: E402  (rover specs: spawn slot, cameras)

SPAWN_BACK = {name: registry.get(name).spawn_back for name in registry.names()}  # all 16 (plant.ts spawnCars)
SAME_START_BACK = 16.0  # SGDrive's slot; used for every rover when SAME_START=1


def same_start() -> bool:
    """SAME_START=1 is on; anything else, including unset, is off."""
    return os.environ.get("SAME_START", "").strip() == "1"


def spawn_back(rover: str) -> float:
    if rover not in SPAWN_BACK:
        raise ValueError(f"no SPAWN_BACK for rover {rover!r}")
    return SAME_START_BACK if same_start() else SPAWN_BACK[rover]


def _sample_closest_to_s(world: "World", target: float) -> int:
    """plant.ts spawnCars: sample whose s is closest to target, wrapping around the loop."""
    best, best_d = 0, math.inf
    s_arr = world.s["s"]
    length = world.length
    for k in range(world.n):
        ds = abs(float(s_arr[k]) - target)
        wrap = min(ds, length - ds)
        if wrap < best_d:
            best_d, best = wrap, k
    return best


def spawn_fields(world: "World", rover: str) -> dict:
    """Pose and along-track s used to place this rover. Default: the baked hellas.json slot."""
    if rover not in SPAWN_BACK:
        raise ValueError(f"no SPAWN_BACK for rover {rover!r}")
    if not same_start() and rover in world.spawn:
        baked = world.spawn[rover]
        q = world.project(baked["x"], baked["z"])
        return {
            "x": baked["x"], "z": baked["z"], "yaw": baked["yaw"], "h": baked["h"],
            "pitch": baked["pitch"], "roll": baked["roll"], "s": q["s"], "back": spawn_back(rover),
        }
    # Centreline, SAME_START_BACK metres before the finish posts, heading along the road (plant.ts spawnCars). Also
    # the start of a rover with no baked slot (ltf: plant.ts's grid has three cars), = its 16 m / lat 0 slot pose.
    back, lat = spawn_back(rover), 0.0  # SAME_START_BACK when SAME_START=1
    target = (FINISH_S - back + world.length) % world.length
    k = _sample_closest_to_s(world, target)
    x = float(world.s["x"][k]) + float(world.s["lx"][k]) * lat
    z = float(world.s["z"][k]) + float(world.s["lz"][k]) * lat
    yaw = math.atan2(-float(world.s["tx"][k]), -float(world.s["tz"][k]))
    return {
        "x": x, "z": z, "yaw": yaw, "h": world.height(x, z),
        "pitch": 0.0, "roll": 0.0, "s": float(world.s["s"][k]), "back": back,
    }

def centreline_spawn_fields(world: "World", back: float) -> dict:
    """Pose on the centreline `back` metres before the finish posts, heading along the road (the SAME_START slot
    with a different distance). SETUP=v2 warm start: back = the usual 16 m + the warm-up distance."""
    target = (FINISH_S - back) % world.length
    k = _sample_closest_to_s(world, target)
    x, z = float(world.s["x"][k]), float(world.s["z"][k])
    yaw = math.atan2(-float(world.s["tx"][k]), -float(world.s["tz"][k]))
    return {"x": x, "z": z, "yaw": yaw, "h": world.height(x, z), "pitch": 0.0, "roll": 0.0,
            "s": float(world.s["s"][k]), "back": back}


# ---------------------------------------------------------------- noise (worlds.ts hash2/noise/fbm, uint32 exact)

M32 = 0xFFFFFFFF


def _hash2(ix: int, iz: int) -> float:
    n = ((ix & M32) * 374761393 + (iz & M32) * 668265263) & M32
    n = (n ^ (n >> 13)) & M32
    n = (n * 1274126177) & M32
    return ((n ^ (n >> 16)) & M32) / 4294967296.0


def _noise(x: float, z: float) -> float:
    x0 = math.floor(x)
    z0 = math.floor(z)
    fx = x - x0
    fz = z - z0
    sx = fx * fx * (3 - 2 * fx)
    sz = fz * fz * (3 - 2 * fz)
    a = _hash2(x0, z0)
    b = _hash2(x0 + 1, z0)
    c = _hash2(x0, z0 + 1)
    d = _hash2(x0 + 1, z0 + 1)
    return a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz


def fbm(x: float, z: float) -> float:
    a = 0.0
    w = 0.5
    f = 1.0
    for _ in range(5):
        a += w * _noise(x * f, z * f)
        w *= 0.5
        f *= 2
    return a


def _hash2_v(ix: np.ndarray, iz: np.ndarray) -> np.ndarray:
    a = (ix.astype(np.int64) & M32).astype(np.uint64)
    b = (iz.astype(np.int64) & M32).astype(np.uint64)
    n = (a * np.uint64(374761393) + b * np.uint64(668265263)) & np.uint64(M32)
    n = (n ^ (n >> np.uint64(13))) & np.uint64(M32)
    n = (n * np.uint64(1274126177)) & np.uint64(M32)
    return ((n ^ (n >> np.uint64(16))) & np.uint64(M32)).astype(np.float64) / 4294967296.0


def fbm_v(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    w, f = 0.5, 1.0
    for _ in range(5):
        xs, zs = x * f, z * f
        x0, z0 = np.floor(xs), np.floor(zs)
        fx, fz = xs - x0, zs - z0
        sx, sz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
        a = _hash2_v(x0, z0)
        b = _hash2_v(x0 + 1, z0)
        c = _hash2_v(x0, z0 + 1)
        d = _hash2_v(x0 + 1, z0 + 1)
        out += w * (a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz)
        w *= 0.5
        f *= 2
    return out


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_linear(text: str) -> np.ndarray:
    text = text.lstrip("#")
    return srgb_to_linear([int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


# ---------------------------------------------------------------- world


class World:
    def __init__(self, path: Path = WORLD_JSON, check_sources: bool = True) -> None:
        raw = path.read_bytes()
        data = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()[:16]
        if check_sources:
            stale = []
            for rel, want in data["sources"].items():
                src = ROOT / rel
                if src.exists() and hashlib.sha256(src.read_bytes()).hexdigest() != want:
                    stale.append(rel)
            if stale:
                raise SystemExit(
                    f"{path.name} is stale for {stale}. Regenerate: node --experimental-strip-types "
                    "--import ./scripts/mars-world/register.mjs scripts/mars-world/export.ts"
                )
        self.data = data
        spec = data["world"]
        self.spec = spec
        self.g = spec["g"]
        self.mu_road = spec["muRoad"]
        self.mu_off = spec["muOff"]
        self.half = spec["halfWidth"]
        self.shoulder = spec["shoulder"]
        self.length = spec["length"]
        self.berm = spec["berm"]
        self.curbs = spec["curbs"]
        self.wall = spec["wall"]
        self.grade = spec["grade"]
        self.detail = spec["detail"]
        s = data["samples"]
        self.s = {k: np.asarray(v, dtype=np.float64) for k, v in s.items()}
        self.n = len(self.s["x"])
        self.sx = self.s["x"].tolist()
        self.sz = self.s["z"].tolist()
        self.hazards = data["hazards"]
        self.pits = [h for h in self.hazards if h["kind"] == "pit"]
        # SETUP=v3 only (infer.run_mars sets it after check_port): interpolate roadH along the centreline instead of
        # taking the nearest 2 m sample, which is a staircase of 0.04-0.09 m steps on the Hellas start hill (each
        # crossing costs the plant 0.3-0.95 m/s). Off = project() is exactly the viewer port.
        self.road_h_interp = bool(spec.get("roadHInterp", False))
        self.soft_pits = spec.get("id") == "underwood"  # worlds.ts UW_PIT_MAX / UW_PIT_SLOPE soft pits
        self.solids = [h for h in self.hazards if h["kind"] != "pit"]
        self.hash: dict[int, list[int]] = {}
        for i, (x, z) in enumerate(zip(self.sx, self.sz)):
            self.hash.setdefault(math.floor(x / CELL) * 8192 + math.floor(z / CELL), []).append(i)
        self.spawn = {c["id"]: c for c in data["spawn"]}
        # ford spans (worlds.ts fordAlong): for each ground-2 sample, the s of the first and last sample of its span
        g = [int(v) for v in self.s["ground"]]
        n = self.n
        self.ford_a = [0.0] * n
        self.ford_b = [0.0] * n
        self.ford_wrap = [False] * n
        if 2 in g and not all(v == 2 for v in g):
            ss = self.s["s"]
            for i in range(n):
                if g[i] != 2:
                    continue
                a = i
                while g[(a - 1) % n] == 2 and a != (i + 1) % n:
                    a = (a - 1) % n
                b = i
                while g[(b + 1) % n] == 2 and b != (i - 1 + n) % n:
                    b = (b + 1) % n
                self.ford_a[i], self.ford_b[i], self.ford_wrap[i] = float(ss[a]), float(ss[b]), a > b
        self.ford_a_v = np.asarray(self.ford_a)
        self.ford_b_v = np.asarray(self.ford_b)
        self.ford_wrap_v = np.asarray(self.ford_wrap, dtype=bool)
        self.props = data["props"]
        # airless worlds (worlds.ts Vehicle / Relief); absent = the plant.ts literals, so the arithmetic is unchanged
        veh = spec.get("vehicle") or {}
        self.vehicle = veh
        self.air_drag = veh.get("airDrag", 0.011)
        self.rolling = veh.get("rolling", 0.05)
        self.a_floor = veh.get("aFloor", 0.45)
        self.off_c0 = veh.get("offC0", OFF_ROAD_DRAG_C0)
        self.off_c1 = veh.get("offC1", OFF_ROAD_DRAG_C1)
        self.v_top = veh.get("vTop")
        self.wheelbase = veh.get("wheelbase", WHEELBASE)
        self.track = veh.get("track", TRACK)
        self.probe = (veh["wheelbase"] / 2 if "wheelbase" in veh else 1.35,
                      veh["track"] / 2 if "track" in veh else 0.75,
                      veh["track"] / 2 if "track" in veh else 0.78)
        self.drive_frac = veh.get("driveFrac", 0.45)
        self.true_slope = veh.get("trueSlope") is True
        self.max_pitch = veh.get("maxPitch", 0.55)
        self.smooth_bump = veh.get("smoothBump") is True
        self.rollback = veh.get("rollback") is True
        self.relief = data.get("relief") or []
        self.relief_hash: dict[int, list[int]] = {}
        for i, f in enumerate(self.relief):  # worlds.ts hashRelief, same cells and order
            if f["kind"] == "crater":
                hx = hz = f["r"] * 2.2
            else:
                ext = f["w"] * 1.6
                hx = abs(f["dx"]) * f["len"] + abs(f["dz"]) * ext
                hz = abs(f["dz"]) * f["len"] + abs(f["dx"]) * ext
            for ix in range(math.floor((f["x"] - hx) / RELIEF_CELL), math.floor((f["x"] + hx) / RELIEF_CELL) + 1):
                for iz in range(math.floor((f["z"] - hz) / RELIEF_CELL), math.floor((f["z"] + hz) / RELIEF_CELL) + 1):
                    self.relief_hash.setdefault(ix * 8192 + iz, []).append(i)

    # worlds.ts projectGeom (exact, scalar)
    def project_index(self, x: float, z: float) -> int:
        ix = math.floor(x / CELL)
        iz = math.floor(z / CELL)
        best, best_d = 0, math.inf
        sx, sz = self.sx, self.sz
        for dx in range(-2, 3):
            for dz in range(-2, 3):
                arr = self.hash.get((ix + dx) * 8192 + (iz + dz))
                if not arr:
                    continue
                for i in arr:
                    d = (x - sx[i]) ** 2 + (z - sz[i]) ** 2
                    if d < best_d:
                        best_d, best = d, i
        if best_d > 36 * 36:
            def consider(i: int) -> None:
                nonlocal best, best_d
                d = (x - sx[i]) ** 2 + (z - sz[i]) ** 2
                if d < best_d:
                    best_d, best = d, i
            for i in range(0, self.n, 8):
                consider(i)
            for i in range(max(0, best - 10), min(self.n - 1, best + 10) + 1):
                consider(i)
        return best

    def road_h_along(self, i: int, x: float, z: float) -> float:
        """roadH linearly interpolated along the centreline between the samples either side of the projection of
        (x, z) (sample i is the nearest one). Closed loop: the neighbours wrap."""
        s, n = self.s, self.n
        along = float((x - s["x"][i]) * s["tx"][i] + (z - s["z"][i]) * s["tz"][i])
        a, b = (i, (i + 1) % n) if along >= 0 else ((i - 1) % n, i)
        ds = float(s["s"][b] - s["s"][a])
        if ds <= 0:
            ds += self.length
        pos = along if along >= 0 else ds + along
        u = min(1.0, max(0.0, pos / ds))
        ha, hb = float(s["roadH"][a]), float(s["roadH"][b])
        return ha + (hb - ha) * u

    def project(self, x: float, z: float) -> dict:
        i = self.project_index(x, z)
        s = self.s
        lateral = (x - s["x"][i]) * s["lx"][i] + (z - s["z"][i]) * s["lz"][i]
        road_h = self.road_h_along(i, x, z) if self.road_h_interp else float(s["roadH"][i])
        return {"index": i, "s": float(s["s"][i]), "lateral": float(lateral), "dist": abs(float(lateral)),
                "tx": float(s["tx"][i]), "tz": float(s["tz"][i]), "lx": float(s["lx"][i]), "lz": float(s["lz"][i]),
                "roadH": road_h, "ground": int(s["ground"][i])}

    # worlds.ts fordAlong (exact, scalar)
    def ford_along(self, index: int, x: float, z: float) -> float:
        s = self.s
        along = float(s["s"][index]) + (x - float(s["x"][index])) * float(s["tx"][index]) + (z - float(s["z"][index])) * float(s["tz"][index])
        entry = self.ford_a[index] - 1
        exit_ = self.ford_b[index] + 1
        t = along
        if self.ford_wrap[index]:
            exit_ += self.length
            if t < entry:
                t += self.length
        u = max(0.0, min(1.0, (t - (entry - FORD_RAMP / 2)) / FORD_RAMP, (exit_ + FORD_RAMP / 2 - t) / FORD_RAMP))
        return u * u * (3 - 2 * u)

    # worlds.ts heightAt (exact, scalar)
    def height(self, x: float, z: float) -> float:
        q = self.project(x, z)
        detail = (fbm(x * 0.045, z * 0.045) - 0.5) * self.detail
        low = (fbm(x * 0.007, z * 0.007) - 0.45) * self.grade * 0.35
        h = q["roadH"] + low + detail
        shoulder = self.half + self.shoulder
        dist = q["dist"]
        if dist < shoulder:
            t = 0.0 if dist <= self.half else (dist - self.half) / self.shoulder
            u = t * t * (3 - 2 * t)
            h = q["roadH"] * (1 - u) + h * u
        if self.berm and abs(dist - self.half) < 0.85:
            e = 1 - abs(dist - self.half) / 0.85
            h += 0.28 * e * e
        ground = q["ground"]
        if ground == 2 and dist < self.half + 0.6:
            e = max(0.0, 1 - dist / (self.half + 0.2))
            h -= FORD_DIP * e * self.ford_along(q["index"], x, z)
        elif ground == 1 and dist < self.half:
            h -= 0.07
        if self.curbs and abs(dist - self.half) < 0.4:
            e = 1 - abs(dist - self.half) / 0.4
            h += 0.06 * e
        for hz in self.pits:
            dx = x - hz["x"]
            dz = z - hz["z"]
            r2 = dx * dx + dz * dz
            r = hz["radius"]
            if r2 >= r * r:
                continue
            u = math.sqrt(r2) / r
            if self.soft_pits:  # underwood: smooth cosine bowl, no rim (worlds.ts UW_PIT_*)
                h += hz["depth"] * 0.5 * (1.0 + math.cos(math.pi * u))
                continue
            rim = math.exp(-((u - 0.84) * (u - 0.84)) / 0.0075) * 0.22
            bowl = math.cos((u / 0.93) * math.pi * 0.5) ** 1.25 if u < 0.93 else 0.0
            h += rim + hz["depth"] * bowl
        if self.relief:
            for i in self.relief_hash.get(math.floor(x / RELIEF_CELL) * 8192 + math.floor(z / RELIEF_CELL), ()):
                h += relief_one(self.relief[i], x, z)
        return h

    # Vectorised heightAt for the render grid. Nearest sample by exact nearest neighbour (the TS hash search finds
    # the same sample everywhere near the track; far off-track it may pick a different, equally distant one).
    def fields_v(self, x: np.ndarray, z: np.ndarray) -> dict:
        pts = np.stack([x.ravel(), z.ravel()], 1)
        idx = _nearest(np.stack([self.s["x"], self.s["z"]], 1), pts).reshape(x.shape)
        s = self.s
        lateral = (x - s["x"][idx]) * s["lx"][idx] + (z - s["z"][idx]) * s["lz"][idx]
        dist = np.abs(lateral)
        road_h = s["roadH"][idx]
        ground = s["ground"][idx].astype(np.int64)
        detail = (fbm_v(x * 0.045, z * 0.045) - 0.5) * self.detail
        low = (fbm_v(x * 0.007, z * 0.007) - 0.45) * self.grade * 0.35
        h = road_h + low + detail
        shoulder = self.half + self.shoulder
        t = np.where(dist <= self.half, 0.0, (dist - self.half) / self.shoulder)
        u = t * t * (3 - 2 * t)
        h = np.where(dist < shoulder, road_h * (1 - u) + h * u, h)
        if self.berm:
            e = 1 - np.abs(dist - self.half) / 0.85
            h = h + np.where(np.abs(dist - self.half) < 0.85, 0.28 * e * e, 0.0)
        e2 = np.maximum(0.0, 1 - dist / (self.half + 0.2))
        m2 = (ground == 2) & (dist < self.half + 0.6)
        m1 = (~m2) & (ground == 1) & (dist < self.half)
        along = s["s"][idx] + (x - s["x"][idx]) * s["tx"][idx] + (z - s["z"][idx]) * s["tz"][idx]
        entry = self.ford_a_v[idx] - 1
        exit_ = self.ford_b_v[idx] + 1
        wrap = self.ford_wrap_v[idx]
        exit_w = np.where(wrap, exit_ + self.length, exit_)
        t_al = np.where(wrap & (along < entry), along + self.length, along)
        u_al = np.maximum(0.0, np.minimum(1.0, np.minimum((t_al - (entry - FORD_RAMP / 2)) / FORD_RAMP,
                                                          (exit_w + FORD_RAMP / 2 - t_al) / FORD_RAMP)))
        ford_al = u_al * u_al * (3 - 2 * u_al)
        h = h - np.where(m2, FORD_DIP * e2 * ford_al, 0.0) - np.where(m1, 0.07, 0.0)
        if self.curbs:
            e = 1 - np.abs(dist - self.half) / 0.4
            h = h + np.where(np.abs(dist - self.half) < 0.4, 0.06 * e, 0.0)
        for hz in self.pits:
            r2 = (x - hz["x"]) ** 2 + (z - hz["z"]) ** 2
            r = hz["radius"]
            m = r2 < r * r
            if not m.any():
                continue
            u = np.sqrt(r2[m]) / r
            if self.soft_pits:
                h[m] += hz["depth"] * 0.5 * (1.0 + np.cos(np.pi * u))
                continue
            rim = np.exp(-((u - 0.84) ** 2) / 0.0075) * 0.22
            bowl = np.where(u < 0.93, np.cos(np.minimum(u, 0.93) / 0.93 * np.pi * 0.5).clip(0) ** 1.25, 0.0)
            h[m] += rim + hz["depth"] * bowl
        if self.relief:
            # a meshgrid block (Renderer._grid): each feature touches only the sub-block of its support (same values
            # and the same per-cell summation order as the masked path)
            grid = x.ndim == 2 and x.shape[0] > 1 and bool(np.all(x == x[:1])) and bool(np.all(z == z[:, :1]))
            if grid:
                xs, zs = x[0], z[:, 0]
            for f in self.relief:
                if not grid:
                    relief_add_v(f, x, z, h)
                    continue
                ex, ez = relief_extent(f)
                i0, i1 = np.searchsorted(xs, f["x"] - ex, "left"), np.searchsorted(xs, f["x"] + ex, "right")
                j0, j1 = np.searchsorted(zs, f["z"] - ez, "left"), np.searchsorted(zs, f["z"] + ez, "right")
                if i0 < i1 and j0 < j1:
                    relief_add_v(f, x[j0:j1, i0:i1], z[j0:j1, i0:i1], h[j0:j1, i0:i1])
        return {"h": h, "lateral": lateral, "roadH": road_h, "ground": ground}


def relief_one(f: dict, x: float, z: float) -> float:
    """worlds.ts reliefOne (exact, scalar)."""
    dx = x - f["x"]
    dz = z - f["z"]
    if f["kind"] == "crater":
        u = math.sqrt(dx * dx + dz * dz) / f["r"]
        if u >= 2.2:
            return 0.0
        if u < 1:
            return -f["d"] + (f["d"] + f["rim"]) * u * u
        k = 1 / (2.2 * 2.2 * 2.2)
        return (f["rim"] * (1 / (u * u * u) - k)) / (1 - k)
    a = dx * f["dx"] + dz * f["dz"]
    t = abs(dx * f["dz"] - dz * f["dx"]) / f["w"]
    if t >= 1.6 or abs(a) >= f["len"]:
        return 0.0
    e = abs(a) / f["len"]
    taper = 1.0 if e < 0.75 else 1 - ((e - 0.75) / 0.25) * ((e - 0.75) / 0.25)
    g = lambda v: math.exp(-(v * v))  # noqa: E731
    crest = (g((t - 0.45) / 0.28) + g((t + 0.45) / 0.28) - 0.1 * g(t / 0.2)) if f["dbl"] else g(t / 0.55)
    return f["h"] * taper * crest * (1 - t / 1.6)


def relief_extent(f: dict) -> tuple[float, float]:
    """Half extents (x, z) of a relief feature's support box."""
    if f["kind"] == "crater":
        return f["r"] * 2.2, f["r"] * 2.2
    ext = f["w"] * 1.6
    return abs(f["dx"]) * f["len"] + abs(f["dz"]) * ext, abs(f["dz"]) * f["len"] + abs(f["dx"]) * ext


def relief_add_v(f: dict, x: np.ndarray, z: np.ndarray, h: np.ndarray) -> None:
    """worlds.ts reliefOne over a grid, added into h in place (only cells inside the feature's support)."""
    ext_x, ext_z = relief_extent(f)
    m = (np.abs(x - f["x"]) <= ext_x) & (np.abs(z - f["z"]) <= ext_z)
    if not m.any():
        return
    dx = x[m] - f["x"]
    dz = z[m] - f["z"]
    if f["kind"] == "crater":
        u = np.sqrt(dx * dx + dz * dz) / f["r"]
        k = 1 / (2.2 * 2.2 * 2.2)
        us = np.maximum(u, 1e-9)
        out = np.where(u < 1, -f["d"] + (f["d"] + f["rim"]) * u * u, (f["rim"] * (1 / (us * us * us) - k)) / (1 - k))
        h[m] += np.where(u >= 2.2, 0.0, out)
        return
    a = dx * f["dx"] + dz * f["dz"]
    t = np.abs(dx * f["dz"] - dz * f["dx"]) / f["w"]
    e = np.abs(a) / f["len"]
    taper = np.where(e < 0.75, 1.0, 1 - ((e - 0.75) / 0.25) ** 2)
    g = lambda v: np.exp(-(v * v))  # noqa: E731
    crest = (g((t - 0.45) / 0.28) + g((t + 0.45) / 0.28) - 0.1 * g(t / 0.2)) if f["dbl"] else g(t / 0.55)
    h[m] += np.where((t >= 1.6) | (np.abs(a) >= f["len"]), 0.0, f["h"] * taper * crest * (1 - t / 1.6))


def _nearest(ref: np.ndarray, pts: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree

        return cKDTree(ref).query(pts)[1]
    except ImportError:
        out = np.empty(len(pts), dtype=np.int64)
        for i in range(0, len(pts), 65536):
            p = pts[i:i + 65536]
            d = ((p[:, None, :] - ref[None]) ** 2).sum(-1)
            out[i:i + 65536] = d.argmin(1)
        return out


# ---------------------------------------------------------------- plant (plant.ts, exact)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def basis(yaw: float) -> tuple[float, float, float, float]:
    return -math.sin(yaw), -math.cos(yaw), -math.cos(yaw), math.sin(yaw)  # fx, fz, lx, lz


def _sign(v: float) -> float:
    return (v > 0) - (v < 0)


@dataclass
class Car:
    id: str
    x: float
    z: float
    yaw: float
    v: float = 0.0
    wheel: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    slip: float = 0.0
    h: float = 0.0
    prevH: float = 0.0
    bite: float = 0.0
    onRoad: bool = True
    traveled: float = 0.0
    need: float = 0.0
    finished: float | None = None
    prevS: float = 0.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def spawn(cls, world: World, rover: str) -> "Car":
        s = spawn_fields(world, rover)
        return cls(
            id=rover, x=s["x"], z=s["z"], yaw=s["yaw"], h=s["h"], prevH=s["h"],
            pitch=s["pitch"], roll=s["roll"], prevS=s["s"], need=s["back"] + world.length,
        )


def mu_here(world: World, dist: float, h: float, road_h: float, ground: int = 0) -> tuple[float, bool]:
    in_lane = dist < world.half
    mu = world.mu_road if in_lane else world.mu_off
    drop = max(0.0, road_h - h)
    if drop > 0.15:
        mu *= clamp(1 - drop * 0.28, 0.5, 1)
    if in_lane and ground == 1:
        mu *= 0.5
    if in_lane and ground == 2:
        mu *= FORD_GRIP
    return mu, in_lane


def slope_along(world: World, x: float, z: float, yaw: float) -> float:
    fx, fz, _, _ = basis(yaw)
    eps = 0.8
    h1 = world.height(x + fx * eps, z + fz * eps)
    h0 = world.height(x - fx * eps, z - fz * eps)
    grad = (h1 - h0) / (2 * eps)
    if world.true_slope:
        return -world.g * (grad / math.sqrt(1 + grad * grad))
    return -world.g * grad


def pitch_at(world: World, x: float, z: float, yaw: float) -> tuple[float, float]:
    fx, fz, lx, lz = basis(yaw)
    H = world.height
    px, py, pr = world.probe  # 1.35 / 0.75 / 0.78 (plant.ts literals) unless the world has its own vehicle
    hf = (H(x + fx * px + lx * py, z + fz * px + lz * py) + H(x + fx * px - lx * py, z + fz * px - lz * py)) * 0.5
    hr = (H(x - fx * px + lx * py, z - fz * px + lz * py) + H(x - fx * px - lx * py, z - fz * px - lz * py)) * 0.5
    hl = (H(x + lx * pr, z + lz * pr) + H(x + fx * 0.2 + lx * pr, z + fz * 0.2 + lz * pr)) * 0.5
    hrr = (H(x - lx * pr, z - lz * pr) + H(x + fx * 0.2 - lx * pr, z + fz * 0.2 - lz * pr)) * 0.5
    mp = world.max_pitch
    return clamp(math.atan2(hf - hr, world.wheelbase), -mp, mp), clamp(math.atan2(hl - hrr, world.track), -0.5, 0.5)


def max_wheel(v: float) -> float:
    return min(0.5, 0.2 + 0.45 / (1 + v * 0.12))


def grip_accel(throttle: float, brake: float, mu: float, g: float, floor: float = 0.45, drive: float = 0.45) -> tuple[float, float]:
    a_max = max(floor, mu * g)
    return clamp(throttle * a_max * drive - brake * a_max * 1.2, -a_max, a_max * max(0.55, drive)), a_max


# Off-road longitudinal penalty. Keep identical to plant.ts OFF_ROAD_DRAG_C0 / C1
# and offRoadDrag. A rover that leaves the lane is slower (it should cost time)
# but can still crawl back at full throttle on flat ground.
#
# The old constant 1.35 m/s² was larger than off-road full-throttle accel, so once
# a rover left the road it stopped for good, and at v = 0 it could not yaw either.
# Off-road ax = throttle * aMax * 0.45 with aMax = max(0.45, muOff * g). On Hellas
# (muOff = 0.3, g = 3.71) that is ≈ 0.501 m/s²; minus rolling 0.05, net at v = 0
# is ≈ 0.451 − c0. c0 = 0.2 leaves ≈ +0.25 m/s² (target ≥ +0.2). At speed, c0 +
# c1 |v| plus the existing 0.011 v|v| term caps off-road top speed at ≈ 3.5 m/s
# at full throttle on flat ground. The penalty ramps linearly across the shoulder
# (0 at the lane edge, full at halfWidth + shoulder and beyond).

# Underwood river fords (ground 2): shallow wet crossing. Keep identical to worlds.ts FORD_DIP / FORD_RAMP and
# plant.ts FORD_GRIP / FORD_BLEED / FORD_BLEED_FULL_V (was a 0.28 m dip with square ends, grip x0.32, flat 7 m/s^2).
FORD_DIP = 0.11
FORD_RAMP = 4.0
FORD_GRIP = 0.6
FORD_BLEED = 2.0
FORD_BLEED_FULL_V = 3.0

OFF_ROAD_DRAG_C0 = 0.2
OFF_ROAD_DRAG_C1 = 0.033


def off_road_drag(v: float, dist: float, half_width: float, shoulder: float, c0: float = OFF_ROAD_DRAG_C0,
                  c1: float = OFF_ROAD_DRAG_C1) -> float:
    if dist < half_width:
        return 0.0
    t = min(1.0, (dist - half_width) / max(shoulder, 1e-6))
    return t * (c0 + c1 * abs(v))


def motor(world: World, throttle: float, v: float) -> float:
    """plant.ts motor: moon / europa motor limit, throttle * max(0, 1 - v / vTop); other worlds pass throttle."""
    return throttle if world.v_top is None else throttle * max(0.0, 1 - v / world.v_top)


def lerp_exp(cur: float, target: float, dt: float, tau: float) -> float:
    return cur + (target - cur) * (1 - math.exp(-dt / tau))


def step_car(car: Car, world: World, steer: float, throttle: float, brake: float, dt: float) -> None:
    """plant.ts stepCar with manual=false (how the viewer replays trace.json)."""
    lag = 1 - math.exp(-dt / 0.14)
    target_wheel = clamp(steer, -1, 1) * max_wheel(car.v)
    car.wheel += (target_wheel - car.wheel) * lag
    car.throttle += (clamp(throttle, 0, 1) - car.throttle) * lag
    car.brake += (clamp(brake, 0, 1) - car.brake) * lag

    q = world.project(car.x, car.z)
    h0 = world.height(car.x, car.z)
    mu, _on_road = mu_here(world, q["dist"], h0, q["roadH"], q["ground"])
    cos_t = 1.0
    if world.true_slope:
        fx0, fz0, _, _ = basis(car.yaw)
        eps = 0.8
        grad = (world.height(car.x + fx0 * eps, car.z + fz0 * eps) - world.height(car.x - fx0 * eps, car.z - fz0 * eps)) / (2 * eps)
        cos_t = 1.0 / math.sqrt(1 + grad * grad)
    slope = slope_along(world, car.x, car.z, car.yaw)
    eff_mu = mu * cos_t if world.true_slope else mu
    ax, a_max = grip_accel(motor(world, car.throttle, car.v), car.brake, eff_mu, world.g, world.a_floor, world.drive_frac)
    if world.rollback:
        r = world.rolling
        roll_drag = _sign(car.v) * r if abs(car.v) > 0.02 else clamp(ax + slope, -r, r)
        a = ax + slope - world.air_drag * car.v * abs(car.v) - roll_drag
        ord_ = off_road_drag(car.v, q["dist"], world.half, world.shoulder, world.off_c0, world.off_c1)
        a -= _sign(car.v) * ord_ if abs(car.v) > 0.02 else ord_
        car.v = clamp(car.v + a * dt, -8.0, 1e9)
    else:
        a = ax + slope - world.air_drag * car.v * abs(car.v) - world.rolling
        a -= off_road_drag(car.v, q["dist"], world.half, world.shoulder, world.off_c0, world.off_c1)
        car.v = max(0.0, car.v + a * dt)

    yaw_cmd = (car.v * math.tan(car.wheel)) / world.wheelbase
    a_lat = car.v * yaw_cmd
    lat_max = math.sqrt(max(0.0, a_max * a_max - min(a_max, abs(ax)) ** 2))
    yaw_rate = yaw_cmd
    slip = 0.0
    if abs(a_lat) > lat_max and car.v > 0.4:
        yaw_rate = (_sign(yaw_cmd) * lat_max) / car.v
        slip = (abs(a_lat) - lat_max) / a_max
    car.slip = lerp_exp(car.slip, slip, dt, 0.18)
    if world.rollback and car.v < 0:
        car.v = min(0.0, car.v + car.slip * 5 * dt)
    else:
        car.v = max(0.0, car.v - car.slip * 5 * dt)
    if q["ground"] == 2 and q["dist"] < world.half + 0.4:
        car.v = max(0.0, car.v - FORD_BLEED * min(1.0, car.v / FORD_BLEED_FULL_V) * dt)
    elif q["ground"] == 1 and q["dist"] < world.half:
        car.v = max(0.0, car.v - 1.6 * dt)
    car.yaw += yaw_rate * dt

    fx, fz, lx, lz = basis(car.yaw)
    slide = -(_sign(yaw_cmd) or 1) * car.slip * min(car.v, 12)
    v_adv = car.v * cos_t if world.true_slope else car.v
    car.x += (fx * v_adv + lx * slide) * dt
    car.z += (fz * v_adv + lz * slide) * dt

    q2 = world.project(car.x, car.z)
    if world.wall is not None and q2["dist"] > world.half + world.wall:
        pen = q2["dist"] - (world.half + world.wall)
        sign = _sign(q2["lateral"]) or 1
        car.x -= q2["lx"] * sign * pen
        car.z -= q2["lz"] * sign * pen
        car.v *= max(0.62, 1 - pen * 0.25)
        q2 = world.project(car.x, car.z)

    h = world.height(car.x, car.z)
    rise = h - car.prevH
    bump_rise = rise - max(0.0, q2["roadH"] - q["roadH"]) if world.smooth_bump else rise
    if bump_rise > 0.04:
        vert = bump_rise / dt
        if (not world.rollback) or car.v >= 0:
            car.v = max(0.0, car.v - max(0.0, vert - 1.2) * 0.22)
    fall = car.prevH - h
    drop = max(0.0, q2["roadH"] - h)
    car.bite = max(0.0, car.bite - dt)
    if fall > 0.05 and drop > 0.22 and car.bite <= 0:
        car.v *= clamp(1 - fall * 3.2, 0.62, 1)
        car.bite = 0.75
    car.prevH = h
    car.h = h
    pitch, roll = pitch_at(world, car.x, car.z, car.yaw)
    car.pitch = lerp_exp(car.pitch, pitch, dt, 0.1)
    car.roll = lerp_exp(car.roll, roll, dt, 0.1)
    car.onRoad = q2["dist"] < world.half
    if not (math.isfinite(car.v) and math.isfinite(car.x)):
        raise FloatingPointError(f"plant produced non-finite state for {car.id}")


def _push_circle(car: Car, ox: float, oz: float, rad: float) -> None:
    fx, fz, _, _ = basis(car.yaw)
    along = clamp((ox - car.x) * fx + (oz - car.z) * fz, -BODY, BODY)
    vx = car.x + fx * along - ox
    vz = car.z + fz * along - oz
    d = math.hypot(vx, vz) or 1e-4
    m = rad + SKIN
    if d >= m:
        return
    pen = m - d
    car.x += (vx / d) * pen
    car.z += (vz / d) * pen
    if car.v > 3:
        car.v *= 0.55 if pen > 0.4 else 0.75


def update_progress(car: Car, world: World, time: float) -> None:
    """plant.ts updateProgress, line for line. The viewer marks the lap finished when traveled >= need."""
    q = world.project(car.x, car.z)
    if q["dist"] > 18:
        car.prevS = q["s"]
        return
    length = world.length
    delta = q["s"] - car.prevS
    if delta > length / 2:
        delta -= length
    if delta < -length / 2:
        delta += length
    if q["dist"] > 12 and delta > 0:
        delta = 0.0
    car.traveled += delta
    car.prevS = q["s"]
    if car.finished is None and car.traveled >= car.need:
        car.finished = time


def resolve_solids(car: Car, world: World) -> None:
    for hz in world.solids:
        if hz["kind"] == "log" and hz.get("span") is not None and hz.get("yaw") is not None:
            c, s = math.cos(hz["yaw"]), math.sin(hz["yaw"])
            along = clamp((car.x - hz["x"]) * c + (car.z - hz["z"]) * s, -hz["span"], hz["span"])
            _push_circle(car, hz["x"] + c * along, hz["z"] + s * along, hz["radius"])
        else:
            _push_circle(car, hz["x"], hz["z"], hz["radius"])


def check_port(world: World) -> dict:
    """Compare the Python port with the TypeScript reference values in hellas.json."""
    ref = world.data["check"]
    hmax = 0.0
    idx_bad = 0
    for x, z, h, index, lateral in ref["heights"]:
        hmax = max(hmax, abs(world.height(x, z) - h))
        idx_bad += world.project_index(x, z) != index
    pmax = 0.0
    for run in ref["plant"]:
        st = run["start"]
        car = Car(id=run["id"], x=st["x"], z=st["z"], yaw=st["yaw"], v=st["v"], wheel=st["wheel"],
                  throttle=st["throttle"], brake=st["brake"], pitch=st["pitch"], roll=st["roll"], slip=st["slip"],
                  h=st["h"], prevH=st["prevH"], bite=st["bite"])
        for cmd, want in zip(run["cmds"], run["states"]):
            for _ in range(30):
                step_car(car, world, cmd[0], cmd[1], cmd[2], TICK)
                resolve_solids(car, world)
            got = [car.x, car.z, car.yaw, car.v, car.h, car.pitch, car.roll, car.wheel, car.slip]
            pmax = max(pmax, max(abs(a - b) for a, b in zip(got, want)))
    out = {"height_max_err": hmax, "index_mismatch": idx_bad, "plant_max_err": pmax}
    if hmax > 1e-6 or idx_bad or pmax > 1e-4:
        raise RuntimeError(f"Python port drifted from src/range: {out}")
    return out


# ---------------------------------------------------------------- cameras


@dataclass
class Cam:
    """Pinhole camera on the rover body. fx/fy/cx/cy in output pixels; yaw_deg is left-positive about body up."""
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    yaw_deg: float = 0.0
    forward: float = 0.0
    up: float = 1.45
    pitch_deg: float = 0.0  # down-positive about the camera right axis, after yaw
    left: float = 0.0


def navsim_cam(name: str, width: int, height: int, *, crop_top: int = 0, crop_bottom: int = 0, yaw_deg: float = 0.0,
               forward: float = 0.0, up: float = 1.45, pitch_deg: float = 0.0, left: float = 0.0,
               crop_left: int = 0, crop_right: int = 0) -> Cam:
    """NAVSIM-like 1920x1080 camera (f=1545 px, principal point 960,560), cropped then resized to width x height."""
    src_w, src_h = 1920.0 - crop_left - crop_right, 1080.0 - crop_top - crop_bottom
    sx, sy = width / src_w, height / src_h
    return Cam(name, width, height, 1545.0 * sx, 1545.0 * sy, (960.0 - crop_left) * sx, (560.0 - crop_top) * sy,
               yaw_deg, forward, up,
               pitch_deg, left)


def carla_cam(c) -> Cam:
    """registry.CamSpec with fov_deg > 0: a CARLA sensor.camera.rgb (width x height, horizontal FOV fov_deg, square
    pixels, principal point at the centre: CARLA's K, f = width / (2 tan(fov / 2)), c = (width / 2, height / 2))."""
    if c.crop_top or c.crop_bottom or c.crop_left or c.crop_right:
        raise ValueError(f"{c.name}: a CARLA camera (fov_deg) is rendered whole; the adapter crops")
    f = c.width / (2.0 * math.tan(math.radians(c.fov_deg) / 2.0))
    return Cam(c.name, c.width, c.height, f, f, c.width / 2.0, c.height / 2.0, c.yaw_deg, c.forward, c.up,
               c.pitch_deg, c.left)


def intrinsics_cam(c) -> Cam:
    """registry.CamSpec with explicit intrinsics (fx, fy, cx, cy) at width x height (nuScenes cameras): rendered whole."""
    if c.crop_top or c.crop_bottom or c.crop_left or c.crop_right or c.fov_deg:
        raise ValueError(f"{c.name}: a camera with explicit intrinsics takes no crops and no fov_deg")
    fx, fy, cx, cy = c.intrinsics
    return Cam(c.name, c.width, c.height, fx, fy, cx, cy, c.yaw_deg, c.forward, c.up, c.pitch_deg, c.left)


def rover_cams(rover: str, v2: bool | None = None) -> list[Cam]:
    """The rover's cameras from registry.py (RoverSpec.cams), built with navsim_cam:
    djepa   drive_jepa_features: cam_f0.image[28:-28] -> cv2.resize (512, 256); current and previous frame
    ipad    pad bev_feature_build: cam_b0, cam_f0, cam_l0, cam_r0 at 1920x1080, RandomScale 0.4 -> 768x432 (pad 448)
    sgdrive sgdrive_features: cam_f0 1920x1080 file per history frame -> internvl load_image. Rendered at half size
            and upsampled to 1920x1080 (InternVL tiles at 448 px, so detail above 960x540 never reaches the model).
    ltf     l0 | f0 | r0 stitched to 1024x256, each rendered at its 4x-down share (NAVSIM rig)
    recogdrive  cam_f0 1920x1080 file, current frame only, rendered natively (InternVL 4x2 tiles of 448 px)
    hydra_mdp   l0 | f0 | r0 stitched to 2048x512, each rendered at its 2x-down share (NAVSIM rig)
    diffusiondrive  same cameras as ltf; the LiDAR (RoverSpec.lidar) is lidar.py's ray-cast, see render_frame.
    tcp     three CARLA cameras (1600x900, fov 70; Bench2Drive TCP agent rig), built with carla_cam.
    vad     the six nuScenes cameras at the real nuScenes rig, 1280x720 (RandomScale 0.8), built with intrinsics_cam.
    uniad   the same six cameras at native 1600x900 (no resize), K unscaled.
    v2 (default: SETUP=v2, setup_v2.py): RoverSpec.cams_v2 when the rover has them (djepa, sgdrive: NAVSIM rig)."""
    if rover not in registry.ROVERS:
        raise ValueError(rover)
    if v2 is None:
        import setup_v2

        v2 = setup_v2.is_v2()
    specs = registry.get(rover).cams_v2 if v2 and registry.get(rover).cams_v2 else registry.get(rover).cams
    return [intrinsics_cam(c) if c.intrinsics else carla_cam(c) if c.fov_deg > 0 else navsim_cam(c.name, c.width, c.height, crop_top=c.crop_top, crop_bottom=c.crop_bottom, yaw_deg=c.yaw_deg,
                       forward=c.forward, up=c.up, pitch_deg=c.pitch_deg, left=c.left,
                       crop_left=c.crop_left, crop_right=c.crop_right)
            for c in specs]


def cam_frame(car: Car, cam: Cam):
    """World-frame (x, y up, z) camera origin, optical axis cf, camera-left cl and camera-up for `cam` on `car`:
    body pitch/roll from the car, then camera yaw (left+), offsets forward/left/up on the body, then camera pitch
    (down+). Renderer.rays and sanity.py both use this; pitch_deg=0 and left=0 skip their steps entirely."""
    fx, fz, lx, lz = basis(car.yaw)
    f = np.array([fx, 0.0, fz])
    left = np.array([lx, 0.0, lz])
    up = np.array([0.0, 1.0, 0.0])
    p, r = car.pitch, car.roll  # nose-up and left-side-up positive (plant.ts pitchAt)
    f2 = f * math.cos(p) + up * math.sin(p)
    up2 = up * math.cos(p) - f * math.sin(p)
    left2 = left * math.cos(r) + up2 * math.sin(r)
    up3 = up2 * math.cos(r) - left * math.sin(r)
    a = math.radians(cam.yaw_deg)
    cf = f2 * math.cos(a) + left2 * math.sin(a)
    cl = left2 * math.cos(a) - f2 * math.sin(a)
    origin = np.array([car.x, car.h, car.z]) + up3 * cam.up + f2 * cam.forward
    if cam.left:
        origin = origin + left2 * cam.left
    if cam.pitch_deg:  # tilt the optical axis down about the camera right axis (-cl)
        pc = math.radians(cam.pitch_deg)
        cf, up3 = cf * math.cos(pc) - up3 * math.sin(pc), up3 * math.cos(pc) + cf * math.sin(pc)
    return origin, cf, cl, up3


# ---------------------------------------------------------------- renderer


ACES_IN = np.array([[0.59719, 0.07600, 0.02840], [0.35458, 0.90834, 0.13383], [0.04823, 0.01566, 0.83777]]).T
ACES_OUT = np.array([[1.60475, -0.10208, -0.00327], [-0.53108, 1.10813, -0.07276], [-0.07367, -0.00605, 1.07602]]).T


class Renderer:
    """Ray-marches the Hellas heightfield (+ ellipsoid stand-ins for the viewer's rocks, hills and regolith)."""

    def __new__(cls, world: World, *args, **kwargs):
        # the woods world has its own renderer (woods_scene.WoodsRenderer, a subclass); Hellas is unchanged
        if cls is Renderer and world.spec.get("id") == "underwood":
            import woods_scene

            return super().__new__(woods_scene.WoodsRenderer)
        if cls is Renderer and world.spec.get("id") in ("moon", "europa", "titan", "venus", "hillclimb"):
            import space_scene

            return super().__new__(space_scene.SpaceRenderer)
        return super().__new__(cls)

    def __init__(self, world: World, cache: Path, device: str | None = None, res: float = 0.25,
                 look: str | None = None) -> None:
        import torch

        self.torch = torch
        self.world = world
        self.look = look or LOOK
        if self.look not in LOOKS:
            raise ValueError(f"MARS_LOOK must be one of {', '.join(LOOKS)}, not {self.look!r}")
        self.nasa = self.look in ("nasa", "nasa_v2")  # nasa_v2 = nasa sky, fog and shading + the extra ground layers
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        spec = world.spec
        self.horizon = hex_linear(spec["horizon"])
        self.zenith = hex_linear(spec["zenith"])
        self.sun_color = hex_linear(spec["sunColor"])
        sun = np.asarray(spec["sun"], dtype=np.float64)
        self.sun_dir = sun / np.linalg.norm(sun)
        self.fog = spec["fog"]
        self.exposure = spec["exposure"]
        # view.ts setWorld(): scene.fog colour. Classic = world.horizon (linear THREE.Color), nasa = raw display values.
        self.fog_color = np.asarray(NASA["fog"]) if self.nasa else self.horizon
        # view.ts skyAzOffset(): photo azimuth = world atan2(z, x) + offset, so the photo sun sits over world.sun
        self.az_off = NASA["sun_az_photo"] - math.degrees(math.atan2(self.sun_dir[2], self.sun_dir[0]))
        self.res = res
        self.reach = world.half + world.shoulder + 8  # view.ts corridor reach (road mesh, tile 6)
        self._grid(cache)
        self._texture()
        self.props = world.props

    def _grid(self, cache: Path) -> None:
        torch = self.torch
        w = self.world
        pad = 70.0  # view.ts terrain(): sample bounds + 70 m
        x0, x1 = w.s["x"].min() - pad, w.s["x"].max() + pad
        z0, z1 = w.s["z"].min() - pad, w.s["z"].max() + pad
        nx = int(math.ceil((x1 - x0) / self.res)) + 1
        nz = int(math.ceil((z1 - z0) / self.res)) + 1
        path = cache / f"{w.spec.get('id', 'hellas')}_grid_{w.digest}_{self.res}.npz"
        if path.exists():
            blob = np.load(path)
            h, lateral, road_h = blob["h"], blob["lateral"], blob["roadH"]
        else:
            t0 = time.time()
            xs = x0 + np.arange(nx) * self.res
            zs = z0 + np.arange(nz) * self.res
            X, Z = np.meshgrid(xs, zs)
            h = np.empty((nz, nx), np.float32)
            lateral = np.empty((nz, nx), np.float32)
            road_h = np.empty((nz, nx), np.float32)
            for j in range(0, nz, 256):
                f = w.fields_v(X[j:j + 256], Z[j:j + 256])
                h[j:j + 256], lateral[j:j + 256], road_h[j:j + 256] = f["h"], f["lateral"], f["roadH"]
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, h=h, lateral=lateral, roadH=road_h)
            print(f"[mars] baked {nx}x{nz} height grid in {time.time() - t0:.1f}s -> {path}", flush=True)
        self.x0, self.z0, self.nx, self.nz = float(x0), float(z0), nx, nz
        # view.ts vertex shading: corridor (|lat| < reach) and terrain bowls darken where the ground drops below the road
        dist = np.abs(lateral)
        drop = road_h - h
        bowl_c = np.where(drop > 0.08, np.minimum(1.0, (drop - 0.08) * 1.15), 0.0)
        lip = np.where(h > road_h + 0.08, 0.18, 0.0)
        shade_c = np.maximum(0.04, 1 - bowl_c * 0.96 + lip)
        bowl_t = np.where(drop > 0.12, np.minimum(0.62, (drop - 0.12) * 0.55), 0.0)
        shade_t = np.maximum(0.28, 1 - bowl_t * 0.85)
        shade = np.where(dist < self.reach, shade_c, shade_t)
        dev = self.device
        self.H = torch.from_numpy(h.astype(np.float32)).to(dev)
        self.L = torch.from_numpy(lateral.astype(np.float32)).to(dev)
        self.S = torch.from_numpy(shade.astype(np.float32)).to(dev)
        gz, gx = np.gradient(h.astype(np.float64), self.res)
        self.GX = torch.from_numpy(gx.astype(np.float32)).to(dev)
        self.GZ = torch.from_numpy(gz.astype(np.float32)).to(dev)
        self.hmax = float(h.max())
        self.hmin = float(h.min())

    def _pyramid(self, lin: np.ndarray) -> list:
        """GPU-style mip chain (2x2 box), level 0 first."""
        levels = [lin.astype(np.float32)]
        while levels[-1].shape[0] > 1:
            a = levels[-1]
            levels.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
        return [self.torch.from_numpy(np.ascontiguousarray(t)).to(self.device) for t in levels]

    def _texture(self) -> None:
        if self.nasa:
            self._texture_nasa()
            if self.look == "nasa_v2":
                self._texture_v2()
            return
        torch = self.torch
        from PIL import Image

        img = np.asarray(Image.open(TEXTURE).convert("RGB"), dtype=np.float64) / 255.0
        lin = srgb_to_linear(img)
        # view.ts rust(): moss correction then * (1.22, 0.7, 0.5), applied to the linear diffuse colour
        moss = lin[..., 1] - np.maximum(lin[..., 0], lin[..., 2])
        k = np.clip(moss * 8.0, 0, 1)[..., None]
        lin = lin * (1 - k) + lin * np.array([1.15, 0.62, 0.45]) * k
        lin = lin * np.array([1.22, 0.7, 0.5])
        levels = [lin.astype(np.float32)]
        while levels[-1].shape[0] > 1:
            a = levels[-1]
            levels.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
        self.tex = [torch.from_numpy(np.ascontiguousarray(t)).to(self.device) for t in levels]
        self.tex_size = img.shape[0]

    def _texture_nasa(self) -> None:
        """view.ts dress() nasa look: map (sRGB -> linear, no rust tint), normalMap (raw), sky + band (raw, no mips)."""
        from PIL import Image

        def load(path: Path, mode: str) -> np.ndarray:
            return np.asarray(Image.open(path).convert(mode), dtype=np.float64) / 255.0

        self.sets = {}
        for key in ("terrain", "road"):
            name = NASA[key]
            alb = srgb_to_linear(load(GROUND_DIR / f"{name}_diff.jpg", "RGB"))
            nor = load(GROUND_DIR / f"{name}_nor.png", "RGB")
            rough = load(GROUND_DIR / f"{name}_rough.jpg", "L")[..., None]
            self.sets[key] = (self._pyramid(alb), self._pyramid(nor), self._pyramid(rough))
        self.tex_size = self.sets["terrain"][0][0].shape[0]
        self.sky_img = self.torch.from_numpy(load(SKY_DIR / "mars_sky.jpg", "RGB").astype(np.float32)).to(self.device)
        band = np.dstack([load(SKY_DIR / "mars_horizon.jpg", "RGB"), load(SKY_DIR / "mars_horizon_a.png", "L")])
        self.band_img = self.torch.from_numpy(band.astype(np.float32)).to(self.device)
        self.gain = self.torch.tensor(NASA["albedo_gain"], device=self.device, dtype=self.torch.float32)
        sh = json.loads(SHADING_JSON.read_text())
        T = lambda a: self.torch.tensor(a, device=self.device, dtype=self.torch.float32)  # noqa: E731
        self.sh_rough, self.sh_el = T(sh["rough"]), T(sh["view_el"])
        self.sh_env_d, self.sh_env_s, self.sh_kd = T(sh["env_diffuse"]), T(sh["env_spec"]), T(sh["sun_kd"])

    def _texture_v2(self) -> None:
        """view.ts dressNasaV2(): the stacked layer atlases become array textures, each layer with its own mip chain
        (albedo sRGB -> linear; normal RGB and roughness raw, packed as RGBA in the viewer). Splat a (dust, sand,
        bedrock) and b (pebble, macro) are LinearFilter textures without mips, clamped to the edge."""
        from PIL import Image

        def load(name: str, mode: str) -> np.ndarray:
            a = np.asarray(Image.open(GROUND_DIR / name).convert(mode), dtype=np.float64) / 255.0
            return a[..., None] if a.ndim == 2 else a

        diff, nor, rough = load("mars_v2_diff.jpg", "RGB"), load("mars_v2_nor.png", "RGB"), load("mars_v2_rough.jpg", "L")
        n = diff.shape[1]
        self.v2_layers = []
        for i in range(len(NASA_V2["layers"])):
            rows = slice(i * n, (i + 1) * n)
            self.v2_layers.append((self._pyramid(srgb_to_linear(diff[rows])), self._pyramid(nor[rows]), self._pyramid(rough[rows])))
        self.v2_size = n
        T = lambda a: self.torch.from_numpy(np.ascontiguousarray(a).astype(np.float32)).to(self.device)  # noqa: E731
        sb = load("mars_v2_splat_b.png", "RGB")
        self.v2_splat = T(np.concatenate([load("mars_v2_splat_a.png", "RGB"), sb[..., 0:1]], -1))  # dust sand bedrock pebble
        self.v2_macro = T(sb[..., 1:2])
        r = NASA_V2["splat_res"]
        h, w = self.v2_splat.shape[:2]
        # u = (x - ox) / sw: texel i centre at x0 + r * i (x0 = the height grid origin, view.ts terrain() bounds)
        self.v2_ox, self.v2_oz = self.x0 - 0.5 * r, self.z0 - 0.5 * r
        self.v2_sw, self.v2_sh = w * r, h * r

    # ---- sampling helpers
    def _bilinear(self, grid, x, z):
        torch = self.torch
        gx = (x - self.x0) / self.res
        gz = (z - self.z0) / self.res
        gx = gx.clamp(0, self.nx - 1.001)
        gz = gz.clamp(0, self.nz - 1.001)
        i = gx.floor().long()
        j = gz.floor().long()
        fx = gx - i
        fz = gz - j
        a = grid[j, i]
        b = grid[j, i + 1]
        c = grid[j + 1, i]
        d = grid[j + 1, i + 1]
        return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz

    def _inside(self, x, z):
        return (x >= self.x0) & (x <= self.x0 + (self.nx - 1) * self.res) & (z >= self.z0) & (z <= self.z0 + (self.nz - 1) * self.res)

    def _tex(self, u, v, level, pyr=None):
        """Trilinear lookup, RepeatWrapping, three.js flipY (v=0 is the bottom row)."""
        torch = self.torch
        pyr = self.tex if pyr is None else pyr
        out = torch.zeros(u.shape + (pyr[0].shape[-1],), device=self.device)
        lv = level.clamp(0, len(pyr) - 1.0)
        l0 = lv.floor().long()
        fr = (lv - l0)[:, None]
        for L in range(len(pyr)):
            m = l0 == L
            if not m.any():
                continue
            a = self._tex_level(pyr[L], u[m], v[m])
            b = self._tex_level(pyr[min(L + 1, len(pyr) - 1)], u[m], v[m])
            out[m] = a * (1 - fr[m]) + b * fr[m]
        return out

    def _tex_level(self, t, u, v):
        size = t.shape[0]
        px = (u - u.floor()) * size - 0.5
        py = (1 - (v - v.floor())) * size - 0.5
        i = px.floor().long()
        j = py.floor().long()
        fx = (px - i)[:, None]
        fy = (py - j)[:, None]
        i0, i1 = i % size, (i + 1) % size
        j0, j1 = j % size, (j + 1) % size
        return (t[j0, i0] * (1 - fx) + t[j0, i1] * fx) * (1 - fy) + (t[j1, i0] * (1 - fx) + t[j1, i1] * fx) * fy

    def _tex_clamp(self, t, u, v):
        """Bilinear, LinearFilter without mips, ClampToEdge on both axes, flipY (v=0 is the bottom row)."""
        h, w = t.shape[0], t.shape[1]
        px = (u * w - 0.5).clamp(0, w - 1)
        py = ((1 - v) * h - 0.5).clamp(0, h - 1)
        i = px.floor().long()
        j = py.floor().long()
        fx = (px - i)[:, None]
        fy = (py - j)[:, None]
        i1 = (i + 1).clamp(max=w - 1)
        j1 = (j + 1).clamp(max=h - 1)
        return (t[j, i] * (1 - fx) + t[j, i1] * fx) * (1 - fy) + (t[j1, i] * (1 - fx) + t[j1, i1] * fx) * fy

    def _equirect(self, t, u, v):
        """Bilinear, LinearFilter without mips, wrapS repeat, wrapT clamp-to-edge, flipY (v=0 bottom row)."""
        h, w = t.shape[0], t.shape[1]
        px = (u - u.floor()) * w - 0.5
        py = ((1 - v) * h - 0.5).clamp(0, h - 1)
        i = px.floor().long()
        j = py.floor().long()
        fx = (px - i)[:, None]
        fy = (py - j)[:, None]
        i0, i1 = i % w, (i + 1) % w
        j0, j1 = j.clamp(0, h - 1), (j + 1).clamp(0, h - 1)
        return (t[j0, i0] * (1 - fx) + t[j0, i1] * fx) * (1 - fy) + (t[j1, i0] * (1 - fx) + t[j1, i1] * fx) * fy

    def _sky_nasa(self, ds):
        """view.ts dome + band ShaderMaterials (nasa look): sky photo, then the horizon band composited over it."""
        torch = self.torch
        el = torch.rad2deg(torch.asin(ds[:, 1].clamp(-1, 1)))
        az = torch.rad2deg(torch.atan2(ds[:, 2], ds[:, 0])) + self.az_off
        u = (az + 180.0) / 360.0
        col = self._equirect(self.sky_img, u, 0.5 + el / 180.0)
        top, bot = NASA["band_el"]
        inb = (el <= top) & (el >= bot)
        if inb.any():
            b = self._equirect(self.band_img, u[inb], (el[inb] - bot) / (top - bot))
            a = b[:, 3:4]
            col[inb] = b[:, :3] * a + col[inb] * (1 - a)
        return col

    # ---- camera rays
    def rays(self, car: Car, cam: Cam):
        torch = self.torch
        origin, cf, cl, up3 = cam_frame(car, cam)
        u = (torch.arange(cam.width, device=self.device, dtype=torch.float64) + 0.5 - cam.cx) / cam.fx
        v = (torch.arange(cam.height, device=self.device, dtype=torch.float64) + 0.5 - cam.cy) / cam.fy
        V, U = torch.meshgrid(v, u, indexing="ij")
        T = lambda a_: torch.tensor(a_, device=self.device, dtype=torch.float64)  # noqa: E731
        d = T(cf)[None, None] + U[..., None] * (-T(cl))[None, None] - V[..., None] * T(up3)[None, None]
        d = d / d.norm(dim=-1, keepdim=True)
        return T(origin).float(), d.reshape(-1, 3).float()

    # ---- render
    def render(self, car: Car, cam: Cam) -> np.ndarray:
        torch = self.torch
        o, d = self.rays(car, cam)
        n = d.shape[0]
        t_hit = self._march(o, d)
        t_prop, n_prop, c_prop = self._props(o, d, car, t_hit)
        use_prop = t_prop < t_hit
        t = torch.where(use_prop, t_prop, t_hit)
        hit = torch.isfinite(t)
        color = torch.zeros(n, 3, device=self.device)
        # sky dome (ShaderMaterial: no tone mapping, no colour-space conversion, no fog)
        hor = torch.tensor(self.horizon, device=self.device, dtype=torch.float32)
        zen = torch.tensor(self.zenith, device=self.device, dtype=torch.float32)
        sund = torch.tensor(self.sun_dir, device=self.device, dtype=torch.float32)
        sunc = torch.tensor(self.sun_color, device=self.device, dtype=torch.float32)
        sky = ~hit
        if sky.any() and self.nasa:
            color[sky] = self._sky_nasa(d[sky]).clamp(0, 1)
        elif sky.any():
            ds = d[sky]
            hh = ds[:, 1].clamp(0, 1)
            s = (hh / 0.62).clamp(0, 1)
            s = s * s * (3 - 2 * s)
            col = hor * (1 - s[:, None]) + zen * s[:, None]
            dot = (ds @ sund).clamp(min=0)
            col = col + sunc * (dot ** 1200 * 1.4)[:, None] + sunc * (dot ** 5 * 0.28)[:, None]
            color[sky] = col.clamp(0, 1)
        if hit.any():
            th = t[hit]
            dh = d[hit]
            p = o + th[:, None] * dh
            terr = ~use_prop[hit]
            albedo = torch.zeros_like(p)
            normal = torch.zeros_like(p)
            rough = torch.ones(p.shape[0], device=self.device)  # props: roughness 1 in the nasa shading
            if terr.any():
                pt = p[terr]
                x, z = pt[:, 0], pt[:, 2]
                gx = self._bilinear(self.GX, x, z)
                gz = self._bilinear(self.GZ, x, z)
                nrm = torch.stack([-gx, torch.ones_like(gx), -gz], 1)
                nrm = nrm / nrm.norm(dim=1, keepdim=True)
                lat = self._bilinear(self.L, x, z)
                shade = self._bilinear(self.S, x, z)
                footprint = th[terr] / min(cam.fx, cam.fy) / (dh[terr] * nrm).sum(1).abs().clamp(min=0.12)
                if self.nasa:
                    alb, nrm, rgh = self._ground_nasa(x, z, lat, footprint, nrm)
                    alb = alb * shade[:, None]
                    rough[terr] = rgh
                else:
                    tile = torch.where(lat.abs() < self.reach, 6.0, 7.0)
                    level = torch.log2((footprint * self.tex_size / tile).clamp(min=1.0))
                    alb = self._tex(x / tile, z / tile, level) * shade[:, None]
                # view.ts offsetStrip: painted edge lines at |lat| = halfWidth - 0.55, 0.16 m wide, colour 0xe6e0d6
                paint = torch.tensor(hex_linear("#e6e0d6"), device=self.device, dtype=torch.float32)
                edge = (lat.abs() - (self.world.half - 0.55)).abs()
                cover = ((0.08 + footprint * 0.5 - edge) / footprint.clamp(min=1e-3)).clamp(0, 1)
                alb = alb * (1 - cover[:, None]) + paint * cover[:, None]
                albedo[terr] = alb
                normal[terr] = nrm
            if (~terr).any():
                albedo[~terr] = c_prop[hit][~terr]
                normal[~terr] = n_prop[hit][~terr]
            # MeshStandardMaterial, rough dielectric: sun (5.2, physically based, /pi) + hemisphere (0.55) + room env
            ndl = (normal @ sund).clamp(min=0)
            hemi_sky = torch.tensor(hex_linear("#f0b090"), device=self.device, dtype=torch.float32)
            hemi_gnd = torch.tensor(hex_linear("#9a4528"), device=self.device, dtype=torch.float32)
            wsky = (0.5 * normal[:, 1] + 0.5)[:, None]
            hemi = (hemi_gnd * (1 - wsky) + hemi_sky * wsky) * 0.55
            if self.nasa:
                radiance = self._shade_nasa(albedo, normal, rough, -dh, sund, sunc, hemi)
            else:  # classic: unchanged legacy approximation, so classic frames match main bit for bit
                irr = sunc * (5.2 * ndl)[:, None] + hemi + 0.45 * math.pi  # room environment as a flat ambient
                radiance = albedo * irr / math.pi
            ldr = self._aces(radiance)
            srgb = torch.where(ldr <= 0.0031308, ldr * 12.92, 1.055 * ldr.clamp(min=1e-8) ** (1 / 2.4) - 0.055)
            fogf = (1 - torch.exp(-((self.fog * th) ** 2)))[:, None]
            fogc = torch.tensor(self.fog_color, device=self.device, dtype=torch.float32)
            color[hit] = srgb * (1 - fogf) + fogc * fogf
        img = (color.clamp(0, 1) * 255 + 0.5).to(torch.uint8).reshape(cam.height, cam.width, 3)
        return img.cpu().numpy()

    def _ground_nasa(self, x, z, lat, footprint, nrm):
        """view.ts applyNasa(): terrain mesh = terrain set at tile 7; corridor mesh (|lat| < reach) = road set at tile
        6 mixed into the terrain set (uv * 6/7) by smoothstep(road_blend) on |lat| past halfWidth. Albedo * gain
        (MeshStandardMaterial.color), tangent-space normal map through three's derivative TBN (getTangentFrame)."""
        torch = self.torch
        tpyr_a, tpyr_n, tpyr_r = self.sets["terrain"]
        rpyr_a, rpyr_n, rpyr_r = self.sets["road"]
        lv7 = torch.log2((footprint * self.tex_size / 7.0).clamp(min=1.0))
        lv6 = torch.log2((footprint * self.tex_size / 6.0).clamp(min=1.0))
        a_t = self._tex(x / 7.0, z / 7.0, lv7, tpyr_a)
        n_t = self._tex(x / 7.0, z / 7.0, lv7, tpyr_n)
        r_t = self._tex(x / 7.0, z / 7.0, lv7, tpyr_r)
        v2 = None
        if self.look == "nasa_v2":
            v2 = self._layers_v2(x, z, footprint)
            S, la, ln, lr = v2
            n_t = self._nor_v2(n_t, ln, S, 1.0, 1 - S + NASA_V2["detail"] * S)
            a_t, r_t = a_t * (1 - S) + la, r_t * (1 - S) + lr
        dist = lat.abs()
        corridor = dist < self.reach
        lo, hi = NASA["road_blend"]
        s = ((dist - (self.world.half + lo)) / (hi - lo)).clamp(0, 1)
        w_terr = torch.where(corridor, s * s * (3 - 2 * s), torch.ones_like(s))[:, None]
        alb, mapn, rough = a_t, n_t, r_t
        if corridor.any():
            c = corridor
            a_r = self._tex(x[c] / 6.0, z[c] / 6.0, lv6[c], rpyr_a)
            n_r = self._tex(x[c] / 6.0, z[c] / 6.0, lv6[c], rpyr_n)
            r_r = self._tex(x[c] / 6.0, z[c] / 6.0, lv6[c], rpyr_r)
            if v2 is not None:
                k = NASA_V2["road_k"]
                S, la, ln, lr = (t[c] for t in v2)
                a_r, r_r = a_r * (1 - k * S) + k * la, r_r * (1 - k * S) + k * lr
                n_r = self._nor_v2(n_r, ln, S, k, 1 - 0.5 * k * S)
            alb, mapn, rough = alb.clone(), mapn.clone(), rough.clone()
            alb[c] = a_r * (1 - w_terr[c]) + a_t[c] * w_terr[c]
            mapn[c] = n_r * (1 - w_terr[c]) + n_t[c] * w_terr[c]
            rough[c] = r_r * (1 - w_terr[c]) + r_t[c] * w_terr[c]
        if self.look == "nasa_v2":  # view.ts: diffuseColor *= macro after the map mix (terrain and corridor meshes)
            m = self._tex_clamp(self.v2_macro, (x - self.v2_ox) / self.v2_sw, (z - self.v2_oz) / self.v2_sh)
            lo, hi = NASA_V2["macro"]
            alb = alb * (lo + (hi - lo) * m)
        if v2 is None:
            mapn = mapn * 2 - 1  # v2: already decoded by _nor_v2
        ns = NASA["normal_scale"]
        mx, my, mz = mapn[:, 0:1] * ns, mapn[:, 1:2] * ns, mapn[:, 2:3]
        ex = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        ez = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        T = ex[None] - nrm[:, 0:1] * nrm  # surface gradient of u = x / tile (direction; scale cancels below)
        B = ez[None] - nrm[:, 2:3] * nrm  # surface gradient of v = z / tile
        k = torch.maximum((T * T).sum(1, keepdim=True), (B * B).sum(1, keepdim=True)).rsqrt()
        n = (T * k) * mx + (B * k) * my + nrm * mz
        n = n / n.norm(dim=1, keepdim=True)
        return alb * self.gain, n, rough[:, 0]

    def _nor_v2(self, base, ln, S, k, keep):
        """view.ts nasa_v2 normals, returned decoded (* 2 - 1). The layers' relief adds to the base set's relief instead of
        averaging with it: xy = (2 base - 1) * keep + k * (2 ln - S) (ln is the splat-weighted sum, so 2 ln - S is the
        weighted sum of decoded layer normals), z = (base * (1 - k S) + k ln) * 2 - 1. keep is 1 - S + detail * S for the terrain
        set and 1 - k S / 2 for the corridor set."""
        xy = (base[:, :2] * 2 - 1) * keep + k * (ln[:, :2] * 2 - S)
        z = (base[:, 2:3] * (1 - k * S) + k * ln[:, 2:3]) * 2 - 1
        return self.torch.cat([xy, z], 1)

    def _layers_v2(self, x, z, footprint):
        """view.ts layersV2 (GLSL): splat weights w_i (S = sum) and the weighted layer sums sum_i w_i * layer_i, each layer
        sampled at world xz / tile_i (array texture, own mip level). The terrain set then mixes as set * (1 - S) + sum,
        the corridor's road set as set * (1 - k S) + k sum. Raw normals are mixed before the * 2 - 1 decode."""
        torch = self.torch
        sp = self._tex_clamp(self.v2_splat, (x - self.v2_ox) / self.v2_sw, (z - self.v2_oz) / self.v2_sh)
        n = x.shape[0]
        la = torch.zeros(n, 3, device=self.device)
        ln = torch.zeros(n, 3, device=self.device)
        lr = torch.zeros(n, 1, device=self.device)
        for i, tile in enumerate(NASA_V2["tiles"]):
            w = sp[:, i:i + 1]
            on = w[:, 0] > 0
            if not on.any():
                continue
            pa, pn, pr = self.v2_layers[i]
            lv = torch.log2((footprint[on] * self.v2_size / tile).clamp(min=1.0))
            u, v = x[on] / tile, z[on] / tile
            la[on] += w[on] * self._tex(u, v, lv, pa)
            ln[on] += w[on] * self._tex(u, v, lv, pn)
            lr[on] += w[on] * self._tex(u, v, lv, pr)
        return sp.sum(1, keepdim=True), la, ln, lr

    def _table(self, tab, rough, el):
        """Bilinear lookup in a viewer_shading.json table [rough][view_el], clamped at the edges."""
        torch = self.torch

        def axis(grid, v):
            v = v.clamp(grid[0], grid[-1])
            i = (torch.searchsorted(grid, v.contiguous()) - 1).clamp(0, len(grid) - 2)
            f = (v - grid[i]) / (grid[i + 1] - grid[i])
            return i, f

        ri, rf = axis(self.sh_rough, rough)
        ei, ef = axis(self.sh_el, el)
        a = tab[ri, ei] * (1 - ef) + tab[ri, ei + 1] * ef
        b = tab[ri + 1, ei] * (1 - ef) + tab[ri + 1, ei + 1] * ef
        return a * (1 - rf) + b * rf

    def _shade_nasa(self, albedo, normal, rough, view, sund, sunc, hemi):
        """MeshStandardMaterial (metalness 0) under the Hellas lights, as the viewer renders it. Sun: Lambert * kd +
        three's BRDF_GGX (F_Schlick f0 0.04, V_GGX_SmithCorrelated, D_GGX) with a 5% multi-scatter allowance; hemisphere:
        Lambert * kd; RoomEnvironment PMREM: measured irradiance and specular tables (probe.mjs). Returns linear radiance."""
        torch = self.torch
        nv = (normal * view).sum(1).clamp(1e-4, 1.0)
        el = torch.rad2deg(torch.asin(nv))
        kd = self._table(self.sh_kd, rough, el)[:, None]
        ei = NASA["env_intensity"]  # view.ts MARS_NASA.envIntensity -> material.envMapIntensity (scales both terms)
        env_d = self._table(self.sh_env_d, rough, el)[:, None] * ei
        env_s = self._table(self.sh_env_s, rough, el)[:, None] * ei
        ndl = (normal @ sund).clamp(min=0)
        hv = sund[None] + view
        hv = hv / hv.norm(dim=1, keepdim=True)
        nh = (normal * hv).sum(1).clamp(0, 1)
        vh = (view * hv).sum(1).clamp(0, 1)
        a = rough.clamp(min=0.045) ** 2
        a2 = a * a
        F = 0.04 + 0.96 * (1 - vh) ** 5
        gv = ndl * torch.sqrt(a2 + (1 - a2) * nv * nv)
        gl = nv * torch.sqrt(a2 + (1 - a2) * ndl * ndl)
        vis = 0.5 / (gv + gl).clamp(min=1e-6)
        D = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
        spec_sun = (F * vis * D * ndl * 5.2 * 1.05)[:, None] * sunc
        diffuse = albedo * (kd * (sunc * (5.2 * ndl)[:, None] + hemi) / math.pi + env_d)
        return diffuse + env_s + spec_sun

    def _aces(self, c):
        torch = self.torch
        c = c * (self.exposure / 0.6)
        c = c @ torch.tensor(ACES_IN.T, device=self.device, dtype=torch.float32)
        a = c * (c + 0.0245786) - 0.000090537
        b = c * (0.983729 * c + 0.4329510) + 0.238081
        c = a / b
        c = c @ torch.tensor(ACES_OUT.T, device=self.device, dtype=torch.float32)
        return c.clamp(0, 1)

    def _march(self, o, d, t_near: float = 0.3, t_far: float = 800.0, iters: int = 420):
        torch = self.torch
        n = d.shape[0]
        t_out = torch.full((n,), float("inf"), device=self.device)
        idx = torch.arange(n, device=self.device)
        t = torch.full((n,), t_near, device=self.device)
        t_prev = t.clone()
        dd = d
        for _ in range(iters):
            if idx.numel() == 0:
                break
            p = o + t[:, None] * dd
            inside = self._inside(p[:, 0], p[:, 2])
            h = self._bilinear(self.H, p[:, 0], p[:, 2])
            dy = p[:, 1] - h
            below = inside & (dy < 0)
            if below.any():
                lo, hi = t_prev[below], t[below]
                db = dd[below]
                for _ in range(8):  # bisection refine between the last point above and the first point below
                    mid = 0.5 * (lo + hi)
                    pm = o + mid[:, None] * db
                    under = pm[:, 1] < self._bilinear(self.H, pm[:, 0], pm[:, 2])
                    hi = torch.where(under, mid, hi)
                    lo = torch.where(under, lo, mid)
                t_out[idx[below]] = 0.5 * (lo + hi)
            gone = (t > t_far) | ((p[:, 1] > self.hmax) & (dd[:, 1] >= 0)) | (~inside & self._leaving(p, dd))
            keep = ~(below | gone)
            idx, t, dd, dy, t_prev = idx[keep], t[keep], dd[keep], dy[keep], t[keep]
            step = torch.maximum(dy.clamp(min=0) * 0.45, 0.004 * t + 0.01)
            step = torch.where(dy > self.hmax - self.hmin + 1, dy.clamp(max=60.0), step)
            t = t + step
        return t_out

    def scan_lidar(self, car: Car) -> np.ndarray:
        """Ray-cast NAVSIM merged LiDAR (lidar.py) into this world: (N, 3) float32, NAVSIM ego frame."""
        import lidar

        return lidar.scan(self, car)

    def _leaving(self, p, d):
        x1 = self.x0 + (self.nx - 1) * self.res
        z1 = self.z0 + (self.nz - 1) * self.res
        return ((p[:, 0] < self.x0) & (d[:, 0] <= 0)) | ((p[:, 0] > x1) & (d[:, 0] >= 0)) | \
               ((p[:, 2] < self.z0) & (d[:, 2] <= 0)) | ((p[:, 2] > z1) & (d[:, 2] >= 0))

    def _props(self, o, d, car: Car, t_terrain):
        torch = self.torch
        n = d.shape[0]
        best = torch.full((n,), float("inf"), device=self.device)
        nrm = torch.zeros(n, 3, device=self.device)
        col = torch.zeros(n, 3, device=self.device)
        reach = {"hill": 1e9, "rock": 220.0, "stone": 160.0, "regolith": 60.0}
        oc = o.cpu().numpy()
        keep = [p for p in self.props if math.hypot(p["x"] - oc[0], p["z"] - oc[2]) < reach[p["kind"]]]
        for p in keep:
            c = torch.tensor([p["x"], p["y"], p["z"]], device=self.device, dtype=torch.float32)
            r = torch.tensor([p["rx"], p["ry"], p["rz"]], device=self.device, dtype=torch.float32)
            oo = (o - c) / r
            dd = d / r
            a = (dd * dd).sum(1)
            b = 2 * (dd * oo).sum(1)
            cc = (oo * oo).sum() - 1
            disc = b * b - 4 * a * cc
            m = disc > 0
            if not m.any():
                continue
            tt = torch.full((n,), float("inf"), device=self.device)
            tt[m] = (-b[m] - disc[m].sqrt()) / (2 * a[m])
            win = m & (tt > 0.05) & (tt < best) & (tt < t_terrain + 0.02)
            if not win.any():
                continue
            best[win] = tt[win]
            ph = o + tt[win][:, None] * d[win]
            g = (ph - c) / (r * r)
            nrm[win] = g / g.norm(dim=1, keepdim=True)
            col[win] = torch.tensor(p["color"], device=self.device, dtype=torch.float32)
        return best, nrm, col


LIDAR_KEY = "lidar_pc"  # frame dict entry: (N, 3) float32 ray-cast NAVSIM merged LiDAR, NAVSIM ego frame (lidar.py)


def render_frame(renderer, car: Car, cams: list[Cam], lidar_kind: str = "") -> dict:
    """One NAVSIM frame: every camera image, plus the synthesized LiDAR cloud when the rover's registry entry asks
    for one (RoverSpec.lidar)."""
    if hasattr(renderer, "render_cams"):  # woods: all cameras of the frame in one pass (woods_scene.py)
        frame = renderer.render_cams(car, cams)
    else:
        frame = {cam.name: renderer.render(car, cam) for cam in cams}
    if lidar_kind:
        if lidar_kind != "navsim_merged":
            raise ValueError(f"unknown lidar kind {lidar_kind!r}")
        frame[LIDAR_KEY] = renderer.scan_lidar(car)
    return frame


def lidar_bev_image(points: np.ndarray, split: float = 0.2, half: float = 32.0, ppm: int = 4) -> np.ndarray:
    """Top-down view of a NAVSIM-ego cloud for the saved frames (forward up, left on the left, +-32 m): points above
    `split` (what the TransFuser BEV histogram reads) white, scaled by count (5 = full); the rest dim grey."""
    n = int(2 * half * ppm)
    img = np.zeros((n, n, 3), np.uint8)
    if len(points):
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        r = np.floor((half - x) * ppm).astype(int)
        c = np.floor((half - y) * ppm).astype(int)
        ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        low = ok & (z <= split)
        img[r[low], c[low]] = 60
        hi = ok & (z > split)
        cnt = np.zeros((n, n))
        np.add.at(cnt, (r[hi], c[hi]), 1)
        m = cnt > 0
        img[m] = (80 + 175 * np.minimum(cnt[m], 5) / 5).astype(np.uint8)[:, None]
    mid = n // 2
    img[mid - 2:mid + 2, mid - 1:mid + 1] = (255, 60, 40)  # the ego
    return img


def save_frame_images(frame: dict, frames_dir: Path, stem: str, width: int = 384) -> list[str]:
    """Save a frame's camera PNGs (and the LiDAR as <stem>_lidar_bev.png); returns the file names."""
    names = []
    for name, data in frame.items():
        if name == LIDAR_KEY:
            dest = frames_dir / f"{stem}_lidar_bev.png"
            save_png(lidar_bev_image(data), dest)
        else:
            dest = frames_dir / f"{stem}_{name}.png"
            save_png(data, dest, width=width)
        names.append(dest.name)
    return names


def save_png(img: np.ndarray, path: Path, width: int | None = None) -> None:
    from PIL import Image

    im = Image.fromarray(img)
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--cache", type=Path, default=JOB / "cache" / "mars")
    args = ap.parse_args()
    world = World()
    if args.check or args.sample:
        print(json.dumps(check_port(world)))
    if args.sample:
        r = Renderer(world, args.cache)
        for rover in registry.names():
            car = Car.spawn(world, rover)
            for cam in rover_cams(rover):
                t0 = time.time()
                img = r.render(car, cam)
                save_png(img, args.sample / f"{rover}_{cam.name}_{cam.width}x{cam.height}.png")
                print(f"{rover} {cam.name} {cam.width}x{cam.height} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
