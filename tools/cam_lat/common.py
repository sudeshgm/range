"""R3.3 camera-only lateral offset / heading study: shared helpers (CPU only, no GPU, no model, no change to any lap code).

Everything here imports the existing Mars sim (gpu_jobs/mars-three) READ-ONLY. SETUP=v3 MODE=mars is forced before the import so
the renderer, rig and road-height interpolation are exactly the v3 lap setup. Physics / hellas.json are not touched.

Conventions (same as probe_grid.py and the lap traces):
  lat   metres, + = car is LEFT of the centreline (direction of travel), - = right
  head  degrees, yaw minus road tangent, + = car turned LEFT
  body frame for the estimator: x forward, y left, z up, origin = the ego origin (the rover's x, z) on the ground.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ["SETUP"] = "v3"
os.environ["MODE"] = "mars"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, always
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # the box is shared: idle OpenMP threads must not spin (inflates CPU seconds)
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("CAMLAT_THREADS", "4"))

REPO = Path(__file__).resolve().parents[2]
JOB = REPO / "gpu_jobs" / "mars-three"
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import numpy as np  # noqa: E402

CAM_NAME = "cam_f0"  # the NAVSIM front camera of the v3 rig (hydra_mdp / ltf / ... all render it at the same pose)
DATA = Path(os.environ.get("CAMLAT_DATA", "/workspace/r33-data"))  # frames are big: kept out of git
OUT = REPO / "tools" / "cam_lat" / "results"
BLOCKS = 24  # the loop is cut into 24 blocks of s; test poses live in even blocks, training poses in odd ones


def load_sim():
    """(ms, world, renderer, cam, pg). Same construction as probe_grid.main() (v3: road_h_interp, NAVSIM rig)."""
    import mars_scene as ms
    import probe_grid as pg
    import setup_v2

    assert setup_v2.is_v3(), "SETUP=v3 expected"
    world = ms.World()
    ms.check_port(world)
    world.road_h_interp = True
    renderer = ms.Renderer(world, JOB / "cache" / "mars")
    assert str(renderer.device) == "cpu", renderer.device
    cams = ms.rover_cams("hydra_mdp", setup_v2.is_v2())
    cam = [c for c in cams if c.name == CAM_NAME][0]
    return ms, world, renderer, cam, pg


# ------------------------------------------------------------------ estimator camera model (rig numbers only)

def rig_numbers(cam) -> dict:
    """Everything the estimator may know about the camera: intrinsics and the mounting on the body (registry NAVSIM_RIG
    via mars_scene.Cam). Nothing about the pose."""
    return dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, yaw_deg=cam.yaw_deg, pitch_deg=cam.pitch_deg,
                forward=cam.forward, left=cam.left, up=cam.up, width=cam.width, height=cam.height)


def pixel_rays_body(rig: dict, u: np.ndarray, v: np.ndarray, dpitch_deg: float = 0.0, droll_deg: float = 0.0):
    """Unit-less ray directions in the BODY frame (x fwd, y left, z up) for pixel indices (u, v) (pixel centre = index + 0.5,
    as mars_scene.Renderer.rays), and the camera origin in the body frame. The body is assumed level (dpitch = droll = 0)
    unless a pitch / roll correction is passed (nose-up +, left-side-up +, as mars_scene.Car)."""
    a = math.radians(rig["yaw_deg"])
    pc = math.radians(rig["pitch_deg"])
    f = np.array([1.0, 0.0, 0.0]); l = np.array([0.0, 1.0, 0.0]); up = np.array([0.0, 0.0, 1.0])
    cf = f * math.cos(a) + l * math.sin(a)
    cl = l * math.cos(a) - f * math.sin(a)
    cf, up_c = cf * math.cos(pc) - up * math.sin(pc), up * math.cos(pc) + cf * math.sin(pc)
    U = (np.asarray(u, float) + 0.5 - rig["cx"]) / rig["fx"]
    V = (np.asarray(v, float) + 0.5 - rig["cy"]) / rig["fy"]
    d = cf[None] + U[:, None] * (-cl)[None] - V[:, None] * up_c[None]
    o = np.array([rig["forward"], rig["left"], rig["up"]])
    if dpitch_deg or droll_deg:  # body rotated by (pitch, roll) relative to the level ground: rotate rays and origin
        p, r = math.radians(dpitch_deg), math.radians(droll_deg)
        # nose-up pitch p about +y(left) axis... a nose-up body: f -> f cos p + up sin p ; left-side-up roll r about x
        Rp = np.array([[math.cos(p), 0, -math.sin(p)], [0, 1, 0], [math.sin(p), 0, math.cos(p)]])
        Rr = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        R = Rp @ Rr  # mars_scene.cam_frame: roll about the body x axis, then pitch about the left axis
        d = d @ R.T
        o = R @ o
    return d, o


def ground_points(rig: dict, u, v, dpitch_deg: float = 0.0, droll_deg: float = 0.0):
    """Intersect the pixel rays with the flat ground z = 0 of the body frame: (N, 2) x, y (ego frame, metres) and a mask of
    rays that hit the ground in front of the camera."""
    d, o = pixel_rays_body(rig, u, v, dpitch_deg, droll_deg)
    ok = d[:, 2] < -1e-6
    t = np.where(ok, -o[2] / np.where(ok, d[:, 2], -1.0), np.nan)
    p = o[None] + t[:, None] * d
    return p[:, :2], ok & (t > 0)


def row_for_depth(rig: dict, depth_cam: float) -> float:
    """Image row of the flat-ground point at forward distance depth_cam from the camera (level body)."""
    ang = math.atan2(rig["up"], depth_cam)  # below the horizontal
    below_axis = ang - math.radians(rig["pitch_deg"])
    return rig["cy"] + rig["fy"] * math.tan(below_axis) - 0.5


# ------------------------------------------------------------------ truth and sampling

def sample_poses(world, n: int, seed: int, parity: int, lat_max: float = 5.0, head_max: float = 10.0) -> list[dict]:
    """n poses stratified in s over the blocks of the given parity (0 = test blocks, 1 = training blocks), lat ~ U(-lat_max,
    lat_max), heading ~ U(-head_max, head_max) deg. s is snapped to a centreline sample (as probe_grid.make_car)."""
    rng = np.random.default_rng(seed)
    blk = world.length / BLOCKS
    blocks = [b for b in range(BLOCKS) if b % 2 == parity]
    per = n / len(blocks)
    out = []
    k = 0
    for bi, b in enumerate(blocks):
        cnt = int(round((bi + 1) * per)) - int(round(bi * per))
        for j in range(cnt):
            s = (b + (j + rng.random()) / cnt) * blk
            out.append(dict(k=k, s_req=float(s), lat=float(rng.uniform(-lat_max, lat_max)),
                            head=float(rng.uniform(-head_max, head_max)), block=b))
            k += 1
    return out


def road_curvature_deg_per_m(world, i: int, span: float = 20.0) -> float:
    pg_road_yaw = lambda j: math.atan2(-float(world.s["tx"][j]), -float(world.s["tz"][j]))  # noqa: E731
    s_arr = world.s["s"]
    tgt = (float(s_arr[i]) + span) % world.length
    j = int(np.argmin(np.abs(s_arr - tgt)))
    return math.degrees(math.remainder(pg_road_yaw(j) - pg_road_yaw(i), 2 * math.pi)) / span


class CpuMeter:
    def __init__(self):
        self.c0, self.w0 = time.process_time(), time.time()

    def lap(self):
        return time.process_time() - self.c0, time.time() - self.w0


def project_ground(rig: dict, xy: np.ndarray, dpitch_deg: float = 0.0, droll_deg: float = 0.0):
    """Inverse of ground_points for a level body: ego-frame ground points (N, 2) -> pixel index coordinates (u, v) and a front mask."""
    a = math.radians(rig["yaw_deg"]); pc = math.radians(rig["pitch_deg"])
    f = np.array([1.0, 0.0, 0.0]); l = np.array([0.0, 1.0, 0.0]); up = np.array([0.0, 0.0, 1.0])
    cf = f * math.cos(a) + l * math.sin(a)
    cl = l * math.cos(a) - f * math.sin(a)
    cf, up_c = cf * math.cos(pc) - up * math.sin(pc), up * math.cos(pc) + cf * math.sin(pc)
    o = np.array([rig["forward"], rig["left"], rig["up"]])
    R = np.eye(3)
    if dpitch_deg or droll_deg:  # same tilt convention as pixel_rays_body
        p, r_ = math.radians(dpitch_deg), math.radians(droll_deg)
        Rp = np.array([[math.cos(p), 0, -math.sin(p)], [0, 1, 0], [math.sin(p), 0, math.cos(p)]])
        Rr = np.array([[1, 0, 0], [0, math.cos(r_), -math.sin(r_)], [0, math.sin(r_), math.cos(r_)]])
        R = Rp @ Rr
    q = (np.concatenate([xy, np.zeros((len(xy), 1))], 1) - (R @ o)[None]) @ R  # (P - R o) in the body frame = R^T (P - R o)
    depth = q @ cf
    ok = depth > 0.3
    d = np.where(ok, depth, 1.0)
    u = rig["cx"] + rig["fx"] * (q @ (-cl)) / d - 0.5
    v = rig["cy"] - rig["fy"] * (q @ up_c) / d - 0.5
    return np.stack([u, v], 1), ok
