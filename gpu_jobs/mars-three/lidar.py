"""Synthesized NAVSIM merged LiDAR for the Mars scene (ray-cast, never zeros, never a learned stand-in).

NAVSIM's `lidar_pc` is nuPlan's MergedPointCloud: five LiDARs merged into one cloud in the ego frame (OpenScene
metadata lidar2ego = identity; x forward, y left, z up, origin at the rear-axle centre, ~0.35 m above the ground:
the real ground returns sit at z = -0.34..-0.37). The five sensors below were fitted (scipy least squares, every
ring's elevation constant in the sensor frame) on a real stationary NAVSIM frame: OpenScene v1.1 mini,
log 2021.06.28.16.29.11_veh-38_01415_01821, MergedPointCloud/1de570a38c5050fb.pcd (ego speed 0; 92,100 points;
per-ring elevation residual 0.000 deg on all five sensors). Fields: lidar_info 0..4, ring.
  id  origin (ego, m)            roll/pitch/yaw (deg)    rings  what it looks like
  0   (1.53, 0.00, 1.595)        roof, 40 rings -16.1..+14.9 deg
  1   (2.537, 0.861, 1.068)      front-left, 40 rings -24.5..+6.4 deg
  2   (2.526, -0.88, 1.056)      front-right, 40 rings -24.9..+6.1 deg
  3   (-1.1, -0.257, 0.578)      rear, 20 rings
  4   (4.012, -0.017, 0.012)     front bumper, 20 rings
Azimuth step 0.4 deg (median spacing of the real returns). Azimuth coverage per sensor (1-deg bins with returns in
any of 10 real frames of that log, split into rings below / from -3 deg) masks the rays the vehicle body blocks.
Not modelled: motion distortion of a moving sweep, intensity, beam divergence, dropouts. Range cap 250 m (the real
cloud reaches ~220 m; the TransFuser BEV only reads +-32 m).

scan(renderer, car) casts these rays into the same world the cameras see (Renderer._march heightfield + _props
ellipsoids) from the rover's body frame (mars_scene.cam_frame axes, ego origin NAVSIM_EGO_ORIGIN_HEIGHT above the
ground) and returns the hits as an (N, 3) float32 array in the NAVSIM ego frame.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

import registry

AZ_STEP_DEG = 0.4
MAX_RANGE_M = 250.0
LOW_RING_DEG = -3.0
SOURCE = ("OpenScene v1.1 mini 2021.06.28.16.29.11_veh-38_01415_01821 MergedPointCloud/1de570a38c5050fb.pcd "
          "(stationary), fitted sensor origins / attitudes / ring elevations")
# (id, origin xyz ego m, roll/pitch/yaw deg (extrinsic xyz), ring elevations deg, azimuth intervals deg for rings
#  below LOW_RING_DEG, azimuth intervals for the other rings); azimuth in the sensor frame, x forward, left positive
NAVSIM_LIDARS = (
    (0, (1.53, 0.0, 1.595), (-0.34, -0.246, -2.625),
     (-16.109, -14.541, -12.947, -11.983, -11.007, -10.025, -9.033, -8.035, -7.038, -6.037, -5.702, -5.367, -5.032,
      -4.696, -4.36, -4.025, -3.688, -3.351, -3.014, -2.677, -2.339, -2.002, -1.665, -1.327, -0.989, -0.651, -0.313,
      0.025, 0.363, 0.701, 1.039, 1.377, 1.714, 2.052, 3.064, 4.747, 7.42, 10.075, 12.354, 14.906),
     ((-180, -179), (-176, 180)), ((-180, 180),)),
    (1, (2.537, 0.861, 1.068), (-0.346, -0.54, -0.611),
     (-24.511, -21.729, -18.503, -15.75, -13.548, -11.618, -9.664, -8.675, -7.676, -7.011, -6.346, -5.677, -5.343,
      -5.009, -4.673, -4.337, -4.002, -3.665, -3.328, -2.992, -2.655, -2.318, -1.981, -1.643, -1.305, -0.968, -0.63,
      -0.292, 0.046, 0.384, 0.722, 1.06, 1.398, 1.736, 2.074, 2.411, 3.086, 3.76, 4.769, 6.445),
     ((-86, 179),), ((-180, -177), (-103, 180))),
    (2, (2.526, -0.88, 1.056), (-0.064, -0.397, -17.797),
     (-24.902, -22.12, -18.894, -16.14, -13.938, -12.008, -10.054, -9.065, -8.066, -7.401, -6.736, -6.067, -5.733,
      -5.399, -5.063, -4.727, -4.392, -4.055, -3.718, -3.382, -3.045, -2.708, -2.371, -2.033, -1.695, -1.358, -1.02,
      -0.682, -0.344, -0.006, 0.332, 0.67, 1.008, 1.346, 1.684, 2.021, 2.696, 3.37, 4.379, 6.055),
     ((-163, 110),), ((-166, 118), (173, 174))),
    (3, (-1.1, -0.257, 0.578), (-0.476, -0.393, -0.454),
     (-18.933, -13.974, -12.05, -9.929, -8.103, -7.107, -6.105, -5.101, -4.094, -3.084, -2.409, -1.732, -1.057,
      -0.381, -0.044, 0.293, 0.969, 1.644, 1.984, 2.996),
     ((-180, -98), (95, 180)), ((-180, -99), (96, 180))),
    (4, (4.012, -0.017, 0.012), (-0.199, 0.832, 3.806),
     (-24.621, -13.658, -9.777, -6.291, -4.283, -3.273, -2.262, -1.25, -0.996, -0.743, -0.489, -0.236, 0.018, 0.271,
      0.524, 0.778, 1.031, 1.285, 1.538, 1.792),
     ((-113, -112), (-111, -110), (-109, 122), (124, 128)), ((-101, 99),)),
)
# Real ground returns of that frame, per sensor / ring: (ring, returns, median horizontal range from the sensor m);
# ground = |z + 0.37| < 0.08. test_diffusiondrive.py checks the fitted rays reproduce them on a flat plane.
REAL_GROUND_RINGS = {0: ((0, 432, 6.831), (1, 447, 7.572), (2, 423, 8.543), (3, 278, 9.256)),
                     1: ((0, 189, 3.164), (1, 196, 3.641), (2, 218, 4.366), (3, 255, 5.227)),
                     2: ((0, 430, 3.057), (1, 442, 3.483), (2, 470, 4.126), (3, 508, 4.895))}


def rotation(rpy_deg) -> np.ndarray:
    """scipy Rotation.from_euler('xyz', rpy) (extrinsic x, then y, then z) as a matrix: sensor -> ego."""
    r, p, y = (math.radians(v) for v in rpy_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _in(az: np.ndarray, intervals) -> np.ndarray:
    keep = np.zeros(az.shape, bool)
    for a, b in intervals:
        keep |= (az >= a) & (az < b)
    return keep


@lru_cache(maxsize=1)
def rays() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Per sensor: (origin (3,), unit directions (M, 3), ring index (M,)) in the NAVSIM ego frame."""
    out = []
    az_all = np.arange(-180.0 + AZ_STEP_DEG / 2, 180.0, AZ_STEP_DEG)
    for _id, origin, rpy, elev, low_mask, high_mask in NAVSIM_LIDARS:
        R = rotation(rpy)
        dirs, rings = [], []
        for k, e in enumerate(elev):
            az = az_all[_in(az_all, low_mask if e < LOW_RING_DEG else high_mask)]
            el, a = math.radians(e), np.radians(az)
            d = np.stack([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.full_like(a, math.sin(el))], 1)
            dirs.append(d @ R.T)
            rings.append(np.full(len(az), k))
        out.append((np.array(origin, dtype=np.float64), np.concatenate(dirs), np.concatenate(rings)))
    return tuple(out)


def ego_axes(car):
    """World (x, y up, z) ego origin and its forward / left / up axes, exactly as mars_scene.cam_frame builds the
    camera rig (body pitch and roll included)."""
    import mars_scene as ms

    origin, f, left, up = ms.cam_frame(car, ms.Cam(name="ego", width=1, height=1, fx=1.0, fy=1.0, cx=0.0, cy=0.0,
                                                    up=registry.NAVSIM_EGO_ORIGIN_HEIGHT))
    return origin, f, left, up


def scan(renderer, car) -> np.ndarray:
    """Ray-cast the five NAVSIM LiDARs from `car` into the renderer's world -> (N, 3) float32 hits, NAVSIM ego frame."""
    torch = renderer.torch
    o_w, f, left, up = ego_axes(car)
    E = np.stack([f, left, up], 1)  # ego (x, y, z) -> world
    pts = []
    for origin, dirs, _ in rays():
        o = torch.tensor(o_w + E @ origin, device=renderer.device, dtype=torch.float32)
        d = torch.tensor(dirs @ E.T, device=renderer.device, dtype=torch.float32)
        t = renderer._march(o, d)
        t_prop, _, _ = renderer._props(o, d, car, t)
        t = torch.minimum(t, t_prop).cpu().numpy().astype(np.float64)
        hit = np.isfinite(t) & (t <= MAX_RANGE_M)
        pts.append(origin[None] + t[hit, None] * dirs[hit])
    return np.concatenate(pts).astype(np.float32)


def mirror(points: np.ndarray) -> np.ndarray:
    """Left-right mirror of an ego-frame cloud (y -> -y), for sanity.py's mirror test."""
    out = np.array(points, dtype=np.float32, copy=True)
    out[:, 1] *= -1
    return out
