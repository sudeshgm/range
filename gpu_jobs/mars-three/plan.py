"""Plans in one frame, and the frame / time conversions every adapter shares.

Canonical plan frame = NAVSIM ego frame at the model call: x forward, y left, heading left-positive (rad), metres.
Times are seconds after the call; t = 0 (the ego itself, pose 0,0,0) is implicit and never part of `poses`.
Plant (world) frame, as mars_scene / plant.ts: forward = (-sin yaw, -cos yaw), left = (-cos yaw, sin yaw), yaw grows
when turning left.

Nothing here invents a pose: interpolation only, between poses the model gave (and the ego at t = 0), and never past
the model's last pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

NAVSIM_DT = 0.5  # the three NAVSIM planners predict 8 poses at 0.5 s


@dataclass
class Plan:
    """trajectory: (1, N, 3) float tensor of (x, y, heading) in the call's ego frame; poses at times dt, 2 dt, ..."""
    trajectory: torch.Tensor
    dt: float = NAVSIM_DT
    frame: str = "navsim_ego"
    heading_source: str = "model"
    meta: dict = field(default_factory=dict)

    @property
    def poses(self) -> int:
        return int(self.trajectory.shape[-2])

    @property
    def horizon(self) -> float:
        return self.dt * self.poses

    def pose_at(self, t: float) -> list[float]:
        return pose_at(self.trajectory, t, self.dt)


def pose_at(trajectory: torch.Tensor, t: float, dt: float = NAVSIM_DT) -> list[float]:
    """Linear interpolation of the predicted ego-frame trajectory (poses at dt, 2 dt, ... s) at time t, from the ego
    (0, 0, 0) at t = 0; clamped to [0, last pose] (no extrapolation)."""
    traj = trajectory[0].double().tolist()
    times = [0.0] + [dt * (k + 1) for k in range(len(traj))]
    poses = [[0.0, 0.0, 0.0]] + traj
    t = min(max(t, 0.0), times[-1])
    for k in range(1, len(times)):
        if t <= times[k] + 1e-9:
            u = (t - times[k - 1]) / (times[k] - times[k - 1])
            return [a + (b - a) * u for a, b in zip(poses[k - 1], poses[k])]
    return poses[-1]


def basis(yaw: float) -> tuple[float, float, float, float]:
    """Plant frame: forward = (-sin yaw, -cos yaw), left = (-cos yaw, sin yaw); yaw grows when turning left."""
    return -math.sin(yaw), -math.cos(yaw), -math.cos(yaw), math.sin(yaw)


def ego_to_world(anchor: tuple[float, float, float], pose: list[float]) -> list[float]:
    """Ego-frame pose (x forward, y left, heading) of the anchor frame -> world (x, z, yaw)."""
    fx, fz, lx, lz = basis(anchor[2])
    return [anchor[0] + pose[0] * fx + pose[1] * lx, anchor[1] + pose[0] * fz + pose[1] * lz,
            anchor[2] + pose[2]]


def world_to_ego(car, target: list[float]) -> list[float]:
    """World (x, z, yaw) -> pose in the rover's current ego frame."""
    fx, fz, lx, lz = basis(car.yaw)
    dx, dz = target[0] - car.x, target[1] - car.z
    return [dx * fx + dz * fz, dx * lx + dz * lz, math.remainder(target[2] - car.yaw, 2 * math.pi)]


# ---------------------------------------------------------------- converters for models outside NAVSIM (tested, unused
# by the three current rovers)

def offsets_to_absolute(offsets: list[list[float]]) -> list[list[float]]:
    """Per-step displacements (VAD-style ego_fut_preds) -> cumulative positions."""
    out, x, y = [], 0.0, 0.0
    for dx, dy, *_ in offsets:
        x, y = x + dx, y + dy
        out.append([x, y])
    return out


def nusc_lidar_to_navsim(points: list[list[float]]) -> list[list[float]]:
    """nuScenes LiDAR-frame planning points (x right, y forward; VAD/UniAD) -> NAVSIM ego (x forward, y left)."""
    return [[p[1], -p[0]] for p in points]


def derive_heading(xy: list[list[float]]) -> list[list[float]]:
    """Add a heading from the path tangent (from the ego at the origin) to x, y points that have none. Marked
    heading_source='derived_tangent' by the caller; the first segment starts at the ego (0, 0)."""
    out, px, py, prev = [], 0.0, 0.0, 0.0
    for x, y in xy:
        dx, dy = x - px, y - py
        h = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else prev
        out.append([x, y, h])
        px, py, prev = x, y, h
    return out


def resample(times: list[float], poses: list[list[float]], dt: float) -> tuple[list[float], list[list[float]]]:
    """Resample a plan given at arbitrary increasing `times` (> 0) onto dt, 2 dt, ... up to the last given time (never
    beyond it). Heading is unwrapped before interpolating."""
    if not times or any(b <= a for a, b in zip(times, times[1:])) or times[0] <= 0:
        raise ValueError("times must be positive and strictly increasing")
    unwrapped, prev = [], 0.0
    for p in poses:
        h = prev + math.remainder(p[2] - prev, 2 * math.pi)
        unwrapped.append([p[0], p[1], h])
        prev = h
    src_t = [0.0] + list(times)
    src_p = [[0.0, 0.0, 0.0]] + unwrapped
    n = int(math.floor(times[-1] / dt + 1e-9))
    out_t, out_p = [], []
    for k in range(1, n + 1):
        t = dt * k
        for j in range(1, len(src_t)):
            if t <= src_t[j] + 1e-9:
                u = (t - src_t[j - 1]) / (src_t[j] - src_t[j - 1])
                out_p.append([a + (b - a) * u for a, b in zip(src_p[j - 1], src_p[j])])
                break
        out_t.append(t)
    return out_t, out_p
