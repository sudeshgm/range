"""R3.1 mirror-average test-time augmentation (MIRROR_AVG=1, round1.py, hydra_mdp): every model call is run twice, once
normally and once on the horizontally mirrored scene, and the two plans are averaged. It uses what the model already gets
(cameras, ego status, turn command) and nothing else: no route, goal, centreline or map.

The mirrored call (mirror_frame / mirror_ego), on the NAVSIM rig the hydra_mdp stitch reads (l0 | f0 | r0):
  cameras   every image flipped left-right; cam_l0 and cam_r0 swap places (the flipped right camera is what a left camera
            sees in the mirrored world); cam_f0 stays in the middle. The crops (416 columns off both sides of l0 / r0) and the
            principal point (960 of 1920) are symmetric, so a flipped r0 has exactly l0's geometry.
  command   LEFT <-> RIGHT swapped (index 0 <-> 2 of [left, straight, right, unknown]); STRAIGHT / UNKNOWN stay.
  ego       velocity (vx, vy) -> (vx, -vy), acceleration (ax, ay) -> (ax, -ay), history poses [x, y, yaw] -> [x, -y, -yaw]
            (+ y is left: lateral and yaw components change sign; hydra_mdp reads only command, velocity, acceleration).
            An ego key this module does not know (e.g. a route target point) is refused, not passed through.
The mirrored plan is mirrored back (y -> -y, heading -> -heading) and averaged with the plain one:

    x = (x_a + x_b) / 2,   y = (y_a + y_b') / 2,   heading = h_a + wrap(h_b' - h_a) / 2   (circular mean of the two headings)

where b' is the mirrored-back plan. The heading is the mean of the two plans' own headings (not re-derived from the averaged
chords: hydra's headings differ from its chords by up to ~0.5 deg per segment, which gov.py already accounts for), so an
input whose mirror image is itself gives back the plain plan bit for bit, and a plan that is already symmetric is unchanged.
Per call it logs (extra["mavg"]): the plan's end lateral raw / mirrored-back / averaged, max |raw - averaged| lateral and
heading over the plan, both passes' forward seconds, the second pass's selected index, and both 40-pose plans.
Stacking with GOV=1 (gov.Governor wraps this wrapper): the average first, then the cap.
Nothing here computes steer, throttle or brake; infer.py / tracking.py track the (averaged) plan as before."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

CAM_L, CAM_R = "cam_l0", "cam_r0"
EGO_KEYS = {"command", "velocity", "acceleration", "history"}


def mirror_frame(frame: dict) -> dict:
    """One NAVSIM frame (camera name -> HxWx3 uint8 array) as seen in the mirrored world."""
    if (CAM_L in frame) != (CAM_R in frame):
        raise ValueError("MIRROR_AVG: cam_l0 and cam_r0 must come as a pair")
    out = {}
    for name, img in frame.items():
        if not name.startswith("cam_"):
            raise ValueError(f"MIRROR_AVG: frame entry {name!r} is not a camera image (LiDAR rovers are not mirrored)")
        src = {CAM_L: CAM_R, CAM_R: CAM_L}.get(name, name)
        out[name] = np.ascontiguousarray(np.asarray(frame[src])[:, ::-1])
    return out


def mirror_ego(ego: dict) -> dict:
    unknown = set(ego) - EGO_KEYS
    if unknown:
        raise ValueError(f"MIRROR_AVG: ego status has {sorted(unknown)}, which has no defined mirror image")
    cmd = [float(v) for v in ego["command"]]
    if len(cmd) != 4:
        raise ValueError(f"MIRROR_AVG: command {cmd} is not [left, straight, right, unknown]")
    out = dict(ego)
    out["command"] = [cmd[2], cmd[1], cmd[0], cmd[3]]
    for key in ("velocity", "acceleration"):
        if key in ego:
            vx, vy = ego[key]
            out[key] = [vx, -vy]
    if "history" in ego:  # past ego poses in the current ego frame [x, y, yaw]: the same mirror as a plan pose
        out["history"] = [[x, -y, -yaw] for x, y, yaw in ego["history"]]
    return out


def mirror_plan(traj: torch.Tensor) -> torch.Tensor:
    """(1, N, 3) x, y, heading -> the mirror image: y and heading negated."""
    out = traj.clone()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def average_plans(a: torch.Tensor, b_back: torch.Tensor) -> torch.Tensor:
    """x, y: mean; heading: a + wrap(b - a) / 2 (exactly a when the two agree). Computed in float64, returned as a."""
    p, q = a.double(), b_back.double()
    d = q[..., 2] - p[..., 2]
    wrapped = torch.where(d.abs() <= math.pi, d, torch.remainder(d + math.pi, 2 * math.pi) - math.pi)
    h = p[..., 2] + 0.5 * wrapped
    avg = torch.stack([0.5 * (p[..., 0] + q[..., 0]), 0.5 * (p[..., 1] + q[..., 1]), h], dim=-1)
    return avg.to(dtype=a.dtype, device=a.device)


def _r(traj: torch.Tensor) -> list:
    return [[round(v, 4) for v in pose] for pose in traj[0].double().tolist()]


class MirrorAvg:
    """Wraps call_planner(history, ego) -> (trajectory, plan_dt, extra, provenance) (infer.run_mars; probe_grid.py wraps
    adapter.step the same way). Returns the averaged plan; the first pass's extra and provenance, plus extra["mavg"]."""

    def __init__(self, call) -> None:
        self.call = call
        self.n = 0
        self.forward_first_s = 0.0
        self.forward_mirror_s = 0.0
        self.max_abs_dy: list[float] = []
        self.last_raw: torch.Tensor | None = None   # the latest call's plain plan and mirrored-back plan, unrounded
        self.last_back: torch.Tensor | None = None

    def __call__(self, history, ego: dict):
        t0 = time.time()
        raw, dt, extra, prov = self.call(history, ego)
        t1 = time.time()
        raw_m, dt_m, extra_m, _ = self.call([mirror_frame(f) for f in history], mirror_ego(ego))
        t2 = time.time()
        if tuple(raw.shape) != tuple(raw_m.shape) or dt != dt_m or raw.dim() != 3:
            raise RuntimeError(f"MIRROR_AVG: plans differ in layout {tuple(raw.shape)} {dt} vs {tuple(raw_m.shape)} {dt_m}")
        back = mirror_plan(raw_m)
        avg = average_plans(raw, back)
        dy = (raw[0, :, 1].double() - avg[0, :, 1].double()).abs()
        dh = (raw[0, :, 2].double() - avg[0, :, 2].double()).abs()
        rec = {"lat_end_raw_m": round(float(raw[0, -1, 1]), 4), "lat_end_mirror_back_m": round(float(back[0, -1, 1]), 4),
               "lat_end_avg_m": round(float(avg[0, -1, 1]), 4), "max_abs_dlat_raw_vs_avg_m": round(float(dy.max()), 4),
               "max_abs_dheading_raw_vs_avg_deg": round(math.degrees(float(dh.max())), 4),
               "forward_first_s": round(t1 - t0, 3), "forward_mirror_s": round(t2 - t1, 3),
               "selected_index_mirror": extra_m.get("selected_index") if isinstance(extra_m, dict) else None,
               "plan_raw": _r(raw), "plan_mirror_back": _r(back)}
        self.last_raw, self.last_back = raw, back
        self.n += 1
        self.forward_first_s += t1 - t0
        self.forward_mirror_s += t2 - t1
        self.max_abs_dy.append(float(dy.max()))
        return avg, dt, {**extra, "mavg": rec}, prov

    def summary(self) -> dict:
        d = sorted(self.max_abs_dy)
        return {"calls": self.n, "forward_first_pass_s": round(self.forward_first_s, 1),
                "forward_mirror_pass_s": round(self.forward_mirror_s, 1),
                "max_abs_dlat_raw_vs_avg_m_p50_max": [round(d[len(d) // 2], 4), round(d[-1], 4)] if d else None}


def fields(calls: list, mirror: "MirrorAvg") -> dict:
    """Keys added to mars_<tag>.json and the manifest entry when MIRROR_AVG=1."""
    recs = [c["mavg"] for c in calls if c.get("mavg")]
    ends = lambda k: [r[k] for r in recs]  # noqa: E731
    mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
    return {"mirror_avg": 1,
            "mirror_avg_label": "R3.1 mirror-average (method; plan = mean of the plain and the mirrored-back mirrored-scene plan)",
            "mirror_avg_summary": {**mirror.summary(), "mean_lat_end_raw_m": mean(ends("lat_end_raw_m")),
                                   "mean_lat_end_mirror_back_m": mean(ends("lat_end_mirror_back_m")),
                                   "mean_lat_end_avg_m": mean(ends("lat_end_avg_m"))}}
