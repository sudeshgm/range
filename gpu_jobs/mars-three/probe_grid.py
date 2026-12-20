#!/usr/bin/env python3
"""R2.1(b) static pose-grid probe for hydra_mdp (Idea Creator's range_iter/ROUNDS.md), CPU only, no driving.

The planner is shown the Hellas scene as it would see it at a synthetic pose and the plan is measured, so the
restoring response (plan heading against lateral offset and heading error), the RIGHT-vs-STRAIGHT over-turn by station
and the speed effect can be read off without a lap:

  s        route arc length of the pose (nearest centreline sample, hellas.json s)
  lat      lateral offset from the centreline, metres, + = LEFT of the direction of travel, - = right (same as the traces)
  head     heading error, degrees, yaw minus the road tangent, + = turned LEFT
  cmd      the turn command fed to the model: STRAIGHT [0,1,0,0] or RIGHT [0,0,1,0] (what is shown is exactly what is
           fed; the route rule's own command at that pose is logged as natural_cmd for reference, it is not used)
  v        ego speed, m/s, straight ahead, acceleration 0, yaw rate 0

Inputs are built like setup_v2's warm start: cameras rendered by the normal SETUP=v3 renderer (NAVSIM rig, the v3 road
height interpolation, car pitch / roll from the terrain), ego status = velocity (v, 0), acceleration 0 and a constant
velocity history 0.5 s apart along the rover's own heading. Cameras + ego status + command only: no route, goal or
centreline information reaches the model. The centreline is used only to PLACE the pose and, afterwards, to log the
road's curvature next to the plan's.

Per point it logs: plan heading at +1 s (in the ego frame, and relative to the road tangent = ego + heading error),
mean and peak plan curvature over the first 2 s of the plan (deg/m, + = left, - = right; mean = heading change /
arc length over 2 s, peak = largest |heading change| / arc over 0.5 s windows), the road's mean curvature over the same
arc length, their ratio, and the CPU seconds (render / forward / process CPU). Output: out/probe_grid/<tag>.json and .csv
plus a markdown summary (<tag>.md). Rewritten every few points; a restarted run resumes from the CSV.

  SETUP=v3 PROBE_PRESET=smoke|reduced|full  python3 gpu_jobs/mars-three/probe_grid.py        (ROVER=<name> picks the rover, default hydra_mdp; any other rover writes to out/probe_grid[_mavg][_gov]_<rover>/)
  PROBE_PRESET=auto (default): time the first point, run the full 324-point grid when it fits PROBE_BUDGET_H (default 2 h of
  CPU), else the reduced grid. PROBE_S / PROBE_LAT / PROBE_HEAD / PROBE_CMD / PROBE_V (comma lists, cmd = STRAIGHT,RIGHT)
  override the full grid's axes. PROBE_TAG names the output (default <preset>), PROBE_MAX_POINTS caps the run (testing).

  Opt-in R2.3 check (default behaviour unchanged): PROBE_GOV=1 [PROBE_GOV_KMAX=<deg/m>, default 1.5] passes each plan
  through gov.py's curvature governor (the same call infer.py's GOV=1 makes) and measures the GOVERNED plan; the
  ungoverned plan's numbers are logged next to it as raw_* columns. Output then goes to out/probe_grid_gov/. PROBE_PRESET=slice
  is the 20-point R2.3 slice (s 100 / 200; lat -4, 0, 4 at heading 0; heading -10 / +10 at lat 0; STRAIGHT and RIGHT; v 4).

  Opt-in R3.1 check: PROBE_MIRROR=1 runs every point twice (mirror_avg.py: the plain forward and the forward on the mirrored
  frame + mirrored ego / command) and measures the average of the two plans (mirrored back); the plain and mirrored-back plans'
  numbers are logged as plain_* / back_* / mavg_* columns. With PROBE_GOV=1 as well the cap is applied to the average (the same
  order as infer.py's MIRROR_AVG=1 GOV=1). Output: out/probe_grid_mavg/ (mirror alone), out/probe_grid_mavg_gov/ (both)."""

from __future__ import annotations

import csv
import itertools
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch

JOB = Path(__file__).resolve().parent
if str(JOB) not in sys.path:
    sys.path.insert(0, str(JOB))

import mars_scene as ms  # noqa: E402
import plan as plan_mod  # noqa: E402
import registry  # noqa: E402
import route  # noqa: E402
import setup_v2  # noqa: E402

ROVER = os.environ.get("ROVER", "").strip() or "hydra_mdp"  # default hydra_mdp: the old results reproduce
HYDRA_DEFAULT = ROVER == "hydra_mdp"
FULL = {"s": [40, 100, 200, 350, 450, 540], "lat": [-4.0, 0.0, 4.0], "head": [-10.0, 0.0, 10.0],
        "cmd": ["STRAIGHT", "RIGHT"], "v": [2.0, 4.0, 6.0]}
CMDS = {"STRAIGHT": [0.0, 1.0, 0.0, 0.0], "RIGHT": [0.0, 0.0, 1.0, 0.0]}
BUDGET_H_DEFAULT = 2.0
MEM_MODES = {"zero": "heading memory reset to command onset at every probe point (visual-only restoring)",
             "injected": "heading memory reset to command onset, then moved by the probe's (heading error, lateral offset), left + "
                         "(view-plus-memory response, as the offline D1 checks)"}
COLUMNS = ["s_req", "s", "lat_req", "lat", "head_deg", "cmd", "v", "natural_cmd", "road_yaw_deg",
           "plan_h1_ego_deg", "plan_h1_rel_road_deg", "plan_y1_m", "plan_x1_m",
           "arc2s_m", "plan_h2_deg", "kappa_mean_deg_per_m", "kappa_peak_deg_per_m", "road_kappa_deg_per_m",
           "kappa_ratio", "plan_x4_m", "plan_y4_m", "plan_h4_deg", "selected_index", "p_drivable",
           "render_s", "forward_s", "cpu_s"]
MIRROR_COLUMNS = ["plain_plan_h1_ego_deg", "plain_plan_h1_rel_road_deg", "plain_kappa_mean_deg_per_m", "plain_plan_y4_m",
                  "back_plan_h1_ego_deg", "back_plan_h1_rel_road_deg", "back_kappa_mean_deg_per_m", "back_plan_y4_m",
                  "mavg_plan_h1_ego_deg", "mavg_plan_h1_rel_road_deg", "mavg_kappa_mean_deg_per_m", "mavg_plan_y4_m",
                  "forward_first_s", "forward_mirror_s"]
GOV_COLUMNS = ["gov_active", "gov_max_shift_m", "gov_max_clip_deg", "raw_plan_h1_ego_deg", "raw_plan_h1_rel_road_deg",
               "raw_plan_y1_m", "raw_kappa_mean_deg_per_m", "raw_kappa_peak_deg_per_m", "raw_max_kappa_cum_deg_per_m"]


def reduced_points() -> list[dict]:
    """All six stations x lat {-4, 0, 4} x both commands at heading 0, v = 4 (36 points), plus a heading slice
    (-10 / +10 deg at lat 0) and a speed slice (2 / 6 m/s at lat 0, heading 0) at s = 40 and 450 (16 points): 52."""
    pts = [dict(s=s, lat=lat, head=0.0, cmd=c, v=4.0) for s in FULL["s"] for lat in FULL["lat"] for c in FULL["cmd"]]
    for s in (40, 450):
        for c in FULL["cmd"]:
            pts += [dict(s=s, lat=0.0, head=h, cmd=c, v=4.0) for h in (-10.0, 10.0)]
            pts += [dict(s=s, lat=0.0, head=0.0, cmd=c, v=v) for v in (2.0, 6.0)]
    return pts


SLICE_S = (100.0, 200.0)


def slice_points() -> list[dict]:
    """PROBE_PRESET=slice (R2.3 governor check): per station s100 / s200, lat {-4, 0, 4} at heading 0 and heading {-10, 10} at
    lat 0, both commands, v = 4: 2 x 5 x 2 = 20 points."""
    pts = []
    for s in SLICE_S:
        for c in FULL["cmd"]:
            pts += [dict(s=s, lat=lat, head=0.0, cmd=c, v=4.0) for lat in (-4.0, 0.0, 4.0)]
            pts += [dict(s=s, lat=0.0, head=h, cmd=c, v=4.0) for h in (-10.0, 10.0)]
    return pts


def grid_points(axes: dict) -> list[dict]:
    return [dict(s=s, lat=lat, head=h, cmd=c, v=v) for s, lat, h, c, v in
            itertools.product(axes["s"], axes["lat"], axes["head"], axes["cmd"], axes["v"])]


def smoke_points() -> list[dict]:
    return [dict(s=40, lat=0.0, head=0.0, cmd="STRAIGHT", v=4.0), dict(s=40, lat=0.0, head=0.0, cmd="RIGHT", v=4.0)]


def axis_env(name: str, default: list, cast) -> list:
    raw = os.environ.get(name, "").strip()
    return [cast(x) for x in raw.split(",") if x.strip()] if raw else list(default)


def full_axes() -> dict:
    axes = {"s": axis_env("PROBE_S", FULL["s"], float), "lat": axis_env("PROBE_LAT", FULL["lat"], float),
            "head": axis_env("PROBE_HEAD", FULL["head"], float), "cmd": axis_env("PROBE_CMD", FULL["cmd"], str),
            "v": axis_env("PROBE_V", FULL["v"], float)}
    for c in axes["cmd"]:
        if c not in CMDS:
            raise SystemExit(f"PROBE_CMD: {c!r} is not one of {', '.join(CMDS)}")
    return axes


def key(p: dict) -> tuple:
    return (float(p["s"]), float(p["lat"]), float(p["head"]), p["cmd"], float(p["v"]))


def order(points: list[dict]) -> list[dict]:
    """Group by pose (s, lat, head) so one render serves every (cmd, v) of that pose."""
    return sorted(points, key=lambda p: (p["s"], p["lat"], p["head"], p["cmd"], p["v"]))


# ---------------------------------------------------------------- poses and metrics

def sample_for_s(world, s_target: float) -> int:
    s_arr = world.s["s"]
    return min(range(world.n), key=lambda k: abs(float(s_arr[k]) - s_target))


def road_yaw(world, i: int) -> float:
    return math.atan2(-float(world.s["tx"][i]), -float(world.s["tz"][i]))  # plant yaw of the road tangent (left +)


def make_car(world, i: int, lat: float, head_deg: float, v: float):
    s = world.s
    yaw0 = road_yaw(world, i)
    x = float(s["x"][i]) + lat * float(s["lx"][i])
    z = float(s["z"][i]) + lat * float(s["lz"][i])
    yaw = yaw0 + math.radians(head_deg)
    h = world.height(x, z)
    pitch, roll = ms.pitch_at(world, x, z, yaw)
    return ms.Car(id=ROVER, x=x, z=z, yaw=yaw, v=v, h=h, prevH=h, pitch=pitch, roll=roll, prevS=float(s["s"][i]))


def ego_for(infer_mod, world, car, v: float, cmd: str) -> tuple[dict, list[float]]:
    """Constant-velocity ego status like setup_v2's warm start: history poses 0.5 s apart along the rover's heading,
    velocity (v, 0), acceleration 0. Returns (ego, the route rule's own command at this pose: logged only)."""
    fx, fz, _, _ = plan_mod.basis(car.yaw)
    track = infer_mod.EgoTrack(car, "navsim4", "", False)
    track.poses = [(car.x - fx * v * 0.5 * k, car.z - fz * v * 0.5 * k, car.yaw) for k in (3, 2, 1)] + [(car.x, car.z, car.yaw)]
    track.vel = track.vel_prev_step = (v, 0.0)
    track.acc = (0.0, 0.0)
    track.rc_mode = route.resolve_mode(route.route_cmd_mode(), ROVER)
    ego = track.status(world, car)
    natural = route.navsim4_name(ego["command"])
    ego["command"] = list(CMDS[cmd])
    return ego, natural


def plan_metrics(world, i: int, car, traj: torch.Tensor, dt: float, head_deg: float) -> dict:
    poses = traj[0].double().tolist()
    def at(t):
        return plan_mod.pose_at(traj, t, dt)
    p1, p2, p4 = at(1.0), at(2.0), at(4.0)
    # arc length and headings on the model's own pose grid up to 2 s
    n2 = int(round(2.0 / dt))
    xs = [0.0] + [p[0] for p in poses[:n2]]
    ys = [0.0] + [p[1] for p in poses[:n2]]
    hs = [0.0] + [p[2] for p in poses[:n2]]
    arc = [0.0]
    for k in range(1, len(xs)):
        arc.append(arc[-1] + math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1]))
    arc2 = arc[-1]
    kappa_mean = math.degrees(hs[-1]) / arc2 if arc2 > 0.5 else float("nan")
    w = max(1, int(round(0.5 / dt)))
    peaks = [(hs[k + w] - hs[k]) / (arc[k + w] - arc[k]) for k in range(len(hs) - w) if arc[k + w] - arc[k] > 0.25]
    kappa_peak = math.degrees(max(peaks, key=abs)) if peaks else float("nan")
    # road curvature over the same arc length, from the centreline tangent at s and at s + arc2 (analysis only)
    s0 = float(world.s["s"][i])
    j = sample_for_s(world, (s0 + arc2) % world.length)
    d_yaw = math.remainder(road_yaw(world, j) - road_yaw(world, i), 2 * math.pi)
    road_kappa = math.degrees(d_yaw) / arc2 if arc2 > 0.5 else float("nan")
    ratio = kappa_mean / road_kappa if abs(road_kappa) > 0.05 and not math.isnan(kappa_mean) else float("nan")
    return {"plan_h1_ego_deg": math.degrees(p1[2]), "plan_h1_rel_road_deg": math.degrees(p1[2]) + head_deg,
            "plan_y1_m": p1[1], "plan_x1_m": p1[0], "arc2s_m": arc2, "plan_h2_deg": math.degrees(p2[2]),
            "kappa_mean_deg_per_m": kappa_mean, "kappa_peak_deg_per_m": kappa_peak,
            "road_kappa_deg_per_m": road_kappa, "kappa_ratio": ratio,
            "plan_x4_m": p4[0], "plan_y4_m": p4[1], "plan_h4_deg": math.degrees(p4[2])}


# ---------------------------------------------------------------- run

def f(v, nd=4):
    return v if isinstance(v, str) or v is None else (round(v, nd) if isinstance(v, float) and math.isfinite(v) else v)


def write_outputs(folder: Path, tag: str, rows: list[dict], meta: dict) -> None:
    columns = (COLUMNS + (GOV_COLUMNS if meta.get("gov_kmax_deg_per_m") is not None else [])
               + (MIRROR_COLUMNS if meta.get("mirror_avg") else []))
    (folder / f"{tag}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")
    with open(folder / f"{tag}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: f(r.get(k)) for k in columns})


def load_done(folder: Path, tag: str) -> list[dict]:
    p = folder / f"{tag}.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())["rows"]
    except (OSError, ValueError, KeyError):
        return []


def main() -> None:
    if not setup_v2.is_v3():
        raise SystemExit("probe_grid.py renders with the SETUP=v3 setup: set SETUP=v3")
    if route.world_id() != "hellas":
        raise SystemExit("probe_grid.py is for the Hellas route (RANGE_WORLD unset or hellas)")
    import infer as infer_mod
    from adapters.base import make_adapter

    preset = os.environ.get("PROBE_PRESET", "auto").strip().lower() or "auto"
    if preset not in ("auto", "full", "reduced", "smoke", "slice"):
        raise SystemExit(f"PROBE_PRESET={preset!r}: auto | full | reduced | smoke | slice")
    gov_raw = os.environ.get("PROBE_GOV", "").strip()
    if gov_raw not in ("", "0", "1"):
        raise SystemExit(f"PROBE_GOV={gov_raw!r}: use 1")
    mirror_raw = os.environ.get("PROBE_MIRROR", "").strip()
    if mirror_raw not in ("", "0", "1"):
        raise SystemExit(f"PROBE_MIRROR={mirror_raw!r}: use 1")
    mirror_on = mirror_raw == "1"
    mem_mode = os.environ.get("PROBE_MEM_MODE", "").strip().lower()
    if mem_mode not in ("", "zero", "injected"):
        raise SystemExit(f"PROBE_MEM_MODE={mem_mode!r}: zero | injected (stateful adapters only; unset = zero)")
    # Stage 3 (B2 v5 trunk + v3.1 FiLM memory), ROVER visual_b2_mem: PROBE_MEM_MODE zero and injected allowed, as heading_mem_d1v31.
    # The allowlist line below is kept verbatim (existing tests check it); for visual_b2_mem the check sees heading_mem_d1v31.
    _s3_rover = ROVER
    if ROVER == "visual_b2_mem":
        globals()["ROVER"] = "heading_mem_d1v31"
    if mem_mode and ROVER not in ("heading_mem_d1", "heading_mem_d1v3", "heading_mem_d1v31") and not (ROVER == "visual_b2" and mem_mode == "zero"):
        raise SystemExit(f"PROBE_MEM_MODE is for the stateful heading_mem_d1 / heading_mem_d1v3 / heading_mem_d1v31 adapters, not {ROVER}")
    globals()["ROVER"] = _s3_rover  # restore the Stage 3 rover name (no-op for every other rover)
    gov_kmax = None
    if gov_raw == "1":
        import gov as gov_mod
        gov_kmax = float(os.environ.get("PROBE_GOV_KMAX", "").strip() or gov_mod.KMAX_DEFAULT_DEG_PER_M)
    budget_s = float(os.environ.get("PROBE_BUDGET_H", str(BUDGET_H_DEFAULT))) * 3600.0
    max_points = int(os.environ.get("PROBE_MAX_POINTS", "0") or 0)
    cache, folder = JOB / "cache", JOB / "out" / ("probe_grid" + ("_mavg" if mirror_on else "") + ("_gov" if gov_kmax is not None else "")
                                                  + ("" if HYDRA_DEFAULT else "_" + ROVER))
    folder.mkdir(parents=True, exist_ok=True)

    world = ms.World()
    ms.check_port(world)
    world.road_h_interp = True  # SETUP=v3, as infer.run_mars
    renderer = ms.Renderer(world, cache / "mars")
    spec = registry.get(ROVER)
    cams = ms.rover_cams(ROVER, setup_v2.is_v2())
    t0 = time.time()
    adapter = make_adapter(ROVER, cache)
    adapter.open()
    load_s = time.time() - t0
    print(f"[probe] {ROVER} loaded in {load_s:.1f}s; threads={torch.get_num_threads()}", flush=True)

    mirror = None
    if mirror_on:
        import mirror_avg

        def _plain(history, ego):
            plan_obj, extra, prov = adapter.step(history, ego)
            return plan_obj.trajectory, plan_obj.dt, extra, prov

        mirror = mirror_avg.MirrorAvg(_plain)

    def run_point(p: dict, frames_cache: dict) -> dict:
        adapter.reset()  # per-point state: no-op unless the adapter is stateful (heading_mem_d1 clears its heading memory)
        if mem_mode == "injected":  # view-plus-memory response: onset memory moved by the probe's heading error and lateral offset
            adapter.inject_memory(math.radians(float(p["head"])), float(p["lat"]))
        i = sample_for_s(world, float(p["s"]))
        pose_key = (p["s"], p["lat"], p["head"])
        c0, w0 = time.process_time(), time.time()
        car = make_car(world, i, float(p["lat"]), float(p["head"]), float(p["v"]))
        t1 = time.time()
        if pose_key not in frames_cache:
            frames_cache.clear()
            frames_cache[pose_key] = ms.render_frame(renderer, car, cams, spec.lidar)
        render_s = time.time() - t1
        q = world.project(car.x, car.z)
        ego, natural = ego_for(infer_mod, world, car, float(p["v"]), p["cmd"])
        t2 = time.time()
        if mirror is not None:  # opt-in PROBE_MIRROR=1: the plain forward and the mirrored forward, averaged
            avg_traj, avg_dt, extra, _prov = mirror([frames_cache[pose_key]], ego)
            plan_obj = types.SimpleNamespace(trajectory=avg_traj, dt=avg_dt)
        else:
            plan_obj, extra, _prov = adapter.step([frames_cache[pose_key]], ego)
        forward_s = time.time() - t2
        traj = plan_obj.trajectory
        raw_traj = traj
        gov_rec = None
        if gov_kmax is not None:  # opt-in PROBE_GOV=1: measure the governed plan, keep the ungoverned numbers as raw_*
            traj, gov_rec = gov_mod.govern(raw_traj, plan_obj.dt, gov_kmax)
        if not bool(torch.isfinite(traj).all()):
            raise RuntimeError(f"non-finite plan at {p}")
        row = {"s_req": float(p["s"]), "s": q["s"], "lat_req": float(p["lat"]), "lat": q["lateral"],
               "head_deg": float(p["head"]), "cmd": p["cmd"], "v": float(p["v"]), "natural_cmd": natural,
               "road_yaw_deg": math.degrees(road_yaw(world, i)),
               **plan_metrics(world, i, car, traj, plan_obj.dt, float(p["head"])),
               "selected_index": extra.get("selected_index"), "p_drivable": extra.get("p_drivable_area_compliance"),
               "render_s": round(render_s, 2), "forward_s": round(forward_s, 2),
               "cpu_s": round(time.process_time() - c0, 2), "wall_s": round(time.time() - w0, 2)}
        if mirror is not None:
            for pre, tj in (("plain", mirror.last_raw), ("back", mirror.last_back), ("mavg", avg_traj)):
                mm = plan_metrics(world, i, car, tj, plan_obj.dt, float(p["head"]))
                row.update({f"{pre}_plan_h1_ego_deg": mm["plan_h1_ego_deg"], f"{pre}_plan_h1_rel_road_deg": mm["plan_h1_rel_road_deg"],
                            f"{pre}_kappa_mean_deg_per_m": mm["kappa_mean_deg_per_m"], f"{pre}_plan_y4_m": mm["plan_y4_m"]})
            row.update({"forward_first_s": extra["mavg"]["forward_first_s"], "forward_mirror_s": extra["mavg"]["forward_mirror_s"]})
        if gov_rec is not None:
            raw_m = plan_metrics(world, i, car, raw_traj, plan_obj.dt, float(p["head"]))
            row.update({"gov_active": gov_rec["active"], "gov_max_shift_m": gov_rec["max_shift_m"],
                        "gov_max_clip_deg": gov_rec["max_clip_deg"], "raw_plan_h1_ego_deg": raw_m["plan_h1_ego_deg"],
                        "raw_plan_h1_rel_road_deg": raw_m["plan_h1_rel_road_deg"], "raw_plan_y1_m": raw_m["plan_y1_m"],
                        "raw_kappa_mean_deg_per_m": raw_m["kappa_mean_deg_per_m"],
                        "raw_kappa_peak_deg_per_m": raw_m["kappa_peak_deg_per_m"],
                        "raw_max_kappa_cum_deg_per_m": gov_rec["max_raw_kappa_cum_deg_per_m"]})
        if abs(row["lat"] - float(p["lat"])) > 0.2:
            raise RuntimeError(f"pose placement: asked lat {p['lat']}, projected {row['lat']:.2f} at s {p['s']}")
        return row

    # ---- choose the grid
    frames_cache: dict = {}
    if preset == "smoke":
        points = smoke_points()
    elif preset == "reduced":
        points = reduced_points()
    elif preset == "full":
        points = grid_points(full_axes())
    elif preset == "slice":
        points = slice_points()
    else:  # auto: time the first point (render + forward), then decide
        first = dict(s=FULL["s"][0], lat=0.0, head=0.0, cmd="STRAIGHT", v=4.0)
        t = time.time()
        r = run_point(first, frames_cache)
        # one render serves up to 6 (cmd, v) forwards, so estimate from the measured forward time and render time
        est = len(grid_points(full_axes())) * r["forward_s"] + len(grid_points({**full_axes(), "cmd": ["x"], "v": [0]})) * r["render_s"]
        print(f"[probe] first point {time.time() - t:.1f}s (render {r['render_s']}s, forward {r['forward_s']}s); "
              f"full grid estimate {est / 3600:.2f} h vs budget {budget_s / 3600:.2f} h", flush=True)
        preset = "full" if est <= budget_s else "reduced"
        points = grid_points(full_axes()) if preset == "full" else reduced_points()
        frames_cache.clear()
    points = order(list({key(p): p for p in points}.values()))
    if max_points:
        points = points[:max_points]
    tag = os.environ.get("PROBE_TAG", "").strip() or preset
    if mem_mode:
        tag = f"{tag}_mem{mem_mode}"
    rows = load_done(folder, tag)
    done = {key({"s": r["s_req"], "lat": r["lat_req"], "head": r["head_deg"], "cmd": r["cmd"], "v": r["v"]}) for r in rows}
    todo = [p for p in points if key(p) not in done]
    meta = {"rover": ROVER, "setup": setup_v2.setup(), "preset": preset, "points_planned": len(points),
            "weights_sha256_prefix": getattr(adapter, "info", {}).get("weights_sha256", "")[:12] if isinstance(getattr(adapter, "info", {}), dict) else "",
            "frames": "SETUP=v3 NAVSIM rig, Mars NASA look, torch CPU ray-march", "dt": 0.1,
            "convention": {"lat": "+ left of travel, - right", "head": "+ turned left", "kappa": "deg/m, + left, - right",
                           "cmd": CMDS}, "load_s": round(load_s, 1), "torch_threads": torch.get_num_threads(),
            **({"gov_kmax_deg_per_m": gov_kmax} if gov_kmax is not None else {}),
            **({"mirror_avg": 1} if mirror_on else {}),
            **({"mem_mode": mem_mode, "mem_mode_meaning": MEM_MODES[mem_mode]} if mem_mode else {})}
    print(f"[probe] preset={preset}: {len(points)} points, {len(rows)} already done, {len(todo)} to run", flush=True)
    t_run = time.time()
    for n, p in enumerate(todo):
        rows.append(run_point(p, frames_cache))
        r = rows[-1]
        print(f"[probe {n + 1}/{len(todo)}] s={r['s_req']:g} lat={r['lat_req']:g} head={r['head_deg']:g} {r['cmd']} v={r['v']:g} "
              f"h1={r['plan_h1_ego_deg']:.2f} kappa={r['kappa_mean_deg_per_m']:.2f} (road {r['road_kappa_deg_per_m']:.2f}) "
              f"fwd {r['forward_s']}s render {r['render_s']}s", flush=True)
        if (n + 1) % 5 == 0 or n + 1 == len(todo):
            meta["wall_s_total"] = round(time.time() - t_run, 1)
            write_outputs(folder, tag, rows, meta)
    meta["wall_s_total"] = round(time.time() - t_run, 1)
    write_outputs(folder, tag, rows, meta)
    import probe_report

    full_json = JOB / "out" / "probe_grid" / "full.json"
    (folder / f"{tag}.md").write_text(probe_report.mirror_slice_markdown(rows, meta, full_json) if mirror_on
                                      else probe_report.markdown(rows, meta) if gov_kmax is None
                                      else probe_report.gov_slice_markdown(rows, meta, full_json))
    print(f"[probe] wrote out/{folder.name}/{tag}.json .csv .md ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
