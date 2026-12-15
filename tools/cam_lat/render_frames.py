#!/usr/bin/env python3
"""Step 1: render front-camera frames (cam_f0, SETUP=v3 MODE=mars, NASA look) at synthetic poses and their road labels.

  python3 tools/cam_lat/render_frames.py test 200      # held-out test poses  (even s-blocks)
  python3 tools/cam_lat/render_frames.py train 400     # separate training poses (odd s-blocks)

Per frame: <DATA>/<split>/f<k>.png (image), l<k>.png (480x256 label: 0 other terrain/sky, 1 road |lat| <= halfWidth, 2 painted edge
line, 3 prop/rock) and a row in poses.jsonl with the TRUE lat / heading from the sim's centreline, car pitch/roll, CPU seconds.
The label is computed from the renderer's own ray hits: the same road polygon (|lateral offset| <= halfWidth, from the centreline
samples) as a polygon projection, but hidden parts behind terrain/rocks are not labelled road. Labels and truth are used for
training / evaluation only. Resumable. CPU only."""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import cv2

from common import DATA, CpuMeter, load_sim, road_curvature_deg_per_m, sample_poses


def half_cam(cam):
    """The same camera at half resolution (480 x 256): the labels are made at the size the segmenters work at (the ray of half
    pixel i is the mean of full pixels 2i, 2i+1, so the label is the 2x2 block's centre ray)."""
    import dataclasses

    return dataclasses.replace(cam, width=cam.width // 2, height=cam.height // 2, fx=cam.fx / 2, fy=cam.fy / 2, cx=cam.cx / 2, cy=cam.cy / 2)


def road_labels(renderer, world, car, cam):
    """Per-pixel label image (half resolution) from the same ray march the renderer uses (no shading)."""
    cam = half_cam(cam)
    o, d = renderer.rays(car, cam)
    t_hit = renderer._march(o, d)
    t_prop, _n, _c = renderer._props(o, d, car, t_hit)
    use_prop = t_prop < t_hit
    t = torch.where(use_prop, t_prop, t_hit)
    hit = torch.isfinite(t)
    lab = torch.zeros(d.shape[0], dtype=torch.uint8)
    terr = hit & ~use_prop
    if terr.any():
        p = o + t[terr][:, None] * d[terr]
        lat = renderer._bilinear(renderer.L, p[:, 0], p[:, 2]).abs()
        l = torch.zeros(lat.shape[0], dtype=torch.uint8)
        l[lat <= world.half] = 1
        l[(lat - (world.half - 0.55)).abs() <= 0.08] = 2
        lab[terr] = l
    lab[hit & use_prop] = 3
    return lab.reshape(cam.height, cam.width).numpy()  # half-res shape


def main():
    split, n = sys.argv[1], int(sys.argv[2])
    ms, world, renderer, cam, pg = load_sim()
    parity, seed = (0, 3301) if split == "test" else (1, 3302)
    poses = sample_poses(world, n, seed, parity)
    folder = DATA / split
    folder.mkdir(parents=True, exist_ok=True)
    jl = folder / "poses.jsonl"
    done = {json.loads(x)["k"] for x in jl.read_text().splitlines()} if jl.exists() else set()
    meter = CpuMeter()
    for p in poses:
        if p["k"] in done:
            continue
        c0 = time.process_time()
        i = pg.sample_for_s(world, p["s_req"])
        car = pg.make_car(world, i, p["lat"], p["head"], 4.0)
        img = renderer.render(car, cam)
        lab = road_labels(renderer, world, car, cam)
        q = world.project(car.x, car.z)
        row = dict(p, i=i, s=float(world.s["s"][i]), x=car.x, z=car.z, yaw=car.yaw, h=car.h, pitch_deg=math.degrees(car.pitch),
                   roll_deg=math.degrees(car.roll), kappa_deg_per_m=road_curvature_deg_per_m(world, i),
                   road_yaw_deg=math.degrees(pg.road_yaw(world, i)), cpu_s=time.process_time() - c0)
        cv2.imwrite(str(folder / f"f{p['k']:03d}.png"), img[..., ::-1])
        cv2.imwrite(str(folder / f"l{p['k']:03d}.png"), lab)
        with open(jl, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if p["k"] % 5 == 0:
            print(f"[{split}] {p['k']}/{len(poses)} s={row['s']:.0f} cpu_s={row['cpu_s']:.1f}", flush=True)
    c, w = meter.lap()
    print(f"[{split}] done: this run cpu={c:.0f}s wall={w:.0f}s", flush=True)
    with open(DATA / "cpu_log.txt", "a") as fh:
        fh.write(f"render {split} n={n} cpu_s={c:.1f} wall_s={w:.1f}\n")


if __name__ == "__main__":
    main()
