#!/usr/bin/env python3
"""Moon / Europa camera parity: mars-three cam_f0 frames vs the viewer's rover eye camera at the same poses.

  node scripts/space/shoot.mjs VIEWER moon          # VIEWER/moon_eye_s*.png + moon_poses.json (ONLY=eye for just those)
  RANGE_WORLD=moon python space_parity.py VIEWER OUT  # needs playwright; writes OUT/moon_three_s*.png, moon_parity.json

The frames come from the viewer scene in headless Chrome (woods_three.ThreeWoods(world=...)), so parity is expected to
be exact up to rasteriser nondeterminism; the report gives the mean absolute difference (8-bit levels) and the share
of differing pixels per pose, plus the LiDAR point count of the same frame (mars_scene ray-cast)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import mars_scene as ms


def main() -> None:
    viewer, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    wid = ms.WORLD_ID
    if wid not in ("moon", "europa", "titan", "venus", "hillclimb"):
        raise SystemExit("set RANGE_WORLD=moon, europa, titan, venus or hillclimb")
    poses = json.loads((viewer / f"{wid}_poses.json").read_text())
    world = ms.World()
    r = ms.Renderer(world, ms.JOB / "cache" / "mars")
    cam = ms.navsim_cam("cam_f0", 512, 288)
    rep = {"world": wid, "poses": {}}
    keep = os.environ.get("PARITY_POSES")  # e.g. "40,330": a subset of the viewer poses
    for s, p in poses.items():
        if keep and s not in keep.split(","):
            continue
        car = ms.Car(p["id"], p["x"], p["z"], p["yaw"], v=p["v"], pitch=p["pitch"], roll=p["roll"], h=p["h"])
        ref = np.asarray(Image.open(viewer / f"{wid}_eye_s{s}.png").convert("RGB"))
        t0 = time.time()
        frame = ms.render_frame(r, car, [cam], lidar_kind="navsim_merged")
        img = frame["cam_f0"]
        dt = time.time() - t0
        Image.fromarray(img).save(out / f"{wid}_three_s{s}.png")
        d = np.abs(img.astype(int) - ref.astype(int))
        rep["poses"][s] = {"mad": round(float(d.mean()), 3), "pixels_differing": round(float((d.max(2) > 0).mean()), 5),
                           "max": int(d.max()), "lidar_points": int(len(frame.get(ms.LIDAR_KEY, []))),
                           "seconds": round(dt, 1)}
        print(s, rep["poses"][s], flush=True)
    rep["renderer"] = r.three.describe() if r.three else None
    (out / f"{wid}_parity.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
