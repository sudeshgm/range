#!/usr/bin/env python3
"""Woods camera parity: mars-three cam_f0 frames vs the viewer's rover eye camera at the same lap poses.

  PARITY=0,64,128,ford,ford2,s278 node scripts/woods/shoot.mjs VIEWER woods_v2   # eye_step*.png + poses.json (woods_v3 suvlook=suv_v3: same, then WOODS_LOOK=woods_v3 SUV_LOOK=suv_v3 below)
  RANGE_WORLD=underwood python woods_parity.py VIEWER OUT [--torch]               # needs playwright (+ scikit-image)

Renders each pose through woods_three (the viewer scene in headless Chrome) and, with --torch, through the torch port
(WOODS_RENDERER=torch) on the same eye pose and lens; writes OUT/{three,torch}_step*.png, OUT/parity.json (mean
absolute difference in 8-bit levels and SSIM vs the viewer frame, per pose) and the per-frame render times."""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import mars_scene as ms


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def main() -> None:
    viewer, out = Path(sys.argv[1]), Path(sys.argv[2])
    use_torch = "--torch" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    poses = json.loads((viewer / "poses.json").read_text())
    world = ms.World()
    if ms.WORLD_ID != "underwood":
        raise SystemExit("set RANGE_WORLD=underwood")
    r = ms.Renderer(world, ms.JOB / "cache" / "mars")
    import woods_three

    cam = ms.navsim_cam("cam_f0", 512, 288)
    t0 = time.time()
    three = woods_three.ThreeWoods()
    start_s = time.time() - t0
    rep = {"renderer": three.describe(), "startup_s": round(start_s, 1), "poses": {}}
    fx, fy, cx, cy = woods_three.eye_intrinsics(cam)
    eye = ms.Cam("cam_f0", 512, 288, fx, fy, cx, cy)
    t3, tt = [], []
    for step, p in poses.items():
        car = ms.Car(p["id"], p["x"], p["z"], p["yaw"], v=p["v"], pitch=p["pitch"], roll=p["roll"], h=p["h"])
        ref = np.asarray(Image.open(viewer / f"eye_step{step}.png").convert("RGB"))
        t1 = time.time()
        img = three.render_many(car, [cam], 0.0)[0]
        t3.append(time.time() - t1)
        Image.fromarray(img).save(out / f"three_step{step}.png")
        d = {"three": {"mad": round(float(np.abs(img.astype(int) - ref).mean()), 2), "ssim": round(ssim(img, ref), 4)}}
        if use_torch:
            # the eye pose on the torch port: level body, camera 1.05 m ahead / 1.45 m up, pitched down onto the
            # view.ts look-at point (40 m ahead at h + 0.85 - 10 pitch)
            flat = copy.copy(car)
            flat.pitch = flat.roll = 0.0
            ec = ms.Cam("cam_f0", 512, 288, fx, fy, cx, cy, forward=1.05, up=1.45,
                        pitch_deg=math.degrees(math.atan2(0.6 + 10 * car.pitch, 38.95)))
            t1 = time.time()
            old = r.render_torch(flat, ec)
            tt.append(time.time() - t1)
            Image.fromarray(old).save(out / f"torch_step{step}.png")
            d["torch"] = {"mad": round(float(np.abs(old.astype(int) - ref).mean()), 2), "ssim": round(ssim(old, ref), 4)}
        rep["poses"][step] = d
        print(step, d, flush=True)
    big = ms.navsim_cam("cam_f0", 1920, 1080)
    car = ms.Car(**{k: v for k, v in next(iter(poses.values())).items() if k in ("id", "x", "z", "yaw", "v", "pitch", "h")})
    three.render_many(car, [big], 0.0)
    t1 = time.time()
    for _ in range(3):
        three.render_many(car, [big], 0.0)
    rep["three_s_1920x1080"] = round((time.time() - t1) / 3, 3)
    rep["three_s_512x288"] = round(float(np.median(t3[1:] or t3)), 3)
    if tt:
        rep["torch_s_512x288"] = round(float(np.median(tt)), 3)
    three.close()
    (out / "parity.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "poses"}))


if __name__ == "__main__":
    main()
