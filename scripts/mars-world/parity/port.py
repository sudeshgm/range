#!/usr/bin/env python3
"""Viewer vs headless-renderer parity for the Hellas look (both renderers, same poses, same pinhole cameras).

  1. python3 scripts/mars-world/parity/port.py cases OUT        # OUT/cases.json + OUT/port_<case>.png
  2. node scripts/mars-world/parity/shoot.mjs OUT [nasa|classic]  # OUT/view_<case>.png (vite + headless Chrome)
  3. python3 scripts/mars-world/parity/port.py compare OUT       # OUT/side_<case>.jpg, OUT/parity.json

Set MARS_LOOK=classic for step 1 to check the classic look. Cars are hidden in the viewer (the port has none);
the viewer's GLB rocks / hills are ellipsoid stand-ins in the port, so prop pixels differ by design.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

JOB = Path(__file__).resolve().parents[3] / "gpu_jobs" / "mars-three"
sys.path.insert(0, str(JOB))
import mars_scene as ms  # noqa: E402


def lap_car(world: ms.World, idx: int, lat: float = 0.0) -> ms.Car:
    s = world.s
    x = float(s["x"][idx] + s["lx"][idx] * lat)
    z = float(s["z"][idx] + s["lz"][idx] * lat)
    yaw = math.atan2(-float(s["tx"][idx]), -float(s["tz"][idx]))
    pitch, roll = ms.pitch_at(world, x, z, yaw)
    h = world.height(x, z)
    return ms.Car(id="lap", x=x, z=z, yaw=yaw, h=h, prevH=h, pitch=pitch, roll=roll)


def cases(world: ms.World):
    out = []
    for rover in ("djepa", "ipad", "sgdrive"):
        car = ms.Car.spawn(world, rover)
        for cam in ms.rover_cams(rover):
            if rover == "ipad" and cam.name in ("cam_f0", "cam_r0"):
                continue
            out.append((f"{rover}_{cam.name}", car, cam))
    n = world.n
    for k, frac in enumerate((0.18, 0.43, 0.71)):
        car = lap_car(world, int(frac * n) % n)
        out.append((f"lap{k}_front", car, ms.navsim_cam("cam_f0", 960, 540, forward=1.05)))
        out.append((f"lap{k}_left", car, ms.navsim_cam("cam_l0", 960, 540, yaw_deg=90.0)))
    return out


def camera_frame(car: ms.Car, cam: ms.Cam):
    """Same maths as Renderer.rays(): origin, forward (cf), right (-cl), up (up3)."""
    fx, fz, lx, lz = ms.basis(car.yaw)
    f = np.array([fx, 0.0, fz])
    left = np.array([lx, 0.0, lz])
    up = np.array([0.0, 1.0, 0.0])
    p, r = car.pitch, car.roll
    f2 = f * math.cos(p) + up * math.sin(p)
    up2 = up * math.cos(p) - f * math.sin(p)
    left2 = left * math.cos(r) + up2 * math.sin(r)
    up3 = up2 * math.cos(r) - left * math.sin(r)
    a = math.radians(cam.yaw_deg)
    cf = f2 * math.cos(a) + left2 * math.sin(a)
    cl = left2 * math.cos(a) - f2 * math.sin(a)
    origin = np.array([car.x, car.h, car.z]) + up3 * cam.up + f2 * cam.forward
    return origin, cf, -cl, up3


def run_cases(out: Path) -> None:
    from PIL import Image

    world = ms.World()
    r = ms.Renderer(world, ms.JOB / "cache" / "mars")
    rows = []
    for name, car, cam in cases(world):
        o, fwd, right, up = camera_frame(car, cam)
        rows.append({"name": name, "width": cam.width, "height": cam.height, "fx": cam.fx, "fy": cam.fy,
                     "cx": cam.cx, "cy": cam.cy, "origin": o.tolist(), "forward": fwd.tolist(),
                     "right": right.tolist(), "up": up.tolist(), "car": [car.x, car.h, car.z]})
        Image.fromarray(r.render(car, cam)).save(out / f"port_{name}.png")
        print("port", name, flush=True)
    (out / "cases.json").write_text(json.dumps({"look": r.look, "cases": rows}, indent=1))


def compare(out: Path) -> None:
    from PIL import Image, ImageDraw

    meta = json.loads((out / "cases.json").read_text())
    res = {"look": meta["look"], "cases": {}}
    for c in meta["cases"]:
        a = np.asarray(Image.open(out / f"port_{c['name']}.png").convert("RGB")).astype(np.float64)
        b = np.asarray(Image.open(out / f"view_{c['name']}.png").convert("RGB")).astype(np.float64)
        d = np.abs(a - b).mean(-1)
        h = a.shape[0]
        horizon_row = int(round(c["cy"]))  # rows above the principal point are mostly sky / hills
        res["cases"][c["name"]] = {
            "mad": round(float(d.mean()), 2),
            "mad_upper": round(float(d[:horizon_row].mean()), 2) if horizon_row > 0 else None,
            "mad_lower": round(float(d[horizon_row:].mean()), 2),
            "mean_port": a.reshape(-1, 3).mean(0).round(1).tolist(),
            "mean_view": b.reshape(-1, 3).mean(0).round(1).tolist(),
        }
        w = a.shape[1]
        side = Image.new("RGB", (w * 3, h + 22), (16, 16, 16))
        side.paste(Image.fromarray(b.astype(np.uint8)), (0, 22))
        side.paste(Image.fromarray(a.astype(np.uint8)), (w, 22))
        side.paste(Image.fromarray(np.clip(d * 4, 0, 255).astype(np.uint8)).convert("RGB"), (2 * w, 22))
        dr = ImageDraw.Draw(side)
        dr.text((6, 5), f"viewer (three.js)  {c['name']}  look={meta['look']}", fill=(230, 230, 230))
        dr.text((w + 6, 5), "mars_scene.py (torch)", fill=(230, 230, 230))
        dr.text((2 * w + 6, 5), f"|diff| x4   MAD {res['cases'][c['name']]['mad']:.1f}/255", fill=(230, 230, 230))
        side.save(out / f"side_{c['name']}.jpg", quality=88)
    allm = [v["mad"] for v in res["cases"].values()]
    res["mad_mean"] = round(float(np.mean(allm)), 2)
    (out / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    run_cases(out) if cmd == "cases" else compare(out)
