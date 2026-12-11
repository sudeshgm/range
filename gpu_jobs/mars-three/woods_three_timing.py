#!/usr/bin/env python3
"""Per-frame cost of the woods cameras (woods_three: the viewer scene in headless Chrome) on this machine, e.g. a T4:

  pip install playwright && python -m playwright install --with-deps chromium
  RANGE_WORLD=underwood python woods_three_timing.py [frames=12]

Prints the WebGL backend Chrome got (RANGE_CHROME_GL=auto tries the GPU first) and the median seconds per frame for the
djepa (512x256), hydra_mdp (three cameras, 544+960+544 x 512), sgdrive (960x540) and recogdrive (1920x1080) cam_f0 and the ipad four-camera rig, along the lap, then
the same with RANGE_CHROME_GL=swiftshader (CPU) for comparison, and the torch port (WOODS_RENDERER=torch) at 512x256."""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import mars_scene as ms


def lap_cars(world, n):
    cars = []
    for k in range(n):
        i = int(world.n * (k + 0.5) / n)
        s = {key: float(a[i]) for key, a in world.s.items()}
        car = ms.Car("jepa", s["x"] + s["lx"] * -1.7, s["z"] + s["lz"] * -1.7, ms.math.atan2(-s["tx"], -s["tz"]), v=5.0)
        car.h = world.height(car.x, car.z)
        car.pitch, car.roll = ms.pitch_at(world, car.x, car.z, car.yaw)
        cars.append(car)
    return cars


def run(gl, cars, rigs):
    import woods_three

    t0 = time.time()
    tw = woods_three.ThreeWoods(gl=gl)
    out = {"backend": tw.describe(), "startup_s": round(time.time() - t0, 1)}
    for name, cams in rigs.items():
        tw.render_many(cars[0], cams, 0.0)  # shader compile
        ts = []
        for i, car in enumerate(cars):
            t1 = time.time()
            tw.render_many(car, cams, i * 0.5)
            ts.append(time.time() - t1)
        out[name] = round(statistics.median(ts), 3)
    tw.close()
    return out


def main() -> None:
    if ms.WORLD_ID != "underwood":
        raise SystemExit("set RANGE_WORLD=underwood")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    world = ms.World()
    cars = lap_cars(world, n)
    rigs = {name: ms.rover_cams(name) for name in ("djepa", "sgdrive", "recogdrive", "ipad", "hydra_mdp")}
    rep = {"auto": run(os.environ.get("RANGE_CHROME_GL", "auto"), cars, rigs)}
    print(json.dumps(rep["auto"]), flush=True)
    if "--no-cpu" not in sys.argv:
        rep["swiftshader"] = run("swiftshader", cars[:4], {"djepa": rigs["djepa"]})
        print(json.dumps(rep["swiftshader"]), flush=True)
    if "--no-torch" not in sys.argv:
        import woods_scene

        r = woods_scene.WoodsRenderer(world, ms.JOB / "cache" / "mars")
        r.render_torch(cars[0], rigs["djepa"][0])
        ts = []
        for car in cars[:4]:
            t1 = time.time()
            r.render_torch(car, rigs["djepa"][0])
            ts.append(time.time() - t1)
        rep["torch_djepa"] = {"device": str(r.device), "s": round(statistics.median(ts), 3)}
        print(json.dumps(rep["torch_djepa"]), flush=True)
        ts = []  # hydra_mdp's three-camera stitch rig (l0 + f0 + r0), the whole call
        for car in cars[:3]:
            t1 = time.time()
            for cam in rigs["hydra_mdp"]:
                r.render_torch(car, cam)
            ts.append(time.time() - t1)
        rep["torch_hydra_mdp"] = {"device": str(r.device), "s": round(statistics.median(ts), 3)}
        print(json.dumps(rep["torch_hydra_mdp"]), flush=True)
    print("TIMING", json.dumps(rep))


if __name__ == "__main__":
    main()
