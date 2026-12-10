#!/usr/bin/env python3
"""Render the hydra_mdp turn lap's front camera (cam_f0) at logged steps, under one MARS_LOOK, for look comparisons.

  MARS_LOOK=lines_v2 python3 gpu_jobs/mars-three/hydra_poses_shots.py OUTDIR PREFIX [--steps 0,64,128] [--module mars_scene]

Poses come from out/mars_hydra_mdp_turn.json (x, z, yaw per step; height and pitch/roll from the terrain, as the plant
does). Nothing is stepped. Writes OUTDIR/PREFIX_step<N>_full.png (960x512, what the model gets) and
OUTDIR/PREFIX_step<N>.png (384 px wide, as out/frames) plus OUTDIR/PREFIX_hashes.json (sha256 of the raw pixels)."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    out, prefix = Path(sys.argv[1]), sys.argv[2]
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
    steps = [int(x) for x in arg("--steps", "0,64,128").split(",")]
    ms = importlib.import_module(arg("--module", "mars_scene"))
    log = json.loads((ms.JOB / "out" / "mars_hydra_mdp_turn.json").read_text())
    by_step = {s["step"]: s for s in log["steps"]}
    out.mkdir(parents=True, exist_ok=True)
    world = ms.World()
    r = ms.Renderer(world, Path(arg("--cache", str(ms.JOB / "cache" / "mars"))))
    cam = [c for c in ms.rover_cams("hydra_mdp") if c.name == "cam_f0"][0]
    hashes = {}
    for n in steps:
        x, z, yaw = by_step[n]["pose"]
        pitch, roll = ms.pitch_at(world, x, z, yaw)
        h = world.height(x, z)
        car = ms.Car(id="hydra_mdp", x=x, z=z, yaw=yaw, h=h, prevH=h, pitch=pitch, roll=roll)
        img = r.render(car, cam)
        hashes[f"step{n}"] = hashlib.sha256(img.tobytes()).hexdigest()
        ms.save_png(img, out / f"{prefix}_step{n}_full.png")
        ms.save_png(img, out / f"{prefix}_step{n}.png", width=384)
        print("step", n, r.look, flush=True)
    (out / f"{prefix}_hashes.json").write_text(json.dumps(hashes, indent=1))


if __name__ == "__main__":
    main()
