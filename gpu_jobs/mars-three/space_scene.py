#!/usr/bin/env python3
"""Moon and Europa (RANGE_WORLD=moon / europa) for the mars-three pipeline.

Camera images come from the viewer's own three.js scene (src/range/space.ts) in headless Chrome, through the same page
as the woods cameras (woods_three.ThreeWoods, scripts/woods/cam.ts ?world=moon|europa): cam_f0 of a single-camera NAVSIM
rig is the viewer eye camera (1.05 m ahead, 1.45 m up, 62 deg), other rigs keep their own lens and mars_scene.cam_frame
pose. So the rover frames are the frames the in-app eye camera shows (parity by construction; space_parity in
docs/WORLDS_MOON_EUROPA.md). LiDAR is the mars_scene ray-cast on the same heightAt grid (relief included) plus the
stone ellipsoids from the baked props. Physics: mars_scene.World / step_car with the world's vehicle block (no air
drag, motor speed limit, LRV wheelbase / track on the Moon), checked against the TypeScript plant by --check.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import mars_scene as ms


class SpaceRenderer(ms.Renderer):
    """mars_scene.Renderer for the airless worlds: the height grid for LiDAR, cameras from three.js."""

    def __init__(self, world: "ms.World", cache: Path, device: str | None = None, res: float = 0.25,
                 look: str | None = None) -> None:
        import torch

        self.torch = torch
        self.world = world
        self.look = "default"  # one look per airless world (space.ts SPACE); MARS_LOOK / WOODS_LOOK do not apply
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        spec = world.spec
        sun = np.asarray(spec["sun"], dtype=np.float64)
        self.sun_dir = sun / np.linalg.norm(sun)
        self.horizon = ms.hex_linear(spec["horizon"])
        self.zenith = ms.hex_linear(spec["zenith"])
        self.sun_color = ms.hex_linear(spec["sunColor"])
        self.fog = 0.0
        self.fog_color = self.horizon
        self.exposure = spec["exposure"]
        self.res = res
        self.reach = world.half + world.shoulder + 8
        self.water_time = 0.0  # race clock (infer.py sets it); the airless scenes have no animated water
        self.three = None
        self._grid(cache)
        self.props = world.props

    def render_cams(self, car: "ms.Car", cams: list) -> dict:
        if self.three is None:
            import woods_three

            self.three = woods_three.ThreeWoods(world=self.world.spec["id"])
            print(f"{self.world.spec['id']} cameras: {self.three.describe()}", flush=True)
        return dict(zip([c.name for c in cams], self.three.render_many(car, cams, self.water_time)))

    def render(self, car: "ms.Car", cam: "ms.Cam") -> np.ndarray:
        return self.render_cams(car, [cam])[cam.name]
