#!/usr/bin/env python3
"""Woods (underwood, woods_v2 / woods_v3) rover cameras drawn by the viewer itself: the three.js CourseView scene in headless
Chrome, through the viewer's own rover eye renderer (view.ts attachEye: ACES, sRGB, antialias), so a mars-three camera
frame is the frame the in-app eye camera shows at the same pose: the same 3D fir crowns and branch atlas, glTF logs,
stumps, rocks, branches, ferns and shrubs, finish posts, materials, ground / track / puddle shaders, river water
(rippled on the race clock), fog, sky dome, far tree line, lights and the bonnet in view.

WOODS_LOOK=woods_v3 (viewer ?woodslook=woods_v3: HDR light probe, sun shadows on the eye camera, AgX, 2k scanned maps with
AO, bark / foot moss, contact shadows) is drawn only here (the torch port has woods_v2 only). woods_scene.WoodsRenderer uses this for every camera image by default (WOODS_RENDERER=three); WOODS_RENDERER=torch keeps
the torch ray-marched port. LiDAR stays on the torch port's geometry either way. Hellas never comes here.

Cameras
  - cam_f0 of a single-camera NAVSIM rig (djepa, sgdrive, recogdrive) is the viewer eye camera (WOODS_CAM_F0=eye, default): the eye pose (1.05 m ahead of the car
    centre, 1.45 m up, aimed 40 m ahead at h + 0.85 - 10 pitch, horizon level) and the eye lens (62 deg vertical FOV
    at 16:9 = f 898.7 px at 1920x1080, principal point at the centre), cut and resized exactly as the rig's
    navsim_cam crop / resize; the car body (bonnet) is drawn as in the eye view (SUV_LOOK=default|suv_v2|suv_v3|suv_v4 picks the car
    like ?suvlook; unset = suv_v4, the GAZ-67 open jeep). WOODS_CAM_F0=navsim keeps the NAVSIM lens and pose for cam_f0, without the body.
  - every other camera (multi-camera rigs keep one consistent lens set; CARLA / nuScenes rigs): its own intrinsics
    and mars_scene.cam_frame pose, without the body.

Runtime: python playwright (pip install playwright; python -m playwright install --with-deps chromium, or point
RANGE_CHROME at a Chrome binary). RANGE_CHROME_GL=auto|egl|vulkan|swiftshader picks the WebGL backend: auto tries
the GPU (ANGLE on EGL, then Vulkan) when CUDA is present and falls back to SwiftShader (CPU). The page bundle is
woods_cam/ (scripts/woods/build_cam.mjs); in a checkout a bundle older than its sources is refused. The page culls
instanced woods per instance against the view frustum before drawing (WOODS_CAM_CULL=0 turns it off): kept
instances stay in order and culled ones have no on-screen fragment, so the frame matches the viewer's eye camera.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import http.server
import json
import math
import os
import threading
from pathlib import Path

import numpy as np

import mars_scene as ms

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "woods_cam"
PUBLIC = ms.ROOT / "public"
EYE_FOV = 62.0  # view.ts eyeCam vertical FOV
NAVSIM = (1920.0, 1080.0, 1545.0, 960.0, 560.0)  # mars_scene.navsim_cam full frame: w, h, f, cx, cy
GL_ARGS = {
    "egl": ["--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"],
    "vulkan": ["--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist",
               "--enable-gpu"],
    "swiftshader": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
}
SOFTWARE = ("swiftshader", "llvmpipe", "software")


def check_bundle() -> dict:
    man = json.loads((BUNDLE / "manifest.json").read_text())
    stale = []
    for rel, sha in man["sources"].items():
        p = ms.ROOT / rel
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            stale.append(rel)
    if stale:
        raise SystemExit(f"woods_cam bundle is stale ({', '.join(stale)}): run node scripts/woods/build_cam.mjs")
    return man


class _Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        path = path.split("?", 1)[0].split("#", 1)[0]
        if path in ("/", "/cam.html"):
            return str(BUNDLE / "cam.html")
        if path.startswith("/bundle/"):
            return str(BUNDLE / path.lstrip("/"))
        return str(PUBLIC / path.lstrip("/"))

    def log_message(self, *a):
        pass


def is_navsim(cam: "ms.Cam") -> bool:
    """cam is a mars_scene.navsim_cam (f 1545 px, principal point 960, 560 on 1920x1080), any crop / resize."""
    w, h, f, cx0, cy0 = NAVSIM
    sx, sy = cam.fx / f, cam.fy / f
    sw, sh = cam.width / sx, cam.height / sy
    cl, ct = cx0 - cam.cx / sx, cy0 - cam.cy / sy
    return -0.5 <= cl and cl + sw <= w + 0.5 and -0.5 <= ct and ct + sh <= h + 0.5


def eye_intrinsics(cam: "ms.Cam") -> tuple[float, float, float, float]:
    """The eye lens through the same crop / resize as the NAVSIM cam (mars_scene.navsim_cam)."""
    w, h, f, cx0, cy0 = NAVSIM
    sx, sy = cam.fx / f, cam.fy / f
    crop_left, crop_top = cx0 - cam.cx / sx, cy0 - cam.cy / sy
    fe = (h / 2.0) / math.tan(math.radians(EYE_FOV / 2.0))
    return fe * sx, fe * sy, (w / 2.0 - crop_left) * sx, (h / 2.0 - crop_top) * sy


class ThreeWoods:
    def __init__(self, suv_look: str | None = None, gl: str | None = None, cam_f0: str | None = None,
                 executable: str | None = None, timeout_s: float = 240.0, woods_look: str | None = None,
                 world: str = "underwood") -> None:
        from playwright.sync_api import sync_playwright

        self.manifest = check_bundle()
        self.woods_look = woods_look or os.environ.get("WOODS_LOOK", "woods_v2")
        if self.woods_look not in ("woods_v2", "woods_v3"):
            raise ValueError(f"WOODS_LOOK must be woods_v2 or woods_v3, not {self.woods_look!r}")
        self.suv_look = suv_look or os.environ.get("SUV_LOOK", "suv_v4")  # default Underwood car: the GAZ-67 open jeep (suv_v4)
        if self.suv_look not in ("default", "suv_v2", "suv_v3", "suv_v4"):
            raise ValueError(f"SUV_LOOK must be default, suv_v2, suv_v3 or suv_v4, not {self.suv_look!r}")
        self.cam_f0 = cam_f0 or os.environ.get("WOODS_CAM_F0", "eye")
        if self.cam_f0 not in ("eye", "navsim"):
            raise ValueError(f"WOODS_CAM_F0 must be eye or navsim, not {self.cam_f0!r}")
        if world not in ("underwood", "moon", "europa", "titan", "venus", "hillclimb"):
            raise ValueError(f"woods_cam draws underwood, moon, europa, titan, venus or hillclimb, not {world!r}")
        self.world = world  # moon / europa: space_scene.SpaceRenderer (src/range/space.ts scene, same page, ?world=)
        handler = functools.partial(_Handler, directory=str(BUNDLE))
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = (f"http://127.0.0.1:{self.server.server_address[1]}/cam.html"
                    f"?woodslook={self.woods_look}&suvlook={self.suv_look}"
                    + ("&cull=0" if os.environ.get("WOODS_CAM_CULL", "1") == "0" else "")
                    + (f"&world={world}" if world != "underwood" else ""))
        self.pw = sync_playwright().start()
        exe = executable or os.environ.get("RANGE_CHROME") or None
        mode = (gl or os.environ.get("RANGE_CHROME_GL", "auto")).strip()
        if mode == "auto":
            try:
                import torch
                gpu = torch.cuda.is_available()
            except ImportError:
                gpu = False
            tries = ["egl", "vulkan", "swiftshader"] if gpu else ["swiftshader"]
        elif mode in GL_ARGS:
            tries = [mode]
        else:
            raise ValueError(f"RANGE_CHROME_GL must be auto, egl, vulkan or swiftshader, not {mode!r}")
        self.gl = None
        for i, m in enumerate(tries):
            self.browser = self.pw.chromium.launch(headless=True, executable_path=exe, args=GL_ARGS[m])
            self.page = self.browser.new_page(viewport={"width": 640, "height": 400}, device_scale_factor=1)
            self.page.goto(self.url)
            self.page.wait_for_function("() => !!window.rangeCam", timeout=60_000)
            info = self.page.evaluate("() => window.rangeCam.info()")
            soft = any(s in str(info["gl"]).lower() for s in SOFTWARE)
            if m == "swiftshader" or not soft or i == len(tries) - 1:
                self.gl, self.info = m, info
                break
            self.browser.close()
        if not self.page.evaluate(f"() => window.rangeCam.ready({int(timeout_s * 1000)})"):
            raise RuntimeError(f"woods_cam: the {world} scene did not finish loading its assets")
        if self.info.get("world", "underwood") != world:
            raise RuntimeError(f"woods_cam: page world {self.info} != {world}")
        if world == "underwood" and (self.info["look"] != self.woods_look or self.info["suv"] != self.suv_look):
            raise RuntimeError(f"woods_cam: page look {self.info} != {self.woods_look} / {self.suv_look}")

    def describe(self) -> str:
        return f"three {self.manifest['three']} in Chrome, WebGL {self.gl}: {self.info['gl']}"

    def cam_req(self, car: "ms.Car", cam: "ms.Cam", eye_ok: bool) -> dict:
        if eye_ok and cam.name == "cam_f0" and self.cam_f0 == "eye" and not cam.yaw_deg and is_navsim(cam):
            fx, fy, cx, cy = eye_intrinsics(cam)
            return {"w": cam.width, "h": cam.height, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "mode": "eye"}
        o, cf, cl, up = ms.cam_frame(car, cam)
        return {"w": cam.width, "h": cam.height, "fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "mode": "rig",
                "origin": [float(v) for v in o], "cf": [float(v) for v in cf], "cl": [float(v) for v in cl],
                "up": [float(v) for v in up]}

    def render_many(self, car: "ms.Car", cams: list, time_s: float) -> list[np.ndarray]:
        """Images for `cams` on `car` at race time `time_s`. A rig of one NAVSIM cam_f0 (djepa, sgdrive,
        recogdrive) gets the viewer eye camera (WOODS_CAM_F0=eye); multi-camera rigs keep one lens for all cameras."""
        from io import BytesIO

        from PIL import Image

        req = {"car": {k: float(getattr(car, k)) for k in ("x", "z", "yaw", "h", "pitch", "roll", "v", "wheel", "brake")},
               "time": float(time_s), "cams": [self.cam_req(car, c, len(cams) == 1) for c in cams]}
        urls = self.page.evaluate("(r) => window.rangeCam.frame(r)", req)
        out = []
        for u, c in zip(urls, cams):
            img = np.asarray(Image.open(BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB"))
            if img.shape[:2] != (c.height, c.width):
                raise RuntimeError(f"woods_cam: bad frame for {c.name}")
            out.append(img)
        return out

    def close(self) -> None:
        try:
            self.browser.close()
            self.pw.stop()
        finally:
            self.server.shutdown()
