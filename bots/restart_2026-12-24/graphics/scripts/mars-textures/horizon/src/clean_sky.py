#!/usr/bin/env python3
"""Smooth Mars sky from the Navcam/Mastcam-stitched sky_equirect.png.

The stitched sky carries per-frame exposure / vignetting steps (dark wedges between frames). Keep what is reliable:
the colour vs elevation profile (per-row median over azimuth, el 0..90) and a sun-centred glow fitted to the photo's
brightening towards the sun; rebuild a seamless equirect from those.
  out/sky_clean.png (same size / convention as sky_equirect.png: u = (az + 180) / 360, el +90 top .. -90 bottom)
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

OUT = Path(__file__).resolve().parents[1] / "out"
src = np.asarray(Image.open(OUT / "sky_equirect.png").convert("RGB"), dtype=np.float64) / 255.0
meta = json.loads((OUT / "sky_meta.json").read_text())
H, W, _ = src.shape
el = 90.0 - (np.arange(H) + 0.5) / H * 180.0
az = (np.arange(W) + 0.5) / W * 360.0 - 180.0
saz, sel = np.radians(meta["sun_az"]), np.radians(meta["sun_el"])
sun = np.array([np.cos(sel) * np.cos(saz), np.cos(sel) * np.sin(saz), np.sin(sel)])
E, A = np.meshgrid(np.radians(el), np.radians(az), indexing="ij")
d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
theta = np.degrees(np.arccos(np.clip(d @ sun, -1, 1)))
glow_shape = np.exp(-theta / 12.0)

# elevation profile from pixels away from the sun (theta > 35 deg), el >= 7
prof = np.zeros((H, 3))
ok_rows = el >= 7.0  # the stitched image is filled with a flat cream below ~el 4
for i in np.where(ok_rows)[0]:
    m = theta[i] > 35
    prof[i] = np.median(src[i, m] if m.any() else src[i], axis=0)
# smooth along elevation, extend below el 7 with the el 7 row
i1 = np.where(ok_rows)[0].max()
prof[i1 + 1:] = prof[i1]
prof = ndi.gaussian_filter1d(prof, H / 90.0, axis=0, mode="nearest")
base = prof[:, None, :] * np.ones((1, W, 1))
# glow amplitude: median ratio photo / base in the 3..25 deg ring around the sun
ring = (theta > 3) & (theta < 25) & (el[:, None] > 5)
ratio = (src.mean(2)[ring] / np.maximum(base.mean(2)[ring], 1e-3) - 1) / glow_shape[ring]
amp = float(np.clip(np.median(ratio), 0.0, 1.0))
disk = np.clip((1.2 - theta) / 0.4, 0, 1)
sky = base * (1 + amp * glow_shape[..., None]) + disk[..., None] * 0.6
sky = np.clip(sky, 0, 1)
Image.fromarray((sky * 255 + 0.5).astype(np.uint8)).save(OUT / "sky_clean.png")
print(json.dumps({"glow_amp": amp, "zenith": prof[0].round(3).tolist(), "horizon": prof[i1].round(3).tolist()}))
