#!/usr/bin/env python3
"""Pack the Perseverance-derived Hellas ground, sky and horizon assets into public/assets.

Inputs are the box-built prototypes (see public/assets/sky/README.md for how they were made):
  SRC/out/{rocky_regolith,bedrock,sand_regolith}/{albedo_marscolor,normal,roughness}.png
  SRC/horizon/out/{sky_clean.png,horizon_band_v2.png}  (sky: horizon/clean_sky.py, de-seamed sky_equirect.png;
    band: horizon/fill_band.py, gaps filled from NCAM00500; scripts copied under scripts/mars-world/horizon/)
Outputs (committed):
  public/assets/ground/mars_{rocky,bedrock,sand}_{diff.jpg,nor.png,rough.jpg}
  public/assets/sky/mars_sky.jpg (2048x1024 equirect),
    mars_horizon.jpg + mars_horizon_a.png (4096x640 band colour + alpha, split so browsers do not
    un-premultiply the crest), mars_sky.json

  python3 scripts/mars-world/make_nasa_assets.py [--src /workspace/mars-textures] [--band PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SETS = {"rocky": "rocky_regolith", "bedrock": "bedrock", "sand": "sand_regolith"}
BAND_EL = (20.0, -12.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/workspace/mars-textures"))
    ap.add_argument("--band", type=Path, default=None, help="horizon band RGBA png (default SRC/horizon/out/horizon_band_v2.png)")
    ap.add_argument("--sets", default="rocky,bedrock,sand")
    a = ap.parse_args()
    ground = ROOT / "public" / "assets" / "ground"
    sky = ROOT / "public" / "assets" / "sky"
    sky.mkdir(parents=True, exist_ok=True)
    for key in a.sets.split(","):
        d = a.src / "out" / SETS[key]
        Image.open(d / "albedo_marscolor.png").convert("RGB").save(ground / f"mars_{key}_diff.jpg", quality=90, optimize=True)
        Image.open(d / "normal.png").convert("RGB").save(ground / f"mars_{key}_nor.png", optimize=True)
        Image.open(d / "roughness.png").convert("L").save(ground / f"mars_{key}_rough.jpg", quality=90, optimize=True)
    eq = Image.open(a.src / "horizon" / "out" / "sky_clean.png").convert("RGB")  # horizon/clean_sky.py
    eq.resize((2048, 1024), Image.LANCZOS).save(sky / "mars_sky.jpg", quality=92, optimize=True)
    band_path = a.band or a.src / "horizon" / "out" / "horizon_band_v2.png"
    band = Image.open(band_path).convert("RGBA")
    band.convert("RGB").save(sky / "mars_horizon.jpg", quality=90, optimize=True)
    band.getchannel("A").save(sky / "mars_horizon_a.png", optimize=True)
    # fog / horizon colour: mean opaque band colour at el -1..+1 (display sRGB values, as stored in the file)
    b = np.asarray(band).astype(np.float64) / 255.0
    h = b.shape[0]
    el = BAND_EL[0] - (np.arange(h) + 0.5) / h * (BAND_EL[0] - BAND_EL[1])
    rows = b[(el >= -1.0) & (el <= 1.0)]
    opaque = rows[..., 3] > 0.9
    fog = rows[..., :3][opaque].mean(0)
    meta = json.loads((a.src / "horizon" / "out" / "sky_meta.json").read_text())
    out = {
        "credit": "NASA/JPL-Caltech (Perseverance Navcam, site 93, sols 2022-2023)",
        "sky": "mars_sky.jpg: equirect 2048x1024, u = (az + 180) / 360, el +90 (top) to -90 (bottom)",
        "band": f"mars_horizon.jpg (rgb) + mars_horizon_a.png (alpha = hills): 4096x{band.height}, u = (az + 180) / 360, el {BAND_EL[0]:+g} (top) to {BAND_EL[1]:+g} (bottom), alpha = hills",
        "az": "rover-frame azimuth, clockwise from above (+X forward -> +Y right); world az = atan2(z, x) in the Y-up scene",
        "sun_az_deg": meta["sun_az"],
        "sun_el_deg": meta["sun_el"],
        "fog_srgb": [round(float(c), 4) for c in fog],
    }
    (sky / "mars_sky.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    for p in sorted(list(ground.glob("mars_*")) + list(sky.glob("mars_*"))):
        print(f"{p.relative_to(ROOT)} {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
