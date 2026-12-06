# Hellas sky and horizon (Mars "nasa" look)

Credit: **NASA/JPL-Caltech** (Perseverance Navcam). The Mastcam-Z frames used as the colour reference are **NASA/JPL-Caltech/ASU**.
The images come from the public raw-image archive (mars.nasa.gov/mars2020/multimedia/raw-images). They are used under NASA's Images and Media Usage Guidelines: NASA is named as the source, no endorsement is implied, and no NASA insignia or logo is used. Raw images are not colour-calibrated.

| file | what it is |
|---|---|
| `mars_sky.jpg` | 2048x1024 equirect. u = (az + 180) / 360, v from el +90 (top) to -90 (bottom). |
| `mars_horizon.jpg` + `mars_horizon_a.png` | 4096x640 horizon band, colour + alpha (alpha marks the hills). Elevation runs from +20 (top) to -12 (bottom); u is the same as the sky's. Colour and alpha are separate files because a browser un-premultiplies an RGBA image when it decodes it, which left a light fringe on the crests. |
| `mars_sky.json` | Conventions, the photo sun az/el, and `fog_srgb`, the mean opaque band colour at el -1..+1. view.ts and mars_scene.py use that value as their fog colour. |

Az is rover-frame azimuth, clockwise from above. view.ts rotates the sky so that the photo sun (az 164°) lies over `world.sun`. `skyAzOffset()` in view.ts and `Renderer.az_off` in mars_scene.py do this rotation.

## Sources and build

- Site 93 (sols 2022-2023) panorama, made of Navcam NCAM00501 mast-up frames plus NCAM13022/NCAM03022 tiles. A Von Kries gain brings it toward the colour of the Mastcam-Z sol-90 frames. Built by `scripts/mars-world/horizon/build_horizon.py` (CAHVORE camera models in `cahvore.py`).
- Band v2 (`fill_band.py`): the NCAM00500 frames (NLG_2023_08465394xx…, 5 frames, gray) fill the wedges between the cardinal frames and replace the rover-deck fixture near az 180. They are colourised with the panorama's smoothed chroma and one global gain. The skyline is cut per column on the gray strip and clamped to a 61-column running median, which removes frame-edge spikes. The crest pixels take the hill colour from just below the cut. Pixels that no frame covers are inpainted.
- Sky (`clean_sky.py`): the stitched sky had exposure steps from frame to frame. It is rebuilt from the per-elevation median colour (sampled away from the sun) plus a sun glow fitted to the photo, so the result has no seams.
- The scripts are copies of the box prototypes and expect the /workspace/mars-textures/horizon layout. `scripts/mars-world/make_nasa_assets.py` packs their outputs into this folder.
