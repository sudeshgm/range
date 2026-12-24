# Mars horizon and sky assets from Perseverance Navcam

Credit: **NASA/JPL-Caltech**. Raw images from
https://mars.nasa.gov/mars2020/multimedia/raw-images/ via the JSON API
`https://mars.nasa.gov/rss/api/?feed=raw_images&category=mars2020&feedtype=json`.
NASA imagery is generally not subject to copyright in the US; acknowledge NASA
as the source and do not imply endorsement or use the NASA insignia. See
https://www.nasa.gov/nasa-brand-center/images-and-media/

## What was fetched

41 full-resolution ECM colour PNGs (72 MB), all at **site 93, drive 0**
(the rover had not driven between the two sols). Metadata: `raw/catalog.json`
and `out/fetched.json`.

| Sequence | Sol | LMST | What | Coverage |
|---|---|---|---|---|
| NCAM00501 | 2023, 29 Oct 2026 10:10–10:15 UTC | 14:36–14:41 | 5 Left Navcam full frames (1280×960, 4× downsample of 5120×3840). Four cardinal pointings at mast el ≈ +25° plus a near-zenith frame. | **360°** of distant hills and sky. Primary source. |
| NCAM13022 | 2022, 28 Oct 2026 ~10:59–11:02 UTC | 16:02–16:05 | 3 mast az (−158°, −85°, −11°) × Left/Right, top mosaic tiles only | Mid-ground hills, used only to fill gaps |
| NCAM03022 | 2022, 28 Oct 2026 ~08:47–08:51 UTC | 13:54–13:59 | 3 mast az (−75°, +2.5°, +74°) × Left/Right, 2×2 mosaic tiles | Downward views; the user-linked stereo pair is sclk 0846447991 |

The four browse URLs the user sent are the 320 px previews of:

- `NLF_2023_0846539247_993ECM_…NCAM00501` (az ≈ 0°, el ≈ +25°)
- `NLF_2022_0846447991_222ECM_…NCAM03022` and the matching `NRF_` (stereo pair, az ≈ +74°, el ≈ −26°)
- `NRF_2022_0846455714_722ECM_…NCAM13022` (az ≈ −85°, el ≈ −16°)

Azimuth and elevation come from the API `extended.mastAz` / `mastEl` and from
the CAHVORE camera model (`camera.camera_model_component_list`). Rover frame is
+X forward, +Y right, +Z down; elevation is `asin(−Z)`, azimuth `atan2(Y, X)`.
Sun, measured in the zenith frame: **az ≈ 164°, el ≈ 64.2°**.

## Outputs (`out/`)

- `horizon_band.png` — 4096×640 RGBA. Equirectangular strip, **el +20° (top) to −12° (bottom)**,
  360° wrap. Alpha is 1 on hills/terrain, 0 on sky, with a short soft edge.
- `sky_equirect.png` — 4096×2048 RGB. Photographic Navcam sky where the +25°
  frames cover it (up to about el +43°); a smooth fitted gradient (plus a sun
  glow at the measured solar az/el) fills the zenith and the gaps.
  **Elevations above ~43° are extrapolated — the zenith frame was auto-exposed
  for the sun and was not used for colour.**
- `sky_cubemap/{px,nx,py,ny,pz,nz}.png` — 1024 px faces, Y-up world with
  +X = rover forward, +Y = up (rover −Z), +Z = rover right. three.js
  `CubeTextureLoader` can take them in that order.
- `preview_az±*.png` — 60° FOV, camera height 1.5 m, compositing the sky,
  the horizon band, and the `rocky_regolith` ground texture.
- `contact_sheet.png` — sky, band (on a checker), and the preview views.
- `fetched.json`, `info.json`, `sky_meta.json`, `stereo_info.json`.

Colour is shifted toward Mastcam-Z sol-90 natural colour (same von Kries gain
as the ground textures). Pipeline is CPU-only (numpy / OpenCV / scipy, no torch).

## Stereo (optional far-terrain)

The NLF/NRF pair at sclk 0846447991 has a **0.42 m** baseline. At a 500 m
ridgeline the parallax is about 3 arcmin (about one Navcam pixel), so disparity
cannot order distant hills. No far-terrain height strip was written.

## Limitations

- Navcam frames 90° apart have only ~71° of horizontal FOV near the bottom, so
  there are triangular **gaps** in the band (visible around az ≈ +40°). They
  were not invented away.
- A few **crest fringes** (a light outline on some hills) remain from the soft
  alpha. One 00501 frame still shows a small **rover fixture** on the mid-ground
  (az ≈ 180°).
- Exposure varies between the four cardinal frames; they were loosely matched
  but the sun-side sky is brighter, which is real.
- The near tiled ground and the photographic mid-ground do not share a metric
  scale; the join is visible in the previews.
- Heights in the photos are not metric. The band is a cylinder at infinity.

## Integration notes (nothing was edited or pushed in `sudeshgm/range`)

**Viewer (`src/range/view.ts`)**

- Hellas sky is a 520 m `SphereGeometry` with a `ShaderMaterial` (BackSide,
  depthWrite false, `renderOrder = -1`). It mixes `world.horizon` `#d7a484`
  with `world.zenith` `#e6cbb6` by `smoothstep(0, 0.62, dir.y)`, then adds a
  procedural sun (`sunColor` `#ffd0aa`, `sun` `[0.62, 0.58, 0.2]`, powers
  1200 and 5). The dome is parented to the camera each frame.
- `scene.background` and `FogExp2` both use `world.horizon`; `fog` is 0.0012.
- A **horizon cylinder** (or a second, closer sky-sphere) can sit just inside
  the dome: map `horizon_band.png` with `transparent: true`, U = azimuth/360,
  V from el=+20° to −12°. Keep the existing dome *behind* it (or swap the
  dome shader for `sky_equirect.png` / the cubemap as an env map). If the
  texture includes the sun glow, dim or drop the procedural sun so it is not
  drawn twice. Fog will still tint distant terrain toward `#d7a484`; you may
  want to nudge that colour toward the photographic horizon.

**Headless renderer (`gpu_jobs/mars-three/mars_scene.py`)**

- Sky is a line-for-line port of the dome shader (no tone mapping, no fog on
  sky rays). Terrain uses `slabs_diff.jpg` plus the rust tint; far “terrain”
  is just the heightfield plus fog to `horizon`.
- Plugging in: for miss rays, sample `sky_equirect` (or the band, then the
  sky) by ray azimuth/elevation instead of the analytic mix. Fog on hit rays
  should keep the same `horizon` colour unless you also change the viewer, or
  the port-check (`check_port`) and camera-frame diffs will move.

**Port-check.** `check_port` compares the plant/height to `hellas.json`, not
pixels. Changing sky or fog colour does not break that check, but it *does*
change what the rover cameras see, so older Mars traces would no longer match
new frames.
