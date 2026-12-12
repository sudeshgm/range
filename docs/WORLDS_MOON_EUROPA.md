# Moon and Europa worlds

Two airless worlds join Hellas (Mars), Underwood and the circuit. Select them with `?world=moon` or `?world=europa` in
the viewer (they also have tabs), or with `RANGE_WORLD=moon|europa` for the Python camera and LiDAR job
(`gpu_jobs/mars-three`). They are built by `buildSpace` in `src/range/worlds.ts` and drawn by `SpaceScene` in
`src/range/space.ts`. The baked JSON files are `gpu_jobs/mars-three/mars/{moon,europa}.json` (`mars_scene.py --check`
compares them with the TS code).

The existing worlds are unchanged. Every new plant parameter is optional, and when it is absent the code uses the old
literal, so Hellas, Underwood and the circuit run the same arithmetic. Their grid, hazard, drive and trial hashes are
byte-identical to df25587, and so are their default camera frames.

## Physical constants

| Constant | Moon | Europa | Source |
|---|---|---|---|
| Surface gravity g | 1.62 m/s² | 1.315 m/s² | NASA Moon fact sheet; NASA Jovian satellite fact sheet |
| Mean radius (horizon and far-terrain curvature drop d²/2R) | 1737.4 km | 1560.8 km | same |
| Atmosphere | none: `airDrag` 0, `fog` 0, black sky | none | same |
| Sun irradiance relative to 1 AU | 1 | 1/27.04 (5.2 AU) | Jupiter semi-major axis 5.20 AU |
| Sun angular diameter | 0.533° | 0.1025° | 0.533° × (1 AU / r) |
| Normal albedo of the ground | 0.12 | 0.65 | Lunar Sourcebook ch. 9 (mare 0.07–0.12); Buratti & Veverka 1983 and NASA fact sheet (Europa geometric albedo 0.67) |
| Ground colour tint (RGB) | 1.05 / 1.0 / 0.9 | 0.98 / 0.99 / 1.0; non-ice 0.62 / 0.47 / 0.34 | Apollo soil spectra rise to the red; Galileo SSI colour of the lineae and chaos material |
| Photometric function | lunar-Lambert L(g) (McEwen 1991) plus Hapke opposition surge B0 = 1.0, h = 0.06 | near-Lambert, B0 = 0.5, h = 0.02 | McEwen 1991; Helfenstein & Veverka 1987; Domingue et al. 1991 |
| Rock albedo | 0.16 (basalt) | 0.70 (ice blocks) | Lunar Sourcebook; same as the ice |
| Wheel-track darkening | ×0.84 | ×0.90 | LROC NAC images of the Apollo LRV tracks (disturbed regolith is darker) |
| Sky body | Earth, 1.90° wide, albedo 0.30 | Jupiter, 12.17° wide, geometric albedo 0.52 | 2·atan(6371/384400); 2·atan(71492/670900); NASA fact sheets |

### Site and sky geometry (`scripts/space/sky_geometry.py`)

The site frame is +x east, +y up, +z south. Both bodies are tidally locked, so the planet stays near the sub-planet
point and does not move across the sky.

- **Moon: Mare Undarum** (7° N, 68.95° E; IAU feature centre 7.5° N, 68.7° E). Sub-solar longitude 134.75°, which puts
  the Sun at 24.0° elevation in the east (morning). Earth is at 20.9° elevation in the west, phase angle 45.2°, 85 % lit
  (gibbous). Sun direction [0.9122, 0.4067, 0.0499]; Earth [-0.9332, 0.3566, 0.0443].
- **Europa: ridged plains** (8° N, 75.13° E, trailing hemisphere: 90° E is the trailing apex, so this site is on the darker, redder side). Sub-solar longitude 134.83°, Sun at 30.0° elevation
  in the east. Jupiter is at 14.7° elevation in the west, 12.17° across, phase angle 45.2°, 85 % lit. Sun direction
  [0.8632, 0.5, 0.0703]; Jupiter [-0.9665, 0.2541, 0.036].

The script reproduces the SPECS vectors to within 5e-4. They were rounded from an earlier run of the same geometry.

Earth's disc is the AS17 photograph mapped orthographically. The shader divides out the photo's own lighting and
re-lights it with the Sun from the computed direction. Earth's north points along the site's north-pole direction,
(0, sin lat, -cos lat). Jupiter is an equirectangular Cassini map on a sphere whose pole is Europa's spin axis (Europa
orbits in Jupiter's equatorial plane, so the bands run almost vertically for a low-latitude site with Jupiter low in
the west), with Minnaert limb darkening k = 0.9.

### Exposure and stars

Exposure is a camera setting, not a light level:

- **Moon:** exposure 0.38. Sunlit mare renders at about 0.45 display value, like a well-exposed Apollo Hasselblad frame.
- **Europa:** +3.0 EV over the Moon. Ice at albedo 0.65 under 1/27 of the sunlight has 0.20× the radiance of lunar
  regolith, so +2.3 EV would make the two equal; the extra +0.7 EV exposes the ice as white, as a photographer would.

**There are no stars.** At an exposure that renders sunlit ground they sit far below the noise floor. Apollo surface
photographs show none.

### Light

There is one sun with hard shadows. The only fill is sunlight bounced off the ground: a hemisphere light with a black
sky colour and ground colour = albedo × irradiance × sin(sun elevation). The ambient floor is 0.002 of the sun, standing
in for lens scatter. There is no fog and no environment map.

## Terrain

- **Route:** a closed loop, 827.2 m on the Moon and 833.9 m on Europa. The tightest curve radius is 40.7 m on the Moon
  and 27.3 m on Europa. The lane is 3.5 m half-width plus a 2.5 m shoulder on the Moon, and 4 m plus 3 m on Europa. It
  is a graded route: no crater wider than 1.6 m and no ridge taller than 0.3 m inside it.
- **Moon craters:** cumulative N(>D) = 0.079 D⁻² per m², the equilibrium distribution for lunar mare (Gault 1970), for
  D = 1–40 m. Depth-to-diameter d/D runs 0.04–0.2 and is mostly degraded (shallow). Rim height is (0.12–0.42)·d.
  Ejecta fall off as (R/r)³ to zero at 2.2 R. There is one fresh 34 m crater with a boulder field 52 m off the far
  straight.
- **Moon rocks:** the Surveyor distribution N(>D) = 3.7e-5 D^-2.11 per m² (Shoemaker & Morris 1969; Lunar Sourcebook
  ch. 4). Rocks of 0.5 m and larger are solid hazards (after the tuning pass the law is the Li et al. 2017 Surveyor VI fit, see below). Pebbles of 3–50 cm are visual only: the larger ones lie off the lane, the small ones (under 12 cm) also on it, all below the 36 cm LRV ground clearance.
- **Moon small craterlets:** a normal map with D 4 cm–1 m from the same equilibrium law. The regolith colour comes from
  the Apollo 11 bootprint photograph.
- **Europa ridges:** 260 ridges in three cross-cutting orientations, matching the ridge generations seen in Galileo SSI
  ridged plains. 12 % are big (6–14 m wide, 2–6 m high, 60–180 m long) and the rest small (0.8–3 m wide, 0.15–0.95 m
  high). 70 % of the big ridges and 35 % of the small ones are double ridges (two crests with a central trough).
- **Europa craters:** 16 small craters (40 drawn, 2 in 5 kept after the tuning pass), D 1.5–15.5 m. The surface is young, so there are few.
- **Europa chaos:** a patch of 70 tilted ice blocks, 0.8–4.4 m, inside the loop. There are also 30 scattered blocks.
- **Far terrain** (past ±22 m of the route, out to 2.6–2.7 km, beyond the 2.2 km horizon) is visual only and
  procedural. On the Moon it has craters D 12–600 m. On Europa it has 30 large ridges, 300–800 m wide and 15–75 m high,
  plus smaller ones. The surface drops by d²/2R for curvature.

## Vehicle and plant constants (`worlds.ts` `vehicle`, `plant.ts`)

| Constant | Moon (LRV) | Europa (hypothetical rover) | Basis |
|---|---|---|---|
| Wheelbase / track | 2.29 m / 1.83 m | plant defaults 2.8 m / 1.6 m | NSSDC LRV record, LRV Operations Handbook |
| Wheel radius / width (visual) | 0.409 m / 0.23 m | Curiosity glTF | same |
| Road grip μ | 0.55 | 0.35 | Moon: drawbar-pull coefficients of the LRV wire wheel on regolith, about 0.4–0.6 (Costes, Farmer & George 1972, NASA TR R-401). Europa: see the ice-friction note below. |
| Off-road grip μ | 0.45 | 0.30 | looser material |
| Motor top speed vTop (throttle fades as 1 − v/vTop) | 4.2 m/s (15 km/h) | 3.4 m/s (12 km/h) | LRV design speed about 13 km/h; Apollo 17 reached 18 km/h. Europa: a hypothetical choice. |
| Air drag | 0 | 0 | vacuum |
| Rolling resistance | 0.05 m/s² (Crr 0.031) | 0.026 m/s² (Crr 0.020) | Moon keeps the inherited plant literal. Europa: a hard-ice estimate. |
| Traction floor `aFloor` | 0 | 0 | traction is exactly μ·g, with no Earth-tuned floor |
| Off-road drag c0 / c1 | 0.06 / 0.01 | 0.03 / 0.01 | scaled from the plant defaults for low gravity |

**Ice friction note:** a "very slippery" Europa is wrong. Ice at about 100 K has no melt-water film, and lab ice-on-ice
kinetic friction at 98 K is μ ≈ 0.58 (Schulson & Fortt 2012, JGR 117, E12). There are no data for a wheel on 100 K
ice. We use μ = 0.35 on the road and 0.30 off it, a deliberately conservative middle value for metal or elastic wheels
on a frosty, granular surface. It is an assumption, not a measurement.

**Moon dust:** ballistic only, with no drag. Each grain flies a parabola under g = 1.62. Launch speed scales with
wheel speed: up v·(0.12 + 0.38h²), back v·(0.2 + 0.6h). It is a stateless steady-state rooster tail drawn in the
viewer, and physics never sees it.

## Laps (runTrial, scripted drivers, 420 s budget)

| World | Length | vla | jepa | safety | apex |
|---|---|---|---|---|---|
| Moon | 827.2 m | 264.82 s | 270.52 s | 275.57 s | 289.15 s |
| Europa | 833.9 m | DNF (off-road) | 307.25 s | 327.97 s | 326.43 s |

The Moon laps average about 11.4 km/h. Apollo traverses averaged roughly 8–10 km/h. The vla driver on Europa uses its
Earth-trained grip belief and leaves the road.

## Accuracy notes (what is not exact)

- **No public-domain or CC0 LRV model exists**, including in NASA-3D-Resources, so the LRV is a procedural stand-in
  built from the published dimensions. Its details are approximate: the console, the stowed high-gain antenna cone
  (lowered to keep it out of the eye camera), the TV camera, the seats and the pallet.
- **The Europa rover is hypothetical:** Curiosity with its arm and mast triangles removed, at 3.4 m/s. That is about
  80× faster than Curiosity drives.
- **Earth:** the face is whatever face the AS17 photo shows. Earth's rotation, its axial tilt relative to the site, and
  lunar libration are not modelled, and the Earth disc albedo is 0.30 (Bond), not the geometric 0.43.
- **Jupiter:** the central longitude is arbitrary and static (it rotates in 9.9 h in reality). Jupiter's shadow and
  eclipses of the Sun are not modelled.
- **Europa lineae:** the Galileo Conamara pattern is used about 200× scaled down (one tile per 240 m). Europa's
  metre-scale surface has never been imaged (the best is about 6 m/px), so the frost texture is procedural.
- **Lunar regolith normal map:** derived from photo luminance, a proxy rather than a measurement.
- **Mare albedo** 0.095 (Apollo 11 like; the mare range is 0.07–0.12).
- **Plant structure** is inherited from the Earth plant (bicycle model, grip circle). Only the constants above change.
- **Exposure:** the Europa +3 EV is a camera choice.
- **Far terrain** is procedural (no DEM).
- The **finish gate** stays on both worlds for the lap machinery.
- **Sun latitude** is 0 (the axial tilts of 1.5° and about 3° are ignored).

## Tuning pass (Dec 2026): what changed and why

Method: the eye camera was placed at 1.6 m looking along the ground, with the sun elevation and azimuth of the reference
frame (`scripts/space/cmp.mjs`, `window.space.matched()`), rendered, and compared with the NASA frame: luminance
percentiles and R/B ratio of ground crops, shadow vs sunlit contrast, rock and crater size and density, horizon, 1-10 m
roughness, and the sky disc. Only the `moon` and `europa` looks and entries changed. Hellas, the circuit and Underwood
code paths are untouched and their identity hashes are unchanged (see "Accuracy notes" for the check list).

### Moon

Mismatches measured before the pass: ground too warm (R/B 1.13-1.2, the Apollo scans read 0.96-1.07) and too bright
(median 150 against 107 for AS11-40-5931 at 14° sun); craters too crisp and too many bowls, where the mare frames show
shallow rounded depressions; far too few rocks (about 10-70x); the bootprint photo tile carried its own baked shadows and
glints, which showed as gravel blotches; wheel tracks too dark.

| Round | Change | Reason |
|---|---|---|
| 1 | Albedo 0.12 to 0.095, tint [1.03, 1.0, 0.96], chroma of the photo tile kept at 30 %, sun colour #fffcf8 (airless sun is white) | AS11/AS12/AS17 ground R/B 0.96-1.07 and brightness; Apollo 11 mare normal albedo ~0.09 |
| 1 | Craters: 3 % young (d/D 0.13-0.2, bright ejecta), the rest degraded d/D 0.025-0.08; far relief the same | the Apollo mare frames (AS11-40-5931, AS12-48-7121, AS15-85-11425) show soft, shallow craters |
| 1 | Rocks: N(>=D) = 2.7e-4 D^-3.68 per m² for D >= 0.8 m (Li et al. 2017, LPSC 48 abstract 1800, Surveyor VI mare fit), a shallower continuation below | replaces 3.7e-5 D^-2.11, which gave 10-70x too few rocks against the frames |
| 2 | Photo tile luminance soft-limited (tanh) to 0.6-1.45x its mean, a distance fade of tile contrast and normal strength | the bootprint crop has its own cast shadows; the scene sun must do the shading |
| 3 | Found the cause of the "camouflage" blotches by switching layers off per render (shadows, tile, craterlet normals, macro albedo): the photo tile. Tile contrast kept 0.7 to 0.3, soft limit 0.3-0.35, craterlet normal strength 0.85 to 0.4, a +-5 % procedural soil grain at 1-3 cm | AS11-40-5931 shows smooth, fine-grained soil at 1-6 m with sparse stones, not a high contrast pattern; the shadow map was not the cause |
| 3 | Shadow map 2048 over +-24 m, normal bias 0.09 (space worlds only, restored on dispose) | finer shadows for rocks |
| 4 | Visual pebbles from 3 cm to 0.5 m, N from the same law with slope -2.5 below 0.8 m (about 2.2 per m² above 3 cm, 0.1 per m² above 10 cm), also on the lane (under 12 cm only); under 9 cm they cast no shadow; chunked per 48 m cell for frustum culling | 2.3 cm shadow texels turn small shadows into pixel blotches; the Apollo traverses have pebbles on the track |
| 4 | Wheel-track darkening x0.84 to x0.9 | LROC NAC and surface frames show tracks at ~10 % contrast |

### Europa (trailing hemisphere)

The site (8° N, 75.13° E) is on the **trailing** hemisphere, not the leading one as the first docs said: 90° E is the
trailing apex. Its surface is darker and redder (radiolytic sulfur-rich material).

Extrapolated, not measured: anything finer than the best Galileo resolution (about 6 m/px at 1:1; PIA21431 and the
chaos frames are the best). Metre-scale roughness, the sub-metre craterlet population, the regolith grain and the
lineae edges at human scale are physical extrapolations from the Galileo SSI frames and Juno JunoCam true-colour frames.
The surface at 1-10 m being smooth, fine-grained and sintered/gardened ice, with ridges and chaos as the only large
relief, is an inference, not an observation.

| Round | Change | Reason |
|---|---|---|
| 1 | Albedo 0.65 to 0.58 (trailing side, 0.55-0.6), tint [1.04, 1.0, 0.9], non-ice colour [0.74, 0.62, 0.5] instead of [0.62, 0.47, 0.34], colour of the photo tile kept at 40 %, tile contrast x0.55, sun colour white | JunoCam true colour PIA25696/PIA25334/PIA26331 is beige-grey with brown streaks, much less saturated than the enhanced Galileo frames; the Galileo natural-colour PIA00502 trailing side reads R/B ~1.3 |
| 2 | Craterlet normal strength 0.85 to 0.3; 40 to 16 relief craters (the random draws are unchanged so later hazards keep their places) | Europa's crater retention age is 40-90 Myr (Bierhaus et al. 2005); 1-15 m craters are far sparser than the Moon's equilibrium |

### Remaining honest gaps

- The Moon after the pass is smoother than the Apollo frames: real soil has more fine-scale texture, more small rocks with
  crisp dark shadows, and a bright halo around the anti-solar point. Small rocks are rendered, but visually too weak
  against the soil at these resolutions; stronger texture came back as the same blotchy pattern, so it was left low.
- Wheel tracks are straight bands; the real ones are subtle chevron imprints.
- Veiling glare of the Apollo film (the bright ground in sun-facing frames such as AS15-82-11057) is not modelled.
- Hazard rocks (0.5 m and up) use slope -2.3 below 0.8 m, the visual pebbles -2.5 (a 10 % difference at 0.5 m).
- Europa has no human-scale imagery: colour, grain and roughness at 1-10 m are extrapolated. Jupiter's longitude is static.
- The Earth disc is the AS17-148-22727 face re-lit at the computed phase.

## Reference set used for the tuning pass (December 2026)

All images are NASA public domain (credit NASA/JSC, NASA/JPL-Caltech, NASA/GSFC, SwRI/MSSS for JunoCam), fetched at NASA
Images API "medium" size into a scratch folder, used only for side-by-side viewing and for measuring percentiles and colour
ratios, then deleted. Nothing from them is shipped or copied into a texture. No ESA material, no generated imagery.

### Moon: Apollo Hasselblad frames (19)
| NASA ID | Title (NASA Images API) | Centre, date | URL |
|---|---|---|---|
| AS11-40-5903 | Astronaut Edwin Aldrin walks on lunar surface near leg of Lunar Module | JSC 1969-07-20 | https://images.nasa.gov/details/AS11-40-5903 |
| AS11-40-5931 | Astronaut Edwin Aldrin prepares to deploy EASEP on surface of moon | JSC 1969-07-20 | https://images.nasa.gov/details/AS11-40-5931 |
| AS12-47-6897 | Apollo 12 astronaut stands beside United States flag after is was unfurled | JSC 1969-11-19 | https://images.nasa.gov/details/AS12-47-6897 |
| AS12-48-7121 | View of Surveyor III in its crater | JSC 1969-11-20 | https://images.nasa.gov/details/AS12-48-7121 |
| AS14-66-9233 | Apollo 14 Mission image - Astronaut Edgar D. Mitchell, lunar module pilot for the Apollo 1 | JSC 1971-02-05 | https://images.nasa.gov/details/AS14-66-9233 |
| AS15-82-11057 | Lunar Module photographed against lunarscape during Apollo 15 EVA | JSC 1971-07-31 | https://images.nasa.gov/details/AS15-82-11057 |
| AS15-85-11425 | Apollo 15 Mission image - Panoramic view north of Station 1, northwest of Hadley Rille | JSC 1971-07-31 | https://images.nasa.gov/details/AS15-85-11425 |
| AS15-85-11514 | Astronaut David Scott on slope of Hadley Delta during Apollo 15 EVA | JSC 1971-07-31 | https://images.nasa.gov/details/AS15-85-11514 |
| AS15-86-11603 | Astronaut James Irwin works at Lunar Roving Vehicle during Apollo 15 EVA | JSC 1971-07-31 | https://images.nasa.gov/details/AS15-86-11603 |
| AS16-107-17436 | View of the Lunar Module "Orion" and Lunar Roving Vehicle during first EVA | JSC 1972-04-21 | https://images.nasa.gov/details/AS16-107-17436 |
| AS16-113-18339 | Astronaut John Young leaps from lunar surface to salute flag | JSC 1971-04-20 | https://images.nasa.gov/details/AS16-113-18339 |
| AS16-114-18421 | Apollo 16 Mission image - Panoramic view of Station 1  | JSC 1972-04-16 | https://images.nasa.gov/details/AS16-114-18421 |
| AS16-114-18439 | Astronaut John Young in shadow of Lunar Module behind ultraviolet camera | JSC 1972-04-22 | https://images.nasa.gov/details/AS16-114-18439 |
| AS16-117-18825 | Astronaut John Young collecting samples at North Ray crater during EVA | JSC 1972-04-23 | https://images.nasa.gov/details/AS16-117-18825 |
| AS17-137-20989 | View of the orange soil which Apollo 17 crewmen found at Station 4 during EVA | JSC 1972-12-12 | https://images.nasa.gov/details/AS17-137-20989 |
| AS17-140-21497 | Apollo 17 Mission image - Sta 6,Panoramic,LMP | JSC 1972-12-13 | https://images.nasa.gov/details/AS17-140-21497 |
| AS17-145-22183 | Panoramic view of Station 5 (Camelot Crater) during Apollo 17 EVA-2 | JSC 1972-12-12 | https://images.nasa.gov/details/AS17-145-22183 |
| AS17-147-22526 | Astronaut Eugene Cernan drives the Lunar Roving Vehicle during first EVA | JSC 1972-12-10 | https://images.nasa.gov/details/AS17-147-22526 |
| AS17-147-22527 | Astronaut Eugene Cernan drives the Lunar Roving Vehicle during first EVA | JSC 1972-12-10 | https://images.nasa.gov/details/AS17-147-22527 |

### Europa: Galileo SSI and Juno JunoCam (12)
| NASA ID | Title (NASA Images API) | Centre, date | URL |
|---|---|---|---|
| PIA00275 | Europa In Color | JPL 1997-09-07 | https://images.nasa.gov/details/PIA00275 |
| PIA00502 | Natural and False Color Views of Europa | JPL 1997-11-18 | https://images.nasa.gov/details/PIA00502 |
| PIA01403 | A Closer Look at Chaos on Europa | JPL 1998-05-21 | https://images.nasa.gov/details/PIA01403 |
| PIA03878 | Ruddy Freckles on Europa | JPL 2002-10-30 | https://images.nasa.gov/details/PIA03878 |
| PIA21431 | Highest-resolution Europa Image & Mosaic from Galileo | JPL 2017-02-08 | https://images.nasa.gov/details/PIA21431 |
| PIA23166 | Europa's Rhadamanthys Linea | JPL 2019-04-11 | https://images.nasa.gov/details/PIA23166 |
| PIA23872 | Crisscrossing Bands | JPL 2020-05-01 | https://images.nasa.gov/details/PIA23872 |
| PIA23873 | Chaos Near Agenor Linea | JPL 2020-05-01 | https://images.nasa.gov/details/PIA23873 |
| PIA25330 | First Image of Europa From Juno's Close Flyby | JPL 2022-09-29 | https://images.nasa.gov/details/PIA25330 |
| PIA25334 | JunoCam Image of Europa From Flyby | JPL 2022-10-06 | https://images.nasa.gov/details/PIA25334 |
| PIA25696 | JunoCam Close-Up of Europa | JPL 2022-12-14 | https://images.nasa.gov/details/PIA25696 |
| PIA26331 | A JunoCam View of Europa | JPL 2024-05-15 | https://images.nasa.gov/details/PIA26331 |

### Jupiter for the sky disc (3)
| NASA ID | Title (NASA Images API) | Centre, date | URL |
|---|---|---|---|
| PIA04866 | Cassini Jupiter Portrait | JPL 2003-11-13 | https://images.nasa.gov/details/PIA04866 |
| PIA21775 | Jupiter's Great Red Spot in True Color | JPL 2017-07-27 | https://images.nasa.gov/details/PIA21775 |
| GSFC_20171208_ARCHIVE_E000537 | Hubble’s Planetary Portrait Captures New Changes in Jupiter’s Great Red Spot | GSFC 2017-12-08 | https://images.nasa.gov/details/GSFC_20171208_ARCHIVE_E000537 |

Not obtained: LROC NAC images of the Apollo sites (not fetched in this pass; the rock counts rely on Li et al. 2017
instead of the images themselves).

## Camera parity

`gpu_jobs/mars-three/space_parity.py` renders the Python rover eye camera (`space_scene.SpaceRenderer` → woods_cam
`?world=`) at the viewer's shot poses (`scripts/space/shoot.mjs`) and writes the pixel difference. Both sides run the
same `SpaceScene` code in headless Chrome. LiDAR uses the shared `ms.Renderer._grid` of `heightAt`, so it sees exactly
what the wheels drive on.

Result: the Python eye frame (512×288, `navsim_cam cam_f0`) was byte-identical to the viewer's eye frame (MAD 0, max
difference 0) at Moon poses s = 40, 330, 690 and Europa poses s = 40, 330. LiDAR returns 72–80 k points per scan.
Hellas, Underwood and the circuit give byte-identical grids and default frames before and after this change.
