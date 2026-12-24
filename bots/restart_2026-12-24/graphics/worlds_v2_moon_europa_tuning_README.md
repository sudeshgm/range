# Moon / Europa reference-tuning pass (worlds_v2)

Branch `rg-worlds` in /workspace/rg-worlds (local commit, not pushed). Date: 12 Dec 2026 (IST).
Source of truth for per-round changes and reasons: `docs/WORLDS_MOON_EUROPA.md` ("Tuning pass") in the repo.

## Contents

- `sheets/moon_ref_before_after_A.jpg`: NASA frame | before | after for AS11-40-5931, AS15-85-11425, AS16-117-18825
- `sheets/moon_ref_before_after_B.jpg`: AS17-147-22527 (LRV), AS12-48-7121, AS15-82-11057
- `sheets/europa_ref_before_after.jpg`: Juno PIA25696 / Galileo PIA23166 / Juno PIA25334 / Juno PIA26331 | before | after
- `sheets/sky_before_after.jpg`: Earth and Jupiter discs before / after
- `sheets/moon_eye_5poses.jpg`, `sheets/europa_eye_5poses.jpg`: eye camera at the 5 lap poses after tuning
- `shots/`: every single frame (eye, chase, high, overview, vehicle close-ups, wheel roll, sky) after tuning
- `python_cam/`: Python eye camera frames and `*_parity.json` (parity check)
- Before-tuning shots: /workspace/range-graphics-shots/worlds/ (v1)

Matched renders: eye height 1.6 m, FOV 49°, sun elevation and azimuth set from the reference frame, same exposure for all
Moon frames (no per-frame exposure). "Before" = commit 8066433, "after" = the tuned working tree (see the final commit).

## Per-round changes

Moon (details and reasons in the docs):
1. Albedo 0.12 to 0.095, tint, tile chroma 30 %, white sun; craters degraded (3 % young); rock law from Li et al. 2017 (Surveyor VI fit).
2. Photo-tile luminance soft limit (tanh), distance fade of tile contrast and normal strength.
3. Blotches traced to the bootprint photo tile (layer switch-off renders: shadows, tile, craterlet normals, macro albedo). Tile contrast 0.3, craterlet normals 0.4, procedural 1-3 cm soil grain, 2048 shadow map.
4. Pebbles 3 cm to 0.5 m (slope -2.5 below 0.8 m), also on the lane, no shadow under 9 cm, chunked for culling; track darkening 0.9.

Europa (trailing hemisphere, not leading):
1. Albedo 0.58, warmer beige tint, less saturated non-ice colour, tile chroma 40 %, tile contrast 0.55, white sun.
2. Craterlet normal strength 0.3; relief craters 40 to 16.

## Reference images (NASA public domain; fetched at medium size, deleted after the pass)

### Moon: Apollo Hasselblad (19)

| NASA ID | Title | Centre, date | URL |
|---|---|---|---|
| AS11-40-5903 | Astronaut Edwin Aldrin walks on lunar surface near leg of Lunar Module | JSC 1969-07-20 | https://images.nasa.gov/details/AS11-40-5903 |
| AS11-40-5931 | Astronaut Edwin Aldrin prepares to deploy EASEP on surface of moon | JSC 1969-07-20 | https://images.nasa.gov/details/AS11-40-5931 |
| AS12-47-6897 | Apollo 12 astronaut stands beside United States flag after is was unfurled | JSC 1969-11-19 | https://images.nasa.gov/details/AS12-47-6897 |
| AS12-48-7121 | View of Surveyor III in its crater | JSC 1969-11-20 | https://images.nasa.gov/details/AS12-48-7121 |
| AS14-66-9233 | Apollo 14 Mission image - Astronaut Edgar D. Mitchell, lunar module pilot for the Apollo 14 lunar la | JSC 1971-02-05 | https://images.nasa.gov/details/AS14-66-9233 |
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

### Europa: Galileo SSI / JunoCam (12)

| NASA ID | Title | Centre, date | URL |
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

### Jupiter (3)

| NASA ID | Title | Centre, date | URL |
|---|---|---|---|
| PIA04866 | Cassini Jupiter Portrait | JPL 2003-11-13 | https://images.nasa.gov/details/PIA04866 |
| PIA21775 | Jupiter's Great Red Spot in True Color | JPL 2017-07-27 | https://images.nasa.gov/details/PIA21775 |
| GSFC_20171208_ARCHIVE_E000537 | Hubble’s Planetary Portrait Captures New Changes in Jupiter’s Great Red Spot | GSFC 2017-12-08 | https://images.nasa.gov/details/GSFC_20171208_ARCHIVE_E000537 |

Not fetched: LROC NAC frames of the Apollo sites.

## Results

- Commit fb02e40 on rg-worlds (local, not pushed).
- `--check`: hellas, underwood, moon, europa all pass (height/plant errors ~1e-13).
- Identity vs ident_hashes.json (df25587): circuit, hellas, underwood all identical; Python grid hashes hellas b3e25a4d2d20e686, underwood 6b18f9765a9f1244 unchanged.
- Camera parity at s=330: Moon MAD 0, Europa MAD 0 (other earlier poses not re-run because of box load).
- Tests: plant, rovers, test_mars_finish, test_lap_policy, test_setup_v2 pass. test_generic_pipeline was still running at commit time (see report).
