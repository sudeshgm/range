# Moon / Europa assets (`public/assets/space/`)

Every file here is made by `scripts/space/make_space_assets.py` from **NASA public-domain imagery**, or generated
procedurally by that script. No ESA, no CC-BY, no non-commercial sources. No AI image generation, no model weights.
NASA imagery is generally not under US copyright (NASA Images and Media Usage Guidelines,
https://www.nasa.gov/nasa-brand-center/images-and-media/). We credit NASA as the source. Nothing here implies NASA endorsement, and
no NASA insignia or logo is used. The total is about 2.7 MB.

| File | Source | Credit / licence | What was done |
|---|---|---|---|
| `moon/regolith_diff.jpg` | nasa/NASA-3D-Resources, `Images and Textures/Moon - Apollo Astronaut Bootprint/Moon - Apollo Astronaut Bootprint.jpg` (https://github.com/nasa/NASA-3D-Resources). This is the Apollo 11 bootprint Hasselblad photograph (AS11-40-5878 series). | NASA/JSC, public domain | Inpainted the reseau crosses. Cropped bare regolith beside the print and flattened the lighting. Kept 30 % of the film colour cast. Quilted to a 1024 px periodic tile (about 0.45 m) and normalised the mean to 0.5, so albedo is set in code (0.095 after the Dec 2026 tuning pass; the tile's contrast is kept at 30 % and soft-limited in the shader). |
| `moon/regolith_nor.jpg` | same photograph | NASA/JSC, public domain | Normal map from photo luminance. This is a shape-from-shading **proxy**, not a measurement. |
| `moon/craterlets_nor.jpg` | procedural | n/a | An 8 m periodic tile of 3154 craterlets, D 4 cm to 1 m, drawn from the lunar equilibrium size-frequency law N(>D) = 0.079 D^-2 m^-2 (Gault 1970). RMS slope 12°. |
| `moon/earth_disc.jpg` | AS17-148-22727 "The Blue Marble", 1280 px copy, https://commons.wikimedia.org/wiki/File:The_Earth_seen_from_Apollo_17.jpg | NASA/JSC (Apollo 17 crew), public domain | Cropped to the disc, 512 px. The shader removes the photo's own (near-full) lighting and re-lights it at the computed phase. |
| `moon/lrv_tyre.png` | procedural | n/a | Woven zinc-coated piano-wire mesh with titanium chevron treads, after the LRV wire-mesh wheel (NSSDC / LRV Operations Handbook descriptions). |
| `europa/jupiter.jpg` | PIA07782, Cassini ISS true-colour global map of Jupiter, https://assets.science.nasa.gov/content/dam/science/psd/photojournal/pia/pia07/pia07782/PIA07782.jpg | NASA/JPL/Space Science Institute, public domain | Resized to 2048×1024 equirectangular. Brightness is scaled in the shader to Jupiter's geometric albedo 0.52. |
| `europa/lineae_mask.jpg` | PIA01127, Galileo SSI enhanced-colour Conamara Chaos, https://assets.science.nasa.gov/content/dam/science/psd/photojournal/pia/pia01/pia01127/PIA01127.jpg | NASA/JPL/University of Arizona, public domain | A redness (non-ice) mask from the colour ratio, quilted to a periodic tile. The scene uses it about 200× smaller than real scale (one tile per 240 m). |
| `europa/frost_diff.jpg`, `europa/frost_nor.jpg` | procedural | n/a | Metre-scale frost and ice grain. Galileo's best images reach only about 6 m/px, so nothing finer is known. |

Reused existing repo assets (credited in `../CREDITS.md`):

- `moon_rock_01`: a Poly Haven CC0 scan, used for the lunar physics stones with its albedo scaled to a basalt value of about 0.16.
- `curiosity.glb`: NASA/JPL-Caltech, public domain. Used for the hypothetical Europa rover, with the arm and mast triangles dropped in code.

Source images were downloaded to a scratch folder and are not shipped. Re-run the script with them in `SRC_DIR` to rebuild.

## Reference images used for tuning (Dec 2026, not shipped)

NASA public-domain images viewed side by side with renders and then deleted: Apollo Hasselblad frames AS11-40-5903, AS11-40-5931, AS12-47-6897, AS12-48-7121, AS14-66-9233, AS15-82-11057, AS15-85-11425, AS15-85-11514, AS15-86-11603, AS16-107-17436, AS16-113-18339, AS16-114-18421, AS16-114-18439, AS16-117-18825, AS17-137-20989, AS17-140-21497, AS17-145-22183, AS17-147-22526, AS17-147-22527; Galileo SSI and JunoCam frames PIA00275, PIA00502, PIA01403, PIA03878, PIA21431, PIA23166, PIA23872, PIA23873, PIA25330, PIA25334, PIA25696, PIA26331; Jupiter PIA04866, PIA21775, GSFC_20171208_ARCHIVE_E000537. Full table with titles and URLs: `docs/WORLDS_MOON_EUROPA.md`. No texture or mesh was derived from them; the only new look data are numbers (albedo, tint, rock and crater statistics).
