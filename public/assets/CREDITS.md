# Asset credits

Ground textures are Poly Haven CC0 scans, used as photographed. Mars color is `red_laterite`. The cracked-rock relief is `rocky_terrain`. Forest floor, grass, and asphalt are their own scans. `moon_rock_01`, `shrub_02`, and `fern_02` are Poly Haven CC0 models.

Forest ground mixes Poly Haven `forest_floor`, `forest_leaves_02`, and `mud_forest`. Trunks use `pine_bark`. Bushes are `shrub_03`, small boulders are `rock_07`.

The Mars vehicle is NASA/JPL-Caltech's Curiosity rover glTF (public domain). Forest and circuit vehicles are Kenney CC0.

## Mars "nasa" look (ground/mars_*, sky/mars_*)

The Hellas ground sets (`ground/mars_rocky_*`, `mars_bedrock_*`, `mars_sand_*`), the sky (`sky/mars_sky.jpg`) and the horizon band (`sky/mars_horizon.jpg`, `mars_horizon_a.png`) are derived from Perseverance raw images. Credit: **NASA/JPL-Caltech**. The Mastcam-Z frames used as the colour reference are **NASA/JPL-Caltech/ASU**.

How we use them, following NASA's Images and Media Usage Guidelines: NASA imagery, including texture maps made from it, is generally not under US copyright. We name NASA as the source. Nothing here implies that NASA endorses this project, and no NASA insignia or logo is used. The raw images are not colour-calibrated. Our colour is an approximation balanced against Mastcam-Z. See `sky/README.md` for the source frames and how the assets were made. The older Poly Haven `slabs_*` ground is kept for `?marslook=classic`.

Ground source frames. Albedo comes from the frame itself. Normal and roughness come from a monocular depth estimate made with depth-anything-v2-small, Apache-2.0; the model is not shipped.

- `mars_rocky`: FLF_2057_0849551464_020ECM_N0930000FHAZ02008_04_090J (Front Hazcam, sol 2057).
- `mars_bedrock`: FLF_0721_0730952813_309ECM_N0345120FHAZ02008_04_095J (Front Hazcam, sol 721).
- `mars_sand`: NLF_2057_0849551359_488ECM_N0930000NCAM00709_02_090J (Navcam, sol 2057).

## Mars "nasa_v2" look (ground/mars_v2_*)

`?marslook=nasa_v2` (Python: `MARS_LOOK=nasa_v2`) keeps the `nasa` look and adds four ground materials and a patch layout. Nothing in it is
non-commercial or share-alike; every source is a NASA image (not under US copyright, same usage notes as the `nasa` look above).

- Layers (`ground/mars_v2_diff.jpg`, `mars_v2_nor.png`, `mars_v2_rough.jpg`; dust, dark sand, light-toned bedrock, pebble lag):
  four Perseverance **Mastcam-Z left** raw frames, credit **NASA/JPL-Caltech/ASU**. The URL pattern is
  `https://mars.nasa.gov/mars2020-raw-images/pub/ods/surface/sol/<sol>/ids/edr/browse/zcam/<image id>01.png`.
  - dust: `ZL0_1102_0764775992_943EBY_N0511590ZCAM07114_1100LMJ` (sol 1102)
  - sand: `ZL0_0215_0686025405_535EBY_N0072050ZCAM08255_1100LMJ` (sol 215)
  - bedrock: `ZL0_0215_0686024572_534EBY_N0072050ZCAM08255_1100LMJ` (sol 215)
  - pebble: `ZL0_1326_0784664614_864EBY_N0620000ZCAM07125_1100LMJ` (sol 1326)
  Albedo is the frame (flattened light, rover parts inpainted, quilted and made periodic); chroma is pulled towards `mars_rocky` and the
  luminance set relative to it. Normal and roughness maps come from a monocular depth estimate (depth-anything-v2-small, Apache-2.0, not
  shipped) plus, for the sand layer, procedural ripple relief (the rippled Mastcam-Z frames we found were rover wheel tracks).
- Patch layout (`mars_v2_splat_a.png`, `mars_v2_splat_b.png`, `mars_v2_splat.json`): derived from the HiRISE RED browse image
  **ESP_045994_1985** (credit **NASA/JPL-Caltech/UArizona**), https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/ESP/ORB_045900_045999/ESP_045994_1985/ESP_045994_1985_RED.browse.jpg.
  Only weights derived from its brightness and texture energy are shipped, not the image.
- Rebuild: `scripts/mars-world/make_mars_v2_ground.py --src <dir> --fetch` and `scripts/mars-world/make_mars_v2_splat.py`.

## Underwood "woods_v2" look (woods/*)

`?woodslook=woods_v2` uses the CC0 Poly Haven sets in `woods/` (forest_leaves_04, brown_mud_leaves_01, muddy_tracks,
rocky_trail, river_small_rocks, fir_sapling_medium (its colours drive the procedural branch atlas of the 3D crowns), dead_tree_trunk, dead_tree_trunk_02,
tree_stump_01, rock_moss_set_01, dry_branches_medium_01, and the niederwihl_forest HDRI). Per-file sources, authors and
how each was processed are in `woods/ASSETS.md`. The default Underwood look is unchanged.

## SUV "suv_v2" look

`?suvlook=suv_v2` draws a procedural SUV built in code (`src/range/suv.ts`): no model or texture assets. The default
vehicle (Kenney Car Kit `truck.glb`, CC0) is unchanged.


## Underwood "woods_v3" look and "suv_v3" SUV

`?woodslook=woods_v3` reuses the Poly Haven CC0 scans of woods_v2 at 2k with their own AO and roughness maps (forest_leaves_04,
brown_mud_leaves_01, muddy_tracks, rocky_trail, river_small_rocks; models dead_tree_trunk, dead_tree_trunk_02, tree_stump_01,
rock_moss_set_01, dry_branches_medium_01) and the 1k HDR of the CC0 HDRI niederwihl_forest (Adrian Kubasa) as light probe. Per-file
sources, authors and processing: `woods/ASSETS.md`. No AI model output is used. `?suvlook=suv_v3` is the procedural SUV of suv_v2
with a procedural mud shader (no assets). The default looks and woods_v2 are unchanged in scenery; the default Underwood car is now suv_v4 (below).

## "suv_v4" open jeep (default Underwood car)

`?suvlook=suv_v4` draws `cars/gaz67_v4.glb`, converted by `scripts/woods/gaz_v4_convert.mjs` from the CC0 OpenGameArt model
"Lowpoly Soviet jeep" (GAZ-67) by artie31 (credited in the pack as Artie31 / TheFrostedSpirit / Artyom Shebunin;
https://opengameart.org/content/lowpoly-soviet-jeep, licence CC0, about 20k triangles, flat-colour materials, four separate wheels).
The converter only scales it to the plant's 2.8 m wheelbase (body stretched 1.355 along z, 1.15 in width and height, wheels 1.15 round),
puts the tyres on the ground, squeezes the body above 0.5 m to 0.92 of its height and lowers it 0.06 m (so the bonnet takes about 16 % of the eye frame height, like suv_v2 / suv_v3) and swaps the material types; paint, glass and chrome are set in code (`suv.ts` makeSuvV4). The GLB is
a derived file under the same CC0 terms.

`suv_v4` surface detail (scratches, paint chips, seat leather, tyre tread, dust): textures in `cars/gaz/` made from ambientCG CC0 materials
`PaintedMetal004`, `PaintedMetal006`, `PaintedMetal013` and `Leather037` (https://ambientcg.com, CC0 1.0) plus a procedural tread map; per-file sources in
`woods/ASSETS.md`. `scripts/woods/gaz_textures.py` rebuilds them.

## Moon and Europa worlds (space/*)

`?world=moon` and `?world=europa` use `space/`. That folder holds textures made from NASA public-domain imagery or
generated procedurally:

- the Apollo 11 bootprint photograph via NASA-3D-Resources, **NASA/JSC**
- AS17-148-22727 "The Blue Marble", **NASA/JSC**
- PIA07782 Cassini Jupiter map, **NASA/JPL/Space Science Institute**
- PIA01127 Galileo Conamara Chaos, **NASA/JPL/University of Arizona**

Per-file sources and processing are in `space/ASSETS.md`. The same NASA usage-guidelines terms as above apply: we
credit NASA, imply no endorsement, and use no insignia.

The Moon vehicle is a procedural LRV-proportioned stand-in built in code (`src/range/space.ts`). No free LRV model was
found. The Europa vehicle is a hypothetical rover made from the NASA/JPL-Caltech Curiosity glTF (public domain) with
its arm and mast removed. Lunar stones reuse Poly Haven `moon_rock_01` (CC0).

### Reference images for the Moon and Europa tuning pass

NASA public-domain images from the NASA Image and Video Library were used for side-by-side comparison only (viewed, measured and deleted; nothing derived or shipped): Apollo Hasselblad frames AS11-40-5903, AS11-40-5931, AS12-47-6897, AS12-48-7121, AS14-66-9233, AS15-82-11057, AS15-85-11425, AS15-85-11514, AS15-86-11603, AS16-107-17436, AS16-113-18339, AS16-114-18421, AS16-114-18439, AS16-117-18825, AS17-137-20989, AS17-140-21497, AS17-145-22183, AS17-147-22526, AS17-147-22527 (NASA/JSC); Galileo SSI and Juno JunoCam frames PIA00275, PIA00502, PIA01403, PIA03878, PIA21431, PIA23166, PIA23872, PIA23873, PIA25330, PIA25334, PIA25696, PIA26331 (NASA/JPL-Caltech, NASA/JPL/University of Arizona, NASA/JPL-Caltech/SwRI/MSSS); Jupiter images PIA04866, PIA21775, GSFC_20171208_ARCHIVE_E000537 (NASA/JPL-Caltech, NASA/ESA/Hubble via NASA/GSFC). Details in `docs/WORLDS_MOON_EUROPA.md`.

## Titan and Venus (`public/assets/atmo/`)

- **Earth-analogue CC0 texture scans**: Poly Haven CC0 `coast_sand_05`, `dry_river_pebbles`, `rocks_ground_02`, and `rock_boulder_cracked` (https://polyhaven.com/, CC0 1.0 Universal), recoloured and calibrated by `scripts/space/make_atmo_assets.py`. Titan cobble meshes (v4 irregular procedural shapes) are original procedural geometry (MIT).
- **Venus structural normal modulation (`venus/basalt_nor.jpg`, 12% weight, normal/structure only)**: NASA/JPL Magellan SAR mosaic **PIA00085** (*Venus - Lineated Plains in Lakshmi Region*). Credit: NASA/JPL (public domain). Never used as visible albedo.
- **Private visual references for colour/geology calibration (citation only; not bundled or committed)**: Huygens DISR **PIA07232**, **PIA06440**, **PIA07231** (ESA/NASA/JPL/University of Arizona); Cassini **PIA14602**, **PIA14571**, **PIA20710** (NASA/JPL-Caltech/SSI/ASI); Venera 9/10/13/14 surface panoramas (Soviet Academy of Sciences / Don P. Mitchell); Magellan **PIA00103**, **PIA00200** (NASA/JPL).
