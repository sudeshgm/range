# Mars nasa_v2 ground: sources and licences

All files `mars_v2_*` in this folder are derived from public NASA imagery (credit NASA/JPL-Caltech/ASU for Mastcam-Z, NASA/JPL-Caltech/UArizona for HiRISE).
NASA imagery is generally not under US copyright (https://www.nasa.gov/nasa-brand-center/images-and-media/); it is free for an MIT repository
with attribution. No ESA data, nothing non-commercial. The depth model (Depth Anything V2 Small, Apache-2.0) runs at build time and is not shipped.

| Asset | Source | Credit | Licence |
|---|---|---|---|
| `mars_v2_*` layer 0 (dust) | Mastcam-Z ZL0_1102_0764775992_943EBY_N0511590ZCAM07114_1100LMJ | NASA/JPL-Caltech/ASU | public domain (NASA) |
| layer 1 (sand) | ZL0_0215_0686025405_535EBY_N0072050ZCAM08255_1100LMJ | NASA/JPL-Caltech/ASU | public domain (NASA) |
| layer 2 (bedrock) | ZL0_0215_0686024572_534EBY_N0072050ZCAM08255_1100LMJ | NASA/JPL-Caltech/ASU | public domain (NASA) |
| layer 3 (pebble) | ZL0_1326_0784664614_864EBY_N0620000ZCAM07125_1100LMJ | NASA/JPL-Caltech/ASU | public domain (NASA) |
| `mars_v2_splat_*` | HiRISE ESP_045994_1985 RED browse | NASA/JPL-Caltech/UArizona | public domain (NASA/HiRISE) |

Raw-frame URL: `https://mars.nasa.gov/mars2020-raw-images/pub/ods/surface/sol/<sol, 5 digits>/ids/edr/browse/zcam/<image id>01.png`.
HiRISE URL: https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/ESP/ORB_045900_045999/ESP_045994_1985/ESP_045994_1985_RED.browse.jpg.

Layers are stacked top to bottom in the order above, 1024 x 1024 each, in `mars_v2_diff.jpg` (sRGB), `mars_v2_nor.png` (RGB, OpenGL normals)
and `mars_v2_rough.jpg` (L). Build: `scripts/mars-world/make_mars_v2_ground.py`, `make_mars_v2_splat.py`.
