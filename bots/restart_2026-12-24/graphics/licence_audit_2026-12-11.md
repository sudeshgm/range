# Licence audit: sudeshgm/range (read-only)

- **Audited:** `origin/generic-adapters` at `df25587` (11 Dec 2026 22:02 IST), plus the pending suv_v4 asset `public/assets/cars/offroader_v4.glb`. That file is blob `b1b532b` on local branches `rg-suv-v4` (`af71f42`) and `rg-final` (`0469a37`), which are not pushed. The other pending local branches (`rg-road-v2`, `rg-ford-shallow`) add no assets.
- **Method:** a fresh clone in `/workspace/rg-audit`, since deleted. Nothing was changed or pushed. `/workspace/range-graphics` and `/workspace/range-ford` were not touched.
- **How sources were checked:**
  - Poly Haven textures were matched to the official 1k/2k downloads by pixel correlation (1.000 for as-is files) or by md5 (the HDRI and the scenery models).
  - The Curiosity GLB was compared byte for byte with NASA's download.
  - The Depth Anything ONNX file was compared by sha256 with Hugging Face.
  - Source pages were checked for their stated licences.
- **Date:** 11 Dec 2026, about 22:55 IST.

## Summary

- **No PROBLEM asset, mesh, HDRI, sound, font or code was found.** All scene assets are CC0 (Poly Haven, Kenney, OpenGameArt) or NASA material that is "generally not subject to copyright in the United States", and the NASA credits are recorded.
- **The one real gap: the repo has no LICENSE file** on any branch (generic-adapters, main, mars-visuals, soft-offroad), and `package.json` has no `license` field. MIT has to be granted explicitly. Until a LICENSE file is added, nobody has a licence to reuse the code.
- **Needs attribution: none required.** NASA asks for credit, and the repo already gives it. The CC-BY-4.0 `caniuse-lite` package is build-time data only.
- **Minor notes (not blockers):**
  - CREDITS.md names the Mars colour source as `red_laterite`; the actual Poly Haven slug is `red_laterite_soil_stones`.
  - CREDITS.md does not name the asphalt or grass slugs.
  - Two Kenney models are shipped but unused.
  - A compiled `.pyc` is committed.
  - The Grok app-builder template files carry the Grok logo (a trademark and branding matter, see below).
- **AI-derived maps:** the Depth Anything maps came from **Depth Anything V2 Small**, which is Apache-2.0. The exact ONNX file is still on the box and its sha256 matches `onnx-community/depth-anything-v2-small`. No Marigold, Real-ESRGAN, DSINE or StableNormal output is in the repo.
- **Weights:** no model weights or checkpoints are committed (no `.pt`, `.pth`, `.onnx`, `.safetensors` or `.ckpt`, now or anywhere in history).

## 1. Textures, HDRI, meshes (public/assets/**)

| Item | Path | Licence | Source URL | Verdict |
|---|---|---|---|---|
| Asphalt ground (diff/nor) | public/assets/ground/asphalt_{diff,nor}.jpg | CC0 (Poly Haven `asphalt_track`, Dimitrios Savva); pixel match 1.000 | https://polyhaven.com/a/asphalt_track | OK (slug not named in CREDITS) |
| Bark (diff/nor) | public/assets/ground/bark_{diff,nor}.jpg | CC0 (Poly Haven `pine_bark`); match 1.000 | https://polyhaven.com/a/pine_bark | OK |
| Forest floor (diff/nor) | public/assets/ground/forest_{diff,nor}.jpg | CC0 (Poly Haven `forest_floor`, eye-candy.xyz); match 1.000 | https://polyhaven.com/a/forest_floor | OK |
| Grass (diff/nor) | public/assets/ground/grass_{diff,nor}.jpg | CC0 (Poly Haven `grass_ground`, Charlotte Baglioni); match 1.000 | https://polyhaven.com/a/grass_ground | OK (slug not named in CREDITS) |
| Hellas laterite (diff/nor) | public/assets/ground/hellas_{diff,nor}.jpg | CC0 (Poly Haven `red_laterite_soil_stones`, Amal Kumar); match 1.000 | https://polyhaven.com/a/red_laterite_soil_stones | OK (CREDITS says `red_laterite`, which is not a valid slug) |
| Leaves (diff/nor) | public/assets/ground/leaves_{diff,nor}.jpg | CC0 (Poly Haven `forest_leaves_02`); match 1.000 | https://polyhaven.com/a/forest_leaves_02 | OK |
| Mud (diff/nor) | public/assets/ground/mud_{diff,nor}.jpg | CC0 (Poly Haven `mud_forest`); match 1.000; EXIF names Poly Haven | https://polyhaven.com/a/mud_forest | OK |
| Slabs, classic Mars look (diff/nor) | public/assets/ground/slabs_{diff,nor}.jpg | CC0 (Poly Haven `rocky_terrain`, Amal Kumar); match 1.000 | https://polyhaven.com/a/rocky_terrain | OK |
| NASA Mars ground sets (diff/nor/rough ×3) | public/assets/ground/mars_{rocky,bedrock,sand}_{diff.jpg,nor.png,rough.jpg} | NASA/JPL-Caltech Perseverance raw images: "generally not subject to copyright in the United States". Normals and roughness come from Depth Anything V2 Small (Apache-2.0) | https://mars.nasa.gov/mars2020/multimedia/raw-images ; https://www.nasa.gov/nasa-brand-center/images-and-media/ | OK (credit recorded in CREDITS.md) |
| NASA Mars sky and horizon band | public/assets/sky/mars_sky.jpg, mars_horizon.jpg, mars_horizon_a.png, mars_sky.json | NASA/JPL-Caltech (Navcam); Mastcam-Z colour reference NASA/JPL-Caltech/ASU | same as above | OK (credit recorded in sky/README.md) |
| Scenery models ×6 (gltf + bin + textures) | public/assets/scenery/{fern_02,moon_rock_01,rock_07,rock_face_01,shrub_02,shrub_03}/ | CC0 (Poly Haven); every .bin and texture is md5-identical to the Poly Haven 1k glTF download | https://polyhaven.com/models | OK |
| Kenney truck, race car | public/assets/cars/truck.glb, race.glb | CC0 (Kenney Car Kit; the kit page and License.txt both say CC0). Unity-exported variant; proportions match the kit | https://kenney.nl/assets/car-kit | OK |
| Kenney SUV, rover (shipped, not loaded by any code); colormap.png is shared with truck and race | public/assets/cars/suv.glb, rover.glb (cars/Textures/colormap.png) | CC0 (Kenney Car Kit / Space Kit) | https://kenney.nl/assets/car-kit ; https://kenney.nl/assets/space-kit | OK (unused; could be removed) |
| NASA Curiosity rover | public/assets/cars/curiosity.glb (11.9 MB) | NASA/JPL-Caltech 3D model, "free and without copyright" per NASA-3D-Resources; byte-identical (md5 26ed205e…) to NASA's `24584_Curiosity_static.glb` | https://science.nasa.gov/resource/curiosity-rover-3d-model/ ; https://github.com/nasa/NASA-3D-Resources | OK (credit recorded) |
| woods_v2 ground | public/assets/woods/ground/{bed,moss,mud,stone}_*.jpg | CC0 (Poly Haven river_small_rocks, brown_mud_leaves_01, muddy_tracks, rocky_trail); match ≥0.995 | https://polyhaven.com | OK |
| woods_v2 quilted floor | public/assets/woods/ground/floor_{diff,nor,rough}.jpg | CC0 source (Poly Haven forest_leaves_04), quilted. Normal and roughness come from Depth Anything V2 Small (Apache-2.0) | https://polyhaven.com/a/forest_leaves_04 | OK |
| woods_v2 track atlas | public/assets/woods/ground/track_{mask,nor,tint}.jpg | Procedural, made in this repo | n/a | OK |
| woods_v2 trees | public/assets/woods/trees/fir_{diff,alpha,nor}.jpg, fir_branch_{diff,alpha}.jpg | Impostor bake of Poly Haven `fir_sapling_medium` (CC0); branches are procedural, palette sampled from that atlas | https://polyhaven.com/a/fir_sapling_medium | OK |
| woods sky and environment | public/assets/woods/sky/woods_sky.jpg, woods_env.jpg | CC0 (Poly Haven HDRI `niederwihl_forest`, Adrian Kubasa), tone-mapped; woods_sky haze uses Depth Anything V2 Small depth (Apache-2.0) | https://polyhaven.com/a/niederwihl_forest | OK |
| woods_v3 HDRI probe | public/assets/woods/sky/woods_env_1k.hdr | CC0; md5 0daf1122… equals the Poly Haven 1k HDR | https://polyhaven.com/a/niederwihl_forest | OK |
| woods models ×5 | public/assets/woods/models/*.glb | CC0 (Poly Haven); embedded textures match the Poly Haven 1k textures (≥0.998) | https://polyhaven.com/models | OK |
| woods_v3 ground and model textures | public/assets/woods/v3/** | CC0 Poly Haven scan maps (diff, nor, AO, rough); match ≥0.997 for diff/nor; floor quilted from forest_leaves_04 | https://polyhaven.com | OK |
| **suv_v4 off-roader (pending, rg-suv-v4 / rg-final)** | public/assets/cars/offroader_v4.glb (660 KB) | **CC0**, OpenGameArt "soviet military off-road vehicle" by artie31. The page licence field says CC0; the author adds "credit would be great", which is optional. No textures, no logos. Converted with scripts/woods/offroader_v4_convert.mjs | https://opengameart.org/content/soviet-military-off-road-vehicle | OK (recorded in CREDITS.md and woods/ASSETS.md on those branches; credit artie31 as a courtesy) |
| Procedural SUVs suv_v2 / suv_v3 | src/range/suv.ts | Code in this repo, no assets | n/a | OK |

Poly Haven licence page: https://polyhaven.com/license ("Our assets are all licensed as CC0 … You can redistribute them").

## 2. Other images, icons, sounds, fonts

| Item | Path | Licence | Source URL | Verdict |
|---|---|---|---|---|
| Sounds | none in repo | n/a | n/a | OK (none) |
| Font files | none in repo; UI loads Source Sans 3 and Source Serif 4 from Google Fonts at runtime | SIL OFL 1.1 (loaded, not redistributed) | https://fonts.google.com/specimen/Source+Sans+3 | OK |
| Favicon | public/favicon.svg | Simple drawn shapes, made in this repo | n/a | OK |
| OG card and X banner | public/og.jpg, public/x-banner.jpg | "RANGE" brand cards written by the Grok app-builder "brand-asset task" (scripts/write-atomic.mjs). They show the repo's own scene style; no third-party source is recorded | n/a | OK (origin undocumented; low risk, since they are project artwork) |
| Grok PWA template files | public/__grok/** (icon-180.png, install/*.svg including logo-grok.svg, ob-*.png, styles.css) | From the Grok app-builder template (commit 5e300dd); no licence recorded. logo-grok.svg is the Grok logo | n/a | OK for copyright as far as can be told; **branding note**: consider removing the Grok logo and install assets before publishing under MIT, or confirm they may stay |
| Rendered frames and previews | gpu_jobs/mars-three/out/frames/*.png (315), mars/preview/*.png | Renders of this repo's own scenes | n/a | OK |
| Committed bytecode | scripts/woods/__pycache__/texlib.cpython-313.pyc | Compiled from scripts/woods/texlib.py (this repo) | n/a | OK (hygiene: remove it and gitignore `__pycache__`) |

## 3. AI-model-derived content

| Item | Path | Model and licence | Evidence | Verdict |
|---|---|---|---|---|
| Mars NASA ground normals and roughness | public/assets/ground/mars_*_nor.png, mars_*_rough.jpg | Depth Anything V2 **Small**, Apache-2.0 (Base and Large are CC-BY-NC-4.0 and were not used) | /workspace/mars-textures/README.md and src/depth_stage.py load `models/da2s-onnx/onnx/model.onnx`. Its sha256 `afb6a5c2…f10c` equals the Hugging Face LFS oid of `onnx-community/depth-anything-v2-small/onnx/model.onnx`. HF cards: Small apache-2.0, Base and Large cc-by-nc-4.0 | OK |
| woods_v2 floor normal and roughness, woods_sky haze depth | public/assets/woods/ground/floor_*.jpg, sky/woods_sky.jpg | Same Depth Anything V2 Small ONNX (scripts/woods/woods_assets.py default `--model /workspace/mars-textures/models/da2s-onnx/onnx/model.onnx`) | ASSETS.md; woods_assets.py | OK |
| woods_v3 maps | public/assets/woods/v3/** | None: scanned Poly Haven maps only | ASSETS.md woods_v3 section | OK |
| Real-ESRGAN, Marigold, DSINE, StableNormal, TRELLIS and similar | not present | Evaluated only | ASSETS.md "Evaluated and not used" | OK |
| VLA camera net weights | src/range/vla-weights.ts | Trained in this repo (scripts/train-vla.ts) | README | OK |

Note: the depth model's own weights are Apache-2.0 and are not shipped. Model outputs are not separately licensed by Apache-2.0.

## 4. Vendored or copied third-party code

| Item | Path | Licence | Notes | Verdict |
|---|---|---|---|---|
| three.js camera bundle (built, committed) | gpu_jobs/mars-three/woods_cam/bundle/cam.js | three.js 0.187.0, MIT (per package-lock) | Built by scripts/woods/build_cam.mjs from this repo's TS plus three. The minified bundle drops the MIT copyright notice. Strictly, MIT asks for the notice in copies; low risk | OK (optional: add three's MIT notice to woods_cam/ or CREDITS) |
| Model adapters | gpu_jobs/mars-three/adapters/*.py | Own wrapper code | Third-party model code (navsim, GTRS, VAD, UniAD, Bench2DriveZoo mmcv, etc.) is cloned at run time into `cache/`, which is gitignored, and is not committed. Bench2DriveZoo is CC BY-NC-ND 4.0 but is only fetched at run time for research runs, never shipped | OK |
| Horizon scripts, texlib | scripts/mars-world/horizon/*.py, scripts/woods/texlib.py | This project's own prototypes (copied from the box) | No foreign headers | OK |
| Grok app-builder scaffolding | scripts/grok-pwa-*, src/lib/auth, server/**, AGENTS.md | Template code from the owner's app builder; no third-party header | No licence stated | OK (no third-party code found) |
| NAVSIM calibration numbers | gpu_jobs/mars-three/test_generic_pipeline.py | Factual sensor extrinsics copied from OpenScene metadata | Numbers only | OK |

No GPL or AGPL code is vendored.

## 5. Dependencies (not shipped code)

**npm** (package-lock.json, 475 packages):

| Licence | Count | Verdict |
|---|---|---|
| MIT | 381 | OK |
| ISC | 27 | OK |
| Apache-2.0 | 22 | OK |
| BSD-3-Clause / BSD-2-Clause | 7 / 6 | OK |
| BlueOak-1.0.0, Unlicense, 0BSD, Python-2.0, MIT AND ISC | 2 / 1 / 1 / 1 / 1 | OK |
| MPL-2.0 | 24 (lightningcss 1.33.0 and its platform binaries, plus a nested 1.32.0 under @tailwindcss/node) | OK: weak, file-level copyleft, used unmodified as a build tool |
| CC-BY-4.0 | 1 (caniuse-lite, browser data) | OK: build-time data; attribution would apply only if redistributed |
| GPL / AGPL / LGPL / SSPL / NC | 0 | none |

**pip** (there is no requirements file; dependencies are inferred from imports):

| Package | Licence | Verdict |
|---|---|---|
| torch | Apache-2.0 / BSD | OK |
| numpy | BSD-3 | OK |
| pillow | MIT-CMU | OK |
| opencv-python(-headless) | Apache-2.0 | OK |
| scipy | BSD | OK |
| matplotlib | PSF-based | OK |
| scikit-learn | BSD-3 | OK |
| onnxruntime | MIT | OK |
| PyYAML | MIT | OK |
| transformers, diffusers, timm, mmcv, mmdet, safetensors, huggingface_hub | Apache-2.0 (per upstream) | OK |
| pytorch-lightning | Apache-2.0 | OK |
| **casadi** (UniAD planner, installed at run time into cache/uniaddeps) | **LGPL-3.0-or-later** (PyPI) | OK as a run-time dependency that is not shipped; do not vendor it |

## 6. Model weights and LICENSE

| Item | Path | Finding | Verdict |
|---|---|---|---|
| Weight files | *.pt, *.pth, *.onnx, *.safetensors, *.ckpt, *.pkl, and *.bin over 1 MB | None committed on generic-adapters, and none anywhere in its history. The six `scenery/*/*.bin` files are glTF geometry buffers (all under 1 MB). `download_weights.sh` fetches weights into the gitignored `cache/` | OK |
| Checkpoint shape indexes | gpu_jobs/mars-three/ckpt_shapes/*.json | Tensor names and shapes only, no weights | OK |
| LICENSE file | repo root | **Missing on all branches**; `package.json` has no `license` field | **PROBLEM** (repo-level, not an asset) |

## Fix list

1. **Add a `LICENSE` file with the MIT text** (copyright "Sudesh Mirashi", year 2026) and `"license": "MIT"` in package.json. This is the only PROBLEM. Optionally add a short NOTICE or extend CREDITS.md to say the code is MIT and list the third-party assets with their licences.
2. **CREDITS.md accuracy (minor):** change "Mars color is `red_laterite`" to `red_laterite_soil_stones`, and name `asphalt_track` and `grass_ground`.
3. **Grok template branding (optional):** remove `public/__grok/**` (including logo-grok.svg) if the repo will be published, unless those files are wanted.
4. **Hygiene (optional):** remove `scripts/woods/__pycache__/texlib.cpython-313.pyc`; remove the unused Kenney `suv.glb` and `rover.glb` (`cars/Textures/colormap.png` is still used by truck.glb and race.glb, so keep it); add three.js's MIT notice next to the committed bundle.
5. **suv_v4:** no licence fix needed (CC0). Keep the CREDITS.md and ASSETS.md entries that are already on rg-suv-v4 / rg-final, and optionally credit artie31.

No CC0 replacement is needed, because no asset has a restrictive, unclear, NC, SA, ND or editorial licence.
