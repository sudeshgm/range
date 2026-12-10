# woods_v2 assets: sources and licences

Everything in `public/assets/woods/` is derived from **CC0 1.0** (public domain) sources on [Poly Haven](https://polyhaven.com)
(licence: https://polyhaven.com/license). No attribution is required; we credit the authors anyway. The depth model used to
make height / normal maps is **Depth Anything V2 Small** (`onnx-community/depth-anything-v2-small`, Apache-2.0); it runs on
CPU at build time and is not shipped. Nothing here is non-commercial or share-alike. Shared with the default look:
`/assets/ground/bark_*` (Poly Haven `pine_bark`, CC0) and `/assets/scenery/{fern_02,shrub_02,shrub_03,rock_07}`
(Poly Haven, CC0), see `../CREDITS.md`.

Build: `scripts/woods/bake.mjs` (impostor views) then `scripts/woods/woods_assets.py` (everything else). Sources are
downloaded to a scratch dir (1k textures, 1k glTF models, 4k HDRI) and not committed.

| File(s) | Source (Poly Haven slug, author) | Licence | How it was made |
|---|---|---|---|
| `ground/floor_{diff,nor,rough}.jpg` (2048 px, 3 m) | `forest_leaves_04` (Rob Tuytel) | CC0 | Image quilting (Efros-Freeman, min-error cuts) of the 1k scan into a non-repeating 2048 px tile, Moisan periodic decomposition; height from Depth Anything V2 Small (torus-tiled fine + coarse windows + luminance micro-relief), normal and roughness from the height. Same method as the Mars NASA ground sets. |
| `ground/moss_{diff,nor}.jpg` | `brown_mud_leaves_01` (Rob Tuytel) | CC0 | As downloaded (1k), re-encoded. |
| `ground/mud_{diff,nor,rough}.jpg` | `muddy_tracks` (Amal Kumar) | CC0 | As downloaded (1k), re-encoded; roughness 512 px grey. |
| `ground/stone_{diff,nor,rough}.jpg` | `rocky_trail` (Amal Kumar) | CC0 | As downloaded (1k), re-encoded; roughness 512 px grey. Stony track and stony floor patches. |
| `ground/bed_{diff,nor}.jpg` | `river_small_rocks` (Rob Tuytel, Rico Cilliers) | CC0 | As downloaded (1k), re-encoded. Stream bed and ford bed. |
| `ground/track_{nor,mask,tint}.jpg` (1024x2048, 12 m x 24 m) | procedural (this repo) | CC0 (ours) | Painted macro atlas: four wandering wheel ruts with berms, low-frequency lumps, puddle basins, verge mask. |
| `trees/fir_{diff,alpha,nor}.jpg` (2048 px atlas) | `fir_sapling_medium` variants a and b (Rob Tuytel, Rico Cilliers) | CC0 | Impostor bake: the 4.6 M-vertex model rendered headless (three.js, orthographic) from 0/45/90/135 deg: unlit albedo x depth-based occlusion, coverage alpha, view-space normal (= card tangent space). Model not committed. |
| `sky/woods_sky.jpg` (2048x1024 equirect) | HDRI `niederwihl_forest` (Adrian Kubasa) | CC0 | 4k HDR tone-mapped (ACES) to display values; sky / tree mask from luminance; Depth Anything V2 relative depth over the tree ring so farther trees get more haze; tree ring hazed to the scene fog colour; clearing floor below the tree line replaced by fog. Used as the dome, like the Navcam horizon band on Mars. |
| `sky/woods_env.jpg` (1024x512) | same HDRI | CC0 | Tone-mapped, un-hazed; PMREM light probe (ambient + puddle / water reflections). |
| `models/dead_tree_trunk.glb` | `dead_tree_trunk` (Rob Tuytel) | CC0 | gltf-transform simplify (102 k -> 10 k triangles), textures 1k. Fallen logs and the two physics logs. |
| `models/dead_tree_trunk_02.glb` | `dead_tree_trunk_02` (Jenelle van Heerden, Rico Cilliers) | CC0 | Simplify 83 k -> 8 k triangles, textures 1k. Fallen logs. |
| `models/tree_stump_01.glb` | `tree_stump_01` (Rob Tuytel) | CC0 | Simplify 41 k -> 12 k triangles, textures 512 px. |
| `models/rock_moss_set_01.glb` | `rock_moss_set_01` (Kless Gyzen) | CC0 | Simplify to 20 %, textures 512 px. Six mossy rocks: stony patches and stream banks. |
| `models/dry_branches_medium_01.glb` | `dry_branches_medium_01` (Rico Cilliers) | CC0 | Simplify to 20 %, textures 512 px. Dead branches on the verge. |

Download URLs follow `https://api.polyhaven.com/files/<slug>` (1k glTF / 1k jpg / 4k hdr).
