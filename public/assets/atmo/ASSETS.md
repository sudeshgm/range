# Venus surface assets (`public/assets/atmo/`)

Built by `scripts/space/make_atmo_assets.py`. Every bundled asset is derived from **CC0** Earth-analogue scans (Poly Haven) or **NASA/JPL public domain** structural data. No Soviet Venera imagery is bundled, copied, or traced; no AI-generated assets are used.

| File | Size | Source & License |
|---|---|---|
| `venus/basalt_diff.jpg` | 1024×1024 | Derived from Poly Haven CC0 `rocks_ground_02` (https://polyhaven.com/a/rocks_ground_02), recoloured to low-contrast warm ochre fine soil with slightly lighter yellow-brown rock plates (no radar data in visible albedo). License: CC0 / MIT. |
| `venus/basalt_nor.jpg` | 1024×1024 | Normal map from Poly Haven CC0 `rocks_ground_02` (`nor_gl`, 88%) blended with subtle large-scale structural lineation normal (12%) from NASA/JPL Magellan SAR **PIA00085** (*Lineated Plains in Lakshmi Region*, public domain; height/structure only, never albedo). License: CC0 / Public Domain / MIT. |
| `venus/slab_diff.jpg` | 512×512 | Derived from Poly Haven CC0 `rock_boulder_cracked` (https://polyhaven.com/a/rock_boulder_cracked), recoloured to warm yellow-brown basalt for 3D platy slabs, lighter than the surrounding soil. License: CC0 / MIT. |
| `venus/slab_nor.jpg` | 512×512 | Normal map from Poly Haven CC0 `rock_boulder_cracked` (`nor_gl`). License: CC0 / MIT. |

## Private visual references used for calibration only (NOT bundled or committed)
- **Venus**: Venera 9, 10, 13, and 14 surface panoramas reprocessed by Don P. Mitchell (Credit: Soviet Academy of Sciences / Don P. Mitchell — visual reference only); NASA Magellan **PIA00103**, **PIA00200**, **PIA00085** (Credit: NASA/JPL, public domain).
