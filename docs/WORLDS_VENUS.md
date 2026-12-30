# Venus world

A thick-atmosphere world joins Hellas (Mars), Underwood, Club Circuit, Moon, and Europa. Select it with `?world=venus` in the viewer (it also has a tab in `RangeApp`), or with `RANGE_WORLD=venus` for the Python camera and LiDAR job (`gpu_jobs/mars-three`). It is built by `buildAtmo` in `src/range/worlds.ts` and rendered by `AtmoScene` in `src/range/atmo.ts`. The baked JSON file is `gpu_jobs/mars-three/mars/venus.json` (`mars_scene.py --check` validates TS/Python parity). Titan is still in progress and is not included here.

All five existing worlds (Hellas, Underwood, Circuit, Moon, Europa) are untouched in physics: `src/range/plant.ts` was not modified, and the new world parameters pass through the existing optional `world.vehicle` getters.

## Physical constants

| Constant | Venus (`Lavinia Planitia`) | Source |
|---|---|---|
| Surface gravity *g* | 8.87 m/s² | NASA Venus Fact Sheet |
| Mean radius *R* | 6051.8 km | Same |
| Surface pressure & temperature | 92 bar CO₂/N₂, 735 K (462 °C) | NASA Fact Sheets; Seiff et al. (1985) |
| Surface atmospheric density *ρ* | ~65 kg/m³ (~53× Earth) | Same (real gas equation of state at surface *P, T*) |
| Aerodynamic drag `airDrag` (*½ ρ C_d A / m*) | 0.112 m⁻¹ (*C_d*=1.15, *A*=1.8 m², *m*=600 kg) | Standard quadratic drag `a_drag = -k v\|v\|` in `plant.ts` |
| Rolling resistance `rolling` | 0.18 m/s² (*c_rr* ≈ 0.020 × *g*) | Heavy steel wheels on basalt |
| Grip `muRoad` / `muOff` | 0.62 / 0.45 | Weathered platy basalt |
| Motor speed ceiling `vTop` | 3.8 m/s (13.7 km/h) | Slow armored mechanical rover |
| Wheelbase / track | 2.4 m / 1.8 m | Compact high-pressure Venus rover |
| Surface solar irradiance | ~2–3% of Earth (dense H₂SO₄ clouds + 92 bar CO₂) | Moroz et al. (1985); NASA Fact Sheets |
| Sky & visibility | Dim diffuse yellow-amber glow, no Sun disk, virtually shadowless, very short visual contrast due to 92-bar CO₂ Rayleigh scattering (`FogExp2` 0.0255) | Magellan **PIA00200** and atmospheric radiative-transfer models |

## Site and terrain

- **Venus — Lavinia Planitia**: Flat-to-gently-undulating volcanic basaltic plain in northwestern Lavinia Planitia (~27°S, 339°E, imaged by NASA Magellan SAR **PIA00103**). Features low cross-cutting basaltic wrinkle ridges, sparse heavily degraded impact basins (Venus's 92-bar atmosphere filters out small impactors), and fractured platy/slabby basalt outcrops with fine volcanic soil between slabs. Loop length: 817.8 m.

## Vehicle (concept / hypothetical)

- **Venus rover (`makeVenusRover`, concept / hypothetical)**: Inspired by NASA JPL's **AREE (Automaton Rover for Extreme Environments)** NIAC concept. Features a rugged low-slung brushed-titanium and dark-steel chassis with a ribbed cylindrical pressure vessel rated for 462 °C and 92 bar, four all-metal spoked/cleated grouser wheels (`R = 0.44 m`), a front mechanical obstacle-feeler bumper bar, an aft radar retroreflector mast, and a rotating vertical-axis Savonius wind turbine that harvests Venus's dense 65 kg/m³ surface breeze.

## Assets and licensing

See `public/assets/atmo/ASSETS.md` and `public/assets/CREDITS.md`. Ground and slab textures are recoloured Poly Haven CC0 Earth-analogue scans; the ground normal map adds a subtle 12% structural lineation from NASA/JPL Magellan SAR **PIA00085** (public domain, normal only). The rover and slabs are original MIT-licensed procedural code. No Soviet Venera imagery is bundled or committed.

## Measured colour and luminance calibration

Private, uncommitted real surface photos were measured alongside our rover eye-camera renders (`s=180`) to calibrate sky/ground chromaticity, luminance and contrast (no pixels from Venera references were copied or bundled).

Venus v3: the ground is a warm yellow-brown, with lighter platy slabs and darker fine soil. The sky and ground are yellow-orange; fog density is 0.0255 and the lighting is diffuse and shadowless.

Range measurements below use the rover eye camera at `s=180`, with foreground ground at 62–97% of image height. Rock and surrounding-ground values use a separate object mask (3D slab mask; the surrounding ground texture also contains small baked rock detail).

| Sample | Mean sRGB | Hex | Luminance | Contrast (std) | Hue |
|---|---|---|---|---|---|
| Venera 13 — ground colour strip | `(0.428, 0.304, 0.132)` | `#6d4e22` | 0.318 | 0.053 | 35° |
| Venera 14 — ground colour strip | `(0.425, 0.376, 0.163)` | `#6c602a` | 0.371 | 0.050 | 49° |
| Venus v3 — sky | `(0.790, 0.642, 0.328)` | `#c9a454` | 0.651 | 0.007 | 41° |
| Venus v3 — ground | `(0.447, 0.320, 0.133)` | `#725222` | 0.334 | 0.038 | 36° |
| Venus v3 — 3D slabs | `(0.543, 0.397, 0.182)` | `#8a652e` | 0.413 | 0.006 | 36° |
| Venus v3 — surrounding ground texture | `(0.446, 0.319, 0.132)` | `#725122` | 0.333 | 0.037 | 36° |
