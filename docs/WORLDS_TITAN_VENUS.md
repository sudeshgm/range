# Titan and Venus worlds

Two thick-atmosphere worlds join Hellas (Mars), Underwood, Club Circuit, Moon, and Europa. Select them with `?world=titan` or `?world=venus` in the viewer (they also have tabs in `RangeApp`), or with `RANGE_WORLD=titan|venus` for the Python camera and LiDAR job (`gpu_jobs/mars-three`). They are built by `buildAtmo` in `src/range/worlds.ts` and rendered by `AtmoScene` in `src/range/atmo.ts`. Baked JSON files are `gpu_jobs/mars-three/mars/{titan,venus}.json` (`mars_scene.py --check` validates TS/Python parity).

All five existing worlds (Hellas, Underwood, Circuit, Moon, Europa) are untouched in physics: `src/range/plant.ts` was not modified, and all new world parameters pass through the existing optional `world.vehicle` getters.

## Physical constants

| Constant | Titan (`Belet Interdune`) | Venus (`Lavinia Planitia`) | Source |
|---|---|---|---|
| Surface gravity *g* | 1.352 m/s² | 8.87 m/s² | NASA Saturnian Satellite Fact Sheet; NASA Venus Fact Sheet |
| Mean radius *R* | 2574.7 km | 6051.8 km | Same |
| Surface pressure & temperature | 1.47 bar N₂/CH₄, 93.7 K (~94 K) | 92 bar CO₂/N₂, 735 K (462 °C) | NASA Fact Sheets; Fulchignoni et al. (2005); Seiff et al. (1985) |
| Surface atmospheric density *ρ* | ~5.3 kg/m³ (~4.3× Earth) | ~65 kg/m³ (~53× Earth) | Same (ideal/real gas equation of state at surface *P, T*) |
| Aerodynamic drag `airDrag` (*½ ρ C_d A / m*) | 0.014 m⁻¹ (*C_d*=1.05, *A*=2.2 m², *m*=450 kg) | 0.112 m⁻¹ (*C_d*=1.15, *A*=1.8 m², *m*=600 kg) | Standard quadratic drag `a_drag = -k v|v|` in `plant.ts` |
| Rolling resistance `rolling` | 0.025 m/s² (*c_rr* ≈ 0.018 × *g*) | 0.18 m/s² (*c_rr* ≈ 0.020 × *g*) | Low-pressure balloon tyres on organic sand vs. heavy steel wheels on basalt |
| Grip `muRoad` / `muOff` | 0.42 / 0.32 | 0.62 / 0.45 | Compacted interdune sand/pebbles vs. weathered platy basalt |
| Motor speed ceiling `vTop` | 5.0 m/s (18 km/h) | 3.8 m/s (13.7 km/h) | Hypothetical RTG electric rover vs. slow armored mechanical rover |
| Wheelbase / track | 2.6 m / 2.0 m | 2.4 m / 1.8 m | Wide-stance low-*g* Titan rover vs. compact high-pressure Venus rover |
| Surface solar irradiance | ~0.1% of Earth (~1.4 W/m² at 9.54 AU through tholin haze) | ~2–3% of Earth (dense H₂SO₄ clouds + 92 bar CO₂) | Tomasko et al. (2005); Moroz et al. (1985); NASA Fact Sheets |
| Sky & visibility | Diffuse orange-brown photochemical haze, no visible Sun disk or Saturn, soft low-contrast shadows, strong distance haze (`FogExp2` 0.0135) | Dim diffuse yellow-amber glow, no Sun disk, virtually shadowless, very short visual contrast due to 92-bar CO₂ Rayleigh scattering (`FogExp2` 0.0245) | NASA Cassini ISS **PIA14602**/**PIA12320**; Magellan **PIA00200** & atmospheric radiative-transfer models |

## Sites and terrain

- **Titan — Belet Interdune**: Equatorial interdune alluvial flat along the Belet / Shangri-La sand sea margin (~5°S, 250°E). Linear organic (tholin) sand dunes rise off the driving corridor while the flat interdune plain is composed of dark organic-rich sand littered with rounded, fluvially tumbled water-ice cobbles and pebbles. Loop length: 836.4 m.
- **Venus — Lavinia Planitia**: Flat-to-gently-undulating volcanic basaltic plain in northwestern Lavinia Planitia (~27°S, 339°E, imaged by NASA Magellan SAR **PIA00103**). Features low cross-cutting basaltic wrinkle ridges, sparse heavily degraded impact basins (Venus's 92-bar atmosphere filters out small impactors), and fractured platy/slabby dark basalt outcrops with fine volcanic soil between slabs. Loop length: 817.8 m.

## Vehicles (hypothetical / concept)

- **Titan rover (`makeTitanRover`, hypothetical)**: No wheeled Titan rover has ever been flown or selected (NASA's Dragonfly is a rotorcraft). This procedural model represents a plausible **hypothetical** wheeled Titan rover: four large low-pressure balloon/tundra wheels (`R = 0.52 m`, wide footprint for *g* = 1.352 m/s² and soft organic sand), a cryo-insulated gold/amber MLI chassis for 94 K operation, a rear-mounted finned MMRTG (solar power is impractical at 0.1% Earth sunlight), an aft high-gain dish antenna, and a meteorology mast.
- **Venus rover (`makeVenusRover`, concept / hypothetical)**: Inspired by NASA JPL's **AREE (Automaton Rover for Extreme Environments)** NIAC concept. Features a rugged low-slung brushed-titanium and dark-steel chassis with a ribbed cylindrical pressure vessel rated for 462 °C and 92 bar, four all-metal spoked/cleated grouser wheels (`R = 0.44 m`), a front mechanical obstacle-feeler bumper bar, an aft radar retroreflector mast, and a rotating vertical-axis Savonius wind turbine that harvests Venus's dense 65 kg/m³ surface breeze.

## Assets and licensing

See `public/assets/atmo/ASSETS.md` and `public/assets/CREDITS.md`. Only NASA/JPL public-domain imagery and original MIT-licensed procedural code are used. No ESA or Soviet Venera imagery is used.

## Measured colour and luminance calibration (v2 visual polish)

Private, uncommitted real surface photos were measured alongside our rover eye-camera renders (`s=180`) to calibrate sky/ground chromaticity, luminance, contrast, rock burial, and horizon profile (no pixels from ESA or Venera references were copied or bundled):

| Target / World | Region | Measured sRGB | Hex | Luminance | Contrast (std) |
|---|---|---|---|---|---|
| **Ref: Huygens DISR `PIA07232`** (ESA/NASA/JPL/UA) | Sky | `(0.928, 0.739, 0.515)` | `#ecbc83` | `0.763` | `0.143` |
| **Range Titan v2** (eye `s=180`) | Sky | `(0.822, 0.714, 0.531)` | `#d1b687` | `0.724` | `0.120` |
| **Range Titan v2** (eye `s=180`) | Ground (dark organic sand + pale ice cobbles) | `(0.331, 0.202, 0.074)` | `#543312` | `0.220` | `0.108` |
| **Ref: Venera 13 / 14 color** (Don P. Mitchell) | Sky | `(0.671..0.703, 0.625..0.685, 0.115..0.336)` | `#ab9f1d`–`#b3ae55` | `0.598–0.664` | — |
| **Range Venus v2** (eye `s=180`) | Sky | `(0.815, 0.750, 0.440)` | `#cfbf70` | `0.741` | `0.164` |
| **Ref: Venera 13 / 14 color** (Don P. Mitchell) | Ground (platy basalt + soil) | `(0.392..0.421, 0.294..0.346, 0.136..0.164)` | `#635829`–`#6b4a22` | `0.309–0.343` | `0.115–0.126` |
| **Range Venus v2** (eye `s=180`) | Ground (charcoal basalt under yellow-amber sky) | `(0.238, 0.191, 0.051)` | `#3c300d` | `0.191` | `0.085` |

Citation-only visual references: Huygens DISR `PIA07232`, `PIA06440`, `PIA07231` (ESA/NASA/JPL/University of Arizona); Cassini `PIA14602`, `PIA14571`, `PIA20710` (NASA/JPL-Caltech/SSI/ASI); Venera 9/10/13/14 panoramas (Soviet Academy of Sciences / Don P. Mitchell); Magellan `PIA00103`, `PIA00200`, `PIA00085` (NASA/JPL).

## v3 cobble and colour correction

Titan decorative cobbles (`src/range/atmo-cobbles.ts`) are four smooth, thick spheroidal/oblate meshes, 5–20 cm across, with 20–54% of their height buried in darker sand. Larger cobbles and higher density occur in the corridor; size and density decrease outward, with mild clustering. The decorative field uses three instanced detail levels (100, 48 and 24 triangles per cobble), distance culling, and soft contact-darkening decals. It covers the corridor continuously so that it does not outline a cleared driving lane. These cobbles are visual only and follow the existing terrain height; physical hazards retain their positions and dimensions. The previously reversed corridor terrain mesh now faces upward on Titan and Venus, closing the visible gaps between it and the surrounding terrain.

Venus ground is now brighter warm yellow-brown, with lighter platy slabs and darker fine soil. The sky and ground are yellow-orange; fog density remains 0.0255 and the lighting remains diffuse and shadowless.

Range measurements below use the rover eye camera at `s=180`, with foreground ground at 62–97% of image height. Rock and surrounding-ground values use a separate object mask (3D slab mask for Venus; the surrounding ground texture also contains small baked rock details). Reference values are from the private, uncommitted images cited above. Luminance is calculated from display-encoded sRGB.

| Sample | Mean sRGB | Hex | Luminance | Contrast (std) | Hue |
|---|---|---|---|---|---|
| Huygens DISR PIA07232 — sky | `(0.955, 0.713, 0.429)` | `#f4b66d` | 0.744 | 0.020 | 32° |
| Huygens DISR PIA07232 — ground | `(0.760, 0.567, 0.339)` | `#c29056` | 0.591 | 0.056 | 33° |
| Huygens DISR PIA07232 — sand patch | `(0.716, 0.534, 0.318)` | `#b78851` | 0.557 | 0.019 | 33° |
| Huygens DISR PIA07232 — cobble patch | `(0.777, 0.580, 0.346)` | `#c69458` | 0.605 | 0.041 | 33° |
| Titan v3 — sky | `(0.820, 0.711, 0.526)` | `#d1b586` | 0.721 | 0.010 | 38° |
| Titan v3 — ground | `(0.347, 0.242, 0.119)` | `#583e1e` | 0.255 | 0.129 | 32° |
| Titan v3 — 3D cobbles | `(0.446, 0.351, 0.206)` | `#725935` | 0.361 | 0.160 | 36° |
| Titan v3 — sand between cobbles | `(0.288, 0.172, 0.060)` | `#492c0f` | 0.188 | 0.021 | 30° |
| Venera 13 — ground colour strip | `(0.428, 0.304, 0.132)` | `#6d4e22` | 0.318 | 0.053 | 35° |
| Venera 14 — ground colour strip | `(0.425, 0.376, 0.163)` | `#6c602a` | 0.371 | 0.050 | 49° |
| Venus v3 — sky | `(0.790, 0.642, 0.328)` | `#c9a454` | 0.651 | 0.007 | 41° |
| Venus v3 — ground | `(0.447, 0.320, 0.133)` | `#725222` | 0.334 | 0.038 | 36° |
| Venus v3 — 3D slabs | `(0.543, 0.397, 0.182)` | `#8a652e` | 0.413 | 0.006 | 36° |
| Venus v3 — surrounding ground texture | `(0.446, 0.319, 0.132)` | `#725122` | 0.333 | 0.037 | 36° |

Huygens PIA07232 is a brightly processed, low-contrast composite: its ground is substantially brighter than the rendered Titan ground. Titan retains the darker organic-sand appearance between lighter cobbles requested for this world; the relative brightness and rounded, partly buried shapes follow PIA07232 and the higher-contrast PIA06440.
