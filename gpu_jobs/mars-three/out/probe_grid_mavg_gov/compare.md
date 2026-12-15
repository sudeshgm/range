# R3.2: mirror average vs bias, restoring and heading correction (hydra_mdp, CPU, v 4 m/s, SETUP=v3)

Arms: **full** = plain plan, no cap (out/probe_grid/full.json cell); **gov** = cap only (out/probe_grid_gov/slice.json); **mavg** = mirror average (out/probe_grid_mavg/slice.json); **mavg+gov** = average, then cap (out/probe_grid_mavg_gov/slice.json). h1 = plan heading at +1 s relative to the road tangent (deg); y4 = plan lateral at +4 s in the ego frame (m, + left); kappa = mean plan curvature over the first 2 s (deg/m, - right).

## A. Lat 0, heading 0: STRAIGHT / RIGHT plan vs road (the right-lean test)

| s | cmd | road kappa | h1 full | h1 gov | h1 mavg | h1 mavg+gov | kappa full | kappa gov | kappa mavg | kappa mavg+gov | y4 full | y4 gov | y4 mavg | y4 mavg+gov | ideal y4 (road kappa, 0.5 k x4^2) | bias est. = (y4 plain - y4 back)/2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | -0.44 | -6.22 | -5.88 | -2.03 | -2.03 | -0.90 | -0.90 | -0.44 | -0.44 | -1.13 | -1.09 | -1.08 | -1.08 | -0.72 | -0.05 |
| 100 | RIGHT | -0.46 | -12.11 | -5.77 | -6.13 | -5.76 | -2.16 | -1.50 | -1.24 | -1.24 | -3.24 | -2.39 | -2.35 | -2.31 | -0.76 | -0.89 |
| 200 | STRAIGHT | -0.12 | -3.24 | -3.24 | -0.52 | -0.52 | -0.43 | -0.43 | -0.02 | -0.02 | -0.85 | -0.85 | -0.53 | -0.53 | -0.26 | -0.33 |
| 200 | RIGHT | -0.12 | -4.67 | -4.67 | -2.86 | -2.86 | -1.07 | -1.07 | -0.67 | -0.67 | -2.10 | -2.10 | -1.35 | -1.35 | -0.25 | -0.74 |


## B. Lateral restoring: h1(lat) - h1(0), heading 0 (restoring = + at lat -4, - at lat +4)

| s | cmd | lat-4 full | lat-4 gov | lat-4 mavg | lat-4 mavg+gov | lat+4 full | lat+4 gov | lat+4 mavg | lat+4 mavg+gov |
|---|---|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | 2.42 | 2.07 | -1.05 | -1.05 | -2.72 | -0.47 | -2.86 | -2.86 |
| 100 | RIGHT | 8.31 | 1.96 | 3.54 | 3.18 | -2.57 | 0.37 | -2.27 | 0.17 |
| 200 | STRAIGHT | 3.34 | 3.34 | 0.50 | 0.50 | 2.23 | 2.23 | -0.07 | -0.07 |
| 200 | RIGHT | 4.68 | 4.68 | 2.86 | 2.86 | 0.55 | 0.55 | -0.60 | -0.60 |


## C. Heading-error correction at lat 0: h1e(head) - h1e(0) (ego-frame plan heading at +1 s; full correction = +10 for head -10, -10 for head +10)

| s | cmd | head-10 full | head-10 gov | head-10 mavg | head-10 mavg+gov | head+10 full | head+10 gov | head+10 mavg | head+10 mavg+gov |
|---|---|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | 3.38 | 3.03 | 1.71 | 1.71 | -1.56 | 0.30 | -2.28 | -2.28 |
| 100 | RIGHT | 4.33 | 0.18 | 5.17 | 4.81 | 5.95 | 0.14 | 1.88 | 1.51 |
| 200 | STRAIGHT | 1.08 | 1.08 | 0.90 | 0.90 | -5.42 | -2.58 | -3.92 | -3.92 |
| 200 | RIGHT | -5.97 | -1.84 | 0.93 | 0.93 | -3.51 | -1.11 | -2.07 | -2.07 |


## D. CPU seconds per point

| run | points | fwd pass 1 median | mean | fwd pass 2 (mirror) median | mean | render median (per pose) | wall total (s) |
|---|---|---|---|---|---|---|---|
| mavg | 20 | 19.8 | 21.1 | 20.0 | 21.9 | 11.0 | 1026.0 |
| mavg+gov | 20 | 19.5 | 19.5 | 19.2 | 19.4 | 8.7 | 860.8 |
| gov | 20 | 13.7 | 17.9 | - | - | 4.3 | 428.8 |
