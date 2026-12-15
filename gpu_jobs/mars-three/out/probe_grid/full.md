# hydra_mdp pose-grid probe (full, 324 points, SETUP=v3, CPU)

Model load 2.9 s. Forward (one hydra_mdp plan, CPU): median 18.7 s, min 12.7, max 1923.7. Render of the 3-camera frame (once per pose, reused for every cmd/v): median 7.3 s. Process CPU seconds per point (incl. render when it ran, multi-thread): median 118.8 s. Wall total 16931.6 s for 324 points = 52.3 s/point wall.

## A. STRAIGHT: plan heading at +1 s relative to the road tangent (deg) vs lateral offset, heading error 0, v 4 m/s

| s | road kappa | h1 lat -4 | h1 lat +0 | h1 lat +4 | h1(-4)-h1(0) | h1(+4)-h1(0) | kappa lat -4 | kappa lat +0 | kappa lat +4 |
|---|---|---|---|---|---|---|---|---|---|
| 40 | -0.70 | -4.68 | -0.25 | -2.55 | -4.42 | -2.30 | -1.14 | 0.02 | -0.66 |
| 100 | -0.49 | -3.80 | -6.22 | -8.94 | 2.42 | -2.72 | -0.73 | -0.90 | -2.16 |
| 200 | -0.13 | 0.10 | -3.24 | -1.01 | 3.34 | 2.23 | 0.08 | -0.43 | -0.57 |
| 350 | -0.75 | -1.25 | -7.65 | 0.09 | 6.40 | 7.74 | -0.42 | -1.35 | 0.02 |
| 450 | -0.33 | 0.13 | -1.76 | -0.39 | 1.89 | 1.37 | 0.06 | -0.82 | -0.08 |
| 540 | -0.81 | -0.08 | 0.17 | -1.76 | -0.25 | -1.93 | 0.41 | 0.53 | -0.82 |

A restoring response would be + for lat -4 (steer back left) and - for lat +4: h1(-4)-h1(0) > 0 and h1(+4)-h1(0) < 0.

## A. RIGHT: plan heading at +1 s relative to the road tangent (deg) vs lateral offset, heading error 0, v 4 m/s

| s | road kappa | h1 lat -4 | h1 lat +0 | h1 lat +4 | h1(-4)-h1(0) | h1(+4)-h1(0) | kappa lat -4 | kappa lat +0 | kappa lat +4 |
|---|---|---|---|---|---|---|---|---|---|
| 40 | -0.69 | -4.60 | -5.52 | -11.78 | 0.92 | -6.26 | -1.30 | -1.95 | -3.79 |
| 100 | -0.49 | -3.80 | -12.11 | -14.68 | 8.31 | -2.57 | -0.73 | -2.16 | -2.90 |
| 200 | -0.13 | 0.01 | -4.67 | -4.12 | 4.68 | 0.55 | 0.02 | -1.07 | -1.02 |
| 350 | -0.76 | -6.22 | -3.83 | 0.09 | -2.39 | 3.92 | -0.90 | -1.47 | 0.02 |
| 450 | -0.35 | -3.54 | -0.52 | -5.88 | -3.02 | -5.36 | -0.43 | -0.57 | -3.03 |
| 540 | -0.66 | -0.97 | -11.06 | -0.52 | 10.09 | 10.54 | -0.69 | -2.82 | -0.57 |

A restoring response would be + for lat -4 (steer back left) and - for lat +4: h1(-4)-h1(0) > 0 and h1(+4)-h1(0) < 0.

## B. RIGHT vs STRAIGHT at lat 0, heading 0, v 4 m/s (kappa = mean plan curvature over the first 2 s, deg/m; ratio = plan / road)

| s | route-rule cmd here | road kappa | STRAIGHT kappa | ratio | RIGHT kappa | ratio | RIGHT peak kappa | RIGHT h1 (ego) | STRAIGHT h1 (ego) |
|---|---|---|---|---|---|---|---|---|---|
| 40 | right | -0.70 | 0.02 | -0.0 | -1.95 | 2.9 | -2.75 | -5.52 | -0.25 |
| 100 | straight | -0.46 | -0.90 | 1.9 | -2.16 | 4.8 | -3.93 | -12.11 | -6.22 |
| 200 | straight | -0.12 | -0.43 | 3.5 | -1.07 | 8.5 | -1.30 | -4.67 | -3.24 |
| 350 | right | -0.74 | -1.35 | 1.8 | -1.47 | 2.0 | -2.21 | -3.83 | -7.65 |
| 450 | straight | -0.36 | -0.82 | 2.3 | -0.57 | 2.0 | -1.37 | -0.52 | -1.76 |
| 540 | right | -0.84 | 0.53 | -0.6 | -2.82 | 3.4 | -3.06 | -11.06 | 0.17 |

## C. heading error (lat 0, v 4): plan heading rel road at +1 s (deg) / mean plan kappa (deg/m)

| s | cmd | head=-10 | head=0 | head=10 |
|---|---|---|---|---|
| 40 | STRAIGHT | -16.22 / -0.90 | -0.25 / 0.02 | 6.61 / -0.67 |
| 40 | RIGHT | -17.79 / -1.68 | -5.52 / -1.95 | -1.78 / -3.79 |
| 100 | STRAIGHT | -12.84 / -0.37 | -6.22 / -0.90 | 2.22 / -1.13 |
| 100 | RIGHT | -17.78 / -1.13 | -12.11 / -2.16 | 3.84 / -2.57 |
| 200 | STRAIGHT | -12.16 / 0.01 | -3.24 / -0.43 | 1.34 / -2.06 |
| 200 | RIGHT | -20.63 / -0.91 | -4.67 / -1.07 | 1.83 / -2.18 |
| 350 | STRAIGHT | -14.62 / -0.90 | -7.65 / -1.35 | 6.24 / -0.71 |
| 350 | RIGHT | -14.68 / -1.14 | -3.83 / -1.47 | 1.88 / -2.72 |
| 450 | STRAIGHT | -10.58 / -0.13 | -1.76 / -0.82 | 10.48 / 0.31 |
| 450 | RIGHT | -20.29 / -1.03 | -0.52 / -0.57 | 4.89 / -2.33 |
| 540 | STRAIGHT | -12.84 / -0.37 | 0.17 / 0.53 | 9.13 / -0.25 |
| 540 | RIGHT | -17.78 / -1.13 | -11.06 / -2.82 | 8.24 / -0.90 |

## C. ego speed (lat 0, heading 0): plan heading rel road at +1 s (deg) / mean plan kappa (deg/m)

| s | cmd | v=2 | v=4 | v=6 |
|---|---|---|---|---|
| 40 | STRAIGHT | -4.33 / -1.74 | -0.25 / 0.02 | -1.65 / -0.25 |
| 40 | RIGHT | -0.43 / -1.43 | -5.52 / -1.95 | -6.52 / -1.47 |
| 100 | STRAIGHT | -0.24 / -0.10 | -6.22 / -0.90 | -1.60 / -0.25 |
| 100 | RIGHT | -9.49 / -3.51 | -12.11 / -2.16 | -8.88 / -1.72 |
| 200 | STRAIGHT | -1.29 / -0.87 | -3.24 / -0.43 | -2.98 / -0.49 |
| 200 | RIGHT | -4.41 / -2.40 | -4.67 / -1.07 | -5.48 / -0.63 |
| 350 | STRAIGHT | -6.82 / -1.44 | -7.65 / -1.35 | -4.71 / -1.54 |
| 350 | RIGHT | -9.70 / -3.76 | -3.83 / -1.47 | -3.81 / -1.38 |
| 450 | STRAIGHT | -4.33 / -1.74 | -1.76 / -0.82 | -3.72 / -0.66 |
| 450 | RIGHT | -9.61 / -4.50 | -0.52 / -0.57 | -3.84 / -1.58 |
| 540 | STRAIGHT | 1.22 / 0.52 | 0.17 / 0.53 | 3.96 / 0.76 |
| 540 | RIGHT | -11.17 / -4.58 | -11.06 / -2.82 | -9.37 / -1.83 |

## D. Decision-rule readings
- Lateral restoring signal: mean |h1(lat -4) - h1(0)| over stations (STRAIGHT, v 4) = 3.12 deg (rule: < 1 deg = no lateral restoring signal).
- RIGHT plan kappa / road kappa by station (lat 0, v 4): s40: 2.9x, s100: 4.8x, s200: 8.5x, s350: 2.0x, s450: 2.0x, s540: 3.4x
