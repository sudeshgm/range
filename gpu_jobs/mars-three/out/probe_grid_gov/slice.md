# hydra_mdp pose-grid probe with the R2.3 governor (GOV kmax 1.5 deg/m, 20 points, SETUP=v3, CPU)

Columns: **full** = the same cell of the non-governed full grid (out/probe_grid/full.json); **raw** = the ungoverned plan of this run's own forward (a rerun of the full-grid cell: it should match full); **GOV** = the governed plan (what the lap would follow). h1 = plan heading at +1 s relative to the road tangent (deg; ego heading + heading error); h1e = in the ego frame; kappa = mean plan curvature over the first 2 s (deg/m, - = right). Governor shift = largest pose move of the clip (m).

## A. Every cell (v 4 m/s)

| s | cmd | lat | head | h1 full | h1 raw | h1 GOV | kappa full | kappa raw | kappa GOV | raw max cum kappa | cap active | shift m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | -4 | +0 | -3.80 | -3.80 | -3.80 | -0.73 | -0.73 | -0.73 | 1.31 | no | 0.00 |
| 100 | STRAIGHT | +0 | +0 | -6.22 | -6.22 | -5.88 | -0.90 | -0.90 | -0.90 | 2.08 | yes | 0.04 |
| 100 | STRAIGHT | +4 | +0 | -8.94 | -8.94 | -6.34 | -2.16 | -2.16 | -1.50 | 2.17 | yes | 0.37 |
| 100 | STRAIGHT | +0 | -10 | -12.84 | -12.84 | -12.84 | -0.37 | -0.37 | -0.37 | 0.93 | no | 0.00 |
| 100 | STRAIGHT | +0 | +10 | 2.22 | 2.22 | 4.42 | -1.13 | -1.13 | -1.13 | 4.04 | yes | 0.20 |
| 100 | RIGHT | -4 | +0 | -3.80 | -3.80 | -3.80 | -0.73 | -0.73 | -0.73 | 1.31 | no | 0.00 |
| 100 | RIGHT | +0 | +0 | -12.11 | -12.11 | -5.77 | -2.16 | -2.16 | -1.50 | 4.32 | yes | 0.86 |
| 100 | RIGHT | +4 | +0 | -14.68 | -14.68 | -5.40 | -2.90 | -2.90 | -1.50 | 5.27 | yes | 1.91 |
| 100 | RIGHT | +0 | -10 | -17.78 | -17.78 | -15.58 | -1.13 | -1.13 | -1.13 | 4.04 | yes | 0.20 |
| 100 | RIGHT | +0 | +10 | 3.84 | 3.84 | 4.37 | -2.57 | -2.57 | -1.50 | 3.80 | yes | 2.05 |
| 200 | STRAIGHT | -4 | +0 | 0.10 | 0.10 | 0.10 | 0.08 | 0.08 | 0.08 | 0.16 | no | 0.00 |
| 200 | STRAIGHT | +0 | +0 | -3.24 | -3.24 | -3.24 | -0.43 | -0.43 | -0.43 | 1.52 | yes | 0.00 |
| 200 | STRAIGHT | +4 | +0 | -1.01 | -1.01 | -1.01 | -0.57 | -0.57 | -0.57 | 0.93 | no | 0.00 |
| 200 | STRAIGHT | +0 | -10 | -12.16 | -12.16 | -12.16 | 0.01 | 0.01 | 0.01 | 1.29 | no | 0.00 |
| 200 | STRAIGHT | +0 | +10 | 1.34 | 1.34 | 4.18 | -2.06 | -2.06 | -1.50 | 2.26 | yes | 0.55 |
| 200 | RIGHT | -4 | +0 | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 | 0.02 | 0.18 | no | 0.00 |
| 200 | RIGHT | +0 | +0 | -4.67 | -4.67 | -4.67 | -1.07 | -1.07 | -1.07 | 1.25 | no | 0.00 |
| 200 | RIGHT | +4 | +0 | -4.12 | -4.12 | -4.12 | -1.02 | -1.02 | -1.02 | 1.07 | no | 0.00 |
| 200 | RIGHT | +0 | -10 | -20.63 | -20.63 | -16.50 | -0.91 | -0.91 | -0.91 | 3.08 | yes | 0.32 |
| 200 | RIGHT | +0 | +10 | 1.83 | 1.83 | 4.22 | -2.18 | -2.18 | -1.50 | 2.18 | yes | 1.11 |

## B. Lateral restoring response: h1(lat) - h1(0), heading 0 (restoring = + at lat -4, - at lat +4)

| s | cmd | lat-4 full | lat-4 raw | lat-4 GOV | lat+4 full | lat+4 raw | lat+4 GOV | GOV left-restoring (lat -4 > 0) | GOV right-restoring (lat +4 < 0) |
|---|---|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | 2.42 | 2.42 | 2.07 | -2.72 | -2.72 | -0.47 | kept | kept |
| 100 | RIGHT | 8.31 | 8.31 | 1.96 | -2.57 | -2.57 | 0.37 | kept | lost/none |
| 200 | STRAIGHT | 3.34 | 3.34 | 3.34 | 2.23 | 2.23 | 2.23 | kept | lost/none |
| 200 | RIGHT | 4.68 | 4.68 | 4.68 | 0.55 | 0.55 | 0.55 | kept | lost/none |

## C. Heading-error correction: h1e(head) - h1e(0) at lat 0 (ego-frame plan heading at +1 s; full correction = +10 for head -10 and -10 for head +10; 0 = keeps its heading)

| s | cmd | head-10 full | head-10 raw | head-10 GOV | head+10 full | head+10 raw | head+10 GOV |
|---|---|---|---|---|---|---|---|
| 100 | STRAIGHT | 3.38 | 3.38 | 3.03 | -1.56 | -1.56 | 0.30 |
| 100 | RIGHT | 4.33 | 4.33 | 0.18 | 5.95 | 5.95 | 0.14 |
| 200 | STRAIGHT | 1.08 | 1.08 | 1.08 | -5.42 | -5.42 | -2.58 |
| 200 | RIGHT | -5.97 | -5.97 | -1.84 | -3.51 | -3.51 | -1.11 |

Cap active at 11 of 20 points; largest governor shift 2.05 m.
