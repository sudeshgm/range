# R3.2 verdict: mirror average on the 20-point slice (hydra_mdp, CPU, SETUP=v3, v 4 m/s; tables in compare.md)

Plain pass of every point reproduces the full-grid cell exactly (max |h1 difference| 0.0000 deg over 20 cells), so differences are the averaging (and the cap).

Bias (lat 0, heading 0, STRAIGHT; ideal = a plan that follows the road: h1 = road kappa x 4 m, y4 = 0.5 x road kappa x x4^2):
- h1 rel. road: s100 -6.22 (full) / -5.88 (gov) / -2.03 (mavg) / -2.03 (mavg+gov), ideal about -1.8; s200 -3.24 / -3.24 / -0.52 / -0.52, ideal about -0.5.
- kappa: s100 -0.90 -> -0.44 (road -0.44); s200 -0.43 -> -0.02 (road -0.12).
- y4 (plan lateral at +4 s): s100 -1.13 / -1.09 / -1.08 / -1.08 (ideal -0.72); s200 -0.85 / -0.85 / -0.53 / -0.53 (ideal -0.26). The -0.85 m is the earlier straight-road mirror check's y_end (same cell: s200 STRAIGHT lat 0).
- Mirror-odd bias estimate (y4 plain - y4 mirrored-back)/2: s100 -0.05 m, s200 -0.33 m (STRAIGHT); heading-wise the two passes disagree by 8.4 deg at s100 (plain -6.22, mirrored-back +2.16).
=> The heading / curvature lean is removed (the averaged plan matches the road's own curvature); the lateral y4 is only partly removed (about 0.3 m right of ideal remains at both stations). The average is exactly mirror-symmetric, so on a mirror-symmetric (straight) scene it would give y = 0; this slice is on the curved Hellas road, not a straight one.

Restoring (h1(lat) - h1(0), heading 0): lat -4, left-restoring (>0): STRAIGHT s100 2.42 -> -1.05 (lost), s200 3.34 -> 0.50 (about gone); RIGHT s100 8.31 -> 3.54, s200 4.68 -> 2.86 (kept, smaller). lat +4 (right-restoring, <0): STRAIGHT s100 -2.72 -> -2.86, s200 +2.23 -> -0.07; RIGHT s100 -2.57 -> -2.27 (+0.17 with the cap: lost), s200 +0.55 -> -0.60. The plain STRAIGHT left-restoring signal was largely the lean varying with position, not a response to the lateral offset.
Heading correction (h1e(head) - h1e(0); full = +10 for head -10, -10 for head +10): mavg is more symmetric but weak, about 10-50% of what is needed: head -10: STRAIGHT 3.38 -> 1.71 / 1.08 -> 0.90, RIGHT 4.33 -> 5.17 / -5.97 -> +0.93 (wrong sign fixed); head +10: STRAIGHT -1.56 -> -2.28 / -5.42 -> -3.92, RIGHT 5.95 -> 1.88 / -3.51 -> -2.07. The cap on top changes only the RIGHT s100 cells.
Time: two forwards per point, median 19.8 s + 20.0 s (box was loaded; the earlier single-forward run measured 13.7 s), so a lap costs about 2x the forward time.
