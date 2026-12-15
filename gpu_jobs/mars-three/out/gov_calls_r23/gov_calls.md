# R2.3 (hydra_mdp_openscene_v3_gov_ks15): calls where the governor moved the plan

Source: out/mars_hydra_mdp_openscene_v3_gov_ks15.json (calls[].gov logs per call max_pose_shift, raw max cumulative and 0.5 s-window curvature, and the unclipped raw_plan for every call the cap touched). s / lat = the call pose projected on the route centreline (mars_scene.World.project, SETUP=v3 road-h interpolation); lat + = left, - = right. Command = command_fed. "raw mean kappa" = unclipped heading at 2 s / arc length of the first 2 s of the raw plan (signed, + = left), computed here from gov.raw_plan; road kappa = centreline heading change over the same arc / arc. Replaying gov.govern_poses(raw_plan, 1.5) on all 89 stored raw plans reproduces the logged max_pose_shift to within 0.0001 m (0 mismatches), so the shifts are the logged ones.

## 1. Calls with max pose shift > 1 m (6 of 430)

| call | t (s) | s (m) | lat (m) | cmd | max pose shift (m) | raw max cum kappa (deg/m) | raw max 0.5 s-window kappa | raw mean kappa 0-2 s (deg/m, +left) | road kappa (deg/m) | poses clipped | selected idx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 20.0 | -0.00 | RIGHT | 6.20 | 3.90 | 5.16 | -3.20 | -0.59 | 36/40 | 8543 |
| 1 | 0.5 | 24.0 | -0.06 | RIGHT | 1.53 | 3.17 | 5.22 | -2.67 | -0.63 | 40/40 | 3115 |
| 3 | 1.5 | 28.0 | -0.49 | RIGHT | 1.00 | 6.62 | 5.47 | -2.20 | -0.69 | 31/40 | 12510 |
| 4 | 2.0 | 30.0 | -0.81 | RIGHT | 1.18 | 4.55 | 5.10 | -4.48 | -0.61 | 40/40 | 14236 |
| 92 | 46.0 | 170.0 | -4.51 | STRAIGHT | 1.26 | 6.08 | 6.21 | +6.07 | -0.21 | 40/40 | 10043 |
| 251 | 125.5 | 412.0 | -4.42 | STRAIGHT | 1.04 | 2.32 | 2.83 | +2.11 | -0.47 | 40/40 | 11293 |

## 2. Summary

| threshold | calls | RIGHT | STRAIGHT | share of RIGHT calls (of 124) | share of STRAIGHT calls (of 306) |
|---|---|---|---|---|---|
| cap active (any clip) | 89 | 47 | 42 | 37.9% | 13.7% |
| material (>= 5 cm) | 52 | 30 | 22 | 24.2% | 7.2% |
| > 0.5 m | 11 | 6 | 5 | 4.8% | 1.6% |
| > 1 m | 6 | 4 | 2 | 3.2% | 0.7% |

Raw turn direction of the 52 material calls (sign of the raw 0-2 s mean curvature): 48 turn right, 4 turn left.

Material (>= 5 cm) calls by 100 m of route (material / all calls whose pose is in that bin):

| s bin | material | calls | share |
|---|---|---|---|
| 0-100 | 9 | 51 | 18% |
| 100-200 | 2 | 59 | 3% |
| 200-300 | 1 | 61 | 2% |
| 300-400 | 10 | 72 | 14% |
| 400-500 | 18 | 75 | 24% |
| 500-600 | 12 | 72 | 17% |
| 600-700 | 0 | 40 | 0% |

Command segments of the lap (calls, s range, material calls in it):

| cmd | calls | s range (m) | material calls |
|---|---|---|---|
| RIGHT | 0-27 | 20-60 | 9 |
| STRAIGHT | 28-191 | 60-336 | 3 |
| RIGHT | 192-241 | 338-398 | 10 |
| STRAIGHT | 242-331 | 398-518 | 18 |
| RIGHT | 332-377 | 520-580 | 11 |
| STRAIGHT | 378-429 | 582-662 | 1 |
