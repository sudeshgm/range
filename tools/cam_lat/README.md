# R3.3: camera-only lateral offset and heading (CPU only, $0)

Branch r3.3-cam-lat off generic-adapters 6061e44. New files only (tools/cam_lat/); no existing file or behaviour was changed. Hellas, SETUP=v3 MODE=mars, NASA look, front camera cam_f0 (NAVSIM rig, 960x512 crop of the 1920x1080 image). Mars physics, hellas.json, gravity 3.71, grip 0.72 untouched.

## Pipeline

1. render_frames.py: 200 held-out TEST poses (even s-blocks of a 24-block split of the 930 m loop) and 240 separate TRAINING poses (odd blocks); lat ~ U(-5,5) m, heading ~ U(-10,10) deg from the centreline; the truth is the construction (probe_grid.make_car). Labels = road (|lateral offset| <= 7.4 m) from the renderer's own ray hits (occlusion-aware polygon projection), half-res.
2. segment.py: A threshold, B logistic regression, C MLP, D tiny CNN, all CPU torch/numpy (sklearn, skimage, SAM are not installed; nothing was installed). fit_line.py: threshold of the painted edge line (E).
3. estimate.py: edge pixels -> ground points (pinhole intrinsics, rig yaw/pitch/mounting, camera height 1.873 m) -> robust fit of a centre curve y = a + b x + c x^2/2 with edges at +-w (w = road half width 7.4 m for mask edges, 6.85 m = 7.4 - 0.55 for the painted lines, known world constants) -> lat and heading at the foot of the ego origin. A weak zero-mean prior on the ground tilt (pitch 1 deg, roll 0.5 deg) is fitted with the edges (--calib).
4. evaluate.py / overlays.py: metrics on the held-out frames, overlays.

The centreline and road polygon are used ONLY for labels, training targets and scoring. The estimator gets image pixels, the rig numbers and the two width constants. The camera-only inputs never include pitch, roll, pose or route.

Rig yaw asymmetry (~0.5 deg): it is in the side cameras (cam_l0 +54.90 deg, cam_r0 -55.46 deg). The front camera used here is at -0.02 deg and the estimator uses that number, so the asymmetry does not enter. A 0.5 deg error in the front camera yaw would shift the heading by 0.5 deg and the lateral offset by about 0.01 m per metre of the edge distance (a few cm).

## Segmentation (held-out test frames, road IoU, half-res)

| method | IoU | precision | recall | IoU p10 |
|---|---|---|---|---|
| A colour/texture threshold | 0.751 | 0.774 | 0.964 | 0.625 |
| B logistic regression | 0.857 | 0.897 | 0.952 | 0.721 |
| C MLP 2x32 | 0.927 | 0.947 | 0.979 | 0.828 |
| D tiny CNN (7k params) | 0.911 | 0.942 | 0.966 | 0.793 |

A (best single feature on train: a_m16) is poor. B, C, D reach IoU 0.86-0.93, but the road/regolith boundary of the surface mask is not the painted-edge line, sits on the berm, and the estimates from it are poor (table below), even with the TRUE mask. SAM ViT-B was not used: it is not installed and the diagnostic shows the mask quality is not the limit.

## Lateral offset and heading on the held-out test frames (n=200)

Main configuration: edges 5.4-25 m from the camera, tilt calibration, curvature prior sigma 0.012 1/m (chosen on the TRAINING frames only).

| | n | with estimate | lat MAE m | lat p90 m | heading MAE deg | heading p90 deg |
|---|---|---|---|---|---|---|
| A colour/texture threshold | 200 | 22 | 4.42 | 9.74 | 30.54 | 59.21 |
| B logistic regression | 200 | 193 | 3.90 | 8.83 | 26.41 | 56.12 |
| C MLP 2x32 | 200 | 200 | 3.19 | 8.51 | 17.02 | 38.08 |
| D tiny CNN (7k params) | 200 | 199 | 2.76 | 6.50 | 14.52 | 33.43 |
| E painted-edge-line colour threshold | 200 | 199 | 0.47 | 0.73 | 3.01 | 4.86 |
| diagnostic: TRUE road mask as input (not camera-only) | 200 | 198 | 1.37 | 2.63 | 7.36 | 16.58 |

Prescribed band (5.4-15 m, same settings):

| | n | with estimate | lat MAE m | lat p90 m | heading MAE deg | heading p90 deg |
|---|---|---|---|---|---|---|
| A colour/texture threshold | 200 | 14 | 4.80 | 10.53 | 28.36 | 41.38 |
| B logistic regression | 200 | 118 | 3.96 | 8.01 | 22.67 | 48.99 |
| C MLP 2x32 | 200 | 194 | 2.91 | 7.37 | 14.17 | 32.45 |
| D tiny CNN (7k params) | 200 | 191 | 2.45 | 6.17 | 13.99 | 34.90 |
| E painted-edge-line colour threshold | 200 | 198 | 0.51 | 0.81 | 4.55 | 7.25 |
| diagnostic: TRUE road mask as input (not camera-only) | 200 | 187 | 1.01 | 1.85 | 5.44 | 10.67 |

Variants of the working method E (painted line):

| | n | with estimate | lat MAE m | lat p90 m | heading MAE deg | heading p90 deg |
|---|---|---|---|---|---|---|
| E, 5.4-25 m, no tilt calibration | 200 | 199 | 0.95 | 2.34 | 6.05 | 19.77 |
| E, 5.4-25 m, tilt calibration (main) | 200 | 199 | 0.47 | 0.73 | 3.01 | 4.86 |
| E, 5.4-15 m, tilt calibration (prescribed band) | 200 | 198 | 0.51 | 0.81 | 4.55 | 7.25 |
| E, 5.4-25 m, calibration + single-edge side check | 200 | 199 | 0.33 | 0.73 | 2.94 | 4.86 |

## Main method E, by part of the loop and by condition

| | n | with estimate | lat MAE m | lat p90 m | heading MAE deg | heading p90 deg |
|---|---|---|---|---|---|---|
| car pitch: 5-10 deg | 1 | 0 | - | - | - | - |
| car pitch: >=10 deg | 5 | 5 | 4.57 | 10.67 | 41.85 | 70.89 |
| car pitch: |pitch|<5 deg | 194 | 194 | 0.37 | 0.63 | 2.01 | 4.22 |
| curve: right (k<=-0.1) | 193 | 192 | 0.48 | 0.73 | 3.09 | 4.89 |
| curve: straight (|k|<0.1 deg/m) | 7 | 7 | 0.17 | 0.39 | 1.09 | 2.21 |
| heading bin: |head|<5 | 99 | 98 | 0.28 | 0.61 | 2.86 | 4.15 |
| heading bin: |head|>=5 | 101 | 101 | 0.65 | 0.83 | 3.16 | 5.43 |
| lat bin: |lat|<2.5 | 96 | 95 | 0.45 | 0.89 | 4.05 | 5.74 |
| lat bin: |lat|>=2.5 | 104 | 104 | 0.49 | 0.48 | 2.07 | 3.35 |
| sector 1 (s 0-155 m) | 33 | 32 | 1.19 | 0.92 | 6.39 | 5.95 |
| sector 2 (s 155-310 m) | 35 | 35 | 0.14 | 0.33 | 0.92 | 1.97 |
| sector 3 (s 310-465 m) | 32 | 32 | 0.38 | 0.72 | 3.22 | 4.51 |
| sector 4 (s 465-620 m) | 34 | 34 | 0.37 | 0.65 | 2.68 | 4.70 |
| sector 5 (s 620-775 m) | 33 | 33 | 0.23 | 0.43 | 1.45 | 3.13 |
| sector 6 (s 775-930 m) | 33 | 33 | 0.56 | 1.08 | 3.67 | 6.65 |
| seen: both edges | 160 | 160 | 0.31 | 0.67 | 2.20 | 4.58 |
| seen: left edge only | 32 | 32 | 0.31 | 0.28 | 4.92 | 2.62 |
| seen: no edge | 1 | 0 | - | - | - | - |
| seen: right edge only | 7 | 7 | 4.83 | 14.09 | 12.85 | 30.32 |

Full per-method tables: metrics_*.md; per-frame rows: per_frame_*.csv.


## Answer

Lat p90 on the held-out frames is 0.73 m (< 1 m) for the painted-edge-line method with edges to 25 m and 0.81 m with the prescribed 5-15 m band. Heading is weaker: MAE 3.0 deg / p90 4.9 deg (25 m band), MAE 4.6 deg / p90 7.3 deg (15 m band). Excluding the 5 frames where the car sits pitched >= 10 deg on terrain (and the single frame with no estimate), lat MAE is 0.37 m / p90 0.63 m and heading MAE 2.0 deg / p90 4.2 deg. A road-surface mask (any of A-D, even the true mask) is not accurate enough: lat p90 6-10 m (1.9-2.6 m even with the TRUE mask).

## Main failure modes

1. Steep car pitch / roll (5 of 200 frames, car pitch >= 10 deg on the berm / slope; overlay k023, k094): the camera looks at the sky or the edge line is at the horizon, the flat-ground model (tilt prior 1 deg) cannot absorb it. Lat errors 1-14 m, heading 20-90 deg.
2. Single visible edge far ahead on a curve (7 right-edge-only frames, overlay k023; k169 similar): the side (left / right) from the sign of the ground y flips beyond ~15 m on the sharp right curves. An optional --side-check (try both sides, keep the one nearer the road centre) fixes part of it (lat MAE 0.47 -> 0.33 m, p90 unchanged); it was not selected on the training set (it never triggered there), so it is reported as a variant, not as the headline.
3. Edges only visible far away (|lat| small: both lines are outside the 63 deg field of view until ~11-13 m): lat and heading are extrapolated from 13-25 m and the heading error grows. With the prescribed 5-15 m band and no tilt calibration the heading was poor (train: p90 ~10 deg). Using 25 m helps; 40-50 m hurts (curvature, ground slope).
4. Heading is the weak quantity: the road curves right almost everywhere (193 of 200 frames |k| >= 0.1 deg/m, up to 0.65 deg/m), so heading relative to the tangent at the foot point depends on the curvature model and the ground slope ahead. Sector 1 (start hill, s 0-155) and sector 6 are worst; sector 2 is the best (lat MAE 0.14 m).
5. Surface-mask edges: the mask boundary is the road / berm edge at |lat| = 7.4 m, on rising berm ground, so the flat-ground back-projection is biased. This is why masks fail even with a perfect segmentation (diagnostic row).
Overlays (results/overlays/): k042 typical good, k124 typical good, k023 steep pitch + single edge, k094 steep pitch, k169 single edge side flip. Green = true road, white dashed = true centre / edges under the same flat-ground model, yellow = estimate, cyan / magenta = edge pixels used.

## Caveats

- Hyper-parameters (band far limit, curvature prior sigma, tilt calibration) were chosen on the 240 training frames' errors, not on the test set. Train and test poses are on different s-blocks but views overlap near block borders. The test frames were scored once per configuration listed.
- The painted edge line is a visible feature of the scene (colour #e6e0d6, 0.16 m wide); the estimator relies on it. It is camera-only, but a world without lines would not work with method E.
- w (7.4 m road half width, 0.55 m line inset) are known world constants used by the estimator; the road width is not estimated.
- Lat / heading are for the ego origin (rear axle) at the centreline foot point; the camera is 1.656 m ahead of it (in the rig numbers).
- Not tested: moving frames, the Underwood scene, other looks, shadows.

## CPU time

Logged CPU seconds (all CPU, no GPU / Kaggle / Modal): rendering 200 test + 240 train frames 11,900 s (wall 2,000 s; the box was shared and OpenMP spin inflates this), segmentation training 1,037 s, segmentation eval 57 s, line-threshold fit about 100 s, estimator evaluations about 250 s in total. About 13,400 CPU-s (3.7 CPU-h) logged. Raw log: results/cpu_log.txt.

## Reproduce

    export PYTHONPATH=/workspace/range-plans/setup-v2/overlay:/workspace/range-plans/r1/pydeps:/workspace/range-adapters-src/pydeps2
    P=/workspace/range-venv/bin/python; cd tools/cam_lat
    $P render_frames.py test 200; $P render_frames.py train 240       # frames to /workspace/r33-data (not in git)
    $P segment.py train; $P segment.py eval; $P fit_line.py
    $P evaluate.py --far 25 --csigma 0.012 --calib --tag main_band25_calib --overlays 1 --which 42,124,23,94,169
