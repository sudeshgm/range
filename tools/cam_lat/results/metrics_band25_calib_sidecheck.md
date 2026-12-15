# R3.3 camera-only lat / heading, test frames (n=200), tag band25_calib_sidecheck, band 5.4-25.0 m from the camera, calib=True


## E_paint_line

| group | n | with estimate | lat MAE m | lat p90 m | lat bias m | head MAE deg | head p90 deg | head bias deg |
|---|---|---|---|---|---|---|---|---|
| ALL | 200 | 199 | 0.33 | 0.73 | -0.07 | 2.94 | 4.86 | +0.37 |
| car pitch: 5-10 deg | 1 | 0 | - | - | - | - | - | - |
| car pitch: >=10 deg | 5 | 5 | 1.86 | 3.73 | +0.11 | 38.98 | 62.27 | -3.94 |
| car pitch: |pitch|<5 deg | 194 | 194 | 0.29 | 0.62 | -0.07 | 2.01 | 4.22 | +0.49 |
| curve: right (k<=-0.1) | 193 | 192 | 0.34 | 0.73 | -0.07 | 3.01 | 4.89 | +0.38 |
| curve: straight (|k|<0.1 deg/m) | 7 | 7 | 0.17 | 0.39 | +0.02 | 1.09 | 2.21 | +0.12 |
| heading bin: |head|<5 | 99 | 98 | 0.28 | 0.62 | -0.06 | 2.72 | 4.15 | -0.20 |
| heading bin: |head|>=5 | 101 | 101 | 0.38 | 0.79 | -0.08 | 3.16 | 5.43 | +0.93 |
| lat bin: |lat|<2.5 | 96 | 95 | 0.45 | 0.89 | -0.03 | 3.90 | 5.74 | -0.46 |
| lat bin: |lat|>=2.5 | 104 | 104 | 0.22 | 0.46 | -0.11 | 2.07 | 3.35 | +1.13 |
| sector 1 (s 0-155 m) | 33 | 32 | 0.34 | 0.79 | -0.25 | 5.94 | 5.95 | +0.09 |
| sector 2 (s 155-310 m) | 35 | 35 | 0.14 | 0.33 | -0.05 | 0.92 | 1.97 | +0.33 |
| sector 3 (s 310-465 m) | 32 | 32 | 0.38 | 0.72 | -0.12 | 3.22 | 4.51 | +1.69 |
| sector 4 (s 465-620 m) | 34 | 34 | 0.37 | 0.65 | -0.18 | 2.68 | 4.70 | +1.36 |
| sector 5 (s 620-775 m) | 33 | 33 | 0.23 | 0.43 | -0.04 | 1.45 | 3.13 | +0.13 |
| sector 6 (s 775-930 m) | 33 | 33 | 0.56 | 1.08 | +0.20 | 3.67 | 6.65 | -1.36 |
| seen: both edges | 160 | 160 | 0.31 | 0.67 | -0.07 | 2.20 | 4.58 | +0.52 |
| seen: left edge only | 33 | 33 | 0.31 | 0.28 | +0.02 | 3.31 | 2.60 | +0.61 |
| seen: no edge | 1 | 0 | - | - | - | - | - | - |
| seen: right edge only | 6 | 6 | 1.05 | 2.11 | -0.62 | 20.65 | 49.57 | -4.76 |

All frames (no estimate = predict lat 0, heading 0): lat MAE 0.33 m, p90 0.73 m; heading MAE 2.94 deg, p90 4.86 deg. Frames with lat error < 1 m: 95% of those with an estimate.
