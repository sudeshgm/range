gaz_v4: BEFORE = woods_v2 + suv_v2 (current default), AFTER = woods_v2 + suv_v4 (CC0 GAZ-67 open jeep, artie31). Local commit on rg-gaz-v4 in /workspace/range-gaz, not pushed.
- composite_car_{side,front34,rear34}.png: before above, after below. car_before/, car_after/: raw shots incl. wheel roll/steer strips (roll_*).
- composite_eye_10poses.png: rover eye frames at the 10 river poses (s = 38 46 56 64 72 82 90 98 108 116), before | after, with bonnet share.
- composites/frame_NN_sXX.png: per pose, chase + eye, before | after.
- bonnet_share.json / analyze.py: bonnet share = rows of the eye frame (640x360) covered by the car, from the diff with the car hidden.
- parity_v4_view / parity_v4_py: viewer vs Python eye frames, woods_v2 + suv_v4 (MAD 0 at 0, 64, 128, ford, s278).
