# Preregistration — r40 (`BEV-KIN-REC v1`, Branch A)

- **Date**: 2027-01-02 (IST)
- **Rover name**: `visual_r40bevkinrec`
- **Branch selected**: **Branch A** (frozen B2 v6.3 DINOv2 ViT-S/14 trunk + new `BEV-KIN-REC v1` head), selected by preregistered **Outcome A** of `offset_check_spec_20270102.md` (both `r39b` and `seed-40` failed Suite 2B on border-mask drop: delta R_mask = 0.353 and 0.471 > 0.35).
- **Standing rule**: No scene-specific tuning. No training, tuning, epoch selection, or launch gating on Hellas or Underwood. Hellas and Underwood are held-out test laps run **only** if Gate 2 (`launch_ok_public`) passes. $0 compute only. Private head weights never committed to git.

---

## 1. Pinned Hashes & Software

| Artifact | Path / Source | SHA256 |
|---|---|---|
| Base code commit (generic-adapters) | sudeshgm/range | e40c92834587adcb599de2553351b39e43bed3f3 |
| Design doc | r40_design_20270102.md | 49d66187cc246a527f056a1afd629f4163514e17801b1a1fe001663c1e94ad7d |
| Offset-check diagnostic spec | offset_check_spec_20270102.md | 8cb875730c295df0a57a4171b3b442d5417d75ed2cbed61a4767f5965715174a |
| Public OpenScene prep tar | gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar | 7181e3503868958c680e0b42a1f033e2eff102c2a42d505a3d193067c2776662 |
| Public OpenScene mini metadata | openscene_metadata_mini (mini.tgz) | c2e08867e062ba916eccd56df191e728d42fb94de854c28f2226eed14cecd8be |
| Frozen v6.3 DINOv2 ViT-S/14 trunk | head_B2v6_3.pt (private) | f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b |
| r39b comparator head | head_V63BEVKINLATv1.pt (private) | 521a8e26b73d8a9a0fd60501477322ee05063934a5eabc0abb04e8afc8c52536 |
| r39b comparator cached plans | plans_private.npz (private) | e12816a0fb16c120531d9e5b1ad5fe978139f52b6dfd916209ff3067f4d9e953 |

- Precision: **fp32** everywhere (training, eval, inference).
- timm: pinned 1.0.32.
- train_zoom = input_zoom = 1.00, mask_accel = True, exact mirror-tied forward.
- Training seed: 40. Epochs: 6. Private head output dataset: hiddenslave/r40bevkinrec-head-private.

---

## 2. Public Data Splits (Zero Sim / Range Data)

1. **Train split (train_logs from elr_v1_prep.tar)**: 4,846 moving frames (vx >= 1.5 m/s and x4_gt >= 6.0 m) from OpenScene v1.1 trainval shards (146, 144, 143, 126, 58, 139, 128, 163).
2. **Held-out split (held_logs from elr_v1_prep.tar)**: 1,059 moving frames (2,382 total) from logs strictly disjoint from train_logs (sha1(log_name) % 4 == 0).
3. **Untouched mini cross-check**: 200 moving frames (vx >= 1.5 m/s, x4_gt >= 6.0 m) from OpenDriveLab/OpenScene openscene_sensor_mini_camera_{0,1,2,3}.tgz (0 log overlap with trainval).

---

## 3. Revised Constants (Public-Data Derived or Physical)

| Constant | Value | Derivation |
|---|---|---|
| K_SCALE | 0.135 rad/m | Public train moving max |kap4| = 0.135355 rad/m (7.7553 deg/m). Held moving frames exceeding 0.135 rad/m: **0 / 1,059** (held moving max 0.088328 rad/m; 15 / 1,713 unfiltered held frames with arc > 1e-3 exceed it, all stationary/creeping). |
| RAMP_SCALE | 0.005 rad/m^2 | Inherited curvature-ramp bound. |
| E_LAT_MAX | 3.0 m | Maximum |dlat| in PERTURB_R40. |
| E_YAW_MAX | radians(10.0) (10 deg) | Maximum |dyaw| in PERTURB_R40. |
| t_rec | 3.0 s | Hermite lateral-recovery horizon (step index 5 at dt = 0.5 s), matching MT.perturb_target. |
| L_floor | 4.5 m | t_rec * move_vx_min = 3.0 s * 1.5 m/s = 4.5 m. |
| CURVE_WEIGHT | 3.096365 | Inverse class frequency on public moving train_logs (n = 4,846): #non-curved (|kap| < 0.25 deg/m) / #curved (|kap| >= 0.25 deg/m) = 3,663 / 1,183 = 3.096365. (For reference, #straight(|kap| < 0.10 deg/m) / #curved = 3,231 / 1,183 = 2.731192.) Computed from train split and logged. |
| Photometric aug | Standard photometric jitter only | Brightness/contrast/saturation/hue/gamma shared identically across clean, perturbed, and mirror views. **No haze.** |
| Warp border handling | Symmetric valid-pixel mask + VIS_MASK gating | Replaces cv2.BORDER_REPLICATE in perturb_homography. Both clean and perturbed views zero-filled (ImageNet mean RGB) outside M_sym = M(dyaw, dlat) & M(-dyaw, -dlat) mirror-symmetrised across L0/R0 and F0, and M_sym projected to BEV multiplies VIS_MASK. |
| PERTURB_R40 | 18 perturbations, N_PERT = 3/frame/epoch | Pure yaw (±5 deg, 0), (±10 deg, 0); pure lat (0, ±1 m), (0, ±2 m), (0, ±3 m); combined same-sign (±4 deg, ±1.5 m), (±8 deg, ±2.5 m); combined opposite-sign (±4 deg, ∓1.5 m), (±8 deg, ∓2.5 m). |
| Dropped scene rules | Removed | g4_net_restore / launch rule, off_road_s < 114.5 transfer rule, Mars Gate 2. |

---

## 4. Architecture Summary (BEV-KIN-REC v1, Branch A)

- Frozen B2 v6.3 DINOv2 ViT-S/14 trunk (174 tensors bit-identical to f7810fa2).
- Fixed calibration-only metric BEV lift (ELR.SAMPLE_GRID, 33x25, gated by VIS_MASK * bev_valid_mask) -> 2 conv blocks -> 11x9 = 99 metric BEV tokens + analytic (X_m, Y_m, Y_m^2, 1/(X_m+4)).
- Two command-neutral queries in a 2-layer Transformer cross-attention decoder (d = 128, 4 heads, norm_first = True, conditioned on (vx, vy) only, mask_accel = True):
  - q_road -> h_road (attends to forward BEV X = 4..32 m) -> ds (even), kap_road = K_SCALE * tanh(...) (odd), ramp_road = RAMP_SCALE * tanh(...) (odd).
  - q_ego -> h_ego (attends to near-field BEV X = 0..16 m) -> e_lat_hat = E_LAT_MAX * tanh(...) (odd), e_yaw_hat = E_YAW_MAX * tanh(...) (odd).
- Additive command-odd bias dpsi_bias(cmd, vx) (456 params, identically 0 on STRAIGHT).
- Differentiable cubic Hermite recovery layer: L = clamp(s_end[5], min=4.5), u = clamp(s / L, 0, 1), dpsi_rec(s) = -e_yaw_hat * (3u^2 - 2u^3) - (e_lat_hat / L) * 6u(1 - u).
- Midpoint unicycle integration, exact fp32 mirror-tied forward.

---

## 5. Preregistered Gates (Hellas-Free, Public Data Only)

### Gate 0 — CPU Architectural & Rule Invariants (Pre-Training)
- Exact fp32 mirror oddness (<= 1e-6) on kap_road, ramp_road, e_lat_hat, e_yaw_hat, dpsi_rec, and full plan y, psi.
- cmd_bias == 0 identically on STRAIGHT, exact odd on LEFT vs RIGHT.
- mask_accel == True (exact accel invariance == 0.0), train_zoom == input_zoom == 1.00.
- Zero references to Hellas, Underwood, g4_net_restore, 114.5, or sim data in r40 training/selection code.
- Finite non-None gradients on all trainable head parameters; B = 1 CPU inference latency logged.

### Gate 1 — Held-Public Eligibility (Per Epoch, held_logs, Comparator = r39b)
Bootstrap: 2,000 resamples, seed 40, 95% percentile CI. Every metric evaluated on the exact same held frames as r39b (offset_check.py / plans_private.npz).
An epoch is eligible iff **all** pass:
1. **Suite 1 (R_real, unwarped, n = 119)**: (a) median R_real >= 0.45 and sign_acc >= 0.80 on both sides; (b) 95% bootstrap lower bound of median R_real > r39b point value (0.3424).
2. **Suite 1 side symmetry**: 95% bootstrap CIs of left_start and right_start median R_real overlap.
3. **Suite 2B (R_lat_2B at |dlat| = 2 m, masked, n = 576)**: (a) median R_lat_2B >= 0.50 and delta R_mask <= 0.25; (b) 95% bootstrap lower bound of median R_lat_2B > r39b point value (0.6637) AND 95% bootstrap upper bound of delta R_mask < r39b point value (0.3526).
4. **Suite 3 (R_comb severe (±2.5 m, ±6 deg), outside-of-curve, n = 88)**: (a) median R_comb >= 0.40 and divergence <= 0.15; (b) 95% bootstrap lower bound of median R_comb > r39b point value (0.4377) AND 95% bootstrap upper bound of divergence < r39b point value (0.5455).
5. **Curvature fidelity (kap4_gain on held moving curves |kap_gt| >= 0.10 deg/m)**: (b) only — 95% bootstrap lower bound of median |kap4_pred / kap4_gt| > r39b point value (0.4306).

### Gate 2 — Public Closed-Loop Rollouts + Untouched mini (launch_ok_public)
1. **400 public kinematic rollouts** (N = 100 held moving frames: 50 straight + 50 curved |kap| >= 0.25 deg/m; 4 starts (±2.0 m, 0 deg), (±2.0 m, ±5 deg); 12 steps = 6.0 s, dt = 0.5 s, symmetric border-masked homography):
   - **Convergence**: |e_lat(t)| < 0.5 * |e_lat(0)| (< 1.0 m) at any step t <= t_rec = 3.0 s.
   - **Divergence**: |e_lat(t)| > 3.0 m at any step t <= 6.0 s.
   - **Pass**: 95% bootstrap lower bound of convergence rate > r39b point value on **each** side (left and right); 95% bootstrap upper bound of divergence rate < r39b point value; 95% bootstrap CIs of left and right convergence rates overlap.
2. **200 untouched OpenScene mini moving frames** (openscene_sensor_mini_camera_{0..3}.tgz): median R_lat_2B >= 0.50 (|dlat| = 2 m) and median R_comb >= 0.40 ((±2.5 m, ±6 deg)).
3. **Selection rule**: Among epochs passing Gate 1 and Gate 2 (launch_ok_public == True), select lowest moving_held_b1. If none passes, selected_epoch = null and do not run Range test laps.
