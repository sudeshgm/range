# r39 V63-BEV-KIN-LAT v1 (rover visual_v63bevkinlat1)

Spec: Idea Creator range_iter/r39_lat_dec_v1_20270101.md.
Base: unchanged V63BevKin11Head on the frozen v6.3 trunk (sha256 f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b). 894,035 params. Seed 39.

Changes over r38:
- Remove drop_pure_dlat_rows. Pure lateral and combined rows stay in training.
- PERTURB_R39 (12): pure yaw (±5°, ±10°), pure lateral (±1 m, ±2 m), combined (+5°, +1 m), (−5°, −1 m), (+5°, −1 m), (−5°, +1 m). N_PERT = 2 per train frame. Views use the existing perturb_homography on public OpenScene frames from elr_v1_prep.tar. No sim data.
- Targets: MT.perturb_target(y, dt=0.5, dyaw, dlat, t_rec=3.0). Clean rows stay bit-identical to y.
- L_pair weight 1.0 on all perturbed rows (dyaw != 0 or dlat != 0).
- r38 decoupling kept: L_off_sup targets −dyaw on all rows and 0 on clean and pure-dlat rows (weight 5.0, beta 0.1, normalised by OFF_MAX); clean_curv on plan_geom(off=0) at weight 0.5 on clean rows; L_kap_inv weight 1.0, beta 0.002, on pure-dyaw rows only.

Held-public eligibility, fixed before training: kap4_gain >= 0.30, rec1s >= 0.35, off_share <= 0.15, lat_rec_y4 >= 0.05 m/m and lat_rec_kap >= 0.015 deg/m/m, both on held dlat ±2 m. Select the lowest held B1 among eligible epochs. If no epoch is eligible, selected_epoch is null and the lap is skipped.

6 epochs. Gate 2 is the r38 launch rule, including g4_net_restore. Lap only if launch_ok. No gate-validation exception.

Head env: VISUAL_V63BEVKINLAT1_HEAD. Head file: head_V63BEVKINLATv1.pt. Private dataset: hiddenslave/v63bevkinlat1-head-private.

```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh v63bevkin-lat-v1-r39-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_lat_v1/v63bevkin_lat_v1_gcp.py
```

## Seed 40 replicate
SEED defaults to 39, which keeps the original r39 configuration and output names. SEED=40 changes only the training seed.
The legacy CNCB_SEED variable is used only when SEED is unset.

- Head: head_V63BEVKINLATv1_s40.pt; epoch heads: head_V63BEVKINLATv1_s40_ep01..ep06.pt
- Private dataset: hiddenslave/v63bevkinlat1s40-head-private
- Rover/env: visual_v63bevkinlat1s40 / VISUAL_V63BEVKINLAT1S40_HEAD
- Lap: mars_visual_v63bevkinlat1s40_openscene_v3.json; trace: trace_v3_s40.json

Upload v63bevkin_lat_v1_s40_gcp.py as wrapper.py; it sets SEED=40 on the VM. Use g2-standard-32 with one L4.
The held-only selection and launch rule are unchanged; the lap runs only if launch_ok.
