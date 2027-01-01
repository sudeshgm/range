# r38 V63-BEV-KIN-DEC v1 (rover visual_v63bevkindec1)

Spec: Idea Creator range_iter/r38_decoupled_off_v1_20270101.md.
Base: r33b V63BevKin11Head on the frozen v6.3 trunk (sha256 f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b). 894,035 params. Seed 38.

Loss changes over r33b:
- L_off_sup = SmoothL1(off/OFF_MAX, clamp(-dyaw)/OFF_MAX, beta=0.1), weight 5.0
- clean_curv_loss on plan_geom with off=0, r33b weight 0.5
- L_kap_inv = SmoothL1(kap_pert, kap_clean.detach(), beta=0.002) on matched dyaw/clean pairs, weight 1.0
Other r33b losses unchanged.

Launch rule: launch_rule_v63bevkin_dec_v1.py replaces g4_straight with g4_net_restore. Old g4 is diagnostic. Lap only if launch_ok.

Head env: VISUAL_V63BEVKINDEC1_HEAD. Head file: head_V63BEVKINDECv1.pt. Private dataset: hiddenslave/v63bevkindec1-head-private.

```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh v63bevkin-dec-v1-r38-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_dec_v1/v63bevkin_dec_v1_gcp.py
```
