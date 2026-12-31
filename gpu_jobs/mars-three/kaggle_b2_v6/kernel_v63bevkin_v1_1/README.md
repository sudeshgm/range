# r33b V63-BEV-KIN v1.1 (rover visual_v63bevkin11)

Spec copy: `/workspace/idea_creator/research/range_iter/r33b_v63_bev_kin_v1_1_20270101.md` (base r33 `2c640ee`).
r33 + r31 456-param command-odd heading bias `dpsi_bias(cmd, vx)` + SCR/CNCB offset `off*smoothstep(t/2 s)`. **894,035** trainable head params (893,450 + 456 + 129). FP32 only. Frozen v6.3 trunk, metric lift, BEV tokeniser, public OpenScene prep, losses, 6 epochs, seed 33, train_zoom = input_zoom = 1.00, held-only selection and saving every epoch are unchanged from r33.

## Files
- `train_v63bevkin_v1_1.py` + `build_kernel_v63bevkin_v1_1.py` -> `train_v63bevkin_v1_1_kernel.py`, `kernel-metadata.json`
- `cpu_precheck_v63bevkin_v1_1.py`: r33 checks + r31 bias checks + offset checks
- `v63bevkin_v1_1_gcp.py`: GCP L4 wrapper (Gate 1 train -> precheck -> Gate 2 unchanged `launch_rule_cncb63_v1.py` + kappa-by-speed log -> Gate 3 plain lap if `launch_ok`, or the preregistered gate-validation lap)

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/`:
- `wrapper.py` = `gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_v1_1/v63bevkin_v1_1_gcp.py`
- `head_B2v6_3.pt` (sha256 `f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b`)
- `renders/*` (`audit_v71/mars`), `head_renders/*` (`audit_v66lap/renders`)
- Prep cache restored from `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar` (`GB_PREP_GCS` overrides).

```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh v63bevkin-v1-1-r33b-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_v1_1/v63bevkin_v1_1_gcp.py
```

Head env for the rover: `VISUAL_V63BEVKIN11_HEAD`. Trained head file: `head_V63BEVKINv1_1.pt`. Private Kaggle dataset for the trained head: `hiddenslave/v63bevkinv11-head-private` (the kernel still reads the frozen trunk from `hiddenslave/b2v63-head-private`).

## Runtime
Same frozen trunk and loader as r33 with a head of about the same size, so about the same as r33: roughly 12.5-13.5 min/epoch, about 75-81 min for 6 epochs, plus about 5-10 min for prep restore, precheck and Gate 2, and about 10-15 min more if a Gate 3 lap (plain or gate-validation) runs.
