# r36 PPR v1 (rover visual_ppr1)

Spec: `/workspace/idea_creator/research/range_iter/r36_ppr_v1_20270101.md`.
Base: r33b V63-BEV-KIN v1.1 (`visual_v63bevkin11`, ba4f3dc, `kernel_v63bevkin_v1_1`).

Frozen B2 v6.3 trunk (sha256 `f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b`) and the r33b metric BEV tokeniser up to the decoder memory. Four learned queries (seed 36) see command-neutral (vx, vy) only. Decoding the input and mirrored views gives 8 proposals. A zero-init Linear(128, 1) scores each proposal. Fusion is a float64 softmax over the 8 scores, and the fused plan is the weighted sum. 894,676 parameters.

Loss: L = L_r33b(P_fuse) + L_prop + 0.5 L_score. The r33b imitation term on P_fuse is ADE(P_fuse, Y). No second fused ADE. Remaining r33b weights are unchanged (pair 1.0, aux 0.5, consistency 1.0, curvature 0.5, smoothness 0.05). The spec text says consistency 0.5, but the r33b trainer uses 1.0; this build keeps the r33b value.

Seed 36, train_zoom = input_zoom = 1.00, 6 epochs, every epoch saved. Held-only selection unchanged: kap4_gain >= 0.30, rec1s >= 0.35, lowest moving-held B1. The final `head_PPRv1.pt` is loaded from the selected epoch file, and the source trunk sha is checked.

Each epoch logs held fusion max-weight (mean/median) and winner usage over the 8 proposals. Diagnostic only.

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/`:
- `wrapper.py` = `gpu_jobs/mars-three/kaggle_b2_v6/kernel_ppr_v1/ppr_v1_gcp.py`
- `head_B2v6_3.pt`
- `renders/*`, `head_renders/*`
- Prep cache from `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar`

```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh ppr-v1-r36-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_ppr_v1/ppr_v1_gcp.py
```

Head env: `VISUAL_PPR1_HEAD`. Trained head: `head_PPRv1.pt`. Private dataset: `hiddenslave/ppr1-head-private`.

Lap rule: Gate 3 runs only when the normal `launch_ok` is true.
