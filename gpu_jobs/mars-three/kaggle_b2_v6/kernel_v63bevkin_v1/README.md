# r33 V63-BEV-KIN v1: Metric Ground-Plane Lifting on Frozen v6.3 Trunk

Spec: Idea Creator `range_iter/r33_v63_bev_kin_v1_20260101.md`; prototype `audit_r33/r33_v63_bev_kin_proto.py`.
FP32 only. Zero Mars-chosen constants, augmentations, or rescales. Uses only exact vehicle camera calibration (`ELR.SAMPLE_GRID` / `ELR.VIS_MASK`, 0 learnable lift params). Public OpenScene labels only (`elr_v1_prep.tar`); no distillation, no warm start, no wrappers, nothing from Mars or sim in training or selection.

## What is included
- `visual_v63bevkin_model.py`: `V63BevKinHead` (**893,450** trainable params; 0 learnable lift params) on frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 patch tokens, 174 tensors bit-identical):
  - Metric 33x25 ground-plane lift (X 0..32 m, Y +-12 m) via `ELR.SAMPLE_GRID` + `ELR.VIS_MASK` (0 learnable lift params).
  - BEV tokeniser: 1x1 conv 385->128 + two 3x3 Conv/GroupNorm(8)/GELU blocks (second stride 3, pad (0, 1)) -> 11x9 = 99 metric BEV tokens + analytic metric coords.
  - Command-neutral, mirror-tied, 2-layer cross-attention decoder (d=128, 4 heads, status `vx/vy` only) -> `ds (8)`, `kap (1)`, `ramp (1)` integrated via differentiable unicycle (offset 0, `w = 1`).
- New rover `visual_v63bevkin` (`adapters.visual_v63bevkin:VisualV63BevKinAdapter`), using the exact deploy camera calibration as ELR, head env `VISUAL_V63BEVKIN_HEAD`, default `cache/weights/visual_v63bevkin/head.pt`.
- `train_v63bevkin_v1.py` + `build_kernel_v63bevkin_v1.py` -> `train_v63bevkin_v1_kernel.py`:
  - r31 public loss suite (`W_IMIT 1.0, W_PAIR 1.0, W_AUX 0.5, W_CURV 0.5 clean-only, W_CONSIST 1.0, W_SMOOTH 0.05, W_HINGE 0.0`), `pure_dlat` dropped, `train_zoom = input_zoom = 1.00`, `mask_accel = True`.
  - `AdamW(lr=3e-4, wd=0.01)`, cosine over **6 epochs**, `seed = 33`, `MICRO = 16 x ACCUM = 4`, save every epoch `ep01..ep06`, held-only selection unchanged (`kap4_gain >= 0.30` and `rec1s >= 0.35`, lowest moving-held B1; fallback lowest B1).
- `cpu_precheck_v63bevkin_v1.py`: r31-style checks adapted for 6 epochs + Gate 0 (mirror, command neutrality, BEV coordinate symmetry = 0.0; finite grads; `lift_params_zero`; `grid_homography_calib_only`).
- `v63bevkin_v1_gcp.py`: full GCP L4 wrapper (Gate 1 train -> Gate 1 CPU precheck -> Gate 2 unchanged `probe_grid`, `kappa_by_speed_v63bevkin_v1.json`, `kink_post_v611.py`, `gates_v611.py`, `launch_rule_cncb63_v1.py` -> Gate 3 plain Mars lap only if `launch_ok`).

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/` (same upload set as r29b/r31):
- `wrapper.py` = `gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_v1/v63bevkin_v1_gcp.py`
- `head_B2v6_3.pt` (sha256 `f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b`)
- `renders/*` (`audit_v71/mars`)
- `head_renders/*` (`audit_v66lap/renders`)
- Prep cache: restored directly from `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar` (override with `GB_PREP_GCS` if needed).

**Pinning reminder**: Always `export GB_COMMIT=<commit_sha>` in the VM startup environment before running `v63bevkin_v1_gcp.py` and upload this folder's `v63bevkin_v1_gcp.py` as `wrapper.py`.

Launch command (`g2-standard-16 + 1x NVIDIA L4`):
```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh v63bevkin-v1-r33-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_v1/v63bevkin_v1_gcp.py
```

## Runtime estimate
r31 took ~13.5 min/epoch on `g2-standard-16 + 1x L4`, dominated by the frozen v6.3 trunk forward pass and CPU data loading/augmentation. V63-BEV-KIN v1 runs the same frozen v6.3 trunk and loader with a smaller head (893k params / 99 BEV tokens vs 2.36M / 324 tokens), so expect **~12.5–13.5 min/epoch** -> **~75–81 min (~1.3 h) for 6 epochs** of training, plus ~5–10 min for prep restore + precheck + Gate 2 (and ~10–15 min more if Gate 3 lap runs).
