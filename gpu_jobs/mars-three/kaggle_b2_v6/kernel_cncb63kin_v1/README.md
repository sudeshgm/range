# r31 CNCB63-KIN v1: Command-Neutral Time-Step Kinematic Head on Frozen v6.3 Trunk

Spec: Idea Creator `range_iter/r31_cncb63_kin_20261231.md` (with 31 Dec 2026 19:05 IST amendment: `train_zoom = input_zoom = 1.00`, hard-coded).
FP32 only. Public OpenScene labels only (`elr_v1_prep.tar`); no distillation, no warm start from v6.7/v6.3 head, no shrinkage (`w = 1`), nothing from Mars or sim in training or selection.

## What is included
- `visual_cncb63kin_model.py`: `CNCB63KinHead` (2,359,498 params = 2,359,042 command-neutral 8-query visual kinematic decoder fed `neutral_status(u)` with `cmd=[0,1,0]` + 456-param image-independent odd `cmd_bias(cmd, vx)`, zero on STRAIGHT and exact odd LEFT<->RIGHT), integrated with `B2.unicycle_integrate`, no shrinkage (`w = 1`).
- New rover `visual_cncb63kin` (`adapters.visual_scr_cncb:VisualCncb63kinAdapter`), head env `VISUAL_CNCB63KIN_HEAD`, default `cache/weights/visual_cncb63kin/head.pt`.
- `train_cncb63kin_v1.py` + `build_kernel_cncb63kin_v1.py` -> `train_cncb63kin_v1_kernel.py`:
  - Frozen B2 v6.3 trunk (`head_B2v6_3.pt`, sha256 `f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b`, 174 tensors bit-identical).
  - Public `elr_v1_prep.tar`, 0 pure-dlat rows, `mask_accel=True`, `train_zoom=input_zoom=1.00`, v6.3 vx jitter (`0.05/0.35/0.60`), B2 v5 appearance aug.
  - Losses: `L_imit 1.0`, `L_pair 1.0` (dyaw), `L_aux 0.5`, clean-only `L_curv 0.5`, `L_consist 1.0` (y8 margin 0.25 m), `L_smooth 0.05` (on `dpsi`), `W_HINGE 0.0`.
  - `AdamW(lr=3e-4, wd=0.01)`, cosine over 8 epochs, `seed=31`, `MICRO=16 x ACCUM=4`, `grad_clip=1.0`, save every epoch `ep01..ep08`, store `str(torch.__version__)`.
  - Held-only selection unchanged: eligible if `kap4_gain >= 0.30` and `rec1s >= 0.35`, lowest moving-held B1 (fallback lowest B1).
- `cpu_precheck_cncb63kin_v1.py`: r29b-style integrity checks + all r31 Gate 0 checks (no HET checks).
- `cncb63kin_v1_gcp.py`: full GCP L4 wrapper (Gate 1 train -> Gate 1 CPU precheck -> Gate 2 unchanged `probe_grid`, `kink_post_v611.py`, `gates_v611.py`, `launch_rule_cncb63_v1.py` + `kappa(v=2,4,6)` diagnostic -> Gate 3 plain Mars lap only if `launch_ok`).

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/` (same upload set as r29b):
- `wrapper.py` = `gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63kin_v1/cncb63kin_v1_gcp.py`
- `head_B2v6_3.pt` (sha256 `f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b`)
- `renders/*` (audit_v71/mars renders)
- `head_renders/*` (audit_v66lap/renders)
- Prep cache: restored directly from `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar` (override with `GB_PREP_GCS` if needed).

**Pinning reminder**: Always `export GB_COMMIT=<commit_sha>` in the VM startup environment before running `cncb63kin_v1_gcp.py` so the wrapper checks out the exact pinned `generic-adapters` commit.

Launch command (g2-standard-16 + 1x NVIDIA L4, ~35-45 min):
```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh cncb63kin-v1-r31-20261231 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cncb63kin_v1/cncb63kin_v1_gcp.py
```

Outputs: trained heads under `train/` in the output zip (private, never pushed), precheck JSON, Gate 2 probe/gates/launch JSON + `kappa_by_speed_cncb63kin_v1.json`, and Gate 3 lap outputs if `launch_ok == True`.
