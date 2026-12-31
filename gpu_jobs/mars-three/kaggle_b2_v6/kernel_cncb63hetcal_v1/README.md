# r30 CNCB63-HET-CAL v1: no-retrain evaluation package

Spec: Idea Creator `range_iter/r30_cncb63_het_nll_cal_20261231.md`. Source heads: r29b CNCB63-HET v1 (fix 3ae579d).
No training. FP32 only. Public OpenScene held data only for tau_cal and selection; nothing from Mars or sim.

## What changes
- `visual_cncb63hetcal_model.py`: `CNCB63HetCalEnsemble(CNCB63HetEnsemble)` with one frozen scalar `tau_cal`
  (default 1.0 = r29b exactly), `w = (s2_prior / (s2_prior + tau_cal * s2_ale + s2_epi)).detach()`.
  tau_cal is checkpoint metadata (like s2_prior), so state_dict keys are identical to r29b.
- New rover `visual_cncb63hetcal` (`adapters.visual_scr_cncb:VisualCncb63hetcalAdapter`), head env
  `VISUAL_CNCB63HETCAL_HEAD`, default `cache/weights/visual_cncb63hetcal/head.pt`. Accepts only
  format `visual_cncb63hetcal-v1` / arm `CNCB63HETCALv1` with frozen tau_cal and `tau_cal_set_from_mars_or_sim=false`.
  r29b `visual_cncb63het` files are unchanged.

## Step order (all in `cncb63hetcal_v1_gcp.py`, GCP L4 VM like the r29b rerun)
1. **calibrate** `calibrate_cncb63hetcal_v1.py`: for each saved r29b epoch ep01..ep08,
   `tau_cal = clamp(mean((kap_raw - kap_t)^2 / max(s2_ale, 1e-12)), 0.05, 5)` on all moving clean public held rows
   (split==1, cond==0, moving==1; 1,059 rows, same held split as r29b; frame ids checked against r29b held_preds.npz).
   kap_raw = mean(kap_vis) + mean(bias) of the ensemble; s2_ale = mean exp(lv). Per-member tau is logged as a
   diagnostic only. Writes `head_CNCB63HETCALv1_epNN.pt` (+ `_mK` copies) with tau_cal frozen, source split,
   `tau_cal_source = public_held_moving_clean_nll_mle`, `tau_cal_set_from_mars_or_sim = false`, and
   `calibration_cncb63hetcal_v1.json`, plus FP32 held-token cache `held_tokens_fp32.pt`.
2. **select** `select_cncb63hetcal_v1.py`: r29b `held_epoch_report` on each calibrated epoch (calibrated plans) and
   unchanged r29b `select_epoch` (eligible if held kap4 gain >= 0.30 and rec1s >= 0.35; lowest moving-held B1;
   fallback lowest B1). Writes `head_CNCB63HETCALv1.pt` (selected) and `results.json`.
3. **precheck** `cpu_precheck_cncb63hetcal_v1.py`: the 27 r29b checks (format/arm checked for the CAL names) plus
   `tau_cal_logged_with_source`, `tau_cal_frozen_in_checkpoint`, `tau_cal_set_from_mars_or_sim_false`.
   Mirror and vx-invariance must be exactly 0.0; `no_grad_through_w_into_lv` must PASS. Stops if not PASS.
4. **Gate 2** unchanged: probe_grid (ROVER=visual_cncb63hetcal), `kink_post_v611.py`, `gates_v611.py`,
   `launch_rule_cncb63_v1.py`.
5. **Gate 3** plain Mars lap (STEPS=finish) only if launch_ok; `lap_metrics_cncb63het_v1.py`.

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/`:
- `wrapper.py` = this folder's `cncb63hetcal_v1_gcp.py`
- `head_B2v6_3.pt`, `renders/*`, `head_renders/*` (same as the r29b rerun)
- `heads/*`: the 41 r29b heads, `heads_SHA256SUMS.txt`, `results.json`, `held_preds.npz`
  (local copies: `/var/tmp/cncb63het-r29b/extracted/train/` and `/var/tmp/cncb63het-r29b-rerun/input/heads/`)
- `prep/elr_v1_prep.tar`: the ELR prep cache r29b restored
  (`gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar`; local copy
  `/workspace/gpubot/elr-v1/gcp_r2/prep/elr_v1_prep.tar`), or set `GB_PREP_GCS` to that gs:// path.

Launch like the r29b rerun (g2-standard-16 + 1 L4), e.g.
`GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh <job_id> <path>/cncb63hetcal_v1_gcp.py`
with the VM startup running the wrapper with `GB_GCS_PREFIX=gs://<bucket>/jobs/<job_id>` (and optional `GB_COMMIT=<sha>`).

Outputs: calibrated heads under `cal_heads/` in the output zip (private, never pushed), calibration and selection
JSON, precheck, Gate 2 and Gate 3 outputs.

Manual step commands (from `gpu_jobs/mars-three`):
```
python3 kaggle_b2_v6/kernel_cncb63hetcal_v1/calibrate_cncb63hetcal_v1.py --heads-dir <r29b heads> --prep <prep dir|tar> --out-dir <cal dir>
python3 kaggle_b2_v6/kernel_cncb63hetcal_v1/select_cncb63hetcal_v1.py --cal-dir <cal dir> --prep <prep dir|tar>
CUDA_VISIBLE_DEVICES= python3 kaggle_b2_v6/kernel_cncb63hetcal_v1/cpu_precheck_cncb63hetcal_v1.py --head <cal dir>/head_CNCB63HETCALv1.pt --v63 <head_B2v6_3.pt> --results <cal dir>/results.json --renders <renders> --head-renders <head_renders> --epoch-heads <cal dir> --out precheck_cncb63hetcal_v1.json
```
