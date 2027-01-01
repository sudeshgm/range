# r35 CNX-BEV-KIN v1 (rover visual_cnxbevkin)

Spec: `/workspace/idea_creator/research/range_iter/r35_cnx_bev_kin_v1_20270101.md`.

End-to-end local ConvNeXt-Tiny (`timm/convnext_tiny.fb_in22k_ft_in1k`, MIT, safetensors sha256 `77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a`) stages 0-1 only (stride 8, 192 ch, 32x128 on the 256x1024 stitch, no resize) + exact `ELR.SAMPLE_GRID` metric lift + exact r33b `V63BevKin11Head(in_dim=192)` (SCR offset, r31 CNCB odd command bias, w = 1).

Params: encoder 1,235,040 + head 869,459 = 2,104,499.

Training: public OpenScene v1.1, r33b losses, encoder lr 1e-4, head lr 3e-4, train_zoom = input_zoom = 1.00, no teacher, no distillation, 6 epochs, save every epoch. Seed 35 (the spec does not name a seed). Held-only selection unchanged: kap4_gain >= 0.30, rec1s >= 0.35, lowest moving-held B1.

The encoder is trained, so `head_CNXBEVKINv1.pt` stores `encoder_state_dict` and the adapter loads stages 0-1 from that checkpoint. Do not commit weights.

End-to-end training needs the prepared camera images, not cached trunk tokens. `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar` contains `prep.pkl` plus `frames/` (7228 PNGs) and fits.

## GPU Bot run
Upload to `gs://<bucket>/jobs/<job_id>/input/`:
- `wrapper.py` = `gpu_jobs/mars-three/kaggle_b2_v6/kernel_cnxbevkin_v1/cnxbevkin_v1_gcp.py`
- `renders/*`, `head_renders/*` (same Mars render dirs as r33b)
- Do not upload `head_B2v6_3.pt`. The VM downloads the public ConvNeXt safetensors via Hugging Face and checks the sha256.
- Prep cache restored from `gs://gpubot-e3bd1c1e/jobs/elr-v1-r2-20261230/prep/elr_v1_prep.tar` (`GB_PREP_GCS` overrides).

```bash
export GB_COMMIT=<commit_sha>
GCP_PROFILE=l4 bash /workspace/gpubot/gcp-setup/runner/launch.sh cnxbevkin-v1-r35-20270101 gpu_jobs/mars-three/kaggle_b2_v6/kernel_cnxbevkin_v1/cnxbevkin_v1_gcp.py
```

Head env: `VISUAL_CNXBEVKIN_HEAD`. Trained checkpoint: `head_CNXBEVKINv1.pt`. Private dataset: `hiddenslave/cnxbevkinv1-head-private`.

Lap rule: Gate 3 runs only when the normal `launch_ok` is true. The spec does not define a gate-validation exception.

## Runtime
Spec estimate from r24 ELR-TW: about 7-10 min/epoch, about 45-60 min for 6 epochs on 1x L4, plus prep restore, precheck and Gate 2. The encoder is trained end to end, so a backward pass through ConvNeXt can make this slower than that estimate.

## Memory
Training uses FP32 micro-batch 4 x accumulation 16 (effective batch 64), without activation checkpointing.
The GCP wrapper pins these values. Each loss component is weighted relative to the original 16-row groups
(including the row counts of masked losses), and the cosine schedule still steps every 64 rows.
Held-out evaluation uses 4 samples per encoder batch and 16 per head batch.
