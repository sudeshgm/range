# GPU bot

Download the weights. Do not run a model. Do not invent a command. Kaggle only. Do not use Modal. paid=0.

```bash
cd /kaggle/working
rm -rf range
git clone https://github.com/sudeshgm/range.git
cd range
git checkout main
git log -1 --format=%H > /kaggle/working/commit.txt
bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp gpu_jobs/mars-three/out/weights.json /kaggle/working/run_meta.txt /kaggle/working/out/
```

The script downloads only these files:

- `LinhanWang/Drive-JEPA` dataset: `drive_jepa_perception_free_agent_vitl.ckpt`, `vitl_merge_3dataset_e50.pt`
- `SII-Whaleice/SGDrive`: `stage2_h20_171.ckpt`, `stage3_rl.ckpt`, `stage1/model.safetensors`, plus the tokenizer files
- iPad folder `1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu` from Google Drive

Do not download NAVSIM, metric caches, or `stage1/runs`. Do not commit `gpu_jobs/mars-three/cache/`.

Commit `gpu_jobs/mars-three/out/weights.json` with a message starting `gpu-bot:`. Reply with `rc` and one line per file: path and bytes. If a download fails, send that error and stop.
