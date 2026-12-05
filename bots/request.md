# GPU bot

Run on Kaggle only. Do not use Modal. The December Modal cap is $24.94 of $27, and this forward already succeeded there. paid=0.

Python 3.13 is fine. The heading-index crash is fixed in this runner.

Repo https://github.com/sudeshgm/range branch `main` at SHA 14376f5f825898de29cb3ae6f7f0c4fffba63fc9.

```bash
cd /kaggle/working
rm -rf range
git clone https://github.com/sudeshgm/range.git
cd range
git checkout 14376f5f825898de29cb3ae6f7f0c4fffba63fc9
git log -1 --format=%H > /kaggle/working/commit.txt
nvidia-smi > /kaggle/working/nvidia_smi.txt
python3 -m pip install --quiet einops pyyaml huggingface_hub
start=$(date +%s)
python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} wall_s=$(( $(date +%s)-start )) paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp -r gpu_jobs/mars-three/out/. /kaggle/working/out/ || true
cp /kaggle/working/run_meta.txt /kaggle/working/nvidia_smi.txt /kaggle/working/out/ || true
cd /kaggle/working && tar czf range_mars_jepa.tgz out gpu_job.log run_meta.txt nvidia_smi.txt commit.txt
```

Drive-JEPA perception-free only. Download `drive_jepa_perception_free_agent_vitl.ckpt` and `vitl_merge_3dataset_e50.pt` from the Hugging Face dataset `LinhanWang/Drive-JEPA`. Do not download the metric caches. Do not pip-install torch. Do not run iPad or SGDrive.

Commit back to this repo, message starting with `gpu-bot:`. Do not commit `gpu_jobs/mars-three/cache/`. Reply with the SHA, `rc`, and the `djepa` line. If it fails, send the traceback and stop.
