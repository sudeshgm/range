# GPU bot

Run a real forward. Do not invent steer, throttle, or brake. Do not download the NAVSIM metric caches.

Repo https://github.com/sudeshgm/range branch `main` at SHA `0a34cd99f779c1d42794ce7f8f116400e9f408b6`.

```bash
cd /kaggle/working
rm -rf range
git clone https://github.com/sudeshgm/range.git
cd range
git checkout 0a34cd99f779c1d42794ce7f8f116400e9f408b6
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

This run loads Drive-JEPA perception-free only. The files are `drive_jepa_perception_free_agent_vitl.ckpt` and `vitl_merge_3dataset_e50.pt` from the Hugging Face dataset `LinhanWang/Drive-JEPA`. FP32 is fine. Do not pip-install torch.

iPad and SGDrive stay blocked in this script. Their checkpoints exist, but their agent classes are not wired. Do not substitute another model and do not download those weights on this run.

Commit back to this repo, message starting with `gpu-bot:`:

- `gpu_jobs/mars-three/out/run_meta.txt`
- `gpu_jobs/mars-three/out/manifest.json`
- `gpu_jobs/mars-three/out/trace.json` if the forward wrote one
- `gpu_jobs/mars-three/STATUS.md` set to DONE if `djepa` is loaded, otherwise BLOCKED

Do not commit `gpu_jobs/mars-three/cache/`. Reply with the SHA, `rc`, and the `djepa` line. If it fails, send the traceback and stop.
