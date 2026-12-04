# GPU bot

Run the Mars smoke. Do not invent steer, throttle, or brake. Do not start a second run until `main` changes.

Repo https://github.com/sudeshgm/range branch `main`. Pin the SHA you clone and write it to `commit.txt`.

```bash
cd /kaggle/working
rm -rf range
git clone https://github.com/sudeshgm/range.git
cd range
git checkout main
git log -1 --format=%H > /kaggle/working/commit.txt
nvidia-smi > /kaggle/working/nvidia_smi.txt
start=$(date +%s)
python3 gpu_jobs/mars-three/infer.py --smoke 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} wall_s=$(( $(date +%s)-start )) paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp -r gpu_jobs/mars-three/out/. /kaggle/working/out/ || true
cp /kaggle/working/run_meta.txt /kaggle/working/nvidia_smi.txt /kaggle/working/out/ || true
cd /kaggle/working && tar czf range_mars_smoke.tgz out gpu_job.log run_meta.txt nvidia_smi.txt commit.txt
```

T4 A alone: `sgdrive`, SGDrive-2B. T4 B, one forward at a time: `djepa` (Drive-JEPA perception-free, ViT-L, 307M), then `ipad` (ResNet-34). FP16 only. A T4 has no BF16 and no FlashAttention. Do not pip-install torch.

If a checkpoint 404s, mark that rover blocked and continue. Do not substitute another model.

Commit the output back to this repo, message starting with `gpu-bot:`:

- `gpu_jobs/mars-three/out/run_meta.txt`
- `gpu_jobs/mars-three/out/manifest.json`
- `gpu_jobs/mars-three/STATUS.md` set to DONE or BLOCKED

Reply with the SHA, `rc`, and one line per rover from the manifest. If it fails, send the traceback and stop.
