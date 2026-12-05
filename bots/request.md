# GPU bot

Run the sgdrive rover. Do not invent a command. Kaggle only. Do not use Modal. paid=0. Use the T4 GPU.

```bash
cd /kaggle/working
[ -d range ] || git clone https://github.com/sudeshgm/range.git
cd range && git checkout main && git pull
git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=sgdrive bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/download.log
ROVER=sgdrive python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp gpu_jobs/mars-three/out/manifest.json /kaggle/working/run_meta.txt /kaggle/working/out/
```

Weights do not persist between Kaggle jobs, so the SGDrive files are fetched first (about 5.3 GB: stage1 VLM + stage3_rl.ckpt; ROVER=sgdrive skips Drive-JEPA and iPad). The repo is public; HF_TOKEN is used if set. Official code LogosIntelligenceLab/SGDrive, class InternVLChatModel_WM, FP32 on the GPU, SDPA with flash off.

Commit gpu_jobs/mars-three/out/manifest.json and out/trace.json with a message starting gpu-bot:. Reply with the SHA, rc, and that rover's line from manifest.json. If it fails, the traceback, then stop that round.
