# GPU bot

Run the ipad rover. Do not invent a command. Kaggle only. Do not use Modal. paid=0.

```bash
cd /kaggle/working/range
git pull
git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=ipad python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp gpu_jobs/mars-three/out/manifest.json /kaggle/working/run_meta.txt /kaggle/working/out/
```

Weights are listed in out/weights.json. Use the official PadModel from Kguo-cs/iPad. Image 1024x256. Inputs camera_feature and ego_status.

Commit gpu_jobs/mars-three/out/manifest.json with a message starting gpu-bot:. Reply with the SHA, rc, and that rover's line from manifest.json. If it fails, the traceback, then stop that round.
