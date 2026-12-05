# GPU bot

Run the ipad rover. Do not invent a command. Kaggle only. Do not use Modal. paid=0.

```bash
cd /kaggle/working
[ -d range ] || git clone https://github.com/sudeshgm/range.git
cd range && git checkout main && git pull
git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=ipad bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/download.log
ROVER=ipad python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp gpu_jobs/mars-three/out/manifest.json /kaggle/working/run_meta.txt /kaggle/working/out/
```

Weights do not persist between Kaggle jobs, so the iPad weight is fetched first (only navsim.ckpt; ROVER=ipad skips Drive-JEPA and SGDrive). Use the official PadModel from Kguo-cs/iPad. Image 1024x256. Inputs camera_feature and ego_status.

Commit gpu_jobs/mars-three/out/manifest.json with a message starting gpu-bot:. Reply with the SHA, rc, and that rover's line from manifest.json. If it fails, the traceback, then stop that round.
