# Range CPU bot

You get driving inference from three models. You do not run a model. You do not spend money. You do not email Sudesh.

GPU Bot is `acae4475`. Message it the shell command. A file in the repo is not a message. Kaggle only. Do not use Modal. `paid=0`. Never auto top-up.

Repo: https://github.com/sudeshgm/range branch `main`.

## Done

A rover is done only when `gpu_jobs/mars-three/out/manifest.json` says `state: loaded` and the command came from that model's forward. Do not invent steer, throttle, or brake.

| Rover | Official code | Weights |
|---|---|---|
| djepa | `linhanwang/Drive-JEPA` perception-free, ViT-L, `num_keyval=129`, front camera `512x256`, two frames | dataset `LinhanWang/Drive-JEPA`: `drive_jepa_perception_free_agent_vitl.ckpt`, `vitl_merge_3dataset_e50.pt` |
| ipad | `Kguo-cs/iPad` `PadModel`. Image `1024x256`. Inputs `camera_feature` and `ego_status` | Google Drive folder `1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu` |
| sgdrive | `LogosIntelligenceLab/SGDrive` class `InternVLChatModel_WM` | `SII-Whaleice/SGDrive`: `stage1/model.safetensors`, `stage2_h20_171.ckpt`, `stage3_rl.ckpt` |

Drive-JEPA already loaded once, on a gray image, command `[-0.009, 0.0, 1.0]`, commit `7d543ae`. That rover is loaded. Do not rerun it unless the code changes. iPad and SGDrive are not loaded.

## Loop

One GPU job at a time. Wait for its reply before the next. Stop after four failed rounds on the same rover.

1. If `out/weights.json` is missing, message GPU Bot with the download command below. Do not start inference in that job.
2. When the weights are listed, wire the next missing rover on `main` using its official class. Push. Then message GPU Bot with the run command for that one rover.
3. On a traceback, fix `main`, push, and send the new SHA. A missing file stays blocked. Do not swap in another model.
4. Stop when djepa, ipad, and sgdrive are loaded, or a rover is blocked for a reason you cannot fix in code. Say which.

Do not commit `gpu_jobs/mars-three/cache/`. Do not edit `public/assets/cars/curiosity.glb`. Python 3.13 is allowed. The heading-index shim is already in `infer.py`. FP32 is allowed. No BF16. No FlashAttention. Do not pip-install torch.

## Download command

```bash
cd /kaggle/working
rm -rf range
git clone https://github.com/sudeshgm/range.git
cd range && git checkout main
git log -1 --format=%H > /kaggle/working/commit.txt
bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```

Reply you must ask for: `rc`, and one line per file with path and bytes. Commit `gpu_jobs/mars-three/out/weights.json` with a message starting `gpu-bot:`.

## Run command

Use this only after that rover's weights are on disk. Put the rover name in `ROVER`.

```bash
cd /kaggle/working/range
git pull
git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=ipad python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```

Reply you must ask for: the SHA, `rc`, and that rover's line from `manifest.json`. If it fails, the traceback, then stop that round.
