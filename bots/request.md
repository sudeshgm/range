# GPU bot

Run the djepa rover closed-loop on Mars again (this replaces the 533b5d3 result; the logic changed to NAVSIM style:
hold the model's 4 s plan and track it). Current main SHA: 69a4ab061646f7c1a9791f3f26ec3d73fba3a854. Do not invent a command. Kaggle only. Do not use Modal. paid=0. Use the T4 GPU.

```bash
cd /kaggle/working
[ -d range ] || git clone https://github.com/sudeshgm/range.git
cd range && git checkout main && git pull
git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=djepa bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/download.log
MODE=mars STEPS=20 ROVER=djepa python3 gpu_jobs/mars-three/infer.py 2>&1 | tee /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
mkdir -p /kaggle/working/out
cp -r gpu_jobs/mars-three/out/. /kaggle/working/out/
```

The download fetches Drive-JEPA from the public HF dataset LinhanWang/Drive-JEPA (2 files, 8.8 GB:
drive_jepa_perception_free_agent_vitl.ckpt 3.7 GB, vitl_merge_3dataset_e50.pt 5.1 GB) into
gpu_jobs/mars-three/cache/weights/djepa/ with `hf download` (needs brotli>=1.2, the script installs it). HF_TOKEN is
used if set. If download.log does not end with `download_weights.sh: OK (ROVER=djepa)`, stop and send its last 30 lines.

MODE=mars renders the rover's front camera (cam_f0, 512x256, current + previous frame) from the repo's Hellas scene
(mars_scene.py, torch ray-march, no OpenGL needed). The model is called at t = 0, 4 and 8 s (rows 0, 8, 16) with ego
status from the simulated plant. Its full 4 s plan is held, and each 0.5 s row drives the viewer's plant to the plan
pose for that time. 20 rows = 10 s, 3 model calls. The weights must match 396/396 tensors or the run fails.

Commit, with a message starting gpu-bot:, only these: gpu_jobs/mars-three/out/manifest.json, out/trace.json,
out/mars_djepa.json, out/frames/djepa_step*.png (3 files: steps 00, 08, 16), out/run_meta.txt. Not cache/, not weights.

Reply with the SHA, rc, the `download_weights.sh:` last line, the djepa entry from manifest.json (state,
weights_matched, steps, model_calls, distance_m, final_v, tracking_error_m, seconds), and the 8 `[mars] djepa step`
lines of the first model call (steps 1-8) from gpu_job.log. If it fails, the traceback, then stop that round.
