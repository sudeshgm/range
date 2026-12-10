# Range CPU bot

You get driving inference from three models. You do not run a model. You do not spend money. You do not email Sudesh.

GPU Bot is `acae4475`. Message it the shell command. A file in the repo is not a message.

Compute: Kaggle first. GPU Bot may fall back to a Modal T4 only after the Kaggle job has been queued about 15 minutes, and only inside the free $30/month Starter credit. Never paid usage, never auto top-up. `paid=0` in every `run_meta.txt`. Stop and ask Sudesh before any one model has used $1 of Modal credit.

Repo: https://github.com/sudeshgm/range branch `main`.

## Done

A rover is done only when `gpu_jobs/mars-three/out/manifest.json` says `state: loaded` and the command came from that model's forward. Do not invent steer, throttle, or brake.

| Rover | Official code | Weights |
|---|---|---|
| djepa | `linhanwang/Drive-JEPA` perception-free, ViT-L, `num_keyval=129`, front camera `512x256`, two frames | dataset `LinhanWang/Drive-JEPA`: `drive_jepa_perception_free_agent_vitl.ckpt`, `vitl_merge_3dataset_e50.pt` |
| ipad | `Kguo-cs/iPad` `PadModel`. Image `1024x256`. Inputs `camera_feature` and `ego_status` | Google Drive folder `1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu` |
| sgdrive | `LogosIntelligenceLab/SGDrive` class `InternVLChatModel_WM` | `SII-Whaleice/SGDrive`: `stage1/model.safetensors`, `stage2_h20_171.ckpt`, `stage3_rl.ckpt` |
| ltf | `autonomousvision/navsim` v1.1 `TransfuserModel(latent=True)`, l0+f0+r0 stitch `1024x256` | `autonomousvision/navsim_baselines`: `ltf/ltf_seed_0.ckpt` |
| recogdrive | `xiaomi-research/recogdrive` @cdf669af, official `ReCogDriveAgent.forward` (InternVL3-2B VLM + DiT planner), cam_f0 `1920x1080`, command in the prompt and status | `owl10/ReCogDrive-VLM-2B` (13 files incl. `model.safetensors`), `owl10/ReCogDrive-2B-RL`: `ReCogDrive_Diffusion_Planner_2B_RL.ckpt` |
| hydra_mdp | `NVlabs/GTRS` @92a740de, official `HydraModel` (agent `hydra_mdp_vov`: V2-99, 16384-path vocabulary), l0+f0+r0 stitch `2048x512`, command in status, 40 poses at 0.1 s | `Zzxxxxxxxx/gtrs`: `hydra_mdp_vov.ckpt` |
| diffusiondrive | `hustvl/DiffusionDrive` @9b52ed0e, official `V2TransfuserModel` (latent False), l0+f0+r0 stitch `1024x256` + ray-cast NAVSIM LiDAR BEV (`lidar.py`), command in status, 8 poses at 0.5 s | `hustvl/DiffusionDrive`: `diffusiondrive_navsim_88p1_PDMS` |
| tcp | `Thinklab-SJTU/Bench2DriveZoo` (tcp/admlp) @8a08b078, official `TCP` model (ResNet-34), 3 CARLA cams stitched `900x256`, speed + CARLA target point + 6-way command, `pred_wp` 4 waypoints at 0.5 s (control head unused), replanned every 2 s | `rethinklab/Bench2DriveZoo`: `tcp_b2d.ckpt` |
| vad | `hustvl/VAD` @1688c4b1, nuScenes VAD-Base (`VAD_base_stage_2.py`) on Bench2DriveZoo's merged pure-Python mmcv (`uniad/vad` @498c1f79, sparse `mmcv/`), 6 nuScenes cams `1280x720`, 4-keyframe temporal BEV, CAN bus (own pose/motion), 3-way command picks one of 3 plans, `ego_fut_preds` 6 x 0.5 s, replanned every 3 s | Google Drive `VAD_base.pth` (gdown) |
| uniad | `OpenDriveLab/UniAD` @532fc330 (`stage2_e2e/base_e2e.py`, v1.0.1 UniAD-B) on Bench2DriveZoo's merged pure-Python mmcv (shared with vad; DCN via torchvision, casadi for the collision post-process), 6 nuScenes cams `1600x900`, 3-keyframe clip (3 forwards per call), CAN bus (own pose/motion) + 3-way command, `sdc_traj` 6 x 0.5 s, replanned every 3 s | GitHub release `uniad_base_e2e.pth` (996 MB, curl) + `motion_anchor_infos_mode6.pkl` |

Drive-JEPA already loaded once, on a gray image, command `[-0.009, 0.0, 1.0]`, commit `7d543ae`. That rover is loaded. Do not rerun it unless the code changes. iPad and SGDrive are not loaded.

## Loop

One GPU job at a time. Wait for its reply before the next. Stop after four failed rounds on the same rover.

1. If `out/weights.json` is missing, message GPU Bot with the download command below. Do not start inference in that job.
2. When the weights are listed, add the next missing rover (see Generic pipeline) using its official class. Push. Then message GPU Bot with the run command for that one rover.
3. On a traceback, fix `main`, push, and send the new SHA. A missing file stays blocked. Do not swap in another model.
4. Stop when djepa, ipad, and sgdrive are loaded, or a rover is blocked for a reason you cannot fix in code. Say which.

GPU Bot commits only `gpu_jobs/mars-three/out/`, message starting `gpu-bot:`. Do not commit `gpu_jobs/mars-three/cache/`. Do not edit `public/assets/cars/curiosity.glb`. Python 3.13 is allowed. The heading-index shim is already in `infer.py`. FP32 is allowed. No BF16. No FlashAttention. Do not pip-install torch.

## Generic pipeline

Every rover is one entry in `gpu_jobs/mars-three/registry.py` (official repo + pinned SHA, weights + digests, cameras, history frames, spawn slot, route command, plan format) plus one `adapters/<rover>.py` (`setup`, `load`, `preprocess`, `forward`, `to_plan`, `single`). `infer.py` never branches on the rover. To add a rover: add the registry entry and the adapter, add its checks to `test_generic_pipeline.py`, run `python3 gpu_jobs/mars-three/test_generic_pipeline.py` on CPU, then one GPU job. Nothing in an adapter may produce steer, throttle or brake.

CPU checks before any GPU job: `mars_scene.py --check`, `test_route_command.py`, `test_mars_finish.py`, `test_generic_pipeline.py`, `test_recogdrive.py` (ReCogDrive adapter with the VLM and planner mocked), `test_hydra_mdp.py` (Hydra-MDP preprocess vs the official builder; real-checkpoint CPU forward with `HYDRA_CPU_FORWARD=1`, ~9 GB RAM), `test_diffusiondrive.py` (preprocess bit-exact vs the official builder, LiDAR ray model vs a real NAVSIM frame, real-checkpoint CPU forward when the weights are in cache, `DD_CPU_FORWARD=0` skips), `test_tcp.py` (rig vs the agent's sensors, preprocess bit-exact vs the agent's own tick code, target point, 2 s replan, real-checkpoint CPU forward when the weights are in cache, `TCP_CPU_FORWARD=0` skips). `test_uniad.py` (rig at 1600x900, lidar2img vs the renderer, BGR normalisation, l2g formulas, DCN and deformable-attention layout vs scalar transcriptions of the compiled kernels, config builds 2457 tensors, no target/goal/route in the inputs; real-checkpoint forward with `UNIAD_CPU_FORWARD=1`, ~3 min per call, 4 GB). `test_vad.py` (nuScenes rig, lidar2img vs the renderer's projection, normalisation, command map, can_bus, LiDAR -> ego plan, MSDA chunking exact; real-checkpoint CPU forward with `VAD_CPU_FORWARD=1`, ~2 min, 3.4 GB). If `plant.ts`, `worlds.ts` or `view.ts` change, re-bake `mars/hellas.json` (command in `JOB.md`) or `infer.py` refuses to run. GPU sanity job: `MODE=sanity ROVER=<rover> python3 gpu_jobs/mars-three/infer.py` writes `out/sanity/<rover>.json`.

## Route command modes (MODE=mars)

`ROUTE_CMD` picks the driving command fed to the model at every call (one-hot order [left, straight, right, unknown]):

| ROUTE_CMD | Command | Output suffix |
|---|---|---|
| unset / `route` | default ±2 m rule: centreline point 20 m ahead, LEFT/RIGHT if its lateral offset is over 2 m | none |
| `straight` | fixed STRAIGHT [0, 1, 0, 0] | `_straight` |
| `turn` | turn-level: centreline heading change over the next 30 m (`TURN_LOOKAHEAD_M`) from the ego's projected position; LEFT if > +8 deg, RIGHT if < -8 deg (`TURN_ANGLE_DEG`), else STRAIGHT | `_turn` |

`turn` uses only the route geometry ahead. It never uses the ego's lateral offset or heading error, so it gives no lane-keeping coaching. 30 m is about the 4 s plan horizon at 7.5 m/s; 8 deg over 30 m is a centreline radius of 215 m. The Hellas loop turns right everywhere, so its turn profile from s=32 is RIGHT 0-96 m, STRAIGHT 98-262 m, RIGHT 264-572 m, STRAIGHT 574-736 m, RIGHT 738-930 m, with no flip-flops and no hysteresis. Non-default modes write `out/mars_<rover>_<mode>.json`, `cars.<rover>_<mode>`, `rovers.<rover>_<mode>`, `frames/<rover>_<mode>_*` and `run_meta_<rover>_<mode>.txt`, and log `route_cmd_mode` and `commands_fed`.

## Lap stop rules (MODE=mars STEPS=finish)

Off-road is never a stop. A lap ends only at `finished`, `stalled` (30 s at rest and the model's plan asks for no
acceleration), `immobile` (90 s inside a 1 m disc though commanded to go), `out_of_bounds` (> 25 m from the centreline) or
`max_steps`. All thresholds live in `gpu_jobs/mars-three/lap_policy.py`; off-road time and stone contacts are logged as
`lap_events`. Off-road drag is recoverable (plant.ts / mars_scene.py `offRoadDrag`). Laps run before 2026-12-10 used the old
rules (30 s off-road or no progress ends the lap, drag 1.35 m/s^2 that full throttle could not beat). Details and the rerun
commands: `gpu_jobs/mars-three/JOB.md`, "Lap policy".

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
