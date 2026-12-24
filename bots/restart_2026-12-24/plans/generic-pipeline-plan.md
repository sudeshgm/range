# Range: one generic driving-model pipeline + 10 more models (PLAN ONLY)

Written 2026-12-07 (Europe/Berlin) by Grok Bot (executor). Nothing was run on a GPU, nothing was pushed, GPU Bot was not messaged.
Read against `origin/main` at `ca44752` (Python code identical to local `main` 69a4ab0; local main is behind by doc/out commits only).

Legend: **[V]** verified today (URL answered / file listed / code read). **[U]** unverified, must be checked when wiring. No VRAM figure below is measured; weight sizes are file sizes from the hosting API.

---

## 0. TL;DR

* Build `gpu_jobs/mars-three/adapters/` with one `Adapter` contract (`setup / load / preprocess / forward / to_plan`) and a `registry.py` that replaces the six places a rover is hard-coded today.
* Migrate djepa, ipad, sgdrive first and prove the refactor is a no-op with an **offline CPU replay** of their logged same-start laps (35a4c30, 551e263, 1ae4b90) before any GPU run.
* Add a sanity suite (blank camera, mirror, command flip, straight road, speed sweep, determinism, rig projection, provenance replay) that every model must pass before it gets a lap.
* 10 new models, ranked by ease: LTF, ReCogDrive-2B-RL, Hydra-MDP, DiffusionDrive, WoTE, TCP, GoalFlow, SimLingo, VAD, UniAD. 6 NAVSIM, 2 CARLA/Bench2Drive, 2 nuScenes; regression, diffusion, flow, scoring, world-model, VLM, direct-control.

---

## 1. What the repo does today (audit)

Files: `gpu_jobs/mars-three/infer.py` (1365 lines), `mars_scene.py` (1163), `navsim_path.py` (253), `download_weights.sh` (93), tests `test_mars_finish.py`, `test_route_command.py`, `test_djepa_import.py`.

### Shared (already generic, keep)
* `run_mars()` closed loop: call model every `PLAN_HOLD` rows, hold the world-anchored plan, `plant_action()` inverts the viewer plant per 0.5 s row, `step_car` at 1/60 s, finish / stuck / off-road stops, logs `calls`, `steps`, `trace.json`, manifest.
* `EgoTrack` (velocity, acceleration, 4 history poses in ego frame), `mars_route_command()` (NAVSIM 20 m / ±2 m rule), `ego_to_world`/`world_to_ego`, `pose_at()` interpolation.
* `mars_scene.Renderer` (torch ray-march), `Cam` pinhole + `navsim_cam()` (f=1545 px at 1920x1080, cx 960, cy 560, crop then resize), SAME_START.
* Strict weight matching (manifest `weights_matched` n/n, fail under 100%).

### Bespoke / duplicated (what the refactor removes)
| Concern | Where it is hard-coded today |
|---|---|
| Rover list | `DEFAULT_ROVERS`, `runners` in `main()`, `MarsRover.__init__` if/elif, `MarsRover.forward` if/elif, `HISTORY_FRAMES`, `mars_scene.rover_cams()`, `SPAWN_BACK`, `download_weights.sh` `case` list and `known` digests |
| Repo pin | three different `ensure_*_repo` (djepa: shallow clone + prefix check; ipad: fetch exact SHA; sgdrive: own) |
| Weights | djepa fetched in `infer.py` *and* in the shell script; ipad gdown only in shell; sgdrive HF in shell |
| Deps | `ensure_ipad_deps` (pure-python mmcv 1.7.2, torch pinned through a pip constraints file, compiled ops stubbed to raise), `ensure_sg_deps` (`SG_PIP` transformers 4.37.2 etc.) |
| Import shims | `stub_nuplan`, `stub_nuplan_for_pad`, `stub_navsim_for_sg`, enum patch |
| Checkpoint matching | three different strip-prefix/strict schemes |
| Device | djepa cuda-if-available, ipad forced CPU (no compiled deformable attn), sgdrive cuda |
| Output contract | `(B, 8, 3)` at 0.5 s asserted in `run_mars`, assumed by `pose_at` (`NAVSIM_DT`), `PLAN_HOLD` limited to 1..8 |
| Route signal | NAVSIM 4-way one-hot only |
| Camera geometry | iPad: `ipad_rig()` (yaw 180/0/55/-55, translation 0) separately from `rover_cams('ipad')` (forward 0, up 1.45). djepa/sgdrive cams at forward 1.05. NAVSIM extrinsics were never taken from a real log **[U]** |
| SGDrive frames | rendered 960x540, written as PNG, upsampled bicubic to 1920x1080, re-read via InternVL `load_image` |
| MODE=single | `command()` turns the first pose into steer/throttle with hand gains (0.4 rad, /6). This is a hand mapping, not the inverter; retire it (single mode should log the plan only) |

Findings worth checking during migration (not proven bugs): iPad camera/lidar2img geometry (translation 0, no NAVSIM extrinsics); SGDrive lap divergence after call 2 with torch 2.11 vs 2.5.1 (version pin needed); upsampling path for SGDrive.

---

## 2. Candidate research (checked 2026-12-07)

### 2.1 Chosen 10, ranked by ease

| # | Model | Train set / family | Checkpoint (where) | Gated | License (code / weights) | Sensors the official model reads | Output | Route input | Size / T4 FP32 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **LTF** (Latent TransFuser) | NAVSIM; regression | HF `autonomousvision/navsim_baselines` `ltf/ltf_seed_0.ckpt` 673 MB [V] | no [V] | Apache-2.0 / Apache-2.0 [V] | camera only: l0+f0+r0 stitched, 1024x256 (TransFuser config `latent=True`) [V config]; LiDAR replaced by positional encoding | 8 x (x,y,h) @0.5 s [U exact head] | NAVSIM 4-way + vel + acc | ResNet-34; expected fits [U] |
| 2 | **ReCogDrive-2B-RL** | NAVSIM; VLM + diffusion DiT, RL | HF `owl10/ReCogDrive-2B-RL` `ReCogDrive_Diffusion_Planner_2B_RL.ckpt` 550 MB + `owl10/ReCogDrive-VLM-2B` `model.safetensors` 4.18 GB [V] | no [V] | Apache-2.0 / Apache-2.0 [V] | cam_f0 (InternVL `load_image`, max_num 12), 4 history poses, command in prompt [V code] | 8 poses via diffusion planner [U] | NAVSIM one-hot + text "turn left/go straight/turn right" [V] | 2B+35M (README); VLM bf16 4.18 GB → about 8.4 GB FP32 weights; SGDrive's same-class 2B ran FP32 on T4, so expected fits [U] |
| 3 | **Hydra-MDP** (GTRS repo, `hydra_mdp_vov.ckpt`) | NAVSIM; scoring over trajectory vocabulary | HF `Zzxxxxxxxx/gtrs` `hydra_mdp_vov.ckpt` 953 MB, linked from NVlabs/GTRS README [V] | no [V] | Apache-2.0 / none stated on HF [V] | camera only: front l0/f0/r0 stitched + back l2/b0/r2 stitched, config 2048x512, V2-99 backbone [V features code] | vocabulary pick (4096/8192 anchors) [U which file] | NAVSIM 4-way + vel + acc [V] | ckpt 953 MB; VRAM [U] |
| 4 | **DiffusionDrive** | NAVSIM; truncated diffusion | HF `hustvl/DiffusionDrive` `diffusiondrive_navsim_88p1_PDMS` 729.5 MB [V] | no [V] | MIT code [V]; HF tag apache-2.0 but model card says "Non-commercial license" [V, conflicting] | camera l0/f0/r0 1024x256 **+ LiDAR BEV 256x256** (`latent=False`, `lidar_feature` used) [V] | 8 poses @0.5 s [U] | NAVSIM 4-way | 60M (README) [V]; expected fits |
| 5 | **WoTE** | NAVSIM; BEV world model + online trajectory evaluation | Google Drive folder `1dIHK8nXkzhIhGCRQOpKibaizwH-7fHqs` (a `...19950.ckpt` + `resnet34.pth`) [V listing] | no | Apache-2.0 / not stated | camera 1024x256 **+ LiDAR** (`lidar_feature` in features/model) [V] | 8 poses (selected) [U] | NAVSIM 4-way | ResNet-34; [U] |
| 6 | **TCP** (Bench2Drive) | CARLA / Bench2Drive; waypoints **and** direct controls | HF `rethinklab/Bench2DriveZoo` `tcp_b2d.ckpt` 319.5 MB [V] | no [V] | GitHub NOASSERTION, HF apache-2.0 [V] | 3 cams 1600x900 fov 70 (yaw 0/±55), cropped + stitched, resized to 900x256; speed/12; target point; 6-way CARLA command [V `tcp_b2d_agent.py`] | `pred_wp` waypoints + control branch (steer, throttle, brake), agent blends them [V] | CARLA RoadOption + target point | ResNet-34 class; expected fits |
| 7 | **GoalFlow** | NAVSIM; goal-point vocabulary + flow matching | Google Drive folder `1iWsPwpqM4WaUVVRZU3xIMPdOaJVB2Kub`: `goalflow_navi_epoch_99-step_132500.ckpt`, `goalflow_traj_epoch_54-step_18260.ckpt`, V2-99 depth weights, `cluster_points_8192_.npy` [V listing] | no | Apache-2.0 / not stated | camera 1024x256 **+ LiDAR** [V refs in features/models] | 8 poses [U] | NAVSIM 4-way | two-stage; [U] |
| 8 | **SimLingo** | CARLA (Bench2Drive/CARLA LB); VLM | HF `RenzKa/simlingo` `simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt` 2.57 GB [V] | no [V] | Apache-2.0 / Apache-2.0 [V] | camera(s) from config (`camera_width_{n}` etc.), route / target points, optional language [V agent]; agent sets `torch.set_default_dtype(torch.bfloat16)` [V] | path + speed waypoints → agent PIDs [U exact] | CARLA route + target point | backbone size [U]; expected fits |
| 9 | **VAD-base** | nuScenes; vectorized BEV planner | Google Drive file `1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS` "VAD_base.pth" (also VAD_tiny) [V title] | no | Apache-2.0 / not stated | 6 cams nuScenes, CAN bus, BEV temporal queue | per-command 6 x (dx,dy) offsets @0.5 s in **LiDAR frame, x = right** → cumsum [U head; command rule V] | `ego_fut_cmd` one-hot **[right, left, straight]**, ±2 m on final x [V converter] | mmdet3d + mmcv-full; [U] |
| 10 | **UniAD-base** | nuScenes; full modular (track, map, motion, occ, plan) | GitHub release `OpenDriveLab/UniAD v1.0.1 uniad_base_e2e.pth` 996 MB [V: HTTP 200, full bytes]; also HF `OpenDriveLab/UniAD2.0_R101_nuScenes` [V] | no [V] | Apache-2.0 [V] | 6 cams nuScenes, CAN bus, temporal tracking state | 6 waypoints @0.5 s [U], occupancy-based collision optimisation [U] | 3-way command (nuScenes) [U order] | heaviest stack; [U] |

Variety: training data NAVSIM x6, CARLA x2, nuScenes x2. Method: regression (LTF), VLM+diffusion (ReCogDrive), vocabulary scoring (Hydra-MDP), truncated diffusion (DiffusionDrive), world-model evaluation (WoTE), direct control (TCP), flow matching (GoalFlow), VLM CARLA (SimLingo), vectorized BEV (VAD), modular BEV (UniAD). Cameras: 1 (ReCogDrive), 3 stitched (LTF, DiffusionDrive, WoTE, GoalFlow, TCP), 6 (Hydra-MDP front+back, VAD, UniAD). LiDAR: 3 need it (DiffusionDrive, WoTE, GoalFlow).

### 2.2 Reserves (public, usable later)
| Model | Checkpoint [V] | Why reserve |
|---|---|---|
| TransFuser (NAVSIM) | `autonomousvision/navsim_baselines transfuser/transfuser_seed_0.ckpt` 672 MB | Same code as LTF but with LiDAR: the cleanest test of the LiDAR synthesiser. Run right after #4 if LiDAR is in doubt |
| DiffusionDriveV2 | `hustvl/DiffusionDriveV2 diffusiondrivev2_rl.ckpt` 235 MB, MIT | Same adapter as DiffusionDrive (cam + LiDAR); nearly free second model |
| SparseDriveV2 (NAVSIM) | `wenchaosun/SparseDriveV2 sparsedrive_navsimv1_92p2.ckpt` 536 MB; code Apache-2.0 | Camera only (l0/f0/r0) but needs compiled CUDA op `deformable_aggregation_ext` (no Python fallback seen) |
| DriveSuprim | `alkaid-2000/DriveSuprim model_ckpt/drivesuprim_r34.ckpt` 594 MB, Apache-2.0 | Close to Hydra/GTRS; DCNv3 ops for the non-R34 variants |
| GTRS-Dense | `Zzxxxxxxxx/gtrs gtrs_dense_vov.ckpt` 945 MB | Same adapter as Hydra-MDP |
| LAW (nuScenes) | Google Drive folder with `LAW.pth` [V listing] | Camera-only latent world model; VAD codebase, so do after VAD |
| GenAD (nuScenes) | Google Drive folder with `checkpoints.pth` [V listing]; third-party B2D weights in `YSHRobotics/Bench2Drive-Checkpoints` (not official) | VAD codebase |
| UniAD / VAD on Bench2Drive | `rethinklab/Bench2DriveZoo(-V0.0.4)` `uniad_base_b2d(_v0.0.4).pth`, `vad_b2d_base.pth` / `vad_base_b2d_v0.0.4.pt`, apache-2.0 | CARLA versions of #9/#10; Bench2DriveZoo docs say Python 3.8 strictly [U on Kaggle] |
| SparseDrive v1 (nuScenes) | GitHub release `swc-17/SparseDrive v1.0 sparsedrive_stage2.pth` [V HTTP 200] | compiled ops |

### 2.3 Rejected
| Candidate | Reason |
|---|---|
| PARA-Drive | Project page/repo still "Code (Coming Soon!)"; no code, no weights [V] |
| DRAMA | Code public (Apache-2.0) but README has no checkpoint link [V]; needs mamba-ssm CUDA wheels |
| Think2Drive | No public release; it is a privileged-input RL teacher (BEV ground truth), not a camera planner |
| InterFuser | Weights only at `http://43.163.208.95/s/jRfM`, which answered HTTP 502 today [V]; also needs LiDAR; CARLA 0.9.10 |
| AutoVLA | Public (`Zewei-Zhou/AutoVLA AutoVLA_PDMS_89.ckpt` 16.29 GB [V]) but that is about 4B params in FP32 already; with activations it cannot fit a 16 GB T4 in FP32, and FP16/BF16 are against the rules. CPU-only on Kaggle is possible in principle but autoregressive and slow [U]. Reconsider only if the user relaxes FP32 |
| TCP original (OpenDriveLab/TCP) | Only an expired Google Drive ablation checkpoint; use the Bench2Drive TCP instead |
| Hydra-MDP `stepankonev/Hydra-MDP` | Third-party re-implementation; its HF repo answered "Invalid username or password" (missing/private) [V]. Use the NVlabs-linked checkpoint |
| UniAD/VAD "VADv2" | No official VADv2 weights found; the B2D "vad_b2d_base" is VAD, not VADv2 |

Licence note: NAVSIM/OpenScene (nuPlan) and nuScenes-trained weights carry the datasets' non-commercial terms on top of the code licence. Fine for personal research; do not ship them in anything commercial (relevant because of the Bosch affiliation).

---

## 3. The generic pipeline

### 3.1 Layout
```
gpu_jobs/mars-three/
  infer.py              # loop + CLI only (MODE, STEPS, SAME_START, ...); ROVER=<registry name>
  registry.py           # ModelSpec per rover (data, no code)
  adapters/base.py      # Adapter protocol, Obs, RawOut, Plan, provenance
  adapters/djepa.py ipad.py sgdrive.py ltf.py recogdrive.py ...
  sensors/rigs.py       # CamSpec presets: navsim8, nusc6, carla_b2d3, carla_b2d6
  sensors/lidar.py      # ray-cast LiDAR from the same Mars scene
  route.py              # canonical route -> navsim4 / nusc3 / carla6 / target point / text
  plan.py               # frame converters, resampling, heading derivation
  sanity.py             # the sanity suite (MODE=sanity)
  download_weights.sh   # reads registry (ROVER=name|all), sha256 known digests from registry
```

### 3.2 ModelSpec (registry, data only)
```python
ModelSpec(
  name="ltf", family="navsim", repo="https://github.com/autonomousvision/navsim.git", sha="<pin>",
  weights=[W(src="hf", repo="autonomousvision/navsim_baselines", file="ltf/ltf_seed_0.ckpt", sha256="<from first download>")],
  deps=Deps(pip=[...], constraints="torch==<kaggle torch>"),       # torch never installed
  device="cuda", dtype="fp32", attn="sdpa",                         # flash always off
  cameras=rig("navsim8", use=["cam_l0","cam_f0","cam_r0"], history=1),
  lidar=None,                                                       # or LidarSpec(...)
  route="navsim4",                                                  # navsim4 | nusc3 | carla6 | text
  ego_inputs=["velocity","acceleration","command"],
  plan=PlanSpec(frame="navsim_ego", n=8, dt=0.5, fields="xyh"),      # fields xy|xyh|xy+speed
  output="poses",                                                   # poses | controls | both
  seed=0, license="Apache-2.0", weights_license="Apache-2.0",
)
```

### 3.3 Adapter contract
```python
class Adapter:
    spec: ModelSpec
    def setup(self, cache) -> dict          # clone at SHA (fail if HEAD != sha), deps under constraints (fail if torch changed), verify weight sha256
    def load(self, device) -> dict          # official class; strict tensor match n/n or raise
    def preprocess(self, obs: Obs) -> dict  # official feature-builder code path on rendered frames; returns model inputs
    def forward(self, inputs) -> RawOut     # the ONLY place the model runs; torch.no_grad; seeded
    def to_plan(self, raw: RawOut, obs: Obs) -> Plan   # pure function of raw (+ obs for frame only)
```
* `Obs`: per history frame per camera RGB uint8 at the rig's source size, optional LiDAR points, `ego` (velocity, acceleration, yaw rate, history poses in ego frame), `route` (canonical: centreline polyline in ego frame + derived signals), sim time.
* `Plan`: `times` (s, strictly increasing, t=0 excluded), `poses` (x forward m, y left m, heading rad CCW+) in the ego frame **at the call**, `heading_source` (`model` | `derived_tangent`), optional `controls` with their unit mapping, `raw_digest`.
* Harness (not adapter) owns rendering, ego status, route, the loop, the inverter, logging.

### 3.4 Provenance (proof the forward made the command)
Per call log: adapter git SHA, model repo SHA, weight file sha256, `weights_matched`, torch/cuda/dtype/device, seed, sha256 of every input tensor, sha256 + full values of the raw output, `to_plan` result, wall time, peak VRAM. `MODE=replay` recomputes every plan from the logged raw output and every trace row from the plans; it must reproduce `trace.json` bit-for-bit on CPU. A forward-hook counter must equal `model_calls`. No row may exist without a call whose raw digest it points to.

### 3.5 Camera rigs
* `CamSpec`: name, source W x H, intrinsics (fx, fy, cx, cy) or fov, extrinsics in ego frame (x, y, z, yaw, pitch, roll), crop, resize, colour order. The renderer renders at source size (or a documented reduced size with exact intrinsics scaling), then the adapter applies the **official** crop/resize/normalise code.
* Presets: `navsim8` (1920x1080, f 1545, cx 960, cy 560 as today; real extrinsics to be read from a NAVSIM/OpenScene log sample [U]), `nusc6` (1600x900, intrinsics/extrinsics from a nuScenes `calibrated_sensor` sample [U]), `carla_b2d3`/`carla_b2d6` (1600x900 fov 70, x 0.80 / 0.27, y 0 / ±0.55, z 1.60, yaw 0/±55 [V from TCP agent]).
* Models that take projection matrices (iPad, VAD, UniAD, SparseDrive) get them from the same `CamSpec`, never a second hand-written rig (today's iPad duplication).
* Camera height vs the training vehicle is part of the spec; the rover's camera mount is set per rig, not per rover.

### 3.6 LiDAR (DiffusionDrive, WoTE, GoalFlow, TransFuser)
Honest synthesis = ray-cast the same Mars terrain and solids from a mount on the ego (NAVSIM uses a merged roof LiDAR [U pattern]); the official `_get_lidar_feature` turns points into the BEV histogram. Manifest records `lidar: synthesized-raycast`. Never zero it for a result; a zero-LiDAR run is only a sanity ablation. Known risk: TransFuser-style features split at a fixed height in the sensor frame, so slopes may read as obstacles; that is a real effect to report, not to tune away. Run TransFuser (same code as LTF) to isolate LiDAR effects.

### 3.7 Frames, units, heading
Canonical = NAVSIM ego (x forward, y left, heading CCW+, m, s). Converters in `plan.py`, each unit-tested:
* NAVSIM: identity.
* nuScenes LiDAR frame (VAD/UniAD): x right, y forward → (x, y) = (y_n, −x_n); VAD outputs per-step offsets → cumulative sum [V converter code].
* CARLA: per adapter; TCP target point is in a rotated local frame (`R.dot`) [V]; exact waypoint axes [U].
* Heading: use the model's if it outputs one; otherwise tangent of the resampled path, marked `derived_tangent`.
* Plant frame: forward (−sin yaw, −cos yaw), left (−cos yaw, sin yaw) as `_basis()` today.

### 3.8 Horizons and resampling
* Resample to the 0.5 s grid by linear interpolation in x, y and unwrapped heading; never extrapolate past the model's last pose.
* Replan interval = min(4 s, model horizon). So 4 s for NAVSIM models, 3 s for VAD/UniAD [U], 2 s for TCP if its 4 waypoints are 0.5 s apart [U].
* For a fair cross-model table, also report every model at a 2 s replan (the shortest horizon) once all are wired.

### 3.9 Route / command mapping (harness computes, adapter selects)
* `navsim4`: today's rule (centreline point 20 m ahead, ±2 m) → [left, straight, right, unknown].
* `nusc3`: VAD's own rule (final future lateral offset ±2 m) evaluated on the route centreline over the model's horizon at current speed → [right, left, straight]. [V rule, U mapping on our track]
* `carla6`: RoadOption; Hellas has no junctions, so LANEFOLLOW is the honest command, with the target point (route point ahead, distances from the agent's route planner) carrying the curve. [U thresholds]
* `text`: the model's own prompt strings ("turn left", "go straight", "turn right").
* Command-flip tests use the same mappers, so a wrong order shows up as a reversed lateral response.

### 3.10 Models that output controls (TCP)
* Primary result: TCP's `pred_wp` → `to_plan` → our inverter, like every other model.
* Secondary run `CONTROL=model`: apply the control branch's (steer, throttle, brake) from the same forward, with only a documented unit mapping (CARLA steer +right → plant +left, so a sign flip; throttle/brake 0..1 kept). The plant is not CARLA's vehicle, so the manifest says `control_source: model_controls_unit_mapped` and the result is reported separately. No gains, no blending we invent (TCP's own blend uses its PID; we do not run that PID).

### 3.11 Sanity suite (`MODE=sanity`, before any lap)
| Test | What it catches | Pass rule |
|---|---|---|
| Weights strict + sha256 | wrong / truncated file (gdown quota page) | n/n, digest matches |
| Frame-converter unit tests (CPU, no model) | axis / sign / offset-vs-absolute errors | synthetic straight and left arc round-trip within 1e-6 |
| Determinism | hidden randomness, unseeded diffusion, version drift | same input twice → identical raw; record across-seed spread for diffusion models |
| Blank camera (gray, black) | cameras not wired, image ignored | plan must change vs the real frame; report |Δ endpoint| |
| Mirrored scene (flip images, swap left/right cams, mirror command and ego lateral) | camera order, left/right swaps | endpoint y roughly mirrors; asymmetry reported |
| Command flip (L/S/R on the same frames) | wrong command order or index | y_L > y_S > y_R expected for command-following; reported, not forced |
| Straight-road start | heading / yaw offset bugs | forward plan, small |y|, heading ≈ 0 |
| Speed sweep (0, 3, 8 m/s ego) | ego-status order/units | plan length grows with speed |
| Ego-field swap (velocity ↔ acceleration) | wrong status indexing | sensitivity logged |
| Rig projection (marker at known ego point) | intrinsics/extrinsics and lidar2img errors | marker projects onto its pixel (±2 px) |
| Torch/deps pin | silent version drift (the SGDrive 2.11 vs 2.5.1 case) | versions equal the registry pin, else run is labelled |
| Provenance replay | invented or edited rows | `MODE=replay` reproduces trace bit-for-bit |

### 3.12 Same-start protocol and metrics
* Every new lap: `SAME_START=1` (centreline s=32, 16 m back, yaw 2.7928, call-0 RIGHT, need 946.364), NASA look, `STEPS=finish`, default MAX_STEPS/stuck/off-road, one lap per model, torch version recorded.
* Metrics: `progress_m` (primary), finished / `lap_time_s`, `stop_reason`, chord `distance_m`, off-road seconds, tracking error mean/max, saturated-row fraction, command-following rate (non-straight calls whose plan endpoint lateral sign matches), closest edge distance, forward seconds per call, peak VRAM, cost, plus the sanity table.

### 3.13 Run order and budget
* Rules kept: one rover at a time, four failed rounds on the same rover → blocked, no substitution, Kaggle first, Modal T4 only after about 15 min queued and only inside the free monthly credit (paid=0), FP32, no flash, no torch install, never commit `cache/`.
* Observed lap costs on Modal (same-start, Dec 2026): djepa about $0.07, ipad about $0.06, sgdrive about $0.14. New models: one sanity job plus one lap each. Proposed caps (policy, not measurements): stop and ask if one model exceeds $1 of Modal credit, and check remaining free credit before every Modal run.
* Order: Phase 0 (CPU refactor + replay) → Phase 1 (GPU regression for the 3 existing rovers) → models 1..10 in rank order. LiDAR synthesiser lands before #4; nuScenes rig + mm* stack before #9.
* `bots/cpu.md` still says "Do not use Modal" and lists only three rovers; it needs an update the user approves before Phase 1.

---

## 4. Migration of djepa / ipad / sgdrive (regression first)
1. Move each rover's existing functions unchanged into `adapters/<rover>.py` behind the contract; registry entries carry today's SHAs (548bb82, 78f990a2, d25cdce3), weights and digests.
2. CPU replay test: feed each logged same-start lap's `raw_plan` per call (out/mars_<rover>.json at 35a4c30, 551e263, 1ae4b90) through the new `to_plan` + loop with a replay planner; trace rows must be bit-identical to the committed `trace.json`.
3. Existing tests (`test_mars_finish.py`, `test_route_command.py`, `test_djepa_import.py`) must pass unchanged.
4. One GPU job per rover: sanity suite + call-0 forward; call-0 raw plan must equal the committed one within FP tolerance on the same torch version (expect differences on a different torch; record them).
5. Only then merge (user approval), and only then start model #1.

---

## 5. Proposed first 3 steps
1. **CPU only, branch `generic-adapters`**: write `adapters/base.py`, `registry.py`, `plan.py`, `route.py`, `sanity.py`; port djepa/ipad/sgdrive; add the offline replay regression and converter unit tests. No GPU, no push to main.
2. **GPU regression (needs the user's go and a message to GPU Bot)**: `MODE=sanity` for djepa, ipad, sgdrive on Kaggle (Modal fallback in the free credit). Includes the rig-projection test that settles the iPad camera question.
3. **First new model, LTF**: registry entry + adapter (same navsim devkit as djepa/iPad), download `ltf/ltf_seed_0.ckpt`, sanity suite, then one same-start lap. Then ReCogDrive-2B-RL (reuses the SGDrive VLM path).

## 6. Sources checked
HF API: autonomousvision/navsim_baselines, hustvl/DiffusionDrive, hustvl/DiffusionDriveV2, wenchaosun/SparseDriveV2, rethinklab/Bench2DriveZoo, rethinklab/Bench2DriveZoo-V0.0.4, owl10/ReCogDrive-2B-RL, owl10/ReCogDrive-VLM-2B, Zzxxxxxxxx/gtrs, alkaid-2000/DriveSuprim, RenzKa/simlingo, Zewei-Zhou/AutoVLA, OpenDriveLab/UniAD2.0_R101_nuScenes, YSHRobotics/Bench2Drive-Checkpoints, Drive-DA/diffdrive. GitHub (gh api): READMEs/configs of autonomousvision/navsim, hustvl/DiffusionDrive(V2), swc-17/SparseDrive(V2), NVlabs/GTRS, YvanYin/GoalFlow, liyingyanUCAS/WoTE, William-Yao-2000/DriveSuprim, xiaomi-research/recogdrive, ucla-mobility/AutoVLA, hustvl/VAD, OpenDriveLab/UniAD, OpenDriveLab/TCP, Thinklab-SJTU/Bench2DriveZoo (tcp/admlp), RenzKa/simlingo, BraveGroup/LAW, wzzheng/GenAD, Chengran-Yuan/DRAMA, opendilab/InterFuser, xinshuoweng/paradrive. Google Drive folder listings for LAW, GoalFlow, WoTE, GenAD; file titles for VAD_base/VAD_tiny.
