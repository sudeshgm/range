# GPU job: three Mars rovers, one model each

CPU Bot does not run this. GPU Bot does. Free only: Kaggle first, then Modal, then Colab. `paid=0`. No auto top-up.

## Who drives

| Rover id | Family | Model | Card |
|---|---|---|---|
| `djepa` | Latent future, then a path | Drive-JEPA, perception-free, ViT-L, one front camera, 307M | T4 B, shared |
| `ipad` | Propose paths, score, pick one | iPad, ResNet-34, camera only | T4 B, shared, not at the same time as Drive-JEPA |
| `sgdrive` | Vision-language model | SGDrive-2B (InternVL3-2B) plus its small decoder | T4 A, alone |
| `ltf` | Camera-only TransFuser | Latent TransFuser (official NAVSIM v1.1 baseline), ResNet-34, l0+f0+r0 stitch | any T4, alone |
| `recogdrive` | Vision-language model + diffusion planner | ReCogDrive-2B-RL (InternVL3-2B VLM + DiT planner, DiffGRPO), cam_f0 | T4, alone (~11 GB FP32) |
| `hydra_mdp` | Score a fixed path vocabulary, pick one | Hydra-MDP (img only, NVlabs GTRS), V2-99, 16384 paths, l0+f0+r0 stitch 2048x512 | T4, alone (~2-3 GB FP32, ~10 GB worst case) |
| `diffusiondrive` | Truncated diffusion over 20 anchor paths | DiffusionDrive (hustvl, NAVSIM 88.1 PDMS), ResNet-34 TransFuser, l0+f0+r0 stitch 1024x256 + ray-cast LiDAR BEV | any T4, alone (~0.3 GB weights, ~1-2 GB FP32) |
| `tcp` | Waypoints + direct control (CARLA) | TCP (Bench2Drive release, Thinklab), ResNet-34, 3 CARLA cams stitched to 900x256, speed + target point + 6-way command; waypoint branch only | any T4, alone (~0.1 GB weights, ~1 GB) |
| `vad` | Vectorized scene (agents + map) then a plan per command | VAD-Base (hustvl, ICCV 2023, nuScenes), ResNet-50 BEVFormer-style BEV, 6 nuScenes cams 1280x720, 4-keyframe temporal BEV, CAN bus + 3-way command | any T4, alone (0.7 GB weights, ~3.4 GB CPU RSS) |
| `uniad` | Tracking + map + motion + occupancy, then a plan from the ego query + command | UniAD-B stage 2 (OpenDriveLab, CVPR 2023, nuScenes), R101-DCN BEVFormer-style BEV, 6 nuScenes cams 1600x900, 3-keyframe temporal clip, CAN bus + 3-way command | any T4, alone (1.0 GB weights, ~4.1 GB CPU RSS; 3 forwards per call) |
| `gtrs_dense` | Score a fixed path vocabulary, pick one | GTRS-Dense (img only, NVlabs GTRS), same V2-99 model as hydra_mdp, l0+f0+r0 stitch 2048x512 | T4, alone (same as hydra_mdp) |
| `ego_mlp` | Blind MLP on ego status + command (control) | NAVSIM EgoStatusMLP (devkit-v1.1), 1.6M params, no sensor at all | CPU, 6.5 MB weights |
| `prix` | Truncated diffusion over 20 anchor paths, camera only | PRIX (KTH-RPL, RA-L 2026, MIT), ResNet-34 + shared CaRT, l0+f0+r0 stitch 1024x256, shared512.ckpt (448 MB) | any T4, alone (~0.5 GB FP32) |
| `drivor` | Learned register tokens -> 64 proposals, scored by predicted PDM sub-scores | DrivoR (valeoai, Apache-2.0), DINOv2 ViT-S/14-reg4 + LoRA, f0+b0+l0+r0 at 1148x672, navtrain-only checkpoint (305 MB) | any T4, alone (~1 GB peak RSS on CPU; GPU memory not measured yet) |

A T4 is 16 GB, FP16 and INT8, and it has no BF16. Cast any BF16 checkpoint to FP16. Do not use FlashAttention. Do not put all three forwards on one card.

## Run

```bash
git clone https://github.com/sudeshgm/range.git && cd range
python3 gpu_jobs/mars-three/infer.py --smoke
```

If `gpu_jobs/mars-three/inbox/clip.json` is present, drop `--smoke` and write the lap.

Official code and weights only. If a download 404s, that rover is `blocked`. Do not substitute another model. SGDrive's checkpoint was still marked "coming soon" when this job was written. A blocked rover is a valid result.

## Output

Commit only these, on `main`, message starting with `gpu-bot:`:

- `gpu_jobs/mars-three/out/run_meta.txt` — `nvidia-smi`, torch version, `paid=0`
- `gpu_jobs/mars-three/out/manifest.json` — per rover: loaded or blocked, and why
- `gpu_jobs/mars-three/out/trace.json` — only if at least one rover produced real commands
- `gpu_jobs/mars-three/STATUS.md` — `DONE` or `BLOCKED`

`trace.json` shape:

```json
{"world":"hellas","dt":0.5,"cars":{"djepa":[[0,0.2,0]],"ipad":[[0,0.2,0]],"sgdrive":[[0,0,1]]}}
```

Each row is `[steer, throttle, brake]`. Steer is -1..1, positive left. Do not write poses. Do not commit weights, datasets, or the Mars rover mesh.

## Mars closed loop (MODE=mars)

```bash
ROVER=djepa bash gpu_jobs/mars-three/download_weights.sh
MODE=mars STEPS=finish ROVER=djepa python3 gpu_jobs/mars-three/infer.py   # or ROVER=ipad / ROVER=sgdrive
# STEPS=20 still runs a fixed 10 s / 20-row loop
```

- Scene: `mars/hellas.json` is baked from `src/range/worlds.ts`, `plant.ts` and `view.ts` by
  `node --experimental-strip-types --import ./scripts/mars-world/register.mjs scripts/mars-world/export.ts`.
  `infer.py` refuses to run if those sources changed since the bake. `mars_scene.py --check` proves the Python port
  of heightAt and stepCar matches the TypeScript reference values.
- Cameras (official feature builders): djepa cam_f0 512x256 (crop 28 px top/bottom, current + previous frame);
  ipad cam_b0/f0/l0/r0 768x432 each (0.4 x 1920x1080, padded to 448, BGR order as the official normalize does);
  sgdrive cam_f0 1920x1080 files, 4 history frames; ltf l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416]
  stitched to 1024x256 (each rendered at its 4x-down share, 272 + 480 + 272); recogdrive one cam_f0 1920x1080 file
  (current frame only, NAVSIM rig, rendered natively: InternVL tiles it 4x2 at 448 px + a thumbnail); hydra_mdp the
  same l0 | f0 | r0 stitch as ltf at 2048x512 (each rendered at its 2x-down share, 544 + 960 + 544), current frame;
  diffusiondrive the ltf stitch at 1024x256 plus a synthesized NAVSIM LiDAR cloud (lidar.py, see DiffusionDrive).
  tcp three CARLA cameras (1600x900, fov 70, the Bench2Drive TCP agent's mounts) rendered natively, then the
  agent's JPEG q20 round trip, crops and bilinear resize to one 900x256 image (see TCP).
  vad six cameras at the real nuScenes rig (CAM_FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT) rendered
  at 1280x720 with K x 0.8 (the test pipeline's RandomScale 0.8), padded to 736, 4 keyframes 0.5 s apart (see VAD).
  uniad the same six cameras at native 1600x900 (no resize in its test pipeline), K unscaled, BGR minus mean, padded to 928,
  3 keyframes 0.5 s apart (see UniAD).
- Control (NAVSIM style, "Option A"): the model is called at t = 0, 4, 8 s (rows 0, 8, 16; `PLAN_HOLD` poses, default
  8 = the full 4 s plan) from the simulated state at that moment. The 8-pose plan is held, anchored in the world.
  Each 0.5 s row inverts the viewer's plant (slope, drag, rolling, off-road terms, throttle/brake gains, the 0.14 s
  input lag, true arc length, wheel = atan(kappa L)) so the rover reaches the plan's pose for that row's end time
  from where it actually is. No gains, no tuning. A plan the plant cannot follow shows up as `saturated` commands
  and `tracking_error_m` in the log; nothing is hidden. Rows go to `out/trace.json` under `cars.<rover>`; other
  rovers are kept. `out/mars_<rover>.json` has `calls` (raw plan, world plan, ego, frames, which rows each call
  fed) and `steps` (per row: call, plan index, target, raw/applied/saturated command, poses, tracking error).
  Frames of the first model call, every `FRAME_EVERY`-th call (default 1 for a fixed STEPS, 8 for STEPS=finish)
  and the last pose are in `out/frames/`.
- Finish: `STEPS=finish` keeps the same hold-plan loop until the rover crosses the viewer's finish line. That line
  is the posts at s = 48 m (`view.ts` addFinish). The viewer (`plant.ts` updateProgress, used by the HUD) marks a
  lap done when `traveled >= need`, with `need = spawn_back + world.length` (all three rovers start 16 m before the posts since 57d4cb9;
  Hellas length 930.364 m). A safety cap `MAX_STEPS` defaults to 2× the route length at 1.5 m/s
  (2481 rows, 20.7 min of sim). Since the lap-policy change (see "Lap policy" below) being off-road never ends
  a lap; it stops only at `finished`, `stalled`, `immobile`, `out_of_bounds` or `max_steps`. The manifest records `finished`, `stop_reason`, `steps`,
  `route_length_m`, `progress_m`, `lap_time_s`. Numeric `STEPS=N` still stops after N rows (or sooner if it
  finishes).
- Same start: since 57d4cb9 the baked slots are already identical (centreline, 16 m before the finish posts, same
  heading, `need = 16 + world.length`, same call-0 command), so `SAME_START=1` is kept only for old logs and replays and
  changes nothing. The manifest and `mars_<rover>.json` record `same_start`, the spawn pose and s, and the call-0 command.
- Fixed command: `ROUTE_CMD=straight` (approved 2026-12-07) feeds every rover's model the STRAIGHT one-hot `[0, 1, 0, 0]`
  at every call of the MODE=mars lap, instead of the ±2 m route rule. Default (unset or `ROUTE_CMD=route`) is the route
  rule, unchanged. Straight-mode outputs are kept apart from the earlier laps: `out/mars_<rover>_straight.json`,
  `trace.json` under `cars.<rover>_straight`, `out/frames/<rover>_straight_step*.png`, `manifest.json` under
  `rovers.<rover>_straight`, and `out/run_meta_<rover>_straight.txt`. `route_cmd_mode` and `commands_fed` (the command
  handed to the adapter at each call) are logged in the straight-mode mars json and run_meta.
  `ROUTE_CMD=straight MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py`
- Turn-level command: `ROUTE_CMD=turn` (2026-12-08) gives LEFT / STRAIGHT / RIGHT from the route centreline's heading
  change over the next `TURN_LOOKAHEAD_M` = 30 m ahead of the ego's projected position (threshold `TURN_ANGLE_DEG` = 8 deg,
  radius 215 m; left-positive yaw). It never uses the ego's lateral offset or heading error. Details in `route.py`.
  Outputs use the `_turn` suffix, like `_straight`. On Hellas the profile from the s=32 start is RIGHT 0-96 m,
  STRAIGHT 98-262 m, RIGHT 264-572 m, STRAIGHT 574-736 m, RIGHT 738-930 m (the loop turns right everywhere).
  `ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py`
- Adjustable turn window (2026-12-10): `TURN_LOOKAHEAD_M` (default 30) and `TURN_THRESHOLD_DEG` (default 8) override the
  two constants for `ROUTE_CMD=turn`. Unset or empty = the defaults, and the command is bit-identical to before. With a
  non-default value the outputs get a suffix, so the `<rover>_turn` results are never overwritten: `<rover>_turn_la15`
  (15 m window), `<rover>_turn_th6` (6 deg), `<rover>_turn_la15_th6` (both). That covers `out/mars_<tag>.json`,
  `trace.json` `cars.<tag>`, `frames/<tag>_step*.png`, `manifest.json` `rovers.<tag>` and `out/run_meta_<tag>.txt`.
  `turn_lookahead_m` and `turn_threshold_deg` are recorded in the mars json, the manifest entry and run_meta of every
  `ROUTE_CMD=turn` run. `python3 gpu_jobs/mars-three/route.py` prints the profile from the same-start spawn.
  Profile at 15 m / 8 deg: RIGHT 0-26 m, STRAIGHT 28-302 m, RIGHT 304-364 m, STRAIGHT 366-484 m, RIGHT 486-546 m,
  STRAIGHT 548-822 m, RIGHT 824-930 m (the later RIGHT segments start 40 m and 86 m later than at 30 m).
  `TURN_LOOKAHEAD_M=15 ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py`
- Setup v2 (2026-12-11, opt-in `SETUP=v2`, MODE=mars only; from Idea Creator's closed-loop design report, details in
  `setup_v2.py`). Four fixes together, for every rover; Mars physics and the gravity fed to the CAN-bus input unchanged:
  1. Command: `ROUTE_CMD` unset = `auto`: `openscene` (OpenScene get_driving_command: centreline point 20 m further
     along the route, in the centreline frame at the ego's projection, LEFT >= +2 m / RIGHT <= -2 m) for every rover not
     trained on nuScenes; `nusc3s` (VAD/UniAD label rule, 3 s x ego speed ahead, same frame, +-2 m) for vad, uniad, ssr,
     law, sparsedrive. Never UNKNOWN. Profile from s=32: RIGHT 0-26, STRAIGHT 28-304, RIGHT 306-366, STRAIGHT 368-486,
     RIGHT 488-548, STRAIGHT 550-824, RIGHT 826-930 (27.6 % RIGHT); nusc3s is STRAIGHT everywhere at <= 5 m/s.
     `ROUTE_CMD=openscene|nusc3s python3 gpu_jobs/mars-three/route.py` prints the profile.
  2. Replanning every 0.5 s; the latest plan's path is followed at 10 Hz (`tracking.py`: pure pursuit
     max(4 m, 1 s x v) for steer, the plan point 0.5 s past the projected plan time for speed, same plant inversion).
  3. djepa / sgdrive render cam_f0 at the NAVSIM rig (`RoverSpec.cams_v2`) like every other NAVSIM rover.
  4. Warm start: centreline 2 s x 6 m/s before the usual start, moving at 6 m/s (`START_V` 5..8); constant-velocity
     pre-roll history for the first warm-up calls only; 2 s (`WARMUP_S`) unscored warm-up driven by the model;
     `scored_progress_m` counts from the scored start.
  Outputs: `<rover>_openscene_v2` / `<rover>_nusc3s_v2` (ablations `<rover>_turn_v2` ...; `_sv8` / `_wu3` for
  non-default START_V / WARMUP_S) in `out/mars_<tag>.json`, `frames/<tag>_step*.png`, `manifest.json` `rovers.<tag>`,
  `out/run_meta_<tag>.txt`, and the 10 Hz controls in `out/trace_v2.json` (`out/trace.json` is never written by v2).
  `SETUP=v2 MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py`
- Setup v3 (2026-12-12, opt-in `SETUP=v3`, MODE=mars only, Hellas and the woods; everything in v2 plus the fixes from Idea
  Creator's v2 review `mars_v2_review_20261211.md`; details in `setup_v2.py` / `tracking.py`). v1 and v2 are unchanged
  (checked bit for bit). Gravity 3.71, grip 0.72, the 0.45 drive factor and the CAN-bus gravity are untouched; the model
  inputs are still cameras + ego status + the turn command. Seven changes:
  1. Road height: `World.road_h_interp` linearly interpolates `roadH` along the centreline instead of the viewer's 2 m
     staircase (28 steps of 0.04-0.09 m in s = 0-56, each costing speed: full throttle from 6 m/s reached s = 52 at 3.3 m/s
     instead of 8.0). Physics only; the renderer's height grid keeps the stepped value (< 9 cm).
  2. Speed reference 2.0 s ahead of the projected plan time (v2: 0.5 s), clamped to the plan's end (min 0.5 s). Steering
     keeps its 0.5 s lag inversion.
  3. Steering look-ahead is a straight-line distance max(4 m, 1 s x v) from the rover (circle crossing the plan polyline),
     not an arc length; plan too short: its farthest point; plan parked at the rover: no steer.
  4. Crawl stop: `stop_reason` "crawl" when the rover's net displacement over the last `CRAWL_S` (120 s) is under
     `CRAWL_M` (30 m). v1 / v2 never apply it. A plan that crawls costs ~2 simulated minutes, not the whole step budget.
  5. `plan_follow` metric (per row in the log, summary in `mars_<tag>.json`): the rover's pose at the end of each row vs
     the pose the plan gave for that time: err / lon / lat (left +) in the plan frame, executed vs planned path length;
     summary over scored rows: mean / median / p90 / max err, mean lon, mean |lat|, share of rows more than 0.1 m short,
     exec_over_plan.
  6. Brake / steer coordination: friction circle. The tracker's own brake / throttle is capped so that
     |ax| <= sqrt(a_max^2 - a_lat^2) for the lateral acceleration the steering asks for (above 0.4 m/s). It only ever
     reduces the tracker's brake / throttle; steer values and plan values are never altered.
  7. `START_V` 0..8 (v2: 5..8). `START_V=0` is the cold-start arm: spawn at the usual s = 32 slot, stationary, stationary
     history, 2 s unscored warm-up (`_sv0`).
  Outputs: `<rover>_openscene_v3` / `<rover>_nusc3s_v3` (+ `_sv..` `_wu..`, `_underwood` in the woods) in `out/mars_<tag>.json`,
  frames, manifest, `run_meta_<tag>.txt`, controls in `out/trace_v3.json` (`trace_v3_underwood.json`).
  `SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py`
  (woods: add `RANGE_WORLD=underwood`; cold-start arm: add `START_V=0`). Tests: `test_setup_v3.py`, `test_setup_v3_underwood.py`.
- Round 1 arms (2026-12-12, opt-in, SETUP=v3 + MODE=mars only, one arm per lap; Idea Creator's
  range_iter/ROUNDS.md R1.1-R1.3, approved by Sudesh; code in round1.py, ego_cf.py, toad_refiner.py, oracle_edges.py).
  With every switch unset, all v1 / v2 / v3 outputs are bit-identical to c65a7fb (stand-in laps on Hellas and the woods,
  every output file hashed). Physics (g 3.71, grip 0.72, hellas.json, the 0.45 drive factor, CAN-bus gravity) and the
  tracker are untouched; no arm computes steer / throttle / brake, they only change which model plan is tracked or what
  the cameras show. Results carry round1_arm, round1_label, diagnostic, round1_params and round1_summary.
  1. R1.1 method, EGO_CF=pick (or 1), ROVER=sgdrive|ltf|hydra_mdp, tag "_egocf": at every replan the planner runs on the
     same frames and command with ego velocity {actual, (2,0), (4,0), (6,0)} m/s and acceleration 0 (4 forwards). A plan
     is forward when its x at 0.5 / 1 / 1.5 / 2 s never drops by more than 5 cm and reaches 0.5 m; among the forward
     ones the one with the smallest mean 2 s-prefix distance to the other three drives (ties: earlier); none forward:
     the actual-speed plan. Every candidate is logged in calls[i].ego_cf (inputs fed, 8 poses at 0.5 s, prefix,
     forward, stability, adapter extras). Only the ego-status channel changes: no route / target / goal / road input.
  2. R1.1 / A8 diagnostic, EGO_CF=sweep [EGO_CF_CALLS=N], tag "_a8sweep_diag[_nN]": speed {actual, 2, 4, 6} x
     acceleration {measured, 0} = 8 forwards per swept call, all logged, none chosen; the rover drives the unmodified
     (actual, measured) plan, so the lap equals the v3 baseline lap (checked: identical controls). diagnostic: true.
  3. R1.2 method, TOAD=1, ROVER=hydra_mdp|gtrs_dense, tag "_toad": TOAD (valeoai/TOAD @cfa88e0, Apache-2.0)
     drivor_cem_portable CEM (5 iterations x 64 samples, TOAD defaults, vote on) over the planner's own top-64
     vocabulary candidates (official combined score, argmax checked) with the DrivoR scorer
     nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth (DrivoR release "Scaling", 305,583,881 B, sha256 fecabf4c...,
     467/467 strict, num_lidar 0; checkpoint licence not stated). The scorer reads its own 4 cameras (f0 b0 l0 r0, NAVSIM
     rig, rendered at TOAD_RENDER_SCALE=0.5 of 1148x672 and resized) and ego status (pose of the previous frame, velocity,
     acceleration, command). No LiDAR, target, goal or route input. When TOAD wins, the refined 8 x 0.5 s plan is
     tracked, else the planner's own plan; calls[i].toad logs both, the scores and the shift. Weights:
     ROVER=toad bash gpu_jobs/mars-three/download_weights.sh; the TOAD repo is cloned into cache/TOAD at run time.
  4. R1.3 DIAGNOSTIC ONLY, ORACLE_EDGES=1 [ORACLE_EDGE_W=0.25], ROVER=hydra_mdp, Hellas, tag "_oracleedges_diag":
     both true edge lines (|lat| = halfWidth - 0.55 m, from the centreline samples and ground height) are drawn as white
     0.25 m ground strips on every rendered camera frame (same pinhole as the renderer, 0.3-90 m, no occlusion test).
     This is privileged road geometry: the result says diagnostic: true and privileged_input; never a fair result.
  GPU laps (Kaggle T4, Hellas, one rover at a time; add MAX_STEPS=N for a capped first look):
    SETUP=v3 EGO_CF=pick MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp python3 gpu_jobs/mars-three/infer.py
    SETUP=v3 EGO_CF=pick MODE=mars STEPS=finish SAME_START=1 ROVER=ltf python3 gpu_jobs/mars-three/infer.py
    SETUP=v3 EGO_CF=pick MODE=mars STEPS=finish SAME_START=1 ROVER=sgdrive python3 gpu_jobs/mars-three/infer.py
    SETUP=v3 EGO_CF=sweep EGO_CF_CALLS=20 MODE=mars STEPS=40 SAME_START=1 ROVER=sgdrive python3 gpu_jobs/mars-three/infer.py
    ROVER=toad bash gpu_jobs/mars-three/download_weights.sh   # once, before the TOAD lap (plus ROVER=hydra_mdp as usual)
    SETUP=v3 TOAD=1 MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp python3 gpu_jobs/mars-three/infer.py
    SETUP=v3 ORACLE_EDGES=1 MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp python3 gpu_jobs/mars-three/infer.py
  Cost per replan on a T4 (from the v2 laps: hydra render 6.3 s + forward 1.44 s, ltf 6.55 + 0.15 s, sgdrive
  2.87 + 13.9 s): EGO_CF=pick hydra ~12 s (4 forwards), ltf ~7 s, sgdrive ~59 s; sweep 8 forwards (sgdrive ~114 s per
  swept call); TOAD hydra ~13 s (1 forward + 4 extra half-size cameras ~4.6 s + scorer / CEM < 1 s); ORACLE_EDGES ~ the
  plain hydra lap (overlay < 0.1 s on CPU). A lap is up to 2481 replans (MAX_STEPS default), fewer when it ends early.
  Tests: test_round1.py (CPU, stand-ins + one real TOAD scorer refine + one real Hellas render).
  Own T4 / A100: `bash gpu_jobs/mars-three/run_all_local.sh setup|plan|run|status` runs every pending lap back to back and pushes each lap's predictions, trace,
  metrics and last frames to the `results-local` branch (RUN_LOCAL.md). Same commands and env as above; physics, fairness and models untouched.
- Round 2 switches (2026-12-15, opt-in, MODE=mars; Idea Creator's range_iter/ROUNDS.md R2.1-R2.3; tests: test_round2.py).
  Default outputs are bit-identical to 2b8fae0 (run_mars with stand-in planners, every output file hashed: 19 Hellas +
  4 woods cases). Physics, fairness (cameras + ego status + turn command only) and the tracker are untouched.
  1. GOV=1 (SETUP=v3, ROVER=hydra_mdp, tag "_gov"; GOV_KMAX_DEG_PER_M=1.5 default, "_gov_k<K>" otherwise): gov.py clips each
     plan pose's heading so |h_k| <= KMAX x S_k (S_k = the plan's own cumulative arc length), and re-integrates x, y from the
     plan's own segment lengths (each segment keeps its chord direction, turned by the change the clip made to its mean
     heading; an unclipped plan comes back as the same tensor, poses before the first clipped pose are unchanged). Only the plan
     goes in: no route, goal, centreline or map. Per call it logs calls[i].gov: active, n_clipped, max_clip_deg, max_shift_m,
     material (>= 5 cm), max_raw_kappa_cum / _window (deg/m), raw_plan (when active); round1_summary has the shares.
     GOV_STOP_SHARE=0.15 [GOV_STOP_MIN_CALLS=100] ends the lap ("gov_cap_share", tag "_ks15") when the material cap share passes it.
  2. STOP_AT_S=<m> (tag "_s<m>", stop reason "stop_at_s": the first row with route arc length s >= m; s as in hellas.json, the
     rover spawns at s = 20) and STOP_GATE=<s>:<lat> (tag "_gate<s>x<lat>", stop reason "gate_lat": at the first row with s >= <s>,
     |lateral offset| > <lat> m). lap_policy.py; out_of_bounds still wins on the same row. They only end a lap earlier.
  3. Already existed: ROUTE_CMD=straight (tag "_straight" -> hydra_mdp_straight_v3; the fixed STRAIGHT command is fed at every
     call, commands_fed in the result) and FRAME_EVERY=<n> (frames on calls 0, n, 2n ...).
  4. sanity.py: ego_for resolves ROUTE_CMD like infer.run_mars (SETUP=v3 MODE=sanity used to stop with "ROUTE_CMD=auto must be
     resolved"); v1 behaviour unchanged. CPU sanity, hydra_mdp, SETUP=v3: out/sanity/cpu_v3/hydra_mdp.json (402 s, 16 forwards).
  5. probe_grid.py (+ probe_report.py): CPU pose-grid probe of hydra_mdp, results in out/probe_grid/.
  GPU laps (Kaggle T4, Hellas):
    R2.2  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp ROUTE_CMD=straight STOP_AT_S=400 STOP_GATE=100:3 FRAME_EVERY=4 python3 gpu_jobs/mars-three/infer.py
    R2.3  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp GOV=1 GOV_STOP_SHARE=0.15 MAX_STEPS=430 FRAME_EVERY=4 python3 gpu_jobs/mars-three/infer.py
- Round 3 switch (2026-12-15, opt-in, SETUP=v3, MODE=mars, hydra_mdp; tests: test_round3.py). R3.1 MIRROR_AVG=1 (mirror_avg.py; stacks with GOV=1;
  tag "_mavg" before the arm's, e.g. "hydra_mdp_openscene_v3_mavg_gov_ks15"): every model call runs twice, plain and on the mirrored scene (every camera
  image flipped left-right, cam_l0 and cam_r0 swapped, LEFT/RIGHT command swapped, ego vy / ay negated, history poses mirrored); the second plan is mirrored back
  (y, heading negated) and averaged with the first (x, y mean; heading = a + wrap(b - a) / 2), then GOV (if on) caps the average. Inputs stay cameras + ego status
  + turn command. Per call calls[i].mavg logs lat_end_raw / mirror_back / avg (m), max |raw - avg| lateral and heading, both passes' forward seconds, the
  second pass's selected index and both plans; the result has mirror_avg_summary and seconds.forward_first_pass / forward_mirror_pass. T4 cost is about 2x the
  forward time. Default outputs unchanged: test_round3.py pins hashes of 7 stand-in laps taken on c81d58a. probe_grid.py: PROBE_MIRROR=1 (out/probe_grid_mavg/,
  with PROBE_GOV=1 out/probe_grid_mavg_gov/); python3 probe_report.py compare <out.md> writes the four-arm table.
- Weights: manifest `weights_matched` is `n/total` tensors (djepa 396/396, ipad 423/423, sgdrive vlm + planner).
  Anything under 100%, or extra checkpoint tensors, fails the run.
- `scripts/mars-world/replay.ts out/trace.json` replays a trace through the viewer's own simulate.ts.

## Generic rover pipeline (branch generic-adapters, step 1: CPU refactor, behaviour unchanged)

- `registry.py` holds one `RoverSpec` per rover: adapter class, repo + pinned SHA, weight sources and known digests,
  cameras (`mars_scene.rover_cams`), history frames, spawn slot (`mars_scene.SPAWN_BACK`), route-command kind and plan
  format. `download_weights.sh` reads its rover list, files and digests from it (`python3 registry.py names|expect|known|fetch`).
- `adapters/<rover>.py` holds the model code moved unchanged out of `infer.py` behind one contract
  (`adapters/base.py`): `setup` (repo, deps, weights), `load` (all tensors matched), `preprocess` (frames + ego ->
  official inputs), `forward` (the only model call), `to_plan` (raw -> `plan.Plan`, NAVSIM ego frame), `single`
  (MODE=single, the original load check). `infer.run_mars` never branches on the rover.
- `plan.py` (frames, pose_at, resampling, converters) and `route.py` (NAVSIM 4-way command, nuScenes 3-way order)
  are the shared conventions. Each model call in `out/mars_<rover>.json` now also has a `provenance` record:
  adapter, repo SHA, torch version, device, input digests, the raw output at full float32 precision and its sha256,
  and the plan sha256 (`provenance.py`).
- CPU checks: `python3 test_generic_pipeline.py` (frames, commands, resampling, provenance, registry == old values,
  iPad rig flag, preprocess == old code, MODE=single dispatch, replay reproducibility) and
  `python3 replay.py --rover R --log out/mars_R.json --trace out/trace.json [--via adapter|planner]`, which feeds a
  logged lap's plans back through the adapter path with no model forward (prefers `provenance.raw.values` when present,
  so laps logged from now on replay exactly; older laps only have plans rounded to 4 decimals).

## GPU sanity job (MODE=sanity, step 2)

```bash
bash gpu_jobs/mars-three/download_weights.sh          # ROVER=<rover>, as for a lap
MODE=sanity ROVER=djepa python3 gpu_jobs/mars-three/infer.py   # then ipad, then sgdrive; one rover per job
SANITY_STANDIN=1 MODE=sanity ROVER=ipad python3 gpu_jobs/mars-three/infer.py   # CPU dry run, no weights, not a model result
```

Writes `out/sanity/<rover>.json` (and `run_meta_<rover>.txt`); `manifest.json` and `trace.json` are not touched.
Tests (full definitions and thresholds in `sanity.py` and in the file's `criteria`): determinism (two identical
forwards), blank camera (black, gray), mirrored scene (flipped frames + mirrored ego, plan mirrored back), command
flip (left / straight / right on the same frames), straight road, and camera markers (a sphere at known points,
rendered, found, and compared with the renderer's pinhole, NAVSIM's nominal 1920x1080 camera and, for iPad, the
model's own `lidar2img`; iPad also gets a rig-sensitivity probe that does not change the shipped rig). The log has
torch / CUDA / GPU / commit and each state's plan with its sha256. Statuses: pass, warn (look at it), fail (broken:
non-finite plan, non-deterministic forward, marker test inconsistent), info, error (a test crashed; the others still run).
Hellas turns right only, so there is no left-bend state; left turns are covered by the mirror test.

## NAVSIM camera rig (step 3)

`registry.NAVSIM_RIG` holds the real NAVSIM camera poses: per-camera medians of `sensor2lidar_{translation,rotation}`
over the official OpenScene v1.1 metadata on Hugging Face (`openscene_metadata_private_test_e2e.tgz`, 8000 frames,
cross-checked on the mini split). lidar2ego is identity there, so these are poses in the NAVSIM ego frame (rear-axle
centre, x fwd, y left, z up). `NAVSIM_EGO_ORIGIN_HEIGHT` = 0.35 m (ground below the ego origin, from annotated vehicle
box bottoms) turns ego z into height above the ground for the renderer. `CamSpec` gained `pitch_deg` (down+), `left`,
`crop_left` and `crop_right`; all default 0 and the renderer skips them at 0, so djepa and sgdrive render bit for bit
as before. iPad (renderer and `adapters/ipad.py ipad_rig`) and LTF use the rig; `ipad_rig(rig="legacy")` is the
old yaw-only, translation-0 rig, kept for `sanity.py`'s comparison. The iPad marker test is now gated: the model's
`lidar2img` must put each rendered marker within 1.5 px.

## LTF (Latent TransFuser)

```bash
ROVER=ltf bash gpu_jobs/mars-three/download_weights.sh   # autonomousvision/navsim_baselines ltf/ltf_seed_0.ckpt, sha256 checked
MODE=sanity ROVER=ltf python3 gpu_jobs/mars-three/infer.py
MODE=mars STEPS=finish SAME_START=1 ROVER=ltf python3 gpu_jobs/mars-three/infer.py
```

Code: navsim tag v1.1 (0811876c), `TransfuserModel(TransfuserConfig(latent=True))`, 669/669 tensors. FP32. The timm
ImageNet download is skipped (every tensor comes from the checkpoint). No LiDAR: `lidar_feature` is zeros and the
backbone replaces it with its learned latent. LTF has no baked hellas.json slot (the viewer's grid has three cars);
it starts on the centreline 16 m before the finish posts, the same pose as `SAME_START=1`. The web viewer does not
draw an `ltf` car yet.

## ReCogDrive (ReCogDrive-2B-RL)

```bash
ROVER=recogdrive bash gpu_jobs/mars-three/download_weights.sh   # owl10/ReCogDrive-VLM-2B (4.18 GB) + owl10/ReCogDrive-2B-RL (550 MB), 14 sha256 checked
MODE=sanity ROVER=recogdrive python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=recogdrive python3 gpu_jobs/mars-three/infer.py
```

Code: xiaomi-research/recogdrive at cdf669af (Apache-2.0), the official eval configuration
(`run_recogdrive_agent_pdm_score_evaluation_2b.sh`: cam_type=single, cache_hidden_state=False, dit_type=small,
vlm_size=small, ddim, grpo=False). `adapters/recogdrive.py` runs the official `ReCogDriveAgent.forward`,
`load_image` and `format_number` from the pinned clone's source, the official `RecogDriveBackbone.forward` and
`ReCogDriveDiffusionPlanner`. Inputs: the current cam_f0 file (1920x1080), 4 history ego poses and the driving command
in the prompt ("Active navigation command: [TURN LEFT | GO STRAIGHT | TURN RIGHT]"), and
status_feature = command(4), velocity(2), acceleration(2) into the planner. Output: 8 poses (x, y, heading), 0.5 s
apart, NAVSIM ego frame (identity to_plan). VLM 685/685 tensors, planner 347/347 (the checkpoint's 347 GRPO
reference-policy tensors are not built). Dependencies are installed with `--no-deps` into `cache/rcdeps`
(transformers 4.37.2, timm 0.9.12, diffusers 0.30.3, accelerate 0.34.2; torch untouched).

Deviations, all for the T4: the VLM runs in FP32 (official BF16) with flash attention off (official on), so
InternVL's own non-flash path is used (eager LLM attention). The unused 2800 x 151682 logits are skipped (the agent
reads `hidden_states[-1]` only; `RECOGDRIVE_KEEP_LM_HEAD=1` keeps them). The DDIM start noise is seeded (0) before
each call, as for SGDrive. `RECOGDRIVE_DTYPE=fp16` exists but is not the default. Memory estimate in FP32: weights
7.4 GB (8.4 GB with lm_head), activations about 2 GB (9 tiles x 1025 ViT tokens, 2800 LLM tokens, eager attention),
renderer and CUDA context about 1 GB: about 11 GB of the T4's 15 GB. Like ltf, recogdrive has no baked hellas.json
slot and starts on the centreline 16 m before the finish posts (= `SAME_START=1`).

## Hydra-MDP (img only, NVlabs GTRS)

```bash
ROVER=hydra_mdp bash gpu_jobs/mars-three/download_weights.sh   # Zzxxxxxxxx/gtrs hydra_mdp_vov.ckpt (953 MB), sha256 checked
MODE=sanity ROVER=hydra_mdp python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp python3 gpu_jobs/mars-three/infer.py
```

Code: NVlabs/GTRS at 92a740de (Apache-2.0), the official Hydra-MDP release (NVlabs/Hydra-MDP has only a README).
Checkpoint `hydra_mdp_vov.ckpt` from HF `Zzxxxxxxxx/gtrs` (linked from the GTRS README, revision ee629749; the HF card
states no licence), config `agent=hydra_mdp_vov`, official inference `docs/gtrs_inference.md` (precision 32).
`adapters/hydra_mdp.py` builds the official `HydraModel` (VoVNet V-99-eSE, 16384-trajectory vocabulary
`traj_final/16384.npy`, sha256 checked and equal to the checkpoint's copy) and loads 797/797 tensors strictly. The
V2-99 DD3D init download is skipped (every tensor comes from the checkpoint). Camera only: the agent asks for no
LiDAR, so none is faked. Inputs: `camera_feature` = l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416] stitched
to 2048x512 (ToTensor, RGB in [0, 1]; the cameras are rendered at their 2x-down share so the official resize is the
identity), current frame only (the model reads `camera_feature[-1]`); `status_feature` = command(4), velocity(2),
acceleration(2). Output: the argmax vocabulary trajectory, 40 poses (x, y, heading) 0.1 s apart, NAVSIM ego frame
(identity to_plan; the loop interpolates it at the plan's own dt). Each call logs `selected_index` and the chosen
path's sub-score probabilities. Trained for NAVSIM v2 (README EPDMS 37.5 on navhard), not the 2024 challenge model.

Memory (FP32): weights 0.33 GB; backbone activations at 512x2048 are small (CPU peak 1.5 GB through the backbone). The
three decoder layers self-attend over the 16384 vocabulary tokens: on CUDA `nn.MultiheadAttention`'s inference fast
path uses fused SDPA (memory-efficient kernel in FP32, O(N)), so about 2-3 GB with the renderer; if it fell back to
the math kernel the 8 x 16384^2 FP32 scores are 8 GiB, about 10 GB total (CPU peak RSS 9.0 GB): still inside a T4.
Flash SDPA is disabled (FP16/BF16 only, unused in FP32). Each call logs `cuda_max_mem_gib`. Like ltf, hydra_mdp has
no baked hellas.json slot and starts on the centreline 16 m before the finish posts (= `SAME_START=1`).

## GTRS-Dense (img only, NVlabs GTRS)

```bash
ROVER=gtrs_dense bash gpu_jobs/mars-three/download_weights.sh   # Zzxxxxxxxx/gtrs gtrs_dense_vov.ckpt (945,297,414 B), sha256 checked
MODE=sanity ROVER=gtrs_dense python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=gtrs_dense python3 gpu_jobs/mars-three/infer.py
```

The same NVlabs/GTRS commit (92a740de, Apache-2.0) and the same `HydraModel` as hydra_mdp; `gtrs_dense_vov.yaml` differs from
`hydra_mdp_vov.yaml` in one line, `vocab_dropout` (a training augmentation). Checkpoint `gtrs_dense_vov.ckpt` (HF
`Zzxxxxxxxx/gtrs` revision ee629749, no licence on the HF card, README EPDMS 41.7 on navhard vs 37.5 for Hydra-MDP): 796
tensors, the same names and shapes as hydra_mdp's 797 minus `_trajectory_head.vocab`; like the official `GTRSAgent`, the
vocabulary is the repo's `traj_final/16384.npy` (digest checked), and the adapter loads strictly. Inputs, rig, plan
(40 x 0.1 s) and the camera + status-only fairness statement are hydra_mdp's; `adapters/gtrs_dense.py` is a subclass with a
different checkpoint. CPU: real checkpoint loads, deterministic forward on a rendered RIGHT-command spawn (test_gtrs_dense.py,
GTRS_DENSE_CPU_FORWARD=1, 76 s, ~9 GB RAM). No GPU run yet.

## GTRS-Aug (NVlabs GTRS, camera only) - ready for GPU sanity

```bash
ROVER=gtrs_aug bash gpu_jobs/mars-three/download_weights.sh   # Zzxxxxxxxx/gtrs gtrs_aug_vov.ckpt (692,722,574 B), sha256 c1c433be... checked
MODE=sanity ROVER=gtrs_aug python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=gtrs_aug python3 gpu_jobs/mars-three/infer.py
# optional, after the first run: the other half / the refined plan
GTRS_AUG_WEIGHTS=student MODE=sanity ROVER=gtrs_aug python3 gpu_jobs/mars-three/infer.py
GTRS_AUG_PLAN=final MODE=sanity ROVER=gtrs_aug python3 gpu_jobs/mars-three/infer.py
```

Same NVlabs/GTRS commit (92a740de) as hydra_mdp / gtrs_dense. Not downloaded on the CPU box: the checkpoint's zip index was
read over HTTP Range (`ckpt_shapes/remote_ckpt.py`, committed index `ckpt_shapes/gtrs_aug_vov.json`): 1692 tensors =
`agent.model.student.model.*` (846) + `agent.model.teacher.model.*` (846), identical names and shapes; the model built from the
repo code (`HydraModel`, 8192-vocabulary, refinement decoder on) has exactly those 846 names and shapes (test_gtrs_aug.py).
Student or teacher? "Student only" does not match the code: the official inference config is `agent.config.inference.model=teacher`
(docs/gtrs_inference.md, `AugMetaArch.forward` runs `self.teacher.model` outside training) and both halves are fed the same clean
`ori_teacher` image. Default here = teacher; `GTRS_AUG_WEIGHTS=student` loads the student. One half (846) is loaded strictly,
the other is ignored. The adapter checks size (692,722,574 B) and sha256 before loading and logs both.
Inputs: the 3-camera 2048x512 stitch (n_camera=3, ToTensor only) = hydra_mdp's, and status = command(4) + velocity(2) +
acceleration(2). No LiDAR, no target / goal / route point, nothing from the centreline. Plan = first-stage vocabulary argmax (40 x
0.1 s; the repo's documented navhard setting `use_first_stage_traj_in_infer=true`), `GTRS_AUG_PLAN=final` = refined `final_traj`;
both computed every call, their end-point gap is logged. Not used: the diffusion-policy candidates (`combined_inference`, which the
published GTRS-Aug numbers use); `DP_PREDS` is removed from the environment so the vocabulary alone is scored (the repo's documented
no-DP variant). Python 3.13: the repo's config dataclasses use a mutable default that 3.11+ rejects; imported with
`unsafe_hash=True` for that module only (values unchanged). scikit-learn is stubbed if missing (KMeans, unused).
Vocabulary (fixes the 83f89f6 GPU stop "checkpoint vocabulary differs from traj_final/8192.npy"): both halves' `_trajectory_head.vocab`
were read over HTTP Range (3.9 MB each, the checkpoint itself not downloaded; `ckpt_shapes/gtrs_aug_vocab.json`). The student's is
bit-equal to traj_final/8192.npy; the teacher's differs by at most 7.1e-4 m (1.3e-5 relative, 55% of the elements) because
`AugMetaArch.update_teacher` EMA-updates every teacher parameter, the frozen vocab included, and float32 `mul_(m).add_(x, 1-m)` of
a constant is not the constant. The official agent (`initialize` -> `load_state_dict`) runs the teacher with that drifted vocab, so
the adapter now does the same: it checks the student's vocab == the file bit for bit, the teacher's within EMA rounding
(1e-4 x max(|v|, 1 m)), and the loaded half's sha256 == the Range-read digest, then loads the half's own vocab strictly.

## GTRS-DP (NVlabs GTRS diffusion policy, camera only) - ready for GPU sanity

```bash
ROVER=gtrs_dp bash gpu_jobs/mars-three/download_weights.sh   # Zzxxxxxxxx/gtrs gtrs_dp.ckpt (1,390,685,430 B, incl. optimizer state), sha256 c24aadb0... checked
MODE=sanity ROVER=gtrs_dp python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=gtrs_dp python3 gpu_jobs/mars-three/infer.py
GTRS_DP_SELECT=medoid ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=gtrs_dp python3 gpu_jobs/mars-three/infer.py   # optional, not official
```

Needs `diffusers` (DDPMScheduler); the adapter installs `diffusers==0.35.2 --no-deps` into `cache/dpdeps` if it is missing. Index
read over HTTP Range (`ckpt_shapes/gtrs_dp.json`): 777 tensors, all `agent.model.*`; the repo-built `DPModel` matches 777/777 names and
shapes (test_gtrs_dp.py). Fairness check on the code: `get_sensor_config` has `lidar_pc=[]`; the model reads `camera_feature`,
`camera_feature_back` and `status_feature` only; no target / goal / route point, no LiDAR. NOTE it uses the REAR cameras too
(`use_back_view: True`, stitch l2 | b0 | r2): the rig gains `cam_l2` / `cam_r2` (private_test_e2e medians, mini agrees to <= 3 mm /
0.13 deg), so this rover renders six cameras per step (front 2048x512 + rear 2048x512). Output: 100 DDPM proposals x 8 poses x 0.5 s;
the repo's standalone "Diffusion Policy" step keeps `proposals[0]` (README: "one is randomly selected", navhard EPDMS 25.6) = default
`GTRS_DP_SELECT=first`. Noise is seeded (`GTRS_DP_SEED`, default 0, + the call index; `GTRS_DP_SEED_FIXED=1` = one fixed draw) so a lap is
reproducible, but each call is a fresh sample. Expect a jittery policy: the log carries the 100-proposal end-point std and mean. In the
full GTRS pipeline a scorer (GTRS-Aug / Dense) ranks the proposals; that combination is not built here.

## LAW (BraveGroup/LAW, nuScenes, perception-free latent world model) - ready for GPU sanity

```bash
ROVER=law bash gpu_jobs/mars-three/download_weights.sh   # Google Drive LAW.pth, exactly 475,149,415 B; the script prints its sha256 (no published digest)
MODE=sanity ROVER=law python3 gpu_jobs/mars-three/infer.py   # strict 368/368 match, size check, sha256 logged; any missing / unexpected / wrong-shape key aborts
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=law python3 gpu_jobs/mars-three/infer.py
```

LAW.pth was NOT downloaded here (475 MB, ~2.3 GB free). The Drive `drive.usercontent.google.com/download?id=...&confirm=t` URL answers
HTTP Range (206), so the checkpoint's tensor index was read with `ckpt_shapes/remote_ckpt.py` (about 0.3 MB transferred):
`ckpt_shapes/law.json` = 368 tensors (`img_backbone` 183 + `pts_bbox_head` 183 + `swin_img_mlp` 2), the pickle references only
`OrderedDict` / `FloatStorage` / `LongStorage` / `_rebuild_tensor_v2` (so `torch.load(weights_only=True)` is safe), and the recorded
training config equals `projects/configs/law/default.py` (Swin-T, num_traj_modal 3, dropout 0.1). The model built from LAW's own
`swin_3d.py` + `waypoint_query_decoder.py` has exactly those 368 names and shapes (test_law.py). On the GPU the adapter additionally
(1) stops unless `LAW.pth` is exactly 475,149,415 B (a Drive quota page or a partial gdown has another size), (2) prints the file's
sha256 (record it from the first run; none is published), (3) matches the real checkpoint against the model AND against the committed
index and raises with the names on any missing, unexpected or wrong-shape tensor (also in MODE=sanity, which opens the adapter).

Fairness, from the code: `WaypointHead.forward(img_feat, img_metas, ego_info=None)` reads the six image features, the metas'
`lidar2img`, `pad_shape` and `ego_fut_cmd` (the 3-way command, which picks 1 of 3 output modes). `ego_info` (his trajs, lcf feat,
command) is built in `LAW.simple_test_pts` but never passed to the head, and is unused inside it. So only the 6 cameras, the camera
calibration and the command reach the network: no ego status, no CAN bus (`ego_can_bus=False`), no target point, no route or
centreline value. test_law.py asserts it three ways: AST of `preprocess` (reads `ego["command"]` only), a spy on the metas dict
(only `lidar2img`, `pad_shape`, `ego_fut_cmd`), and a bit-identical plan when speed / acceleration / history / a target / a CAN bus
are poisoned. Single frame at test time (earlier queue frames are encoded by the official loop but cannot influence the head).
Rig: the six nuScenes cameras at the real poses, rendered at 640x360 (K x 0.4, padded to 640x384). Output: 6 x 0.5 s offsets ->
cumsum, LiDAR frame (x right, y forward) -> NAVSIM ego with the VAD lever-arm conversion; no heading from the model:
`heading_source="derived_tangent"`. The mmcv / mmengine / mmdet names LAW's files import are aliased onto the Bench2DriveZoo merged
mmcv (the VAD / UniAD checkout `cache/bench2drivezoo-vad`, no compiled op needed); needs cv2 (adapters/tcp.ensure_deps) and einops.

## SSR (PeidongLi/SSR, nuScenes, navigation-guided sparse scene tokens) - ready for GPU sanity

```bash
ROVER=ssr bash gpu_jobs/mars-three/download_weights.sh   # Google Drive ssr.pth, exactly 401,048,428 B; the script prints its sha256 (no published digest)
MODE=sanity ROVER=ssr python3 gpu_jobs/mars-three/infer.py   # strict 583/583 match, size check, sha256 logged; any missing / unexpected / wrong-shape key aborts
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=ssr python3 gpu_jobs/mars-three/infer.py
```

ssr.pth was NOT downloaded here (401 MB, ~2.3 GB free). Same method as LAW: the Drive usercontent URL answers HTTP Range (206), so
`ckpt_shapes/ssr.json` holds the 583 tensor names / shapes (`img_backbone` 318, `img_neck` 4, `pts_bbox_head` 225, `latent_world_model`
24, `tokenfuser` 12), the pickle globals (safe for `weights_only=True`) and the checkpoint meta (SSR_e2e.py, epoch 12, iter 42204). The model
built from SSR's own `SSR_head.py` / `SSR_transformer.py` / `tokenlearner.py` / `modules/*` (loaded unmodified from the pinned checkout) has
exactly those 583 names and shapes (test_ssr.py). `SSRHead.__init__` is a DETRHead constructor (losses, assigners); the adapter does not run
it: `HeadShell` holds the head's tensors under the head's names via `SSRHead._init_layers` and calls `SSRHead.forward` unbound. SSR's
registries are shadow registries swapped into the merged builders only while the model is built. On the GPU the adapter (1) stops unless
the file is exactly 401,048,428 B, (2) prints the sha256 (record it from the first run), (3) matches the checkpoint against the model AND the
committed index and raises with the names on any mismatch (also in MODE=sanity). `MultiScaleDeformableAttnFunction` is replaced by the merged
mmcv's pure-torch MSDA (chunked) in SSR's modules, so no compiled op is needed (CUDA is used if available).

Fairness, from the code: `SSRHead.forward(mlvl_feats, img_metas, prev_bev, only_bev, ego_his_trajs, ego_lcf_feat, cmd)` never reads
`ego_his_trajs` / `ego_lcf_feat` (`ego_his_encoder=None`, `ego_lcf_feat_idx=None` in this checkpoint's config; the ego decoder input is
`embed_dims` only). The vehicle-state input is the 18-value `can_bus` in the metas (BEV shift of the previous BEV and `can_bus_mlp`),
which is the rover's own simulated pose / motion, the same as `vad`. Everything else is the six cameras, the camera calibration and the
3-way command (`cmd` picks 1 of 3 output modes and the navigation embedding). No target point, route or centreline value exists in
`SsrNet.forward`, `preprocess` or the metas. test_ssr.py: AST of `preprocess` (reads `ego["command"]`, `["can_bus_frames"]`, `["gravity"]`
only), a spy on the metas dict (the head reads `can_bus`, `lidar2img`, `img_shape`), and the POISON TEST: the ego dict handed to the adapter
holds garbage `target_point`, `route`, `centreline_offset`, `lateral_error`, `goal`, `velocity`, `acceleration`, `history`, `lidar` and raises
on any read outside the three allowed keys; the plan is bit-identical to the clean one. (Moving the CAN bus or the images changes the plan,
as it should.) Temporal: one call replays a fresh 3-keyframe queue (2 previous + current, 0.5 s apart, VAD's way, state reset per call): the
previous frames only build the BEV (`only_bev=True`), the CAN-bus translation / angle deltas follow `SSR.forward_test`. Rig: six nuScenes
cameras at 640x360 (K x 0.4, padded to 640x384). Output: 6 x 0.5 s offsets for the commanded mode -> cumsum, LiDAR frame -> NAVSIM ego (VAD
lever arm); `heading_source="derived_tangent"`. A random-weight CPU forward takes about 6 s (8 cores). The detection / map / action-MLN
branches stay in the checkpoint (loaded, strict) but the test-time plan does not use their outputs. Open the SSR adapter in its own
process (LAW and SSR both install mmdet / mmcv alias modules).

## SparseDrive (swc-17/SparseDrive, nuScenes, sparse instance banks + motion planner) - ready for GPU sanity

```bash
ROVER=sparsedrive bash gpu_jobs/mars-three/download_weights.sh   # GitHub release sparsedrive_stage2.pth, exactly 1,033,678,905 B; the script prints its sha256 (no published digest)
MODE=sanity ROVER=sparsedrive python3 gpu_jobs/mars-three/infer.py   # strict 1324/1324 match, size check, sha256 logged, anchor placeholders asserted overwritten
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=sparsedrive python3 gpu_jobs/mars-three/infer.py
```

sparsedrive_stage2.pth was NOT downloaded here. Its size answers a HEAD request (1,033,678,905 B) and the release asset honours HTTP Range,
so `ckpt_shapes/sparsedrive.json` holds the 1324 tensor names / shapes (`img_backbone` 318, `img_neck` 16, `depth_branch` 6, `head` 984),
the pickle globals (safe for `weights_only=True`; the file also carries `optimizer`, dropped after the load) and the meta. The model is built
from the official `SparseDrive` detector and heads of the pinned checkout (sparsedrive_small_stage2.py) with every loss / sampler cfg set to
None; 86.1 M parameters. The k-means anchors (`data/kmeans/*.npy` are not released) are built as NaN placeholders; the load asserts they
were NaN, that the checkpoint holds every one, and that after the strict load each is finite and equal to the checkpoint tensor.
`flash_attn` is not installed: `adapters/sparsedrive_ops.py` provides the three functions SparseDrive imports (plain fp32 softmax
attention per varlen segment; equals torch MultiheadAttention to 1.8e-7 with and without a key-padding mask). The CUDA
`DeformableAggregation` is replaced by a pure-torch op (grid_sample, with the kernel's border rule; matches a scalar port of the kernel to
5e-7). Both run on CUDA as plain torch.

Fairness, from the code and the tests: the model receives the six cameras, `projection_mat`, `image_wh`, the timestamps, `T_global` /
`T_global_inv` (from the rover's own pose: pos / yaw / pitch / roll only) and `gt_ego_fut_cmd` (the 3-way command; `argmax` picks the plan
branch). `ego_status` is a loss target and is never built. The ego anchor's velocity is the model's own previous `plan_status[..., 6]`
(test_sparsedrive.py hooks `prepare_planning` / `cache_planning` and checks it frame by frame), never the rover's velocity. POISON TEST:
the ego dict and every pose snapshot hold garbage target / route / centreline / velocity / acceleration / yaw rate and raise on any read
outside `command` / `can_bus_frames` and pos / yaw / pitch / roll; the plan is bit-identical. Temporal: VAD-style replay, every call resets
the instance banks and runs the last 4 keyframes 0.5 s apart (the official run carries the banks across the scene; this is the logged
approximation). Output: `final_planning` 6 x 0.5 s (collision-rescored mode of the commanded branch), LiDAR frame -> NAVSIM ego (VAD lever
arm), `heading_source="derived_tangent"`; extras log the mode scores, each branch's best end point and the model's own velocity estimate.
A random-weight CPU forward takes about 12 s per call (4 frames, 8 cores). Open the SparseDrive adapter in its own process (it installs
mmcv / mmdet / flash_attn alias modules).

## EgoStatusMLP (NAVSIM blind baseline)

```bash
ROVER=ego_mlp bash gpu_jobs/mars-three/download_weights.sh   # autonomousvision/navsim_baselines ego_status_mlp_seed_0.ckpt (6,518,594 B), sha256 checked
MODE=sanity ROVER=ego_mlp python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=ego_mlp python3 gpu_jobs/mars-three/infer.py
```

A control, not a camera model: `EgoStatusMLPAgent` asks for no sensors (`SensorConfig.build_no_sensors`) and applies
8-512-512-512-24 ReLU MLP to velocity(2), acceleration(2), driving command(4) (that order). `RoverSpec.cams` is `()`,
so nothing is rendered for it; the sanity `blank_camera` and `markers` tests report "info (no cameras)". Weights: HF
`autonomousvision/navsim_baselines` (Apache-2.0, revision a0680685), seed 0, epoch 49, step 133000, 8 tensors loaded
strictly. Output 8 x 0.5 s (x, y, heading), NAVSIM ego frame. Runs on CPU in about 1 s per lap (it is tiny, so the GPU adds
nothing; `EGO_MLP_DEVICE=cuda` forces it). Anything a camera model scores above this number is not coming from the ego
status and the turn command alone. CPU results on this box (not committed, out/): sanity pass (determinism, mirror, command
order left > straight > right); turn lap stuck at 22.0 m of 946.4 m.

## PRIX (KTH-RPL, camera only)

```bash
ROVER=prix bash gpu_jobs/mars-three/download_weights.sh   # maciejw94/prix512 shared512.ckpt (448,338,133 B), sha256 checked
MODE=sanity ROVER=prix python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=prix python3 gpu_jobs/mars-three/infer.py
```

Code: KTH-RPL/prix branch `prix` @7e71545 (MIT, sparse clone of `navsim/` into `cache/prix`; the default branch only has a
README). Weights: HF `maciejw94/prix512` (revision 4adf1dc7, MIT card). `shared512.ckpt` is the checkpoint whose 442
tensors match the repo's default model (CaRT dim 512) name for name and shape for shape (strict load); `shared256.ckpt`
(384,932,053 B) would need `TransfuserBackboneShared(shared_cart_dim=256)` and is not used. ResNet-34 image encoder, a
shared CaRT transformer over four feature levels, then the DiffusionDrive truncated-diffusion head (20 anchors, 2 DDIM steps).
Same camera feature as LTF / DiffusionDrive (l0 | f0 | r0 stitched to 1024x256), status = command(4), velocity(2),
acceleration(2); output 8 x 0.5 s (x, y, heading), NAVSIM ego frame; `torch.manual_seed(0)` per call (the diffusion noise).
LiDAR: the official feature builder computes a `lidar_feature` and the model passes it on, but `TransfuserBackboneShared
.forward(self, img, *_)` discards it and the checkpoint has no LiDAR tensor. The adapter feeds a zero placeholder and
`test_prix.py` shows the plan is bit-identical when it is replaced by random numbers. diffusers 0.30.3 comes from
`cache/dddeps` (shared with DiffusionDrive). NAVSIM-v1 PDMS 87.8 (README). CPU on this box (not committed, out/): sanity
pass 6/6 (65 s), turn lap off_road at 20.0 m of 946.4 m (108 s). RAM about 2 GB.

## DrivoR (valeoai, camera only)

```bash
ROVER=drivor bash gpu_jobs/mars-three/download_weights.sh   # GitHub release model_weights, drivor_Nav1_train_only_85k_25epochs.ckpt (305,525,829 B), sha256 checked
MODE=sanity ROVER=drivor python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=drivor python3 gpu_jobs/mars-three/infer.py
python3 gpu_jobs/mars-three/test_drivor.py    # strict 467/467 load + deterministic forward on CPU (about 1.5 GB RAM)
```

Code: valeoai/DrivoR @fc6e5aa1 (Apache-2.0; sparse clone of `navsim/` into `cache/DrivoR`, 58 MB). Needs timm, einops, safetensors
and PyYAML (all on Kaggle); pytorch_lightning is stubbed (the repo's logger only wants `rank_zero_only`). No timm download:
the checkpoint holds the whole DINOv2 ViT-S (`lora_vit.*`, including the 1 x 3936 x 384 position embedding) next to the LoRA
matrices, so `pretrained=False` and 467/467 tensors load strictly. timm >= 1.0.2x rejects the repo's bare `timm/<arch>` model
name (the repo pins 1.0.15); the adapter strips the prefix.

Checkpoint choice. The release `model_weights` has three NAVSIM files with identical tensor names and shapes (467 each):
`drivor_Nav1_train_only_85k_25epochs.ckpt` (NAVSIM v1, the 85k navtrain samples only, 25 epochs, README PDMS 93.1;
used), `drivor_Nav1_25epochs.pth` (the README's evaluation file; its training split is not stated) and
`drivor_Nav2_10epochs.pth` (NAVSIM v2 target, navtrain 85k, 10 epochs, README EPDMS 48.3, 305,522,875 B, sha 6d909158...).
Used the first one because it is explicitly navtrain-only, so it is trained on the same data as the other navtrain rovers
(the architecture comparison needs that), the repo's own evaluation path is NAVSIM v1, and the 4-way command interface is
unchanged between the two. The Nav2 file is a valid like-for-like alternative (also navtrain-only): swap the file name and
sha in `registry.py`. The `scaling` files add synthetic SimScale data and are not comparable.

Inputs (the official feature builder `drivor_features.py`), all camera + own status + command:
  image   (1, 4, 3, 672, 1148)  cam_f0, cam_b0, cam_l0, cam_r0 (the builder's order), each whole 1920x1080 frame resized to
                                 1148x672 and ImageNet-normalised. Rendered here directly at 1148x672 (NAVSIM rig).
  status  (1, 1, 11)             ego_pose (0, 0, 0 in its own frame), velocity(2), acceleration(2), command(4). The model reads
                                 `ego_status[:, -1]` only (`full_history_status: false`), so no history.
No LiDAR (`lidar_pc: []`, no LiDAR tensor in the checkpoint), no target / goal / route point, nothing from the centreline.
The feature builder also returns `cam_K` and `world_2_cam`; the model never reads them (test_drivor.py checks the source).
Output: 64 proposals x 8 poses (x, y, heading), 0.5 s apart, NAVSIM ego frame; the plan is the proposal with the highest
combined predicted PDM score. Deterministic (eval mode, no sampling). 40.8M parameters, epoch 23 (25-epoch run), PL 2.5.4.
Licence: code Apache-2.0; the release assets carry no separate licence; trained on NAVSIM (nuPlan / OpenScene data terms).

CPU on this box (not committed, out/): `MODE=sanity` determinism pass, blank_camera pass, straight_road pass (end
x 14.7, y +1.0 m), markers pass (4 cameras), mirror warn (the plan is not left-right symmetric: straight 2.1 m, bend 5.0 m end
error), command_flip warn at rest only (left - right 0.22 m while parked; straight and bend pass with 1.4 m and 2.6 m).
16 forwards in 48 s (about 3 s each on 8 cores), peak RSS about 1 GB. The turn lap was not run here.

## DiffusionDrive (hustvl, NAVSIM)

```bash
ROVER=diffusiondrive bash gpu_jobs/mars-three/download_weights.sh   # hustvl/DiffusionDrive diffusiondrive_navsim_88p1_PDMS (730 MB), sha256 checked
MODE=sanity ROVER=diffusiondrive python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=diffusiondrive python3 gpu_jobs/mars-three/infer.py
```

Code: hustvl/DiffusionDrive at 9b52ed0e (MIT), agent `navsim/agents/diffusiondrive` (config `diffusiondrive_agent`,
`latent: False`). Checkpoint `diffusiondrive_navsim_88p1_PDMS` from HF `hustvl/DiffusionDrive` (revision 8e3cc29c,
sha256 008ffc39...; the HF card says "Non-commercial license"), README navtest PDMS 88.1, 60.7M parameters, epoch 99,
step 16700. `adapters/diffusiondrive.py` builds the official `V2TransfuserModel` (ResNet-34 image + LiDAR encoders,
truncated-diffusion `TrajectoryHead`) and loads 763/763 tensors strictly, plan anchors (20 x 8 x 2) included; the
ImageNet init download is skipped. `diffusers==0.30.3` (+ `huggingface_hub==0.24.7`) is pip-installed `--no-deps` into
`cache/dddeps` on first use (the repo does not pin it); torch is not touched. Inference = the official
`compute_trajectory` path: `forward_test` (truncated noise at t=8 around the anchors, 2 DDIM steps, best-scored
mode). The noise is unseeded upstream; here `torch.manual_seed(0)` before every call, so forwards are reproducible.
Inputs: `camera_feature` = the ltf stitch (1024x256), `lidar_feature` = the official `_get_lidar_feature` on the
current cloud (z < 100 m, points above 0.2 m, 2D histogram 256 x 256 over +-32 m, cap 5, / 5, 1 channel),
`status_feature` = command(4), velocity(2), acceleration(2). Output: 8 poses (x, y, heading) 0.5 s apart, NAVSIM ego
frame (identity to_plan). Each call logs `lidar_points`, `lidar_bev_cells`, `lidar_bev_sum` and `agents_above_0.5`.

LiDAR (the deviation to read first). There is no camera-only or latent NAVSIM DiffusionDrive: the checkpoint's
LiDAR encoder takes a real 1-channel BEV and the agent requests the LiDAR sensor. A zero BEV is not an honest input
(it says "nothing above the ground anywhere"). So `lidar.py` ray-casts the NAVSIM MergedPointCloud geometry into the
same Mars scene the cameras see (terrain + solids, `Renderer._march`): five sensors (3 x 40 rings, 2 x 20 rings,
~110k rays, 0.4 deg azimuth, 250 m range) with mount poses, ring elevations and per-ring azimuth coverage fitted to a
real stationary NAVSIM frame (OpenScene mini log 2021.06.28.16.29.11_veh-38_01415_01821, token 1de570a38c5050fb;
every real return lies within 0.25 deg of a synthesized ray of its ring; flat-ground ring ranges within 4%). Points are
in the ego frame like the real cloud (lidar2ego is identity). Not modelled: intensity, motion distortion, dropouts,
noise. Every call keeps the cloud's digest in provenance and saves `<tag>_stepNN_lidar_bev.png` next to the camera
PNGs. Sanity adds `lidar_zero` (info): the same frames with an empty cloud, to show how much the plan leans on the
LiDAR. Known risk: on Mars, terrain that rises more than 0.2 m above the ego's ground plane (the road climbing ahead,
banks at the sides) lands in the "above" histogram exactly as obstacles would; at the spawn about 5.6k of 65k BEV
cells are set. That is reported, not tuned away.

Memory (FP32): weights 0.24 GB, inputs tiny; about 1-2 GB with the renderer. CPU forward 0.15 s. The LiDAR scan is
one extra ray-march of ~110k rays per call (~2.7 s on CPU, cheap on GPU). Like ltf, diffusiondrive has no baked
hellas.json slot and starts on the centreline 16 m before the finish posts (= `SAME_START=1`).

## TCP (Bench2Drive, CARLA)

**Skipped (2026-12-09): do not run.** Sudesh rejected the CARLA target point as unfair: it tells the model where the
route is relative to the rover, which no NAVSIM rover gets. The code stays for the record. The target point is only
computed when a rover's `route_target` is `"carla"` (tcp only): the NAVSIM rovers' ego status is unchanged (command,
velocity, acceleration, history), and their replan interval stays 8 rows / 4 s.

```bash
ROVER=tcp bash gpu_jobs/mars-three/download_weights.sh   # rethinklab/Bench2DriveZoo tcp_b2d.ckpt (319 MB), sha256 checked
MODE=sanity ROVER=tcp python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=tcp python3 gpu_jobs/mars-three/infer.py
```

Code: Thinklab-SJTU/Bench2DriveZoo branch `tcp/admlp` at 8a08b078 (`TCP/model.py`, `team_code/tcp_b2d_agent.py`;
TCP is OpenDriveLab/TCP, NeurIPS 2022, re-trained on Bench2Drive by the authors' lab). The original OpenDriveLab/TCP
never released weights (issue #11). Checkpoint `tcp_b2d.ckpt` from HF `rethinklab/Bench2DriveZoo` (revision 140aea58,
sha256 e6573ff1...; HF card apache-2.0, the GitHub repo LICENSE is CC BY-NC-ND 4.0), epoch 59, step 52560, 26.6M
parameters, 288/288 tensors loaded strictly (the ImageNet init download is skipped). `opencv-python-headless` is
pip-installed `--no-deps` into `cache/tcpdeps` only if `cv2` is missing (Kaggle has it).
Inputs = the agent's `tick` + `run_step`: image = CAM_FRONT_LEFT[:, :1400] | CAM_FRONT[:, 200:1400] |
CAM_FRONT_RIGHT[:, 200:] after a cv2 JPEG q20 round trip, bilinear to 900x256, ImageNet-normalised (bit-exact against
the agent's own code in `test_tcp.py`); state = speed / 12, target point (2), CARLA command one-hot (6).
- speed: forward body speed (m/s).
- target point: `route.carla_target_point`, Bench2Drive's `downsample_route(50)` (a point every 52 m with 1 m hops)
  + `RoutePlanner(4 m, 50 m)` on the Hellas centreline, anchored at the finish line, at the GNSS mount 1.4 m behind
  the origin, CARLA axes (x forward, y right). It is a route point in the ego frame, so its lateral value moves with
  the rover's offset from the centreline, as in CARLA. Same in every ROUTE_CMD mode.
- command: NAVSIM left -> LEFT, right -> RIGHT, straight / unknown -> LANEFOLLOW (Hellas has no junctions; CARLA's
  STRAIGHT means "straight through a junction").
Output: `pred_wp`, 4 waypoints 0.5 s apart (2 s), x forward / y right -> NAVSIM (x, -y), heading from the path tangent
(`derived_tangent`). The control head (39 discrete actions) and TCP's PID blend are not used; each call logs the
control head's argmax as `model_control_unused` for the record only.
Replan interval = min(4 s, plan horizon): TCP's plan ends at 2 s, so it is called every 2 s (4 rows) and the whole
2 s plan is held; `PLAN_HOLD` above 4 is refused for tcp (it would park the rover on its last waypoint). NAVSIM rovers
are unchanged (8 rows, 4 s).
Memory (FP32): weights 0.1 GB, CPU sanity peak RSS 0.97 GB including the renderer. Rendering is three 1600x900 cameras
per call (~7 s per camera on CPU, cheap on GPU). Like ltf, tcp has no baked hellas.json slot and starts on the
centreline 16 m before the finish posts (= `SAME_START=1`).

## GoalFlow (YvanYin/GoalFlow, CVPR 2025)

**Skipped (2026-12-09): needs LiDAR.** Both released checkpoints (`goalflow_navi_epoch_99-step_132500.ckpt` 1.98 GB,
`goalflow_traj_epoch_54-step_18260.ckpt` 2.28 GB; code @411fdbda) are V2-99 image + ResNet-34 LiDAR TransFuser
fusion models: the LiDAR BEV is a required input of both the goal-point (navi) and the trajectory model, and there is
no camera-only checkpoint. Simulating LiDAR for it was ruled out, so no adapter was written. (The navi checkpoint's
keys also do not match the released code's module names, `_transfuser_model`, GitHub issue #37.) The downloaded files
stay in `range-plans/goalflow/` until Sudesh decides; nothing for GoalFlow is in this repo.

## VAD (hustvl/VAD, nuScenes VAD-Base)

```bash
ROVER=vad bash gpu_jobs/mars-three/download_weights.sh   # Google Drive VAD_base.pth (707 MB, gdown), sha256 checked
MODE=sanity ROVER=vad python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=vad python3 gpu_jobs/mars-three/infer.py
```

Code: hustvl/VAD @1688c4b1 (Apache-2.0), config `projects/configs/VAD/VAD_base_stage_2.py`; checkpoint `VAD_base.pth`
from the README's Google Drive link (id 1FLX-4LVm4z-RskghFbxGuYlcYOQmV5bS, 707,221,363 bytes, sha256 4086547b...; no
licence stated beyond the repo's), epoch 12, 1062/1062 tensors loaded strictly, 58.4M parameters. Why this checkpoint
and not Bench2DriveZoo's CARLA VAD: in this config no ego status reaches the planner (`ego_his_encoder=None`,
`ego_lcf_feat_idx=None`), the CAN bus only aligns the temporal BEV, and the 3-way command only picks one of three
planned trajectories; no target point, goal or route point exists anywhere in its inputs.
Runtime: the merged pure-Python `mmcv` of Thinklab-SJTU/Bench2DriveZoo (branch `uniad/vad` @498c1f79, CC BY-NC-ND 4.0;
its VAD head / transformer / spatial cross-attention files are line-identical to hustvl's), sparse-checked-out to
`cache/bench2drivezoo-vad` (~11 MB, only `mmcv/`). Nothing is pip-installed and nothing is compiled: compiled
extension modules and dataset/eval-only imports are empty stubs (listed in the adapter info), the deformable attention
is mmcv's own PyTorch version on CPU and GPU, run in 2048-query chunks (bit-identical; one piece needs ~6 GB).
Inputs, as the official test pipeline + `VAD.forward_test` build them (details in `adapters/vad.py`):
- images: 6 cameras, RGB normalised (mean 123.675/116.28/103.53, std 58.395/57.12/57.375), padded 720 -> 736;
  lidar2img = K x 0.8 @ inv(cam2ego) @ lidar2ego of the real n015 sample (`registry.NUSCENES_RIG`,
  `NUSCENES_LIDAR2EGO`), checked against the renderer's own projection in `test_vad.py`.
- temporal BEV: each call is a fresh 4-keyframe scene (3 previous frames + the current one, 0.5 s apart), run through
  `forward_test` in order, so prev_bev and the ego-motion deltas are built exactly like inside an official scene; the
  state is reset between calls (deterministic, no dependence on earlier calls).
- can_bus (18): the rover's own simulated pose and motion only (`infer.EgoTrack.can_frame`): world position (x, -z,
  height), body quaternion (yaw, pitch, roll), body acceleration + Mars gravity as an accelerometer would read it,
  yaw rate, body velocity, patch angle. Only vad gets it (`RoverSpec.ego_can_bus`); NAVSIM rovers' ego is unchanged.
- command: NAVSIM right -> Right, left -> Left, straight / unknown -> Straight (VAD's own labels: |x| >= 2 m at 3 s).
Output: `ego_fut_preds[command]`, 6 offsets 0.5 s apart (3 s) of the LiDAR mount in the LiDAR frame, cumulated ->
lidar2ego -> moved back 0.944 m to the rear axle along the path tangent (segments under 0.25 m keep the previous
heading) -> NAVSIM ego (x, y, `derived_tangent` heading). All three branch end points, agent / map counts and CUDA
peak memory are logged per call. Replan interval = min(4 s, 3 s) = 6 rows.
Memory (FP32): weights 0.23 GB in RAM, CPU peak RSS ~3.4 GB (one 4-frame call ~100 s on 8 CPU threads). On a T4 the
same path should be well under 16 GB (see the sanity json's `cuda_max_mem_gib`). Not modelled: the nuScenes car's own
body in the cameras. Like ltf, vad has no baked hellas.json slot and starts 16 m before the finish posts.

## UniAD (OpenDriveLab/UniAD, nuScenes UniAD-B stage 2)

```bash
ROVER=uniad bash gpu_jobs/mars-three/download_weights.sh   # curl: uniad_base_e2e.pth (996,345,538 B) + motion_anchor_infos_mode6.pkl (5 KB)
MODE=sanity ROVER=uniad python3 gpu_jobs/mars-three/infer.py
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=uniad python3 gpu_jobs/mars-three/infer.py
```

Needs `torchvision` (the DCN) and `casadi` (pip, `--no-deps`, installed into `cache/uniaddeps` by the adapter if missing,
~280 MB; the planner's collision post-process, the paper's setting). Nothing else is installed or compiled.
Licences: code and README-stated assets Apache-2.0 (OpenDriveLab/UniAD; checkpoint on its v1.0.1 GitHub release, no
separate weight licence stated, but trained on nuScenes, whose data licence is CC BY-NC-SA 4.0); runtime library
Bench2DriveZoo `uniad/vad` is CC BY-NC-ND 4.0 (same as VAD). Research use only; Sudesh decides.
Code: config `projects/configs/stage2_e2e/base_e2e.py` from OpenDriveLab/UniAD `main` @532fc330 (v1.0 code that the
v1.0.1 weights were trained with; sparse clone of `projects/configs`, `cache/uniad`). Weights `uniad_base_e2e.pth`
(release v1.0.1: R101, avg L2 0.90 m, collision 0.29 %, 131.8M parameters; 2457/2457 tensors checked strictly by name
and shape, the adapter also checks the size and logs the sha256 in `adapter_info`) + `motion_anchor_infos_mode6.pkl`
(release v1.0, sha256 45761de4...). Model code: the merged pure-Python `mmcv` of Bench2DriveZoo (`uniad/vad` @498c1f79,
`cache/bench2drivezoo-vad`, shared with vad) which carries UniAD's heads; the config's `PerceptionTransformer` is renamed
`UniADPerceptionTransformer` there, and its seg-head `get_bboxes` (metric-only lane masks; the library version crashes
without the stuff head) is stubbed: the motion / occupancy / planning heads read the seg head's `args_tuple` only.
Compiled ops replaced exactly: DCNv2 by `torchvision.ops.deform_conv2d` (checked against a transcription of the mmcv
kernel), deformable attention by mmcv's PyTorch version plus the CUDA kernel's own indexing for the seg head
(`adapters/vad.py cuda_kernel_layout`: the module has 4 levels on a 1-level BEV map and the kernel reads flat memory
as 1 level; the released weights were trained that way; checked against a scalar transcription of the kernel).
Inputs, as the official dataset + `UniAD.forward_test` build them (details in `adapters/uniad.py`):
- images: 6 cameras, BGR minus mean (103.53, 116.28, 123.675), std 1, padded 900 -> 928; lidar2img from the real n015
  calibration (`registry.NUSCENES_RIG`), checked against the renderer in `test_uniad.py`.
- temporal state: each call is a fresh 3-keyframe scene (the stage-2 training clip), 0.5 s apart, through `forward_test`
  in order (tracks, prev BEV and the SDC query carried inside the call, everything reset between calls: deterministic).
  A call is 3 full forwards.
- can_bus (18) + l2g_t / l2g_r_mat + time: the rover's own simulated pose and motion only (`EgoTrack.can_frame`; the
  tracker moves its track queries with the ego motion). `RoverSpec.ego_can_bus` is now set for vad and uniad only.
- command: NAVSIM right -> Right (0), left -> Left (1), straight / unknown -> Forward (2); the planner embeds it.
No target / goal / route point and no ground truth is passed anywhere; all planning is the model's own forward pass.
Output: `planning_head` `sdc_traj`, 6 absolute positions 0.5 s apart (3 s) of the LiDAR mount in the LiDAR frame (after the
collision post-process; the shift it made is logged), converted like vad (lever arm 0.944 m back along the path tangent,
`derived_tangent` heading). Replan interval = min(4 s, 3 s) = 6 rows. Not modelled: the nuScenes car's body in the cameras.
Cost: a 3-frame call took 178 s on 8 CPU threads (random weights, plumbing check only), 4.1 GB peak RSS; render 18 images
at 1600x900 per call. Like ltf, uniad has no baked hellas.json slot and starts 16 m before the finish posts.

## Turn-lap results (ROUTE_CMD=turn, same start, Mars finish; as of 2026-12-10; `public/traces/hellas-laps.json`)

Along-route progress in metres (need_m 946.364). These 17 laps were run with the OLD rules (constant 1.35 m/s^2 off-road drag that full throttle could not beat, and a stop after 30 s off-road or 0.5 m of progress in 30 s), so every one ended `off_road` or `stuck` with the rover at v = 0 and throttle 1. They are superseded by the "Lap policy" rerun below. All stopped off_road unless marked stuck.

| rover | turn-lap progress_m |
|---|---|
| hydra_mdp (camera only, GTRS img-only checkpoint) | 398 |
| sgdrive | 84 |
| djepa | 30 |
| ltf | 30 |
| recogdrive | 30 |
| uniad | 28 |
| ipad | 26 |
| vad | 22 |
| gtrs_dense (camera only) | 76 (off_road) |
| drivor | 44 (stuck) |
| ego_mlp (blind) | 22 (stuck) |
| prix | 22 (off_road) |

Skipped: DiffusionDrive and GoalFlow (need LiDAR), TCP (CARLA target point, unfair), WoTE (needs LiDAR, not attempted).

## Lap policy (2026-12-10): laps no longer end for simulator reasons

Audit of why every turn lap ended at 12-398 m (code at 9bc156d):

- Every lap ended with the rover at v = 0, applied throttle 1.0, 60 rows (30 s) off-road, and the model's plan unchanged
  (same frame, same plan: a consequence, not a cause). Off-road drag was a constant 1.35 m/s^2, bigger than full-throttle
  acceleration off-road (aMax = max(0.45, 0.3 * 3.71) = 1.11; 0.45 * 1.11 = +0.50), so a wheel over the lane edge could
  never drive back, and `stuck` / `off_road` fired 30 s later. That is a sim bug, not a model failure.
- Fix (`f9e9ed1` ported): off-road drag = ramp(0 at the lane edge, 1 at 5 m beyond) * (0.2 + 0.033 |v|), in `plant.ts` and
  `mars_scene.py` (parity-checked), and `infer.plant_action` adds the same term back. On-road physics is unchanged
  (`test_plant_offroad.py` on-road bit-identical check; oracle laps at 3.5 m/s are identical before and after).
  A rover at rest, 2 m or more past the lane edge, at full throttle straight at the road now climbs back in 21 of 24 test
  spots (0 of 24 before). The berm (0.28 m ridge at the lane edge, slope up to 0.74 m/s^2) is real terrain and still stops
  a rover that sits at its foot below ~1.5 m/s; that is not changed.
- New stop rules, one place: `lap_policy.py` (`STALL_S` 30, `STALL_ACCEL_MPS2` 0.1, `IMMOBILE_S` 90, `IMMOBILE_M` 1, `BOUNDARY_M` 25;
  env names override for diagnostics). A lap ends only at `finished`, `stalled` (at rest for 30 s and the held plan asks for
  no forward acceleration: the model chose to stop), `immobile` (never left a 1 m disc for 90 s although it was commanded
  to go: physically blocked), `out_of_bounds` (more than 25 m from the centreline) or `max_steps`. Off-road and stone
  contact are events: `mars_<rover>_turn.json` has `lap_events` (policy, `off_road_rows`, `off_road_s`,
  `max_dist_from_centreline_m`, `solid_contact_rows`, `events` list with step, t, s, traveled, lateral) and the manifest
  has `off_road_s`, `max_dist_from_centreline_m`, `solid_contact_rows`.
- The centreline oracle (diagnostic, not a rover) stalled at 1.5-2 m/s near s = 542-584 m: not slope, rolling
  resistance or the inverter. A solid stone (r = 1.04 m) sits on the centreline at s ~ 560; the blind oracle grinds into it for
  5 s and is shoved aside. Without solids it finishes at 1.0, 1.5, 2 and 3.5 m/s. With a lateral dodge around the stone it
  finishes at 1.5, 2 and 3.5 m/s. At 3.5 m/s it glances off the stone. Stones and pits in the lane are hazards by design.
- Controller note (unchanged on purpose): `plant_action` treats a target behind the nose (x < 0) as "brake, steer 0", since the
  plant cannot reverse and yaw needs speed. After a collision turns a rover more than 90 degrees away, a held plan can leave
  it standing; the plan is replaced at the next call (every 4 s), so for a model this only lasts until then. Letting the
  controller drive toward a target behind was tried and made the oracle orbit in circles, so it was reverted.

Rerun every turn lap (one rover per GPU job, Kaggle; same command shape as above, `paid=0`):

```bash
cd /kaggle/working && rm -rf range && git clone https://github.com/sudeshgm/range.git
cd range && git checkout generic-adapters && git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=<rover> bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
ROUTE_CMD=turn MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py 2>&1 | tee -a /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```

Order (cheapest per model call first, so the new rules are checked early): ego_mlp, djepa, hydra_mdp, prix, ltf, gtrs_aug,
gtrs_dense, drivor, recogdrive, ipad, law, gtrs_dp, sgdrive, ssr, sparsedrive, uniad, vad.
Wall time is dominated by the ray-march render and the forward (seconds per call from the old manifests: ego_mlp 0,
djepa 6, hydra_mdp 7, prix 7, ltf 8, gtrs_aug 8, gtrs_dense 9, drivor 10, recogdrive 10, ipad 12, law 13, gtrs_dp 14,
sgdrive 20, ssr 39, sparsedrive 52, uniad 53, vad 69); the sim itself is ~14 ms per 0.5 s row on CPU. A lap that finishes at an
average 3.5 m/s is 541 rows = 68 calls; the `MAX_STEPS` cap is 2481 rows = 311 calls.

## Woods lap (RANGE_WORLD=underwood), hydra_mdp, SETUP=v2

The second scene. `RANGE_WORLD=underwood` selects `mars/underwood.json` (778.2 m loop, finish posts at s = 48, start 16 m
before them on the centreline, g = 9.81, half-width 4.5 m) and the woods camera renderer (woods_scene.py). Everything that
reads the course (route commands, warm start, progress, finish, lap policy, MAX_STEPS = 2 x length / 1.5 m/s = 2076 rows)
already follows the world; only the output names were Hellas-only. A woods run adds `_underwood` to every key and file:
`hydra_mdp_openscene_v2_underwood` in `mars_<tag>.json`, `frames/<tag>_step*.png`, `manifest.rovers.<tag>`,
`run_meta_<tag>.txt`, and the traces go to `out/trace_v2_underwood.json` (v1: `trace_underwood.json`). Hellas names and files
are unchanged and a woods lap never reads or writes the Hellas traces. Commands (openscene 20 m / 2 m, centreline frame) from
the same start: RIGHT 0-26, STRAIGHT 28-232, RIGHT 234-296, STRAIGHT 298-376, RIGHT 378-444, STRAIGHT 446-656, RIGHT 658-778
(RIGHT 36 %, no LEFT). Camera frames come from headless Chrome (woods_three.py); WOODS_RENDERER=torch is the fallback.

```bash
cd /kaggle/working && rm -rf range && git clone https://github.com/sudeshgm/range.git
cd range && git checkout generic-adapters && git log -1 --format=%H > /kaggle/working/commit.txt
pip install -q playwright && python3 -m playwright install --with-deps chromium
ROVER=hydra_mdp bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
cd gpu_jobs/mars-three && RANGE_WORLD=underwood python3 woods_three_timing.py 12 2>&1 | tee -a /kaggle/working/gpu_job.log
cd ../.. && SETUP=v2 RANGE_WORLD=underwood MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp \
  python3 gpu_jobs/mars-three/infer.py 2>&1 | tee -a /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```

## New adapters from Idea Creator's top-10 list (2026-12-12; range_100_models_20261212.md)

Built on CPU only (no GPU run yet), one adapter per commit. Every one: cameras + ego status (+ the turn-level command)
only, no LiDAR, no target / goal / route point; strict weight load (all tensors matched); the model's own trajectory is
followed by the existing tracker (nothing here computes a control). Lap command (Hellas, SETUP=v3), one rover per Kaggle job:

```bash
cd /kaggle/working && rm -rf range && git clone https://github.com/sudeshgm/range.git
cd range && git checkout generic-adapters && git log -1 --format=%H > /kaggle/working/commit.txt
ROVER=<rover> bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=<rover> python3 gpu_jobs/mars-three/infer.py 2>&1 | tee -a /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```

### ZTRS (woxihuanjiangguo/ZTRS, RL-only Hydra) - ROVER=ztrs

Code: woxihuanjiangguo/ZTRS @50a52f26 (Apache-2.0; NVlabs/GTRS + navsim/agents/ztrs), official class
`ztrs.hydra_model.HydraRLModel` with ztrs_vov.yaml. Weights: HF Zzxxxxxxxx/ZTRS ztrs_vov.ckpt (revision ec9216f1,
958,286,509 B, sha256 26d45c0e...3415, epoch 12, step 3120). Strict 801/801 (800 + the stored 16384-trajectory
vocabulary, == traj_final/16384.npy). Trained on NAVSIM navtrain by RL only (EPO on rule-based PDM rewards, no imitation).
Rig / inputs / plan = hydra_mdp's: l0 | f0 | r0 stitch 2048x512, status = command(4) + velocity(2) + acceleration(2), plan
40 x 0.1 s vocabulary argmax (ZTRS score: 0.05 log softmax(rl) + PDM sub-scores). Two choices, both in adapters/ztrs.py:
vocabulary 16384 (the checkpoint's own, the yaml and the paper default; docs/ztrs_inference.md's navhard command swaps in
traj_final/8192.npy, a different set); ec_target=False (with the yaml's no_cond=True the previous-frame pass only fills the
unused prev_trajs output; test_ztrs.py shows all 14 outputs identical with ec_target=True fed another previous frame).
diffusers is not needed (dp_model.diff_traj is loaded from the pinned source alone). CPU (box under load, 4 threads):
load 4.8 s, 49.8 s per call, peak RSS 9.9 GB (CUDA's fused SDPA keeps the 16384-token self-attention small on the T4,
as for hydra_mdp). `python3 gpu_jobs/mars-three/test_ztrs.py` (ZTRS_CPU_FORWARD=1 for the real checkpoint).

### DriveSuprim (William-Yao-2000/DriveSuprim, V2-99) - ROVER=drivesuprim

Code: William-Yao-2000/DriveSuprim @80fe792d (Apache-2.0), official `drivesuprim_model.DriveSuprimModel` with
drivesuprim_agent_vov.yaml (training=false; the yaml's inference block: model=teacher, use_first_stage_traj_in_infer=false).
Weights: HF alkaid-2000/DriveSuprim model_ckpt/drivesuprim_vov.ckpt (revision bd58ece0, 1,370,514,646 B, sha256
4be6312f...9467, epoch 9, step 13300). The checkpoint is a DINO-style SSLMetaArch (student + EMA teacher, 846 tensors
each); official inference runs the teacher, loaded strictly 846/846 (its stored 8192-trajectory vocabulary is the file
traj_final/test_8192_kmeans.npy plus EMA float drift <= 0.0007 m; the student copy equals the file exactly). Trained on
NAVSIM navtrain (README EPDMS 86.0, NAVSIM v2). Rig / inputs = hydra_mdp's: l0 | f0 | r0 stitch 2048x512, status =
command(4) + velocity(2) + acceleration(2). Plan: 40 x 0.1 s = final_traj, the best of the top-256 first-stage vocabulary
trajectories re-scored by the 3-layer refinement decoder (DRIVESUPRIM_PLAN=first_stage gives the first-stage argmax; both
are computed and their end-point gap is logged). Import-time stand-ins only (mmcv BaseModule / mmdet registry, unused
EVA / InternImage / Swin / DAViT classes); none changes a weight or the vov computation. CPU (4 threads): load 1.7 s
(mmap), 4.7 s per call, peak RSS 4.2 GB. `python3 gpu_jobs/mars-three/test_drivesuprim.py` (DRIVESUPRIM_CPU_FORWARD=1
for the real checkpoint).

### SimScale DiffusionDrive, camera only (OpenDriveLab/SimScale) - ROVER=simscale_dd

Code: OpenDriveLab/SimScale @07c3305c (Apache-2.0) navsim/agents/diffusiondrive (hustvl's DiffusionDrive with
latent=True: the LiDAR branch reads a learned constant `lidar_latent`, no LiDAR input; SimScale's feature builder
stitches l0 | f0 | r0 at 2048x512 = hydra_mdp's rig and stitch). Weights: HF dataset OpenDriveLab/SimScale
SimScale_ckpts/DiffusionDrive/diffusiondrive_sim_navtest.ckpt (243,596,717 B, sha256 c8cdb6c5...1d24), strict 764/764
(hustvl's 763 + lidar_latent; the 20 plan anchors equal SimScale's traj_final/kmeans_navsim_traj_20.npy). Trained on
NAVSIM navtrain + SimScale's simulated pseudo-expert scenes (README EPDMS 85.9 on NAVSIM v2 navtest). Status =
command(4) + velocity(2) + acceleration(2). Plan 8 x 0.5 s (truncated diffusion, 2 DDIM steps, seed 0 per call as for
diffusiondrive). Needs diffusers 0.30.3 in cache/dddeps (the diffusiondrive adapter's ensure_deps). CPU (4 threads): load
0.8 s, 0.41 s per call, peak RSS 1.4 GB. `python3 gpu_jobs/mars-three/test_simscale_dd.py` (SIMSCALE_DD_CPU_FORWARD=1 for
the real checkpoint).

### DiffusionDrive on nuScenes (hustvl/DiffusionDrive branch nusc) - ROVER=diffusiondrive_nusc

Code: hustvl/DiffusionDrive @ae54fd87 (branch nusc, MIT), projects/configs/diffusiondrive_configs/
diffusiondrive_small_stage2.py: SparseDrive's trunk (ResNet-50 + FPN, sparse detection and map instance banks, six
cameras at 704x256, 4-frame temporal replay) with DiffusionDrive's truncated-diffusion planning head
(V13MotionPlanningHead: the command's plan anchors noised to a truncated step, 2 DDIM steps, then rescored). Weights: HF
hustvl/DiffusionDrive diffusiondrive_nusc_stage2.pth (1,104,646,785 B, sha256 632eb413...f203), strict 1434/1434 (the
file also holds optimizer state, ignored). Trained on nuScenes (train split). Inputs are sparsedrive's (adapters/
sparsedrive.py, reused unchanged): six cameras, calibration, the rover's own pose + timestamps (ego can-bus) and the
3-way command; no target point. Plan 6 x 0.5 s x, y (heading from the path tangent). torch.manual_seed(0) before every
forward (diffusion noise). CPU (4 threads, box shared with other jobs): load 21 s, 187 s per call (4-frame replay),
peak RSS 2.1 GB. `python3 gpu_jobs/mars-three/test_diffusiondrive_nusc.py` (DDNUSC_CPU_FORWARD=1 for the real
checkpoint).

### CLAP-AD on LTFv6 (clap-ad/clap-ad, NAVSIM checkpoint) - ROVER=clapad

Code: clap-ad/clap-ad @207cc22a (MIT; lead/ = LEAD's TransFuser v6, plus 3rd_party/navsim_workspace/navsimv2.2
carla_transfuser_agent.py, the official NAVSIM agent). Weights: HF clap-ad/clap-ad-ltfv6-navsim model_0060.pth
(475,697,248 B, sha256 30bfab05...03a1) + config.json (sha256 00064182...c322), strict 1349/1349. Trained on NAVSIM
navtrain only (config use_navsim_data, use_carla_data false; model card: NAVSIM v2.2 navhard two-stage EPDMS 38.0).
LTF mode: the LiDAR branch reads a fixed x/y positional grid built inside the backbone, never a sensor; use_tp /
previous / next target points all false. Rig: l0 | f0 | r0 | b0, uncropped, each 480x270 (= 1920x1080 / 4, the
feature builder's resize), stitched 1920x270, JPEG quality 30 encode + decode as the feature builder does. Inputs:
command(4), |velocity|, |acceleration| (the agent passes norms). Output: the CLAP-AD path (48 points, 1 m apart, CARLA
y-right, flipped to NAVSIM y-left by the agent's own code) + speed-bin safety scores -> the agent's traj_from_clapad
(soft safe speed, 0.7 / 1.4 m/s^2 ramp from the current speed, 8 points 0.5 s apart), executed from the agent file's
source. Plan 8 x 0.5 s x, y; the heading is the path tangent (the agent's own headings are its tangent times
hand-tuned LQR factors, not a model output). Import-time stand-ins only when missing (carla, agents.navigation,
numba, torchmetrics, jaxtyping / beartype annotations). Precision: bf16 autocast only on GPUs with native bf16,
otherwise fp32 (T4: fp32). CPU (4 threads, shared box): load 2.7 s, 0.4-1.0 s per call. Repo cloned sparse
(lead/ + the two agent files, ~114 MB). `python3 gpu_jobs/mars-three/test_clapad.py` (CLAPAD_CPU_FORWARD=1 for the real
checkpoint).


### VeteranAD+ (LogosIntelligenceLab/VeteranAD, iPad-based) - ROVER=veteranad

Code: LogosIntelligenceLab/VeteranAD @5f4efb5d (navsim/agents/pad; "Perception in Plan", AAAI 2026, arXiv 2508.11488;
the 2025-12 VeteranAD+ release built on Kguo-cs/iPad). iPad's PadModel (ResNet-34 image encoder on b0 | f0 | l0 | r0,
4 proposal refiners, 20 proposals x 8 poses, PDM-score scorer) + VeteranAD's lift-splat BEV (the encoder's own ResNet
features of f0, l0, r0 through the camera intrinsics / extrinsics) and autoregressive perceive-plan decoder that
refines the proposals; plan = the refined proposal with the best predicted PDM score. Weights: Google Drive
VeteranAD.ckpt (README link, id 1yCTnnkZeF1oCxNSL8fjV2zcDMCYflLEA, 502,575,236 B, sha256 aedde4a2...e03d, epoch 17),
strict 771/771 (the ImageNet ResNet-34 file the encoder loads first is skipped; the checkpoint overwrites it).
Trained on NAVSIM navtrain (README PDMS 91.1 navtest). Rig and inputs = the ipad adapter's (768x432 per camera, pad to
448, ego_status = pose 0 + velocity + acceleration + command) + status(8) + the f0 / l0 / r0 intrinsics (f 1545 px x
0.4) and sensor2lidar extrinsics of the rendered rig + future_egomotion = 0 (official value with one frame). No
LiDAR, no target point. Plan 8 x 0.5 s x, y, heading. Needs iPad's deps (mmcv 1.7.2 source, mmdet 2.28.2; ensure_ipad_deps)
and runs on CPU fp32 like ipad (mmcv's compiled ops are not built). CPU (4 threads, shared box): load 5.6 s, ~10.6 s
per call. Repo cloned sparse (navsim/ only, 11 MB). `python3 gpu_jobs/mars-three/test_veteranad.py`
(VETERANAD_CPU_FORWARD=1 for the real checkpoint).

### SimScale GTRS-Dense (OpenDriveLab/SimScale) - ROVER=simscale_gtrs

Code: OpenDriveLab/SimScale @07c3305c (navsim/agents/gtrs_dense; SimScale, arXiv 2511.23369). GTRS-Dense: V2-99-eSE
(VoVNet) image encoder on the hydra_mdp 2048x512 stitch (l0 | f0 | r0) + ego status, a transformer that scores a fixed
vocabulary of 16384 trajectories (40 x 0.1 s) with 7 PDM sub-score heads + imitation; plan = the best-scored vocabulary
trajectory. Weights: HF dataset OpenDriveLab/SimScale SimScale_ckpts/GTRS_Dense/gtrs_dense_vov_sim_reward_navtest.ckpt
(332,348,155 B, sha256 df64a02c...9091288; the vocabulary is stored in the checkpoint), strict 796/796. Trained on NAVSIM
navtrain + SimScale's simulated pseudo-expert scenes with the reward-based data (README EPDMS 84.8 navtest, the best
navtest GTRS-Dense variant). Rig and inputs = hydra_mdp's (status = command(4) + velocity(2) + acceleration(2)); no
LiDAR, no target point. Plan 40 x 0.1 s x, y, heading. CPU: strict 796/796 weights, 48-83 s per call on a loaded 8-core box (4 threads), peak 9.6 GB RAM.
`python3 gpu_jobs/mars-three/test_simscale_gtrs.py` (SIMSCALE_GTRS_CPU_FORWARD=1 for the real checkpoint).

### SimScale LTF, camera only (OpenDriveLab/SimScale) - ROVER=simscale_ltf

Code: OpenDriveLab/SimScale @07c3305c (navsim/agents/transfuser; SimScale, arXiv 2511.23369). NAVSIM's Latent
TransFuser (latent=True: a learned constant replaces the LiDAR BEV, no LiDAR input) regressing 8 poses, re-trained on
NAVSIM navtrain + SimScale's simulated pseudo-expert scenes on SimScale's 2048x512 stitch. Weights: HF dataset
OpenDriveLab/SimScale SimScale_ckpts/LTF/ltf_sim_navtest.ckpt (224,560,669 B, sha256 9c1a1765...2c69), strict 669/669.
README EPDMS 84.4 navtest. Rig and inputs = hydra_mdp's 2048x512 rig + status = command(4) + velocity(2) +
acceleration(2); no LiDAR, no target point. Plan 8 x 0.5 s x, y, heading. CPU: strict 669/669 weights, 2.3-4.5 s per call (4 threads).
`python3 gpu_jobs/mars-three/test_simscale_ltf.py` (SIMSCALE_LTF_CPU_FORWARD=1 for the real checkpoint).

### LTFv7 (wjl2244/BeyondDrive) - ROVER=ltfv7

Code: wjl2244/BeyondDrive @f0c6abe7 (navsim/agents/transfuser). NAVSIM's Latent TransFuser (latent=True: a learned
constant replaces the LiDAR BEV, no LiDAR input) with BeyondDrive's delta-trajectory head (use_delta_traj=True, the
official scripts/evaluation/run_evaluation_transfuser.sh settings) and negative-sample training on NAVSIM navtrain.
Weights: Google Drive LTFv7-PDMS_89.841.ckpt (README link, id 1ctVDgZf5yAr0oHiUKUe0CSOWWv3fRdZA, 223,716,515 B, sha256
ae772b36...d3da7, epoch 37), strict 669/669. README PDMS 89.8 (NAVSIM v1 navtest). Rig and inputs = the ltf adapter's
(l0 | f0 | r0 cropped, 1024x256 stitch; status = command(4) + velocity(2) + acceleration(2)); no LiDAR, no target point.
Plan 8 x 0.5 s x, y, heading. CPU: strict 669/669 weights, 1.6-2.5 s per call (4 threads).
`python3 gpu_jobs/mars-three/test_ltfv7.py` (LTFV7_CPU_FORWARD=1 for the real checkpoint).


### openpilot (comma.ai driving_supercombo.onnx) - ROVER=openpilot

Code and weights: commaai/openpilot @64dce15d (MIT), openpilot/selfdrive/modeld/models/driving_supercombo.onnx (LFS, 69,699,274 B,
sha256 586696c9...0840c; fetched from media.githubusercontent.com by download_weights.sh, kind url_file). onnxruntime CPU (pip
install onnxruntime), about 30 ms per model step on 4 CPU threads, no GPU needed for the model. Plain zero-shot: a recurrent 20 Hz
model with NO speed, route, goal or map input. Cameras: road and wide-road, as the model's own virtual pinholes (512x256, f 910 px
and 455 px; registry renders exactly those, no resampling). RoverSpec.sub_hz=20: infer.py renders and hands the adapter every 20 Hz
frame since the last call (10 per 0.5 s replan, the first call gets a constant-velocity pre-roll), the adapter steps the model once
per frame; the last step's plan (33 points to 10 s, device frame x fwd / y right / z down) is converted to NAVSIM ego poses of the
rear axle at 0.5 .. 4.0 s. Cost per call is dominated by rendering ~20 x 2 camera frames (CPU smoke: 122 s of render for 3 calls;
a Kaggle T4 renders far faster, expect a few seconds per call). The turn command is NOT fed by default (OPENPILOT_DESIRE=none);
OPENPILOT_DESIRE=command sends LEFT / RIGHT as openpilot's own turnLeft / turnRight desire pulse (the same signal its UI gives). Env: OPENPILOT_RHD=1
(right-hand traffic), OPENPILOT_THREADS. Training data: comma fleet driving logs (the mix of this checkpoint is not published).
GPU Bot: ROVER=openpilot bash gpu_jobs/mars-three/download_weights.sh, then
  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=openpilot python3 gpu_jobs/mars-three/infer.py
Tests: python3 gpu_jobs/mars-three/test_openpilot.py (OPENPILOT_CPU_FORWARD=1 for the real ONNX).

### RAP-DINO (vita-epfl/RAP, DINOv3-H+) - ROVER=rapdino (NAVSIM) and ROVER=rapdino_waymo (Waymo)

Code: vita-epfl/RAP @5fd8630a (navsim/agents/rap_dino). Checkpoints: HF Lanl11/RAP_ckpts (Apache-2.0, not gated):
RAP_DINO_navsimv1.ckpt (3,936,976,557 B, sha256 4823cc6c...baf4da; NAVSIM navtrain + RAP rasterization-augmented views, epoch 17) and
RAP_DINO_waymo_seed1.ckpt (10,618,394,439 B incl. optimizer state, sha256 3e8a884e...a796f; NAVSIM-pretrained, fine-tuned on Waymo Open
Dataset E2E, 11 epochs / 264 steps). 956.8 M parameters, 926 tensors, identical shapes in both (verified from the checkpoint headers with
HTTP range requests, no download). 4 cameras (b0 f0 l0 r0) -> DINOv3-H+/16 -> 64 proposals x 10 poses (0.5 s) refined by 4 BEV-former
decoders -> learned PDM-style scorer, argmax = plan. Inputs: cameras, ego_status = pose (0) + velocity + acceleration + command one-hot
(left, straight, right, unknown). No LiDAR (commented out in the official builder), no goal / route / text. Plain zero-shot.
rapdino: iPad's exact NAVSIM rig (768x432 padded to 448). rapdino_waymo: Waymo's FRONT_LEFT / FRONT / FRONT_RIGHT / REAR at 0.4 x 1920x1280
(rear 1920x886 padded) with an APPROXIMATE rig (Waymo calibration is licence-gated; UNVERIFIED, see registry.py comment).
Deviations (adapters/rapdino.py docstring): the gated facebook/dinov3 repo is never contacted (the checkpoint already holds the backbone;
it is rebuilt from DINO_CONFIG and matches 926/926 tensors), mmcv's compiled deformable-attention op is replaced by its own pure PyTorch
function, nuplan is stubbed. Deps (auto-installed by ensure_deps, pinned to the Kaggle torch / numpy): mmengine, mmcv-lite==2.1.0,
mmdet==3.3.0, transformers>=4.56,<5 (5.x breaks the key names), shapely, scipy, matplotlib, pycocotools, terminaltables, timm.
Run download_weights.sh BEFORE infer.py (ensure_deps downgrades huggingface_hub to 0.36 for transformers, the hf CLI step needs >= 1.0).
Expected VRAM: 3.8 GB fp32 weights + activations, about 6-7 GB; T4 about 2-4 s per call (UNMEASURED on a GPU; CPU runs end to end).
GPU Bot:
  ROVER=rapdino_waymo bash gpu_jobs/mars-three/download_weights.sh
  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=rapdino_waymo python3 gpu_jobs/mars-three/infer.py   (and ROVER=rapdino)
Tests: python3 gpu_jobs/mars-three/test_rapdino.py (RAPDINO_CPU_FORWARD=1: the real architecture, random weights, one CPU forward).

### ViRA-Diffusion (OpenDriveLab/ViRA, DiffusionDrive + DINOv3 alignment) - ROVER=vira

Code: OpenDriveLab/ViRA @1b8eb654 (Apache-2.0); its diffusiondrive agent code is byte-identical to SimScale's, so the adapter reuses
simscale_dd's rig (2048x512 stitch), status (command, velocity, acceleration), plan (8 x 0.5 s) and forward. Checkpoint: HF
OpenDriveLab-org/ViRA ViRA_Diffusion.ckpt (819,889,356 B, sha256 004aff86...ffd55, not gated, epoch 99, NAVSIM navtrain only). 962 tensors
= the 764 of the model + 198 training-only DINOv3 teacher tensors (_backbone.spatial_forcing.*), dropped explicitly; strict 764/764. Camera
only (latent LiDAR). README: 92.3 EPDMS NAVSIM v2 navtest. Needs diffusers 0.30.3 (adapters.diffusiondrive.ensure_deps). Expected VRAM < 2 GB.
GPU Bot: ROVER=vira bash gpu_jobs/mars-three/download_weights.sh, then SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=vira python3 gpu_jobs/mars-three/infer.py
Tests: python3 gpu_jobs/mars-three/test_vira.py.


### Batch 2 (16 Dec 2026): Argus+, Alpamayo 2 Edge, B1 mirror-tied, Alpamayo 1.5, SimWAM Waymo RL / IL

Rulings (Sudesh, 16 Dec 00:31 IST): "Constant straight-ahead goal and navigation text are both fine" (route, target and
centreline-derived points stay banned); "A mirror-symmetric architecture counts as in the model". All zero-shot except the B1
head (trained on public OpenScene mini only). Opt-in ROVER names; nothing else changes. VRAM / time figures below are ESTIMATES
(not measured on a GPU) unless marked CPU.

ROVER=argus_plus (valeoai/Argus @b85aed61, Apache-2.0). DINOv2-B/14-reg4 + LoRA encoder, flow-matching trajectory head trained by
self-play RL in simulation; encoder aligned on PhysicalAI-AV / NuRec and nuPlan views. Weights: GitHub release v1.0.0
argus_dinov2_vitb14.pth (93,230,101 B) + timm vit_base_patch14_reg4_dinov2.lvd142m (346,344,168 B). Inputs: NAVSIM f0/b0/l0/r0 at
1148x672, ego block (speed, acceleration), and the named constant ARGUS_CONSTANT_GOALS = (40,0,0), (60,0,0), (80,0,0) m ahead in
the box-centre frame (the release's own no-route default), logged every call. No command input (logged only, command_used=False).
Plan 10 x 0.3 s, box centre -> rear axle. Est. < 3 GB VRAM, < 1 s/call on a T4. Tests: test_argus_plus.py (ARGUS_CPU_FORWARD=1: real weights on CPU).

ROVER=alpamayo2_edge (NVlabs/alpamayo2-edge @02f55a7a; HF nvidia/Alpamayo2-Edge, not gated, 2.65 B params, 5.3 GB bf16). Six
cameras x 22 frames at 10 Hz (sub_hz=10), 20 ego poses, navigation text from adapters/nav_text.py ONLY: LEFT "Turn left", STRAIGHT
"Go straight", RIGHT "Turn right" (unknown -> "Go straight"); no distances, nothing from the route; the exact string is in each
call's provenance (nav_text_exact). Plan 64 x 0.1 s. Camera rig = unverified pinhole stand-ins (PhysicalAI-AV calibration is gated).
transformers==5.17.0 pinned in place by adapters/pins.py (omegaconf 2.3.0 / hydra-core 1.3.2 / antlr4 4.9.3: the TupleConfig
meta-build fix). Est. 8-12 GB VRAM; default A100-only in run_all_local.py. Tests: test_alpamayo2_edge.py (ALPAMAYO_META_CHECK=1:
the official model built on the meta device matches the 907 checkpoint tensors, no weight download).

ROVER=mirror_tied (B1, Idea Creator's range_iter/r4_b1_mirror_spec_20261216.md). Frozen DINOv2 ViT-S/14 (timm @4610ca14, 88,240,510 B)
on the ltfv7 stitch and its horizontal flip + one shared head, symmetrised in forward() (odd in lateral by construction; control arm
= untied). ltfv7 cameras, status = command + velocity + acceleration, 8 x 0.5 s. The head (cache/weights/mirror_tied/head.pt,
format mirror_tied-v1, or MIRROR_TIED_HEAD) comes from the Kaggle kernel below; run_all_local.py skips the lap (skip-weights) until it
is placed. MIRROR_TIED_CHECK=1 logs the oddness residual. probe_grid.py now takes ROVER (default hydra_mdp: old results reproduce;
output folder suffix _<rover>). < 1.5 GB VRAM.
Go/no-go kernel (GPU Bot only, ~2 T4-h, public OpenScene v1.1 mini downloaded INSIDE Kaggle from HF, nothing from our scenes):
  python3 gpu_jobs/mars-three/kaggle_b1/build_kernel.py      # rebuilds kaggle_b1/kernel/ (test_kaggle_b1.py checks it is current)
  edit "id" in kaggle_b1/kernel/kernel-metadata.json to <kaggle user>/b1-mirror-tied-gonogo, then: kaggle kernels push -p gpu_jobs/mars-three/kaggle_b1/kernel
Three arms: A = symmetric S0, B = symmetric S1 (camera-space homography recovery labels), C = untied control S1; results.json
holds the five offline checks per arm (oddness, command order, straight bias, restoring, overturn ratio) and head_<arm>.pt.

ROVER=heading_mem_d1 (D1 v2, Idea Creator's range_iter/r5_designs_20261216.md D1 + REVISION v2; D3 dropped by Sudesh 16 Dec).
B1's frozen DINOv2-S trunk, ltfv7 stitch + flip, mirror-tied head (heading_mem_model.py) plus a heading-memory token: the adapter keeps a
recurrent state that integrates ego yaw rate (ego["can_bus_frames"][-1]["yaw_rate"], ego_can_bus=True) and speed since the last command
change and resets on a change. Intended heading: STRAIGHT = heading at the onset; LEFT/RIGHT = onset heading + a turn prior of 10 deg/s
that SATURATES at 45 deg (4.5 s), after which the intended heading is the 50/50 blend of the capped prior and the measured heading, so a
RIGHT that persists for minutes never asks for an unbounded turn. Token = heading error, offset from the intended line, sin/cos of the
heading change, time since onset (capped 30 s), speed, |intended heading|; mirror-consistent (yaw rate and LEFT/RIGHT swap). Logged per
call in the trace as extra "heading_mem". Inputs: cameras, command, velocity, acceleration, yaw rate. No route / goal / centreline.
Head: cache/weights/heading_mem_d1/head.pt (format heading_mem_d1-v1, or HEADING_MEM_HEAD) by hand from the kernel's head_D1.pt; trunk
shared with mirror_tied (ROVER=heading_mem_d1 bash download_weights.sh fetches it into cache/weights/mirror_tied/). Skip-weights until placed.
Go/no-go kernel (GPU Bot only, ~1.6 T4-h, hard cap 115 min, public OpenScene v1.1 mini inside Kaggle, nothing from our scenes):
  python3 gpu_jobs/mars-three/kaggle_d1/build_kernel.py      # rebuilds kaggle_d1/kernel/ (test_kaggle_d1.py checks it is current)
  edit "id" in kaggle_d1/kernel/kernel-metadata.json to <kaggle user>/d1-heading-mem-gonogo, then:
  kaggle kernels push -p gpu_jobs/mars-three/kaggle_d1/kernel --accelerator NvidiaTeslaT4
Arms: D1 = full (memory, pairwise restoring gain at 1 s, LEFT > STRAIGHT > RIGHT hinge 1.5 m at 4 s, road-cue dropout on 50 % of frames,
perturbations +-1/2/4 m and +-5/10 deg applied to view AND memory, long-command augmentation), ND = D1 without road-cue dropout, B = B1 arm B
equivalent. results.json: road-visible / road-masked restoring, command spread and order, ADE vs B, first-second-after-switch ADE, and a
GO / NO-GO / KILL verdict per arm (also printed in log.txt); rc file (0 ok, 1 error, 3 time cap hit = INCOMPLETE).
Tests: test_heading_mem_d1.py (properties + adapter with a random head), test_kaggle_d1.py (CPU smoke incl. the built kernel on fake shards).

ROVER=alpamayo15 (NVlabs/alpamayo1.5 @36aeb4c5; HF nvidia/Alpamayo-1.5-10B, 22.2 GB bf16 in 5 shards; also reads the GATED
nvidia/Cosmos-Reason2-8B config/tokenizer: accept its licence and set HF_TOKEN first; setup() checks and stops with a clear message).
Four cameras x 4 frames at 10 Hz, 16 ego poses, plan 64 x 0.1 s. Navigation text EMPTY by default (ALPAMAYO_NAV=none);
ALPAMAYO_NAV=command sends the same fixed strings as alpamayo2_edge. transformers==4.57.1 pinned in place. ALPAMAYO_ATTN=auto|sdpa|flash_attention_2.
Est. 28-34 GB VRAM, a few s/call on an A100. A100-only.

ROVER=simwam_waymo_rl / simwam_waymo_il (H-EmbodVis/SimWAM @1433ee7e, MIT; base Wan2.2-TI2V-5B). RL-tuned and the supervised control;
12.04 GB each + Wan2.2 VAE safetensors (1.41 GB, ModelScope) + Waymo stats json; first run computes the fixed-prompt T5 context ONCE
with umt5-xxl (~11 GB download on the A100 machine, cached). One front camera (unverified Waymo-FRONT stand-in) squashed to 480x512,
state [vx, vy, ax, ay, command one-hot], 20 XY points at 0.25 s, heading from the path tangent. transformers==4.49.0 pinned in place.
Est. 20-26 GB VRAM, several s/call on an A100. A100-only.

Note: the pins switch transformers inside the shared venv for that rover's process; each adapter re-pins its own version at setup().
A100 (Sudesh, run-all; DEFAULT_A100_ONLY = alpamayo15, simwam_waymo_rl, simwam_waymo_il, alpamayo2_edge):
  bash gpu_jobs/mars-three/run_all_local.sh plan
  bash gpu_jobs/mars-three/run_all_local.sh run --only 'alpamayo2_edge.*,alpamayo15.*,simwam_waymo_rl.*,simwam_waymo_il.*'
  single lap: ROVER=<r> bash gpu_jobs/mars-three/download_weights.sh; SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=<r> python3 gpu_jobs/mars-three/infer.py
GPU Bot (Kaggle T4): ROVER=argus_plus bash gpu_jobs/mars-three/download_weights.sh, then
  SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=argus_plus python3 gpu_jobs/mars-three/infer.py
Tests: test_argus_plus.py, test_alpamayo2_edge.py, test_mirror_tied.py, test_kaggle_b1.py, test_a100_adapters.py (stubbed forwards, no weights).
