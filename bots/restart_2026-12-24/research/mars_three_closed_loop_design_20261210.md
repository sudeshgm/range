# Designing a correct, fair closed-loop test of pretrained end-to-end planners in a never-seen scene (mars-three)

*Prepared 10 Dec 2026 (Europe/Berlin) by Idea Creator, for Range Cpu Bot / Sudesh. Read-only research. No GPU jobs, pushes or paid APIs were used.*

**Repo state read:** `sudeshgm/range`, branch `generic-adapters`, commit `92cbe4cc975bf2b694e7e91ef3fec1669a953cef` (committed 10 Dec 2026, 18:40 CET). The read-only clone is at `/workspace/idea_creator/research/range_ro`. All line numbers below refer to that commit, folder `gpu_jobs/mars-three/`.

**Evidence I generated:**
- `analysis/lap_stats.py` and `analysis/speed_gap.py` (beside this file). They compute stats from the logged laps in `out/mars_*_turn*.json`, read-only.
- The command-profile computation in section 1.4, from `mars/hellas.json`.

**Tags used below:**
- **UNVERIFIED:** I could not confirm this from an opened source.
- **HYPOTHESIS:** my inference, still to be tested.

---

## TL;DR: key recommendations

1. **Use NAVSIM's exact command rule.** The rule (OpenScene `get_driving_command`) is: project the ego onto the route centreline, go **20 m further along the centreline**, and express that point **in the centreline's own frame at the projection, not the ego frame**. The command is LEFT/RIGHT if the lateral offset is **≥ +2 m / ≤ −2 m**, else STRAIGHT.
   - On Hellas this rule gives RIGHT on only 27.5 % of the loop. The default `ROUTE_CMD=turn` (30 m, 8°) gives RIGHT on 64.5 %.
   - The `TURN_LOOKAHEAD_M=15` profile that helped sgdrive and gtrs_dense is almost identical to NAVSIM's own rule (§1.4).
   - The nuScenes models' rule is speed-dependent: |lateral| ≥ 2 m at the 3 s future position. At the speeds the rovers actually reach (≤ 5 m/s), that rule says STRAIGHT everywhere on Hellas.
2. **Replan far more often.** Today the model is called once per 4 s (3 s for the nuScenes models) and the plan is held. That is NAVSIM's *one-shot* scoring protocol, not a closed loop; real closed-loop benchmarks query planners at about 10 Hz.
   - Use `PLAN_HOLD=1`, i.e. replan every 0.5 s. This is the native 2 Hz frame rate the models were trained on.
   - Track the latest plan with a 10 Hz LQR or pure-pursuit path tracker on a kinematic bicycle. Use the NAVSIM/nuPlan LQR parameters in §4.
3. **Separate physics from perception.** In the logs, throttle is saturated on 50–100 % of rows. Mean achieved speed is 0.4–3.5 m/s against planned 1.2–6.5 m/s. The controller's demanded acceleration averages 4–49 m/s².
   - The Mars plant gives at most about 1.2 m/s² of drive acceleration (g = 3.71, μ = 0.72). Run a Tier-0 "Earth kinematic bicycle" condition, with no grip or lag limits, before you judge any architecture.
4. **Warm-start every lap.** Start at a NAVSIM-typical speed (for example 5–8 m/s; the typical value is UNVERIFIED) with a consistent pose, velocity and image history, and score only after a NeuroNCAP-style warm-up.
   - Today every lap starts at v = 0, with four identical history poses and frames rendered at the spawn.
   - Replace the single 946 m lap with many short (about 150 m), Bench2Drive-style segments from several start poses. Report route completion, success rate and off-road time per segment.
5. **Fix the interface bugs in §8.**
   - djepa and sgdrive are still rendered on the legacy camera rig (0.42 m too low, no 1.45° pitch).
   - The nuScenes CAN-bus accelerometer gets Mars gravity (3.71) instead of the ~9.8 it was trained with. The global orientation and absolute heading also feed `can_bus_mlp`.
6. **Validate before you claim domain gap.**
   - Run each adapter, unchanged, on real NAVSIM/nuScenes frames and reproduce the published PDMS / L2. NeuroNCAP did exactly this real-vs-rendered check.
   - Then run a 2×2 of appearance (Mars vs asphalt) × road layout (14.8 m edge-lined road vs a 3.5–3.7 m lane with a centre line), plus camera-pose perturbations, an oracle command and a perfect-tracking replay.
7. **Note on the 384×205 figure.** It is only the size of the saved PNG previews. Models receive renders at their own native input geometry (`mars_scene.py:1241-1263`).
8. **Note on the failure pattern.** 18 of 20 logged turn laps first leave the road to the **right**, the inside of the right-hand bends. That points to over-turning, not under-turning, and fits points 1, 2 and 5.

---

## 0. Sources opened (all links verified on 10 Dec 2026)

**Papers (arXiv; the latest version listed on the abs page was read as HTML):**

| Short name | arXiv | Title (as on arXiv) | Latest version read |
|---|---|---|---|
| NAVSIM | [2406.15349](https://arxiv.org/abs/2406.15349) | NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking | v2 |
| Pseudo-sim (NAVSIM v2) | [2506.04218](https://arxiv.org/abs/2506.04218) | Pseudo-Simulation for Autonomous Driving | v3 |
| Bench2Drive | [2406.03877](https://arxiv.org/abs/2406.03877) | Bench2Drive: Towards Multi-Ability Benchmarking of Closed-Loop End-To-End Autonomous Driving | v3 |
| nuPlan | [2106.11810](https://arxiv.org/abs/2106.11810) | NuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles | v4 |
| PDM | [2306.07962](https://arxiv.org/abs/2306.07962) | Parting with Misconceptions about Learning-based Vehicle Motion Planning | v2 |
| HUGSIM | [2412.01718](https://arxiv.org/abs/2412.01718) | HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving | v1 |
| NeuroNCAP | [2404.07762](https://arxiv.org/abs/2404.07762) | NeuroNCAP: Photorealistic Closed-loop Safety Testing for Autonomous Driving | v4 |
| Bench2Drive-R | [2412.09647](https://arxiv.org/abs/2412.09647) | Bench2Drive-R: Turning Real World Data into Reactive Closed-Loop Autonomous Driving Benchmark by Generative Model | v1 |
| Ego-status | [2312.03031](https://arxiv.org/abs/2312.03031) | Is Ego Status All You Need for Open-Loop End-to-End Autonomous Driving? | v2 |
| AD-MLP | [2305.10430](https://arxiv.org/abs/2305.10430) | Rethinking the Open-Loop Evaluation of End-to-End Autonomous Driving in nuScenes | v2 |
| Hidden biases | [2306.07957](https://arxiv.org/abs/2306.07957) | Hidden Biases of End-to-End Driving Models | v2 |
| TransFuser | [2205.15997](https://arxiv.org/abs/2205.15997) | TransFuser: Imitation with Transformer-Based Sensor Fusion for Autonomous Driving | v1 |
| ST-P3 | [2207.07601](https://arxiv.org/abs/2207.07601) | ST-P3: End-to-end Vision-based Autonomous Driving via Spatial-Temporal Feature Learning | v2 |
| CIL | [1710.02410](https://arxiv.org/abs/1710.02410) | End-to-end Driving via Conditional Imitation Learning | v2 |
| Viewpoint robustness | [2309.05192](https://arxiv.org/abs/2309.05192) | Towards Viewpoint Robustness in Bird's Eye View Segmentation | v1 (abstract only) |
| RoboBEV | [2304.06719](https://arxiv.org/abs/2304.06719) | RoboBEV: Towards Robust Bird's Eye View Perception under Corruptions | v1 (abstract only) |

**Code (shallow clones or raw files; the commit is pinned where known):**
- NAVSIM: [autonomousvision/navsim @0a380a90](https://github.com/autonomousvision/navsim/tree/0a380a9063d7162ec93d0f51e9990ebac585f720)
- OpenScene: [OpenDriveLab/OpenScene @72860746](https://github.com/OpenDriveLab/OpenScene/tree/72860746787a67946bef07aa1f78bbbc6b20e445)
- VAD: [hustvl/VAD @1688c4b1](https://github.com/hustvl/VAD/tree/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8)
- UniAD: [OpenDriveLab/UniAD @609ee083](https://github.com/OpenDriveLab/UniAD/tree/609ee083ea51c3521c323f1279dfc4cee0e60467)
- Bench2DriveZoo: [Thinklab-SJTU/Bench2DriveZoo, branch `uniad/vad` @498c1f79](https://github.com/Thinklab-SJTU/Bench2DriveZoo/tree/498c1f799dd90faf840dedb3f0d3234ec2e567db)
- CARLA `PythonAPI/carla/agents/navigation/` from [carla-simulator/carla master](https://github.com/carla-simulator/carla/tree/master/PythonAPI/carla/agents/navigation) (fetched 10 Dec 2026; SHA not pinned)
- nuplan-devkit master: [docs/metrics_description.md](https://github.com/motional/nuplan-devkit/blob/master/docs/metrics_description.md) and [lqr_tracker.yaml](https://github.com/motional/nuplan-devkit/blob/master/nuplan/planning/script/config/simulation/ego_controller/tracker/lqr_tracker.yaml) (SHA not pinned)

**Not opened, so not used for any number:** the NAVSIM supplementary PDF, and the HUGSIM and NeuroNCAP code. The arXiv HTML of NAVSIM did not include the appendix. The OpenScene code is therefore the authority for the command rule.

---

## 1. The driving command: definition, frame, horizon and timing

### 1.1 NAVSIM v1/v2 (OpenScene/nuPlan): route-based, 20 m ahead, ±2 m, centreline frame

The rule is in OpenScene `DriveEngine/process_data/helpers/driving_command.py` ([L40-L100](https://github.com/OpenDriveLab/OpenScene/blob/72860746787a67946bef07aa1f78bbbc6b20e445/DriveEngine/process_data/helpers/driving_command.py#L40-L100)). `create_openscene_metadata.py` calls it once per frame (`driving_command = get_driving_command(ego_pose, map_api, roadblock_ids)`, L127) and stores the result in the pickle that NAVSIM reads.

```python
def get_driving_command(ego_pose, map_api, route_roadblock_ids, distance: float = 20, lateral_offset: float = 2):
    driving_command = np.zeros((4,), dtype=int)  # one-hot: (left, forward, right, unknown)
    ...
    current_progress = centerline.project(Point(*ego_pose.array))
    target_progress = current_progress + distance
    current_pose_array, target_pose_array = centerline.interpolate([current_progress, target_progress], as_array=True)
    target_pose_array = convert_absolute_to_relative_se2_array(StateSE2(*current_pose_array), target_pose_array[None,...])[0]
    if target_pose_array[SE2Index.Y] >= lateral_offset:   driving_command[0] = 1
    elif target_pose_array[SE2Index.Y] <= -lateral_offset: driving_command[2] = 1
    else:                                                   driving_command[1] = 1
```

What this code establishes:
- **Look-ahead:** 20 m of arc length along the route centreline of the current lane.
- **Threshold:** ±2 m lateral, with inclusive `>=` / `<=`.
- **Frame:** the target is expressed relative to `current_pose_array`, which is **the centreline pose at the ego's projection, not the ego pose**. The command therefore depends only on the route's shape, not on the ego's lateral offset or heading error.
- **Fallback:** if the route can't be corrected, the command is UNKNOWN (index 3).
- **Timing:** computed per frame at 2 Hz, with no hysteresis.

The NAVSIM docs agree ([docs/agents.md L79](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/docs/agents.md)): *"the driving command in NAVSIM is based solely on the desired route, and does not entangle information regarding obstacles and traffic signs … Note that the left and right driving commands cover turns, lane changes and sharp curves."*

How NAVSIM models read it: TransFuser/LTF feed `driving_command` raw as the first 4 entries of `status_feature` ([transfuser_features.py L45-L51](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/transfuser/transfuser_features.py#L45-L51)). The NAVSIM paper: *"we provide the navigation goal as a one-hot vector with three categories: left, straight, or right."*

What a 20 m / 2 m rule means geometrically: on a circular arc of radius R, the lateral offset after 20 m is about 20²/(2R) = 200/R. So **RIGHT fires only for R ≲ 100 m**, which is the "sharp curve" regime.

### 1.2 nuScenes models (VAD, UniAD, SSR, LAW, SparseDrive): the future ego position at +3 s, ±2 m, ego/LiDAR frame

**VAD** (`tools/data_converter/vad_nuscenes_converter.py`, [L431-L457](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/tools/data_converter/vad_nuscenes_converter.py#L431-L457), with `fut_ts=6` at L201):

```python
# drive command according to final fut step offset from lcf
if ego_fut_trajs[-1][0] >= 2:    command = np.array([1, 0, 0])  # Turn Right
elif ego_fut_trajs[-1][0] <= -2: command = np.array([0, 1, 0])  # Turn Left
else:                            command = np.array([0, 0, 1])  # Go Straight
```

**UniAD** (`projects/mmdet3d_plugin/datasets/data_utils/trajectory_api.py`, [L271-L279](https://github.com/OpenDriveLab/UniAD/blob/609ee083ea51c3521c323f1279dfc4cee0e60467/projects/mmdet3d_plugin/datasets/data_utils/trajectory_api.py#L271-L279); `planning_steps = 6` in `projects/configs/stage2_e2e/base_e2e.py` L56):

```python
elif planning_all[0, mask][-1][0] >= 2:  command = 0 #'RIGHT'
elif planning_all[0, mask][-1][0] <= -2: command = 1 #'LEFT'
else:                                    command = 2 #'FORWARD'
```

What this establishes:
- The command comes from **the ego's own recorded future position at the last planning step**: 6 keyframes × 0.5 s = **3 s**.
- It is measured in the current LiDAR frame, where x is to the right, with a **±2 m** threshold.
- It is therefore **speed-dependent and partly an oracle**: it encodes where the human actually went.
- The lateral offset at 3 s on an arc is about (3v)²/(2R) ≥ 2 m, i.e. **v ≥ √(4R)/3**. On Hellas's tightest bend (R ≈ 73 m) that is about 5.7 m/s. On the spawn bend (R ≈ 92–110 m) it is about 6.4–7 m/s.
- ST-P3 introduced this style of command for nuScenes ("we adopt the high level command including forward, turn left and turn right", [2207.07601](https://arxiv.org/abs/2207.07601)). The Ego-status paper ([2312.03031](https://arxiv.org/abs/2312.03031)) analyses L2 and collision separately for straight vs left/right commands, and shows these planners lean heavily on ego status (§3).

### 1.3 CARLA / Bench2Drive: a topological RoadOption plus a target point

CARLA's `RoadOption` enum ([local_planner.py L17-L29](https://github.com/carla-simulator/carla/blob/master/PythonAPI/carla/agents/navigation/local_planner.py)) has the values `VOID=-1, LEFT=1, RIGHT=2, STRAIGHT=3, LANEFOLLOW=4, CHANGELANELEFT=5, CHANGELANERIGHT=6`. The global route planner assigns turn decisions only at junction edges (`_turn_decision(..., threshold=math.radians(35))`). Ordinary road segments, curved ones included, are `LANEFOLLOW`.

The Bench2DriveZoo UniAD agent ([uniad_b2d_agent.py](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/498c1f799dd90faf840dedb3f0d3234ec2e567db/team_code/uniad_b2d_agent.py)) works as follows:
- It builds `RoutePlanner(4.0, 50.0, ...)` (L186). On every tick it runs `near_node, near_command = self._route_planner.run_step(pos)` (L288), i.e. the **next sparse route node** and its RoadOption.
- It sets `command -= 1` after mapping VOID to 4 (L347-L351).
- **Its PID controller also gets the route node as `local_command_xy`** (L354-L377) and steers toward it under some conditions ([pid_controller.py L71-L81](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/498c1f799dd90faf840dedb3f0d3234ec2e567db/team_code/pid_controller.py#L71-L81)): *"use target point if it has a smaller angle or if error is large"*.

So in Bench2Drive's own closed loop, route geometry reaches the vehicle **through the controller**, even for "command-only" models. That is stronger guidance than Sudesh's fairness rule allows.

Hidden biases ([2306.07957](https://arxiv.org/abs/2306.07957), Table 1, CARLA, their TransFuser reproduction):

| Conditioning | Augmentation | DS | RC | Route deviations |
|---|---|---|---|---|
| Discrete command | none | 32 ± 8 | 56 ± 12 | 0.86 |
| Discrete command | shift/rotation | 35 ± 3 | 54 ± 4 | 0.99 |
| Target point | none | 39 ± 9 | 84 ± 7 | 0.00 |

The authors' explanation: *"In unknown situations, TP conditioned methods extrapolate their waypoints towards target points. This periodically resets steering errors and is a form of implicit map based recovery."*

This matters for the interpretation. A **command-only, no-route-geometry test is intrinsically harder than any of the source benchmarks**. Lateral recovery must come from vision alone. Expect low completion even from good models, and compare models relative to each other and to the blind baselines.

### 1.4 What mars-three does now, and what it should do

Current code:
- `route.py:31-44` (`navsim4`, the default `ROUTE_CMD=route`) uses the centreline sample 10 × 2 m = 20 m ahead and ±2 m, but measures the lateral offset **in the ego frame** (`lx, lz` from `car.yaw`, origin `car.x, car.z`). OpenScene measures it in the centreline frame at the projection. The ego-frame version leaks the ego's lateral and heading error into the command, which amounts to lane-keeping coaching.
- `route.py:87-88, 143-160` (`ROUTE_CMD=turn`, used for every logged lap): heading change of the centreline over `TURN_LOOKAHEAD_M` = 30 m, threshold 8°. This rule is ego-independent (good) but is **not NAVSIM's rule**.

Profiles from the same start (spawn s ≈ 32 m), computed from `mars/hellas.json`:

| Rule | RIGHT segments (m from start) | Share of loop RIGHT |
|---|---|---|
| `turn`, 30 m / 8° (default) | 0–98, 264–574, 738–end | 64.5 % |
| `turn`, 15 m / 8° (`_la15`) | 0–28, 304–366, 486–548, 824–end | 27.7 % |
| **OpenScene exact** (20 m, ±2 m, centreline frame) | **0–28, 306–368, 488–550, 826–end** | **27.5 %** |
| nuScenes-style (3 s × v, ±2 m), v = 3 or 5 m/s | none | 0 % |
| nuScenes-style, v = 8 m/s | 0–72, 288–390, 462–564, 780–end | 46 % |

The local centreline radius over the first 130 m from the start grows from 92 m to 275 m. The loop's minimum smoothed radius is 73 m.

Consequences:
- **The la15 profile is, to within 2 m, NAVSIM's own command.** So "moving the RIGHT look-ahead to 15 m helped sgdrive (122→396 m) and gtrs_dense (76→330 m)" is best read as **"giving the NAVSIM models their training-distribution command helped"**, not as a tuning trick.
- **Why ltf did not change:** it leaves the road at about 28 m travelled (first off-road at traveled = 28 m, `analysis/lap_stats_out.jsonl`), exactly where the la15 profile switches RIGHT→STRAIGHT. It was already off-road before the two commands differed.
- **Hydra-MDP 402→330 m:** both laps are single deterministic runs from one start. Without multiple start poses this difference can't be called significant (§6).

**Recommendation:**
- Add `ROUTE_CMD=openscene`: a literal port of `get_driving_command` on the Hellas centreline, using the centreline-frame pose at the ego's projection. Use it as the default for all NAVSIM-trained rovers.
- For nuScenes-trained rovers, add `ROUTE_CMD=nusc3s`: the centreline point at arc length max(3·v, ε) ahead, lateral offset ±2 m. Use the centreline frame for fairness. Keep an ego-frame variant only as an ablation, because nuScenes labels are in the ego/LiDAR frame.
- Recompute at every model call. Keep no hysteresis, matching OpenScene.
- For the record, CARLA's equivalent on a junction-free loop is LANEFOLLOW everywhere. Nothing in the current roster consumes it, because TCP is skipped.

---

## 2. Cameras: intrinsics, extrinsics, resolution and FOV

| Rig | Image | Intrinsics | Horizontal FOV (computed) | Mount (ego frame) | What models use |
|---|---|---|---|---|---|
| NAVSIM / OpenScene, 8 cameras | 1920×1080 | fx = fy = 1545, cx = 960, cy = 560 (in 7980/8000 frames, per the repo's metadata scan, `registry.py:58`) | 63.7° (vertical 38.5°) | f0 at (1.656, −0.012, 1.523) m from the rear-axle origin, pitch 1.45° down; l0/r0 at yaw ±55° (`registry.py:60-64`) | TransFuser/LTF/Hydra/GTRS: `l0[28:-28, 416:-416] | f0[28:-28] | r0[28:-28, 416:-416]` → `cv2.resize(1024, 256)` ([transfuser_features.py L62-L71](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/transfuser/transfuser_features.py#L62-L71)). Hydra/GTRS use a 2048×512 stitch. |
| NAVSIM stitched front view | 4096×1024 → 1024×256 | as above | about 149° by my calculation: f0 ±31.9° plus l0/r0 crops of 38.8° each at ±55° yaw. The NAVSIM paper says "around 140°" (Table 2 caption) and lists "60° (1 camera)" vs "160° (3 cameras)" as ablations. | n/a | n/a |
| nuScenes, 6 cameras | 1600×900 | CAM_FRONT fx = 1266.4 (n015 calibration, `registry.py:93`) | front 64.6°, back 89.3° | CAM_FRONT at (1.70, 0.016, 1.51) m, ego origin on the ground | VAD ×0.8 (1280×720), UniAD 1600×900, SSR/LAW ×0.4, SparseDrive ×0.44 then crop to 704×256 (`registry.py` comments) |
| Bench2Drive (CARLA) | 6 × 900×1600, JPEG quality 20 | (CARLA K) | n/a | n/a | B2D retrains models. The JPEG round-trip is in the agent: `cv2.imencode('.jpg', img, [IMWRITE_JPEG_QUALITY, 20])` ([uniad_b2d_agent.py L274-L280](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/498c1f799dd90faf840dedb3f0d3234ec2e567db/team_code/uniad_b2d_agent.py#L274-L280)) |

**The 384×205 render is not what the models see.**
- `save_frame_images(..., width=384)` downsizes only the saved PNGs (`mars_scene.py:1241-1263`). The actual renders are per-rover CamSpecs at native input size (`registry.py:179-563`; for example hydra's f0 is 960×512).
- 1920×1024 (a NAVSIM f0 with 28-row crops) scaled to width 384 gives exactly 384×205. I confirmed this on `out/frames/hydra_mdp_turn_step00_cam_f0.png`.

**What to match, in order of importance:**
1. Intrinsics and crop. These are already matched per model, and the repo has a marker test (`sanity.py` "markers").
2. Camera height and pitch. BEV models are "surprisingly sensitive": *"small changes to pitch, yaw, depth, or height of the camera at inference time lead to large drops in performance"* ([2309.05192](https://arxiv.org/abs/2309.05192), abstract).
3. Yaw of the side cameras.
4. Image statistics: exposure, white balance and compression. RoboBEV ([2304.06719](https://arxiv.org/abs/2304.06719)) benchmarks BEV robustness to brightness, darkness, fog and similar corruptions, but I read only the abstract, so I take no numbers from it.

**Current mismatch, bug B2:** `djepa` (`registry.py:179`) and `sgdrive` (`registry.py:220`) still use the pre-"step-3" **legacy rig**: `CamSpec("cam_f0", ..., forward=1.05)` with the default `up=1.45`, `pitch_deg=0`.
- The NAVSIM f0 rig used for the other NAVSIM rovers is forward 1.656 m and up 1.523 + 0.35 = 1.873 m (`registry.py:61, 74, 80`), pitched 1.45° down.
- So djepa and sgdrive see the world from **0.42 m lower, 0.6 m further back and 1.45° higher-pitched** than in training.
- The pitch alone shifts the image by about 9.8 px at djepa's 256-row input and about 19.6 px at sgdrive's 540 rows.
- The lower height changes the angle below the horizon of a ground point 20 m ahead from 5.35° to 4.15°.
- recogdrive uses the NAVSIM rig (`registry.py:294`), so these two are inconsistent with it. Note also that `NAVSIM_EGO_ORIGIN_HEIGHT = 0.35` is the repo's own estimate, marked "medium confidence" (`registry.py:70-74`).

---

## 3. Ego-status conventions per model family

| Family | Fields fed | Frame / units | Normalisation | Source |
|---|---|---|---|---|
| NAVSIM (TransFuser/LTF, Hydra-MDP, GTRS, DiffusionDrive, Drive-JEPA, PRIX, ReCogDrive, SGDrive) | `driving_command` (4, one-hot L/S/R/U), `ego_velocity` (2), `ego_acceleration` (2) | "in local coordinates" ([docs/agents.md L79](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/docs/agents.md)): ego frame, x forward, y left, m/s and m/s². Both come from `ego_dynamic_state[:2]` / `[2:]` (`navsim/common/dataclasses.py` L199-L203). | None in TransFuser's builder (raw tensors) | [transfuser_features.py L45-L51](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/transfuser/transfuser_features.py#L45-L51) |
| NAVSIM models with history | plus 4 past poses (x, y, heading) at 2 Hz in the current ego frame; iPad and DrivoR prepend pose(3) = 0 for the current frame | ego frame | per model (the repo adapters follow each model's code) | NAVSIM: *"Each modality is available for a duration of 2 seconds into the past, at a frequency of 2Hz (i.e., 4 frames)"* (docs/agents.md L73) |
| nuScenes VAD / UniAD / SSR | 18-value `can_bus`: global position (3), global orientation quaternion (4), accel (3, **includes gravity, z ≈ 9.8**), rotation rate (3), velocity (3), patch angle (rad, deg). Position and degree-angle are turned into deltas against the previous frame; **all 18 values pass through `can_bus_mlp` and are added to every BEV query**. | nuScenes CAN pose message; global frame for position and orientation; body frame for the rates | LayerNorm inside `can_bus_mlp` | VAD [transformer.py L152-L156](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/projects/mmdet3d_plugin/VAD/modules/transformer.py#L152-L156): `can_bus = self.can_bus_mlp(can_bus)...; bev_queries = bev_queries + can_bus * self.use_can_bus`. Deltas at [VAD.py L286-L293](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/projects/mmdet3d_plugin/VAD/VAD.py#L286-L293). Layout from `_get_can_bus_info` in `vad_nuscenes_converter.py` L170-L192. |
| CARLA / B2D | speed, IMU accel / angular velocity, compass; a different packing into can_bus with sign flips (`can_bus[11] *= -1`, `can_bus[13:16] = -angular_velocity`) | CARLA's left-handed frame | n/a | [uniad_b2d_agent.py L336-L346](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/498c1f799dd90faf840dedb3f0d3234ec2e567db/team_code/uniad_b2d_agent.py#L336-L346) |

**How much status matters:**
- NAVSIM's blind Ego Status MLP scores PDMS 65.6, against LTF's 83.8, on navtest (NAVSIM Table 1).
- Dropping velocity and acceleration from TransFuser costs only 1.5–2.6 PDMS (NAVSIM Table 2).
- On nuScenes, the Ego-status paper ([2312.03031](https://arxiv.org/abs/2312.03031)) and AD-MLP ([2305.10430](https://arxiv.org/abs/2305.10430)) show status-only MLPs matching the state of the art on open-loop L2 and collision metrics. That is why the repo's ego-only MLP is the right "blind floor".

**Repo check:**
- `EgoTrack` (`infer.py:81-144`) gives body-frame velocity (last 1/60 s tick) and acceleration (Δv_x over 0.5 s; a_y = v·yaw-rate, left-positive). Signs agree with NAVSIM's x-forward, y-left convention.
- nuScenes CAN-bus frames are built in `adapters/vad.py:469-480` (shared by UniAD and SSR) with **`accel = acc + gravity * up_body`, where gravity = world.g = 3.71** (`infer.py:142-143`, `adapters/uniad.py:51`). In training the z-accelerometer reads about 9.8, so 3.71 is an out-of-distribution input to `can_bus_mlp` (bug B3).
- The global quaternion and absolute patch angle (rad) also enter the MLP, and they depend on an arbitrary world-frame heading. HYPOTHESIS: these may shift the BEV queries. Ablate by rotating the world frame.

---

## 4. Replanning rate and the tracking controller

| Benchmark | Planner query rate | Controller / vehicle model | Source |
|---|---|---|---|
| NAVSIM v1 | **once per scene**: *"driving agents are only queried in the initial frame of each scene. Afterwards, the planned trajectory is kept fixed"*; h = 4 s | *"An LQR controller … and a kinematic bicycle model … We execute this pipeline at 10 Hz over the 4 s trajectory horizon."* | NAVSIM §3 |
| NAVSIM LQR parameters | n/a | `q_longitudinal=[10.0]`, `r_longitudinal=[1.0]`, `q_lateral=[1.0, 10.0, 0.0]`, `r_lateral=[1.0]`, `discretization_time=0.1`, `tracking_horizon=10`, `jerk_penalty=1e-4`, stopping P-gain 0.5 below 0.2 m/s | [batch_lqr.py L60-L71](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/planning/simulation/planner/pdm_planner/simulation/batch_lqr.py#L60-L71). Proposals are sampled with `num_poses: 40`, `interval_length: 0.1` (`config/common/default_common.yaml` L29-L33). |
| NAVSIM v2 pseudo-sim | still one query per (synthetic) start state, 4 s each; stage-2 starts sampled *"laterally … every 0.5 meters up to 2.0 meters on each side; longitudinally … every 5.0 meters"*, weighted by a Gaussian kernel around the stage-1 endpoint | as v1 | [2506.04218](https://arxiv.org/abs/2506.04218) §3; [docs/metrics.md](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/docs/metrics.md) |
| Classical closed loop (CARLA, nuPlan) | *"Traditional closed-loop benchmarks normally infer planners at high frequencies, e.g., 10Hz"* | nuPlan: LQR + kinematic bicycle (`lqr_tracker.yaml`: `discretization_time: 0.1`, `tracking_horizon: 10`). PDM paper: *"the LQR controller used in nuPlan relies exclusively on the first 2 seconds of the trajectory"* | NAVSIM §3; [2306.07962](https://arxiv.org/abs/2306.07962) |
| HUGSIM, NeuroNCAP | closed loop; rates not extracted (UNVERIFIED) | both LQR + discrete kinematic bicycle (HUGSIM §IV: *"we leverage a Linear Quadratic Regulator (LQR) control"*; NeuroNCAP: *"Following Caesar et al. … linear quadratic regulator (LQR)"*) | [2412.01718](https://arxiv.org/abs/2412.01718), [2404.07762](https://arxiv.org/abs/2404.07762) |
| Bench2Drive UniAD/VAD | every CARLA tick (`timestamp = self.step / 20`, i.e. 20 Hz) | PID with `turn_KP=0.75, turn_KI=0.75, turn_KD=0.3, turn_n=40, speed_KP=5.0, speed_KI=0.5, speed_KD=1.0, max_throttle=0.75, brake_speed=0.4, brake_ratio=1.1, clip_delta=0.25, aim_dist=4.0`, plus the target-point override (§1.3) | [pid_controller.py L32](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/498c1f799dd90faf840dedb3f0d3234ec2e567db/team_code/pid_controller.py#L32) |
| TransFuser (CARLA) | every tick | *"two PID controllers for lateral and longitudinal control"*, plus a creep rule: target speed 4 m/s for 1.5 s after 55 s stationary | [2205.15997](https://arxiv.org/abs/2205.15997) |

**mars-three now:**
- `PLAN_HOLD` defaults to the full plan (`infer.py:11-14, 265-278`): **one model call per 4 s** for NAVSIM models and per 3 s for the nuScenes models (hold = 6 rows in the logs).
- The plant inverter (`infer.py:148-197`) drives each 0.5 s row toward the held plan's **time-indexed, world-anchored** pose at the row's end. It holds one steer, throttle and brake value for the 0.5 s (30 physics ticks at 60 Hz).
- This is NAVSIM's *one-shot* protocol chained 4 s at a time. It is the worst of both worlds: no NAVSIM scoring, and no closed-loop feedback.

**Measured symptoms** (`analysis/lap_stats_out.jsonl`, `analysis/speed_gap.py`; 17 turn laps plus 3 la15 laps):
- Throttle is saturated on 50–100 % of rows: hydra 0.56, gtrs_dense 0.83, and 1.00 for uniad, vad, ssr and sparsedrive.
- Mean plan-implied speed vs mean achieved speed at call time: uniad 6.5 vs 2.7, vad 6.2 vs 2.2, ssr 4.7 vs 2.0, sgdrive 3.1 vs 1.4, hydra 2.9 vs 2.8 m/s.
- The demanded acceleration `a_need` averages 4–49 m/s². Its share of rows above 1.2 m/s² (the Mars on-road drive limit) is 0.52–1.00.
- Mean tracking error is about 6 m for uniad and vad.
- Cause: time-indexed tracking of a plan the plant can't follow means the target runs away, and the controller then chases a point the plan placed for a faster vehicle.

**Physics limits of the plant:**
- On road, drive acceleration is at most 0.45·μ·g = 0.45 × 0.72 × 3.71 ≈ 1.2 m/s² (`mars_scene.py:457-459`; `hellas.json`: g 3.71, muRoad 0.72).
- The lateral grip limit is μg ≈ 2.67 m/s². There is a 0.14 s actuator lag and a speed-dependent steering limit (`max_wheel`, `mars_scene.py:453`).
- For comparison, nuPlan's comfort thresholds from human driving are max lon. accel 2.40 m/s² and max lat. accel 4.89 m/s² ([metrics_description.md](https://github.com/motional/nuplan-devkit/blob/master/docs/metrics_description.md)).
- So the plant **cannot execute** typical human-like plans. Under time-indexed tracking that turns into lag, catch-up demands and saturation.

**Recommended settings:**
1. **Replanning:** call the model every **0.5 s** (`PLAN_HOLD=1`). This is the frame rate of NAVSIM and nuScenes keyframes, so history frames stay 0.5 s apart as in training. Report 4 s holds only as a "NAVSIM one-shot" ablation.
   - Cost: about 8× the forwards per lap. Within a ~2 T4-hour first go/no-go, prefer short segments (§5, §6) to full laps.
2. **Controller:** run at **10 Hz** (re-evaluate every 0.1 s) on the **latest** plan. Two options:
   - (a) A port of NAVSIM's batch LQR with the exact parameters above. This is most faithful to how NAVSIM models were scored.
   - (b) A path-based pure-pursuit tracker: project the rover onto the plan polyline, look ahead about max(4 m, 1 s·v) (B2D uses `aim_dist=4.0`), and take the speed from the plan's own spacing.
   - In both cases **track the path in space, not the pose at a time index**, so a slower vehicle doesn't chase a runaway target.
3. **Plant tiers:**
   - **Tier 0:** NAVSIM-like kinematic bicycle with Earth g and no grip, lag or berm. This tells you whether the plans would drive the loop if executed faithfully.
   - **Tier 1:** the Mars plant (g = 3.71, μ = 0.72, lag, off-road drag).
   - Report both. The gap between them is a physics domain gap, not a model failure.

---

## 5. Initial speed, start pose and history warm-up

**Now:**
- Every rover starts at v = 0 on the centreline 16 m before the finish posts.
- `EgoTrack` starts with four identical history poses ("parked at spawn before t=0", `infer.py:93-95`).
- Frames for history indices below 0 are re-rendered at the spawn (`j = max(j, 0)` in the call loop, `infer.py:367`).
- So multi-frame models (sgdrive 4 frames, djepa 2, the nuScenes temporal models 3–4 keyframes) see a frozen scene and zero ego-motion at their first calls. That is a "stationary vehicle" cue.

**Literature:**
- NeuroNCAP gives the planner *"perceptual input t_pre seconds before the test starts in order to build temporal context"* (Fig. 3). Its scenarios are set up from real logs with the ego already moving.
- NAVSIM excludes "trivial" scenes identified with the constant-velocity agent (§4: *"the agent is used to identify trivial driving scenes excluded from the benchmark"*). I did not extract the navtrain speed distribution; any "typical speed" number is UNVERIFIED.
- PDM notes nuPlan speeds *"reaching up to 15 m/s"*.

**Recommendations:**
1. **Warm start (primary condition):**
   - v₀ ∈ {5, 8} m/s (UNVERIFIED as "typical"; choose by checking the navtrain `ego_dynamic_state` histogram).
   - History poses on the centreline at v₀·0.5 s spacing behind the start, with v and a consistent with them (a = 0).
   - **Render the history frames from those past poses**, so temporal models get real parallax.
2. **Warm-up phase:** for the first 2 s (4 frames), drive a scripted centreline follower at v₀ while the model runs but its plans are not executed or scored, as with NeuroNCAP's t_pre. This fills BEV and track memories.
3. **Report the cold start separately** (v = 0, stationary history). It tests a different skill: pulling away.
4. **Many start states:**
   - About 8 starts spread around the loop: some in bends, some on straights.
   - At each start, lateral offsets of {0, ±0.5, ±1.0} m and heading offsets of {0, ±3°}. This mirrors NAVSIM v2's stage-2 offsets of up to 2 m.
   - This gives variance estimates. Without them, differences like hydra 402→330 m can't be interpreted.

---

## 6. Metrics and termination: what fits a single-agent lane loop

| Metric | Definition (source) | Fit for Hellas |
|---|---|---|
| NAVSIM PDMS | (NC·DAC) × weighted mean(EP 5, TTC 5, C 2) after a 4 s LQR rollout (NAVSIM Eq. 1) | Only as an *open-loop probe* on sampled states. NC and TTC are trivially 1 with no agents. EP needs a PDM-Closed reference that doesn't exist here. |
| NAVSIM v2 EPDMS | adds multipliers DDC and TLC, and weighted terms LK (2), HC (2), EC (2); LK fails if lateral deviation exceeds 0.5 m for 2 s (`lane_keeping_deviation_limit: 0.5`, `lane_keeping_horizon_window: 2.0`, [pdm_scorer.py L46-L60](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L46-L60)) | **LK and EC are useful.** EC (consistency between successive plans) fits a replanning loop. Pseudo-sim is the right model for start-offset sampling (§5). |
| Bench2Drive DS / SR | DS = mean over routes of Route-Completion × Π infraction penalties. SR = share of routes completed with no infraction. Off-road is "not considered in route completion". Route deviation > 30 m and agent blocked for 180 s shut the route down immediately (B2D Eq. 1, App. F). About 150 m routes. | **Best fit.** Cut the loop into ~150 m segments (B2D's argument: short routes reduce variance). Score RC per segment and SR (= no off-road at all). The current `out_of_bounds` at 25 m and `immobile` at 90 s are close analogues. |
| nuPlan CLS | weighted average (TTC, progress vs expert, speed limit, comfort) × multipliers (at-fault collision, drivable area 0.3 m, driving direction, making progress ≥ 0.2) ([metrics_description.md](https://github.com/motional/nuplan-devkit/blob/master/docs/metrics_description.md)) | Its components are useful: drivable-area compliance at 0.3 m, the **comfort thresholds**, and making-progress. CLS itself needs an expert route and other agents. |
| HUGSIM HD-Score | HD-Score = R_c × mean_t[(NC·DAC) × weighted mean(TTC, COM)] (Eq. 20) | With no agents it reduces to R_c × mean_t(DAC × COM-term), a clean single-agent score. Use it as the headline closed-loop number. |
| NeuroNCAP NNS | 5 stars if no collision, else linearly reduced by impact speed vs reference | Not applicable (no actors). |

**Recommended mars-three scoreboard (per rover, per condition, mean ± s.d. over start states):**
1. Route completion per 150 m segment (RC_seg), and full-lap progress, for the warm start.
2. Segment success rate: no wheel beyond the lane edge.
3. HD-Score-style: RC × mean_t(DAC × comfort), with DAC = all four corners inside the lane edge plus 0.3 m (the nuPlan tolerance), and comfort from the nuPlan thresholds.
4. Lane-keeping statistics: mean |lateral|, the LK fraction (0.5 m for 2 s, relative to the lane the model chose; see §7 T4 on road width), and time off-road.
5. Plan consistency (EC-like) between successive 0.5 s plans.
6. Diagnostics: tracking error, actuator saturation fraction, achieved vs planned speed. These separate controller failures from planner failures.
7. Floors: constant-velocity and ego-only MLP. Ceiling: a centreline oracle planner (PDM-style IDM on the centreline).

**Termination:** keep `out_of_bounds` (25 m; B2D uses 30 m) and `immobile`. Add a per-segment **timeout**, for example segment length / 2 m/s + 10 s. Score off-road events, don't stop on them, as today.

---

## 7. Separating domain gap (appearance) from a broken interface

Run these in order. Each tier must pass before the next is interpreted.

**T0: adapter on real data (open loop).** For each rover, feed **real** frames through the *exact* adapter code path: `preprocess → forward → to_plan` on the logged camera images and ego status, with no renderer. Compare against the published numbers.
- NAVSIM rovers: navtest (or navmini) PDMS through the official evaluator, from the adapter's trajectories. Published references: LTF 83.8, Ego-MLP 65.6 (NAVSIM Table 1). Other rovers: their own papers' navtest PDMS.
- nuScenes rovers: val L2 and collision against each paper.
- NeuroNCAP is the template. It *"analyze[d] the open-loop real-to-sim gap of VAD and UniAD"*, found *"the displacement error is very similar between original and rendered images"*, and found that VAD loses about 3 NDS on rendered images.
- **Pass:** within about 1 PDMS, or within the paper's L2 to about 0.05 m. A failure here is an interface bug, not domain gap.

**T1: renderer geometry on a real rig (already partly done).** The repo's `sanity.py` marker test checks the pixel projection against each model's K and crop (1.5 px tolerance). Extend it with the plan-level checks below.

**T2: oracle and controller ablations on Hellas (closed loop):**
- (a) **Oracle command:** exact OpenScene rule (§1.4), against `turn30` and `straight`.
- (b) **Perfect tracking:** teleport the rover along the plan path at the plan's speed (Tier-0 kinematics). This removes the controller and plant.
- (c) **Replan rate:** 0.5 s vs 4 s.
- (d) **Warm vs cold start.**
- (e) **Blind floors** (ego-MLP, constant velocity) and **camera-blank** runs (the repo's `blank_camera`). If a model's lap doesn't differ from blank-camera, it isn't using vision on Mars.

**T3: camera-pose perturbations (open loop on fixed states):**
- Change height by ±0.3 m, pitch by ±1.5°, yaw by ±2° and FOV by ±10%, and measure the plan's end-point change.
- Klinghoffer et al. ([2309.05192](https://arxiv.org/abs/2309.05192)) report large drops for small pitch, yaw, height or depth changes. This bounds how much the legacy-rig bug (B2) alone could explain for djepa and sgdrive.

**T4: geometry fixed, appearance varied (and the reverse).** Render the *same* Hellas centreline in a 2×2 (or 2×3) design:

| | Mars regolith/bedrock (now) | Earth asphalt + kerb/grass texture |
|---|---|---|
| 14.8 m road, edge lines only (now; `halfWidth 7.4`) | baseline | appearance-only change |
| 3.5–3.7 m lane, solid edges + dashed centre line, ego in the right lane | layout-only change | "NAVSIM-like" |

Add a **mirrored loop** (left-hand bends) to test direction bias. 18 of 20 logged laps first exit to the right, the inside of the bend: `first_off` lateral is negative for all but drivor (+8.9 m) and sgdrive_la15 (+9.4 m). HYPOTHESIS: a 14.8 m road with no lane markings invites the "drive in the right lane / hug the kerb" prior. The training-city mix is UNVERIFIED; check the nuPlan city list before relying on this.

**T5: pseudo-simulation-style open-loop probing on Hellas:**
- Sample states along the centreline (warm history), with lateral offsets of {0, ±0.5, ±1, ±2} m and heading offsets of ±3°.
- Score each 4 s plan with a NAVSIM-like LQR rollout using DAC and LK relative to the Hellas lane.
- This separates "cannot perceive the road" (bad from the start) from "compounding error" (fine at offset 0, bad at offsets). It follows NAVSIM v2's two-stage idea ([2506.04218](https://arxiv.org/abs/2506.04218); R² = 0.8 correlation with closed loop, against 0.7 for the best open-loop approach).

**Related work on the sim/real and domain gap, as read:**
- NAVSIM explains why graphics simulators carry *"an inherent domain gap in terms of visual fidelity and sensor characteristics"*, and limits itself to real sensor data.
- HUGSIM uses 3DGS to close appearance gaps. It notes that *"VAD shows less satisfying performance … potentially … due to VAD overfitting to the scene and scenario styles in nuScenes"*, while UniAD performed similarly on Waymo and nuScenes. It also re-implemented UniAD and VAD inference to need *"only RGB image observations and sensor poses"*, because the official code couples ground-truth info into inference. That is worth checking against the repo's UniAD/VAD adapters.
- Bench2Drive-R uses a generative renderer with retrieval of real reference frames for a reactive closed loop.
- NeuroNCAP quantifies the real-to-NeRF gap per model (above).

---

## 8. Prioritised checklist for mars-three, with likely interface bugs

**Likely bugs and mismatches** (file:line at `92cbe4c`, folder `gpu_jobs/mars-three/`):

| # | Severity | Where | What | Fix |
|---|---|---|---|---|
| B1 | High | `route.py:87-88, 143-160` (`turn`, 30 m / 8°); `route.py:31-44` (`navsim4`, ego frame) | Neither rule is NAVSIM's. `turn30` commands RIGHT on 64.5 % of the loop vs 27.5 % for OpenScene's rule. `navsim4` measures the offset in the **ego** frame (OpenScene uses the **centreline frame at the projection**), which leaks lateral and heading error. nuScenes rovers get the NAVSIM one-hot mapped to (R, L, S), but their training rule is "lateral ≥ 2 m at +3 s", which at the achieved speeds would be STRAIGHT. | Add `ROUTE_CMD=openscene` (a literal port) for NAVSIM rovers and `ROUTE_CMD=nusc3s` for nuScenes rovers (§1.4). Make them the defaults; keep `turn30` as an ablation. |
| B2 | High (djepa, sgdrive) | `registry.py:179`, `registry.py:220` | Legacy camera pose: forward 1.05, up 1.45 (the default), pitch 0, vs the NAVSIM f0 at 1.656 / 1.873 / 1.45° down (`registry.py:61, 74, 80`), which recogdrive and the other NAVSIM rovers use. | Switch to `navsim_rig_cam("cam_f0", ...)` with the same crops; update `test_generic_pipeline.py:135,143`. |
| B3 | Medium (vad, uniad, ssr) | `adapters/vad.py:474` (shared via `V.can_bus_vector` in `adapters/uniad.py:399` and `adapters/ssr.py:484`); `infer.py:142-143` | The accelerometer z uses Mars g = 3.71; nuScenes training data has about 9.8 g, and the full 18-value vector goes through `can_bus_mlp` (VAD transformer.py L152-L156). The global quaternion and absolute patch angle (rad) also go in. | Use 9.81 in the "in-distribution" condition; ablate g and world-frame yaw. |
| B4 | High | `infer.py:11-14, 265-278` (`PLAN_HOLD` default = full plan) | Replans every 4 s (3 s for the nuScenes rovers). Closed-loop practice is about 10 Hz; native frames are 2 Hz. | Default `PLAN_HOLD=1`. |
| B5 | High | `infer.py:148-197` (`plant_action`), `infer.py` row loop (`target_world` from `pose_at(plan, t_plan)`) | Time-indexed, world-anchored target with one 0.5 s steer hold, so the target runs away when the plant lags. Logs show `a_need` means of 4–49 m/s² and throttle saturated on 50–100 % of rows. | 10 Hz path-based LQR or pure pursuit on the latest plan (§4). |
| B6 | Medium | `hellas.json` (g 3.71, muRoad 0.72); `mars_scene.py:457-459` | Plant drive accel ≤ 1.2 m/s² and lateral grip ≤ 2.67 m/s², below human-like plans (nuPlan comfort max lon 2.40, lat 4.89 m/s²). | Tier-0 Earth kinematic-bicycle condition (§4). |
| B7 | Medium | `infer.py:93-95`; call loop `j = max(j, 0)` (`infer.py:367`) | Cold start: four identical history poses and frames, v = 0. | Warm start plus warm-up (§5). |
| B8 | Medium (interpretation) | `hellas.json` `halfWidth 7.4` | A 14.8 m road with edge lines only and no lane structure. Observed: 18/20 first exits to the inside (right). | T4 layout ablation, mirrored loop. |
| B9 | Low (statistics) | `infer.py` (`SAME_START`, a single start) | One deterministic lap per setting gives no variance, so la15 deltas like hydra's 402→330 are uninterpretable. | Multiple start states (§5). |
| N1 | Not a bug | `mars_scene.py:1241-1263` | 384×205 is only the saved preview size; models get native-size renders. | None. |
| N2 | OK | `route.py:56-59`, `adapters/vad.py:497-505` | NAVSIM (L, S, R, U) → VAD/UniAD (Right, Left, Straight) ordering matches VAD L452-L457 and UniAD L274-L279. | None. |
| N3 | OK | `infer.py:110-121` | Ego velocity and acceleration are in the body frame, x forward, y left, a_y = v·ω with left positive, matching NAVSIM's "local coordinates". | None. |

**Prioritised experiment plan.** Each item notes its approximate cost. All runs are free-GPU via GPU Bot and need Sudesh's go. The first go/no-go fits in about 2 T4-hours if run on segments.

1. **CPU-only, no GPU:**
   - Implement `ROUTE_CMD=openscene` and `nusc3s`, path-based 10 Hz tracking, the Tier-0 plant, warm start and the segment scorer. Unit-test them against the profiles in §1.4.
   - Fix B2 and B3, and re-run the marker tests on the changed rigs.
2. **T0 real-data adapter check** (GPU, open loop, tens of frames per rover on navmini or nuScenes mini): confirm each adapter reproduces published numbers to roughly the right magnitude. If navmini PDMS isn't available, at least check plan L2 to the logged human trajectory. **Gate:** anything far off is an interface bug.
3. **Closed-loop segment sweep, Tier-0 physics, `PLAN_HOLD=1`, OpenScene command, warm start:** 8 starts × 150 m segments for the top NAVSIM rovers (hydra_mdp, sgdrive, gtrs_dense, ltf) plus the ego-MLP floor. This shows whether the "everyone leaves in the first bend" result survives a correct interface.
4. **Ablations on the best two rovers:** `turn30` vs `openscene`; hold 4 s vs 0.5 s; cold vs warm start; Tier-0 vs Mars plant. Together these attribute the old failures.
5. **Appearance/geometry 2×2 plus mirrored loop (T4)** and the **T5 open-loop offset probe:** this answers Sudesh's real question of which architecture generalises to wild scenes, separately for perception (T5 at offset 0) and recovery (T5 offsets and the closed loop).
6. **nuScenes rovers:** rerun steps 3–5 with `nusc3s`, g = 9.81, warm start and the 3 s horizon (`PLAN_HOLD=1`).

**What this design can't settle:** with command-only routing and no target points, low completion is *expected* even for strong models (Hidden biases' discrete-command TransFuser: RC 56 ± 12 vs 84 ± 7 with target points, on CARLA). Rank architectures **relative to each other and to the blind floor under identical, correct interfaces**, rather than against the 946 m finish line.

---

### Appendix: reproducing the numbers in this report
- Lap stats: `python3 /workspace/idea_creator/research/analysis/lap_stats.py`; output in `analysis/lap_stats_out.jsonl`.
- Planned vs achieved speed: `python3 /workspace/idea_creator/research/analysis/speed_gap.py`.
- Command profiles: the inline script in this session, which uses `mars/hellas.json` samples. It uses the turn rule from `route.py:143-160` and the OpenScene rule as quoted in §1.1, applied in the centreline frame (the `lx` / `lz` samples equal the left normal; I checked that `lx == tz`).
- FOVs are computed as 2·atan(W / 2f) from the intrinsics quoted.
