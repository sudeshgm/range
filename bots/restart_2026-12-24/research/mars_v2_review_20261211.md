# Mars closed-loop test, setup v2 review: why v2 under-performs, what is still wrong, what to change

*Prepared 11 Dec 2026, 23:50–00:05 IST, by Idea Creator, for Range Cpu Bot / Sudesh. CPU-only: no GPU, Kaggle or Modal job was started, nothing was committed or pushed. Mars gravity 3.71, grip 0.72 and the 0.45 drive factor are treated as fixed, as requested.*

**Repo state read:** `sudeshgm/range`, branch `generic-adapters`, head `df25587` (sgdrive v2 push). The read-only clone is `/workspace/idea_creator/research/range_ro` (fast-forwarded from `92cbe4c`; nothing else changed). Paths below are relative to `gpu_jobs/mars-three/` unless they say otherwise. Setup v2 is `0812392`.

**Evidence I generated** (all under `/workspace/idea_creator/research/v2_review/`, read-only on the repo; commands in the appendix):
- `replay_sg.py`: re-runs the repo's own plant (`mars_scene.step_car`) on the logged 10 Hz controls in `out/trace_v2.json`. It reproduces the logged speeds at the control ticks (sgdrive ticks 0–30: 6.0, 5.917, 4.948, 4.926, 4.963, 5.011, same as `mars_sgdrive_openscene_v2.json`).
- `terrain_physics.py`, `hill_counterfactual.py`: terrain and plant analysis of `mars/hellas.json`.
- `harness.py`, `gens.py`, `surrogate.py`: a CPU closed-loop harness that calls the repo's own `tracking.path_action` and `infer.plant_action` (extracted verbatim with `ast`, because `infer.py` needs torch) on synthetic plans. No model is run.
- `sg_stats.py`, `exit_analysis.py`, `ctrl_stats.py`, `whatif_horizon.py`, `whatif2.py`, `table_all.py`: statistics over the logged laps. `whatif*.py` re-evaluate the tracker on the logged plan and state at each call (open loop, see caveats).

**Tags:** **VERIFIED** = I opened the code, log or frame. **HYPOTHESIS** = my inference, untested. **UNKNOWN** = could not be established.

---

## 1. Summary

1. **The v2 numbers are not a measure of driving ability yet.** Both finished v2 laps are dominated by two effects that are independent of the models. Everything below is VERIFIED unless tagged.
2. **A terrain staircase at the start eats the warm start.** `roadH` comes from the nearest 2 m centreline sample (`worlds.ts:555`, `mars_scene.py:298`). Each step up of more than 0.04 m triggers a speed penalty `max(0, rise/dt − 1.2) × 0.22` (`plant.ts:178-181`, `mars_scene.py:553-556`), and that penalty does not depend on speed.
   - The first 56 m of the loop (s = 0–56) has 28 such steps, each costing 0.28–0.95 m/s. The v2 start is at s = 20 (`infer.py:423`).
   - Replaying the logged controls shows hydra_mdp and sgdrive each losing about 0.9–1.0 m/s in a single tick, three times in the first 2 s. The scored start is therefore at v = 0.86 (hydra) and 0.80 m/s (sgdrive), not 6 m/s.
   - A perfect driver at full throttle from 6 m/s at s = 20 is at 3.2 m/s by s = 28 and 3.9 m/s by s = 56 (CPU replay). With linearly interpolated `roadH` it is at 7.9 m/s by s = 52.
3. **sgdrive stalls in a model-plus-tracker trap.**
   - At standstill the SGDrive plan has a backward pose at 1.0 s (x(1.0 s) < x(0.5 s) in 2462 of 2481 calls = 99.2 %; also in the old v1 call 0).
   - The v2 tracker only follows the next 0.5 s of each plan, which is replaced every 0.5 s (`setup_v2.py:46`, `tracking.py:85`), so it never reaches the plan's acceleration ramp.
   - The pure-pursuit look-ahead is measured along the plan's arc length, which includes the backward step. The steer target is then a median 0.68 m ahead and steering is saturated on 25 % of controls (`tracking.py:83-84`).
   - Result: a 0 ↔ 0.23 m/s limit cycle for 20 simulated minutes, 2481 calls, 11.6 h of Kaggle T4, 176 m. The v1 4 s hold escaped the same standstill plan.
4. **hydra_mdp is slower, not better.** Mean speed is 1.18 m/s against 2.67 m/s for v1. The tracker takes its speed from a plan prefix that asks for 0.71× the ego speed over the first 0.5 s. At the logged states, a 0.5 s speed reference gives median `a_need` −1.28 m/s² (brake > 0.5 on 51 % of calls). A 1.0 s reference gives −0.20 (5 %), and 2.0 s gives +0.40 (1 %).
5. **The pure-pursuit tracker is sound for a clean plan.**
   - In the harness, an ideal speed-matched plan is held to ±0.01 m/s at 1–6 m/s and to 0.07 m laterally, with no steering flips.
   - Cornering grip never binds on the nominal loop: max curvature is 0.0141 1/m (R = 71 m), so 6 m/s needs 0.51 m/s² against 2.39–2.67 available.
   - The tracker problems are plan-shape sensitivities: arc-length look-ahead, the 0.5 s prefix, and chatter at plan swaps.
6. **Not a cause:** the camera rig change (the standstill backward step is also in v1 call 0 on the legacy rig), the command sequence (sgdrive was fed RIGHT for 153 calls, then STRAIGHT), and plan-frame or timing mismatch (see §4).
7. **Biggest unverified item:** what each model does once the start artifact and the prefix-tracking issue are removed. Hydra's remaining exits are at the sharpest bends (s ≈ 572 in v2, 342–428 in v1).
8. **Cost note:** sgdrive's lap used 41,887 s of T4, about 11.6 h of the 30 h quota. A "crawl" stop rule would have stopped it at t = 163 s and saved about 10 h (§6).
9. **Top fixes, all CPU-only to implement and check first:**
   - (a) neutralise the start-hill staircase;
   - (b) speed-reference horizon 1.5–2.0 s and Euclidean look-ahead;
   - (c) a crawl stop rule;
   - (d) a plan-shape pre-flight (about 0.3 T4-h).
   One-variable GPU ablations follow in §6.

---

## 2. v2 vs old comparison

Source: `out/mars_<key>.json` at `df25587` (all numbers re-computed by `table_all.py`; `analysis`-style JSON in `v2_review/table_all.json`). `progress_m` is the repo's own field. Old runs start at s = 32 (16 m before the finish posts) from standstill. v2 starts at s = 20 and is scored from s = 26 (hydra) or s = 28 (sgdrive), so the two are not exactly the same distance. Mean v is over row-start speeds (v2 includes the warm-up rows).

| Run (commit) | Command / hold / start | progress_m (scored) | Stop | Calls | Mean v m/s | off_road_s | First off-road (progress, t) |
|---|---|---|---|---|---|---|---|
| **hydra_mdp v2** (ce9969e) | openscene, 0.5 s replan + 10 Hz track, warm 6 m/s | 556 (550) | out_of_bounds | 983 | 1.18 | 111.5 | 552 m, 380 s (s = 572, lateral −7.85) |
| hydra_mdp turn30 (94fca98) | turn 30 m/8°, 4 s hold, cold | 402 | out_of_bounds | 39 | 2.67 | 9.0 | 396 m, 145 s (s ≈ 428) |
| hydra_mdp la15 (75d5b94) | turn 15 m, 4 s hold, cold | 330 | out_of_bounds | 33 | 2.67 | 11.5 | 326 m, 117 s (s ≈ 358) |
| **sgdrive v2** (df25587) | as hydra v2 | 176 (168) | max_steps | 2481 | 0.13 | 706.5 | 86 m, 455 s (s = 106) |
| sgdrive turn30 | turn 30 m/8°, 4 s hold, cold | 122 | out_of_bounds | 43 | 1.14 | 141.5 | 52 m, 23 s (s ≈ 84) |
| sgdrive la15 | turn 15 m, 4 s hold, cold | 396 | out_of_bounds | 38 | 2.96 | 76.5 | 310 m, 58.5 s (s ≈ 342, lateral +9.4, v = 6.0) |
| gtrs_dense turn30 / la15 | as above | 76 / 330 | out_of_bounds | 9 / 24 | 2.55 / 3.59 | 6.5 / 6.5 | 74 / 328 m |
| ltf turn30 / la15 | as above | 32 / 32 | out_of_bounds | 6 / 7 | 2.33 / 2.37 | 7.5 / 11.0 | 28 / 28 m |
| ego_mlp 62, gtrs_aug 58, drivor 44, gtrs_dp 38 (immobile), recogdrive 36, ipad 28, prix 22, djepa −56 | turn30, 4 s hold, cold | as listed | out_of_bounds (one `immobile`) | 6–31 | 0.35–2.5 | — | — |
| law 38, uniad 36, vad 26, ssr 18, sparsedrive 10 | turn30 (nuScenes models) | as listed | out_of_bounds / immobile | 6–61 | 0.47–2.8 | — | — |
| **gtrs_dense v2, ltf v2** | — | — | **still running, no result yet** | — | — | — | — |

All 17 turn30 and 4 la15 numbers match the figures Range Cpu Bot gave. For gtrs_dense and ltf, `STATE.md` (last write 22:03 IST on 11 Dec = 17:33 CET) shows gtrs_dense launched at 17:33 CET (22:03 IST) with nothing later, and `report_partial.md` (last write 10:38 IST) covers hydra only. I could not include them.

Reading the table honestly:
- The v2 hydra lap went farther in metres but at less than half the speed, and the first exit moved from the first sharp bend (s ≈ 340–430) to the second one (s = 572).
- The v2 sgdrive lap (176 m) is not a loss against the 396 m la15 run in any driving sense. The rover never drove: its mean speed was 0.13 m/s and its first off-road event came after 455 s.

---

## 3. sgdrive diagnosis (why 176 m vs 396 m)

### 3.1 Timeline of the first 5 simulated seconds (VERIFIED, `mars_sgdrive_openscene_v2.json`, `replay_sg.py`)

| row | t (s) | v at row start | ego acceleration fed to the model | plan x at 0.5 s | plan end (4 s) | what the plant did |
|---|---|---|---|---|---|---|
| 0 | 0.0 | 6.00 | 0.0 | 2.86 | 23.9, y −2.9 | −0.9 m/s at tick 10 (step crossing) |
| 1 | 0.5 | 5.02 | −1.96 | 2.11 | 15.9 | −0.95 m/s at tick 34 |
| 2 | 1.0 | 3.93 | −2.18 | 1.58 | 12.0 | −0.98 m/s at tick 64 |
| 3 | 1.5 | 2.64 | −2.58 | 1.09 | 2.5 | brake 0.5–0.7 |
| 4 | 2.0 | 0.80 (scored start) | −3.67 | 0.54 | −0.2 | — |

- The ego acceleration the model reads is the finite difference of the simulated speed (`infer.py:135`). So the model sees a hard-braking scene and plans to stop. This is a feedback loop through `status_feature = [command, velocity, acceleration]` (`adapters/sgdrive.py:338`). How much of the plan collapse is speed and how much is acceleration is **UNKNOWN**; an input ablation would tell (§6, A8).
- The first of those drops is not caused by the controller. At tick 10 the control is a 12 % throttle command with a small brake still lagging, yet v falls from 5.85 to 4.96 in one tick. The cause is `h` jumping by 0.087 m between consecutive ticks (−0.331 → −0.245 → −0.154 → −0.062), which is the 2 m `roadH` staircase (§5.1).

### 3.2 The standstill trap (VERIFIED)

After t ≈ 5 s the rover sits at v < 0.3 m/s for 94 % of all 2481 rows. Mean speed over the lap is 0.13 m/s. It took 141.5 s to travel 50 m, 530 s for 100 m and 916 s for 150 m.

| Fact | Evidence |
|---|---|
| 99.2 % of calls have x(1.0 s) < x(0.5 s) in the plan (a backward step), and it is 100 % for ego v < 0.3 m/s. For v ≥ 2 m/s it is 0 % (n = 4). | `sg_stats.py` over `calls[*].raw_plan` |
| The same backward step is in the old v1 call 0 (rig and start differ): `[0.41, −1.34, −0.33, 0.96, 2.13, …, 7.86]`, command RIGHT, v = 0. The v1 la15 run executed that plan for 4 s, reached 1.26 m/s at the next call, and later 8 m/s. | `mars_sgdrive_turn_la15.json` calls[0], calls[1] |
| The v2 tracker's speed target at tau + 0.5 s lies at the plan's backward blip as soon as the rover projects 0.08–0.2 s into the plan. | row 163 controls: `speed_target` x = +0.17, −0.007, −0.19, −0.31 m, brake 0.69–0.99 |
| Steer target distance: median 0.68 m, 60 % of controls under 1 m (hydra: median 4.00 m, none under 1 m). Steering is at lock (\|applied\| ≥ 0.999) on 25.3 % of controls, with 437 sign flips between consecutive large steer commands. | `tracking.py:83-84` `point_at_arc` on a polyline whose arc length includes the 1.5 m backward step; `sg_stats.py` |
| Replanning every 0.5 s resets the anchor, so the plan's 7–10 m ramp (end x median 8.4 m at 4 s) is never executed; v2 only ever executes the first ≈ 0.5 s of each plan. | `infer.py:399-402` forces hold = 1 row; `setup_v2.py:46` |
| The rover cannot even realise the plan prefix from rest: median longitudinal error −0.20 m per 0.5 s (rover short of the plan by more than 0.1 m on 80 % of rows; planned mean speed 0.55 m/s vs achieved 0.10 m/s). From rest, full throttle with the 0.14 s lag gives about 0.09 m in 0.5 s (1.2 × (0.125 − 0.07 + 0.0196 × 0.972)). | `calls[*].world_plan[0]` vs the next row's pose; plant lag `mars_scene.py:507-511` |

Where it left the road: rows 0–150 on the road, drifting to lateral −5.7 m by row 750 (s = 98) at about 0.2 m/s with heading error persistently +5° to +12°, off-road at row 910 (t = 455 s, s = 106, lateral −7.4, v = 0.23 m/s), then it sat on the right edge (lateral −7.3 to −8.2) until the step cap. Lap events: `off_road_start` at 455 s, 646 s and 951.5 s, `off_road_end` at 625.5, 901 and 1119 s. Max distance from the centreline 8.2 m.

### 3.3 Controls vs plan, and the command and rig checks

- **Planned vs achieved speed:** see the last row of the table in 3.2. At the plan prefix the rover is short on 80 % of rows, because of the physical lag at rest plus the brake pulses.
- **Command sequence (VERIFIED):** `commands_fed` is RIGHT for the first 153 calls (rows 0–152, s ≈ 20–60) and STRAIGHT for the other 2328. Commands are not flickering and not the cause. The first v1 call 0 got the same RIGHT.
- **Rig and camera pose (VERIFIED code, HYPOTHESIS on effect):** `registry.py:224-226`: v1 sgdrive `CamSpec("cam_f0", 960, 540, forward=1.05)` with default up = 1.45 and pitch 0; v2 `navsim_rig_cam("cam_f0", 960, 540)` with forward 1.656, up 1.523 + 0.35, pitch 1.45° (`registry.py:61, 77-81`). So the camera is 0.62 m further forward, 0.42 m higher and pitched down. This could change the model's behaviour, but the backward blip is also in the v1 plan (legacy rig), and v2 changed four things at once, so any rig effect is **UNKNOWN** and needs a one-variable run (§6, A9).
- **Frames I opened:** `frames/sgdrive_openscene_v2_step00, 624, 1248, 1864, 12408_cam_f0.png`. The rover starts on the road with the white edge line on the right; at steps 624–1864 and in the last frame the right white edge line runs through the lower right of the image, consistent with the rover riding the right edge. The "road" and the surrounding ground use the same regolith texture; only the white edge lines delimit the road (HYPOTHESIS: this is a perception difficulty for NAVSIM-trained models; not tested). The final frame is the last pose, not an exit moment (the frame names under v2 are control indices, see §5.7).

**Answer to Q1:** sgdrive v2 is worse than the la15 run because it never gets moving. The physical start artifact removes the warm start, then the model's standstill plan (backward blip at 1 s) combines with a tracker that executes only the first 0.5 s of each replan and uses an arc-length look-ahead. The 4 s hold in v1 carried the rover through the same plan.

---

## 4. Tracker and warm-start findings (Q2)

### 4.1 Warm start (VERIFIED)

- **It is not realised.** Speeds at rows 0–4 are hydra 6.0, 4.96, 3.33, 1.09, 0.86 and sgdrive 6.0, 5.02, 3.93, 2.64, 0.80. The scored start is at 0.8–0.9 m/s, essentially a cold start, and it also leaves the model's first calls seeing −2 to −3.7 m/s² accelerations (sgdrive's table above; hydra's was not printed).
- **Cause 1 (dominant): the staircase (§5.1).** The loop's first 56 m are the penalised zone, and the warm start puts the rover at s = 20 (`infer.py:423`: `centreline_spawn_fields(back = 16 + 6 × 2)`). Coasting at 6 m/s from s = 20 with zero throttle stops at s = 30 within 4 s (CPU replay).
- **Cause 2: controller braking.** Brake commands of 0.28–1.0 in rows 0–3 add to the loss. Max brake deceleration is 2.67 m/s² (`grip_accel`, clamp at a_max, `mars_scene.py:473-476`), so 6 → 0 m/s takes about 6 m, which is physically consistent. The "6 m/s may be inconsistent with braking or cornering at 1.2 m/s²" worry is only partly right: braking is 2.67 m/s², cornering at the loop's curvature needs 0.51 m/s² at 6 m/s, and the drive limit only matters for speeding up (net max acceleration on flat road = 1.202 − 0.05 − 0.011 v² = 0.76 m/s² at 6 m/s, 0.45 at 8 m/s, top speed about 10 m/s).
- **Pre-roll history** assumes 6 m/s straight behind the start (`infer.py:426-431`), which is not what happened afterwards; the first model calls therefore read history that does not match the rover's deceleration. Effect UNKNOWN.

### 4.2 Pure-pursuit tracker (`tracking.py`, `infer.py:301-349`)

| Candidate | Finding |
|---|---|
| Look-ahead vs Mars grip | **No problem on the nominal loop.** Max \|κ\| = 0.0141 1/m (R = 71 m, at s = 372 and 560); grip-limited speed ≥ 13.8 m/s everywhere; the steer-limited curvature at 6 m/s is 0.178 1/m. |
| Friction circle | **Real but small.** 8.8 % (hydra) and 12.8 % (sgdrive) of moving controls (v > 0.4 m/s) request more lateral acceleration than `lat_max` allows. All of them are brake ≥ 0.83 ticks: `lat_max = sqrt(a_max² − ax²)` goes to ≈ 0 and the plant freezes the yaw rate (`mars_scene.py:524-531`). The controller does not coordinate brake and steer. Computed from commanded (not lagged) inputs, so approximate. |
| Steering saturation | **sgdrive only: 25.3 % at lock** (hydra 0.1 %). Cause: arc-length look-ahead on a non-monotone polyline (§3.2). A Euclidean look-ahead of 4 m on the same logged plans gives median target distance 4.05 m and 0.0 % saturation (open loop). |
| Speed oscillation | **Yes, from plan swaps.** Throttle↔brake switches between consecutive controls: hydra 12 %, sgdrive 16 %. \|Δ(throttle−brake)\| is 0.31 within a row and 1.2 across a replan boundary; \|Δsteer\| is 0.006 vs 0.086 (hydra) and 0.034 vs 0.765 (sgdrive). The harness shows the tracker itself is stable with a clean plan (0 flips, speed ±0.01 m/s), so the chatter comes from the plan changing every 0.5 s, plus the lag inversion assuming a 0.5 s hold while the command is re-evaluated every 0.1 s (`infer.py:198-201` called with `horizon = 0.5` from `tracking.py:88,93`). |
| Plan-frame or timing mismatch | **None found.** Plan anchor, frames and ego state all come from the same simulated instant (`infer.py:480-511`). The cross-track error to the plan is 0.001 m median (hydra and sgdrive; max 0.43 / 0.098). That number is almost 0 by construction (the plan is re-anchored at the rover every 0.5 s), so `tracking_error_m` hides plan-vs-promise error (§5.5). |
| Stale-plan latency | **Not modelled.** The sim waits for each model call (sgdrive 13.9 s forward + 2.9 s render per call in the manifest `seconds`). Plans are never stale. Fine for a quality test, but the realism of "0.5 s replan" is zero-latency. |
| First 2 s | The warm-up rows are unscored, which is exactly where the speed is lost (§4.1). The scored window therefore starts at a cold-start speed with the state the warm-up left behind. |
| **Speed reference = plan point at tau + 0.5 s** (`setup_v2.py:46`, `tracking.py:85,87-88`) | **The main hydra effect.** At the 683 logged on-road states (s ≥ 62), hydra's plan has mean speed 0.71× ego over the first 0.5 s, 0.91× over 1 s, 1.36× over 2 s, 2.36× over 4 s (median ego v 0.98). A 0.5 s reference therefore commands a deceleration most of the time. Table in §4.3. |

Honest note: the "tau + 0.5 s" horizon came from the way my 10 Dec report §4(b) was implemented. The report said "take the speed from the plan's own spacing" without fixing the horizon; nuPlan's LQR uses `tracking_horizon = 10` × 0.1 s = 1 s and the PDM paper says it uses the first 2 s (my report, §4 table, citing [batch_lqr.py L60-L71] and arXiv 2306.07962; not re-opened today). A 0.5 s horizon is shorter than both.

### 4.3 What the tracker would command at the same logged states (open loop)

`whatif2.py`: at each logged call (on-road, s ≥ 62) I rebuild the car state and the plan polyline from the log and evaluate `tracking.path_action` with the speed-reference horizon changed. Caveat: throttle, brake and wheel lag states are set to 0, and only the first control after each replan is evaluated, so this shows the direction of the command, not the closed-loop result (**UNKNOWN** until run).

| Horizon | hydra median a_need (m/s²) / P(throttle > 0.5) / P(brake > 0.5) | sgdrive median a_need / P(throttle) / P(brake) |
|---|---|---|
| 0.5 s (current) | −1.28 / 0.17 / 0.51 | +1.59 / 0.80 / 0.00 |
| 1.0 s | −0.20 / 0.16 / 0.05 | −2.93 / 0.00 / 0.99 (hits the backward blip) |
| 1.5 s | +0.17 / 0.20 / 0.01 | −0.52 / 0.00 / 0.00 |
| 2.0 s | +0.40 / 0.36 / 0.01 | +0.36 / 0.26 / 0.00 |
| 3.0 s | +0.63 / 0.67 / 0.00 | +0.78 / 0.96 / 0.00 |

Hydra's rover on average ran 0.09 m ahead of the plan's 0.5 s pose (achieved speed 0.87 vs planned 0.56 m/s), so for hydra the plant was not the limit; the plan prefix was. For sgdrive, a horizon of 2.0 s or more is needed to step past the backward blip.

**Answer to Q2:** there is no instability in the tracker itself and grip is not binding on the loop. The new failure modes are (a) the 0.5 s speed reference locking the speed to a plan prefix, (b) arc-length look-ahead on a non-monotone plan, (c) command chatter at plan swaps, (d) no brake/steer coordination, and (e) a warm start that the terrain removes.

---

## 5. Remaining setup gaps (file:line at `df25587`, v2 code `0812392`)

| # | Gap | Evidence | Severity |
|---|---|---|---|
| 5.1 | **Staircase terrain at the start.** `roadH` is the nearest 2 m sample (`mars_scene.py:298`; TS `worlds.ts:553-556`, samples built at `worlds.ts:349-351`). Upward steps over 0.04 m take Δv = 0.22 × (60 × rise − 1.2) per crossing, independent of speed (`mars_scene.py:553-556`, `plant.ts:178-181`). In `hellas.json` samples (spacing exactly 2.0 m): 28 of 464 crossings qualify, all in s = 0–56 (rise 0.041–0.092 m, Δv 0.28–0.95 m/s). Full-throttle sustained speed in that zone is 1.96–5.43 m/s, min at s = 24. | `terrain_physics.py`; replay at ticks 10, 34, 64 for both hydra and sgdrive: −0.894, −0.946, −0.983 m/s (sgdrive), −0.899, −0.946, −0.998 (hydra) | **High.** It is a sampling artifact, not Mars physics: the true grade there is 0.02–0.046 (slope term only 0.1–0.17 m/s²). It affects every lap's first 56 m, including v1 (v1 spawn is at s = 32, in the zone). |
| 5.2 | **Warm start sits in that zone.** Start s = 20 (`infer.py:423`), scored from s = 26–28, hill ends at s = 56. | scored_start `v` 0.861 / 0.802 | High (same cause) |
| 5.3 | **Speed reference horizon 0.5 s** (`setup_v2.py:46`). | §4.3 | High |
| 5.4 | **Arc-length look-ahead on the polyline** (`tracking.py:49-62, 83-84`). The jitter that fools it is a model property (SGDrive), so any model with a noisy near-term plan will hit it. | §3.2, §4.3 | High for sgdrive |
| 5.5 | **Diagnostics hide plan-promise error.** `tracking_error_m` (`infer.py:326-327`) is distance to the plan just made from the rover's own pose (median 0.001 m). The real error (position at t + 0.5 s vs plan pose at 0.5 s) must be recomputed from `world_plan`; it was 0.109 m (hydra, median) and 0.207 m (sgdrive, 80 % short by > 0.1 m). `a_need` in the log is the **max** over the row's 5 controls (`infer.py:328`), and that is what `lap_policy` receives (`infer.py:348`, `lap_policy.py:95`). | | Medium |
| 5.6 | **No crawl stop rule.** `lap_policy.py:26-31`: stalled needs v < 0.05 and `a_need` ≤ 0.1 for 30 s, immobile needs < 1 m in 90 s. sgdrive crawled at 0.1–0.2 m/s and ran 2481 calls (41,887 s). See §6, F4. | `STATE.md`: wall 41887 s | High (cost) |
| 5.7 | **Frame logging.** `infer.py:592-600`: `last_k = len(rows) − 1` counts 10 Hz controls under v2, so the final frame is named `step4918` / `step12408` (control index) while other frames use row index. Only 5 frames per lap were pushed (steps 0, 248, 496, 736 and last for hydra). None is at the exit (hydra exit rows 756–765) or at an off-road start. | `ls out/frames/*v2*` | Medium |
| 5.8 | **Right-hand loop only.** The signed curvature of the loop is to the right at every 20 m sample from s = 0 to 920 (right zones at \|κ\| > 0.004 are s = 0–154 and 306–624; no left zone exists). `commands_fed` for hydra: R×75, S×351, R×67, S×211, R×279; no LEFT is ever issued. A model with a right bias is never penalised for it. | `v2_review` curvature table | Medium |
| 5.9 | **Road width and markings.** Road half width 7.4 m (`hellas.json` `halfWidth`; 14.8 m total), shoulder 5 m, road and ground share the regolith texture, only white edge lines. Whether NAVSIM models are confused by such a wide, unmarked carriageway is **UNKNOWN**. Hydra rode 3–5 m right of centre for most of the lap (sampled lateral −5.5 … +2.5 m between s ≈ 40 and 560, mostly −3 to −5). | `exit_analysis.py` | Medium (interpretation) |
| 5.10 | **RIGHT command semantics.** The OpenScene rule (`route.py:245`, 20 m, ±2 m) gives RIGHT where κ ≥ 0.01. In NAVSIM that command normally marks an intersection turn. Hydra's first call (RIGHT, v = 6) planned a hard turn, end (15.1, −9.9), heading −76°, and drifted right by 5 m within the first 40 m, then stayed off-centre for hundreds of metres. In later RIGHT rows (n = 187) the plan end is mild (y −0.31 at x 9.3, the road needs −0.51). | `calls[0]`, `exit_analysis.py` | Medium (HYPOTHESIS that it matters at bends) |
| 5.11 | **Progress bookkeeping.** `progress_m` includes the warm-up distance (6 m hydra, 8 m sgdrive); `scored_need_m` differs per rover (952.364 vs 950.364); old runs start at s = 32. Use `scored_progress_m`. | | Low |
| 5.12 | **Run cost is set by speed.** Hydra: 7.9 s per call (render 6.3, forward 1.44). sgdrive: 16.9 s per call (render 2.87, forward 13.9). Two calls per simulated second under v2 means a 950 m lap at 1 m/s is about 1900 calls (4.2 h hydra); at 3 m/s about 1.4 h. | manifest `seconds`, `STATE.md` | Medium |
| 5.13 | **Seed.** `torch.manual_seed(0)` before every sgdrive planner call (`adapters/sgdrive.py:345`), so near-identical states give near-identical diffusion noise. Whether the backward blip is the model or the seed is **UNKNOWN**. | | Low–Medium |
| 5.14 | **Unscored lap pieces.** No runs for the nuScenes models or for djepa under v2 yet; nusc3s command rule untested on GPU. | | Info |

What the evidence does **not** show: the camera rig, the OpenScene command sequence, plan-frame/timing, and cornering grip are not responsible for the two v2 failures.

---

## 6. Ranked fixes and ablations (proposals only)

GPU costs use the measured wall per call: hydra 7.9 s, sgdrive 16.9 s (1 call per 0.5 s of simulated time, 120 calls per simulated minute). T4 quota: STATE.md says 10.27 h were left before gtrs_dense launched (22:03 IST on 11 Dec), and gtrs_dense and ltf are still queued.

### Fixes (CPU first)

| Rank | Fix | Expected signal | GPU cost |
|---|---|---|---|
| **F1** | **Neutralise the start staircase.** Options: (a) linear interpolation of `roadH` along s in `World.project` (and the same in `worlds.ts`, then re-export `hellas.json` because `sources` hashes change). This is terrain discretisation only; g, μ and the drive factor stay. (b) Or start and score past the zone (s ≥ 64) and say so. | CPU harness: full throttle from 6 m/s at s = 20 reaches 7.9 m/s at s = 52 with interpolation vs 3.9 m/s at s = 56 now; scored-start speed in logs should be 5–6 m/s | 0 (CPU check with `hill_counterfactual.py`) |
| **F2** | **Speed reference horizon 1.5–2.0 s** (`setup_v2.py:46`; guard against the plan end). | §4.3 table: hydra median a_need +0.17…+0.40 vs −1.28; sgdrive escapes the blip at 2.0 s | 0 to implement; see A1 |
| **F3** | **Euclidean look-ahead on the plan polyline** (first plan point at distance ≥ L from the rover) instead of arc length (`tracking.py:83-84`). | sgdrive look-ahead median 0.98 → 4.05 m, saturation 17.6 % → 0 % at the logged states (§4.3 run) | 0 |
| **F4** | **Crawl stop rule** in `lap_policy.py` (progress < 30 m in 120 s after the warm-up). Checked on the logs: stops sgdrive at row 326 (t = 163 s), saves 2155 calls ≈ 10.1 h; on hydra it does not fire before the exit. | stop reason `crawling`, hours saved | 0, saves GPU |
| **F5** | **Plan-promise metric** in the log (position at t + 0.5 s vs plan pose) and frames saved at off-road start, first contact and every 10 s. Fix `last_k` (`infer.py:592`). | diagnosable exits | 0 |
| **F6** | **Brake/steer coordination:** cap brake at 0.8 when \|steer\| > 0.1 and v > 0.4, or scale steer by the friction circle. | friction-circle excesses 8.8 % / 12.8 % → ~0 | 0 |
| **F7** | **Optional, needs an approval from Sudesh:** a monotone plan filter (cumulative max of x along the heading) before tracking. It changes the model's plan geometry, which the repo avoids ("nothing invents steer, throttle or brake"). Use only as a labelled diagnostic arm. | sgdrive with 1.0 s horizon no longer brakes | 0 |
| **F8** | **Pre-flight plan-shape probe** for every candidate rover: 4 calls each on a flat straight road at v ∈ {0, 1, 3, 6} m/s. Report monotonicity and plan speed ratio at 0.5, 1, 2, 4 s. Rejects tracker-hostile plan shapes before an 8–12 h lap. | e.g. sgdrive blip at v = 0 is caught in minutes | ≈ 0.3 T4-h total (load 45 s sgdrive, 13 s hydra; 4 calls each; **UNKNOWN** for the other rovers) |

### One-variable-at-a-time GPU ablations

All arms start after F1 (or at s ≥ 64) so the hill does not confound them. A cold-start arm needs `START_V` below 5 m/s, which `setup_v2.py:42-43,78-80` currently refuses. Use 60 s simulated segments (120 calls) unless stated: hydra ≈ 0.26 T4-h per arm, sgdrive ≈ 0.56 T4-h per arm.

| # | Variable (everything else = v2 as run) | Models | Expected signal if my diagnosis is right | Approx. GPU |
|---|---|---|---|---|
| A0 | **Baseline** on the post-hill start (reproduces v2 minus the hill) | hydra, sgdrive | scored-start v ≈ 5 m/s; hydra speed plateau ≈ 1 m/s (drift ≈ 0 between 0.5 and 2.5 m/s, `sg_stats` drift table) unless F1 changes the plan | 0.26 + 0.56 h |
| A1 | Speed-reference horizon 0.5 → 2.0 s | hydra, sgdrive | hydra mean v rises above 2 m/s; sgdrive leaves the standstill (speed > 1 m/s within 30 s). If sgdrive does not, the blip is deeper than the tracker. | 0.26 + 0.56 h |
| A2 | Replan every 2 s (hold 4 rows, `infer.py:399-402` guard lifted) with the current tracker | sgdrive first | same escape as v1 (1.26 m/s after 4 s) | 0.56 h |
| A3 | Euclidean look-ahead only | sgdrive | steering saturation 25 % → 0; speed unchanged (isolates steering from speed) | 0.56 h |
| A4 | Command STRAIGHT everywhere vs openscene, post-hill start with a bend probe at s = 540–590 | hydra | if the s = 572 exit disappears, RIGHT semantics matter (5.10) | 0.26 h per arm (probe ≈ 50 m at 1 m/s) |
| A5 | **Bend probe:** start at s = 520, v = 3, lateral offsets {0, −3, −5} m, openscene command, 60 s | hydra | tests "already 5 m inside + RIGHT + sharpest bend (R = 71 m)" | 3 × 0.26 = 0.8 h |
| A6 | ROUTE_CMD=openscene vs the old `turn` rule with the same tracker | hydra | attributes the first-exit shift (s 428 → 572) to the command rule | 0.52 h |
| A7 | Mirrored loop | hydra | detects the right bias (5.8); needs world generation, effort **UNKNOWN** | UNKNOWN |
| A8 | sgdrive ego acceleration fed as 0 for the model (diagnostic only; breaks NAVSIM faithfulness) for the first 5 calls from the logged states | sgdrive | removes the plan collapse in rows 1–4 if acceleration drives it | ≈ 0.2 T4-h |
| A9 | Legacy vs NAVSIM camera rig for sgdrive (needs a flag; today `cams_v2` is bundled into SETUP=v2) | sgdrive | isolates the rig effect on the standstill plan | 0.56 h per arm |

Suggested order given the quota: F1–F6 on CPU; F8 (0.3 h); A0 + A1 + A3 on hydra and sgdrive (≈ 2.4 T4-h); then A2, A4/A5. A full-lap v2 re-run of sgdrive only after F2/F3 and F4 are in.

---

## 7. Checks that came back clean (so nobody re-does them)

- The plant port reproduces the logged runs exactly (the replay above), and `check` values match (`port_check` in the manifest: `plant_max_err` 2.8e−14).
- Ideal-plan tracking (harness): speed error ≤ 0.01 m/s at 1, 2, 4 m/s; 6 m/s ±0.01 (min 5.99); 8 m/s ±0.13; lateral error ≤ 0.07 m on the bends (R ≥ 71 m); no steer flips; from rest it reaches the plan speed (`gens.py`, 40 s runs).
- Plans are anchored where the model was called (`infer.py:508-511`), history frames come from `snaps` (`infer.py:480, 495`).
- `START_V` and the warm-up rules are as documented (`setup_v2.py:42-87`).

## 8. Caveats

- The `whatif` evaluations are open loop at logged states (lag states set to 0, first control after each replan only). They show direction, not closed-loop speed.
- My harness uses the repo's `step_car`, `plant_action` and `path_action` unchanged, but its own row loop and its own plan generators; plan generators are not models.
- The friction-circle counts use commanded rather than lagged inputs.
- I did not open the TS viewer's runtime behaviour; the staircase is read from `plant.ts` / `worlds.ts` source and reproduced in the Python port.
- gtrs_dense and ltf v2 were not finished when I looked (STATE.md last written 22:03 IST).

## Appendix: reproduce

```
cd /workspace/idea_creator/research/v2_review
python3 replay_sg.py sgdrive_openscene_v2 2        # stair drops at ticks 10, 34, 64
python3 replay_sg.py hydra_mdp_openscene_v2 4
python3 terrain_physics.py                          # staircase zone, curvature, grip limits
python3 hill_counterfactual.py                      # stair vs interpolated roadH, coasting
python3 sg_stats.py sgdrive_openscene_v2            # plan shape, controls, command counts
python3 sg_stats.py hydra_mdp_openscene_v2
python3 exit_analysis.py hydra_mdp_openscene_v2     # lateral by s, commands
python3 ctrl_stats.py                               # chatter, plan-swap steps, friction circle
python3 whatif_horizon.py; python3 whatif2.py       # tracker what-ifs at logged states
python3 surrogate.py                                # ideal/surrogate tracker harness (surrogate result not used: it collapsed to v = 0 because low-speed bins are too sparse; not evidence)
python3 table_all.py                                # table in §2 (table_all.json)
```
Frames opened: `out/frames/hydra_mdp_openscene_v2_step{00,248,496,736}_cam_f0.png`, `…_step4918_cam_f0.png`, `…_step4918_cam_l0.png`, `sgdrive_openscene_v2_step{00,624,1248,1864,12408}_cam_f0.png`.
