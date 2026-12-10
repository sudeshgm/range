status: DONE
run: 2026-12-07 05:30 UTC
by: gpu-bot
platform: Kaggle T4
range_main_sha: 1ae4b90ec0d6f11aa008d9a9138400b0ef21f422
command: ROVER=sgdrive MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py (same-start, NASA look)
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, look=nasa, steps=91, distance_m=31.59, final_v=0.0, command [0.0, 0.0, 0.0018], tracking_error_m mean=1.799 max=8.825, model_calls=12, stop_reason=off_road, progress_m=32.0, weights_matched=396/396
  ipad: loaded, mode=mars, look=nasa, steps=123, distance_m=42.99, final_v=0.0, command [0.0, 0.5555, 0.0], tracking_error_m mean=1.621 max=8.943, model_calls=16, stop_reason=off_road, progress_m=40.0, weights_matched=423/423
  sgdrive: loaded, mode=mars, look=nasa, steps=204, distance_m=325.15, final_v=0.0, command [-1.0, 1.0, 0.0], tracking_error_m mean=2.132 max=9.348, model_calls=26, stop_reason=off_road, progress_m=356.0, weights_matched vlm=1119/1119 planner=347/347
trace: out/trace.json holds the commands from the real forwards on Hellas (4 s plan hold, NAVSIM style) for all three rovers. Mars closed-loop complete for djepa (NASA look, same-start, off_road at 32 m), ipad (NASA look, same-start, off_road at 40 m), and sgdrive (off_road at 356 m).
note: manifest matches SHA 1ae4b90ec0d6f11aa008d9a9138400b0ef21f422. Every rover loaded. Mars closed-loop for all three (STEPS=finish, plan hold) complete; none finished the route (all stopped off_road).
cpu-bot checked: manifest matches, every rover loaded. 2026-12-07

## Turn-lap table (2026-12-10, ROUTE_CMD=turn, same start; progress_m of need_m 946.364)
Superseded by the grouped table below (lap-policy rerun at 94fca98). Old rules (drag trap): hydra_mdp (camera only) 398 | sgdrive 84 | djepa 30 | ltf 30 | recogdrive 30 | uniad 28 | ipad 26 | vad 22 (all off_road)
skipped: DiffusionDrive, GoalFlow (LiDAR); TCP (target point); WoTE (LiDAR, not attempted)

## Turn-lap table grouped by training data (2026-12-10, ROUTE_CMD=turn, same start; progress_m of need_m 946.364)
Compare rows inside one group only: they were trained on the same data. Architecture columns come from `architecture.py` (paper or code; the full table with sources and the unverified marks is in NEXT10.md).

**New results: lap-policy rerun at 94fca98** (GPU Bot, Kaggle T4, $0; pushes b38a5d8 ... 3deadcd). Off-road no longer ends a lap and off-road drag is recoverable. A lap ends only at `finished`, `stalled`, `immobile` (90 s inside a 1 m disc although the plan asked for acceleration), `out_of_bounds` (> 25 m from the centreline) or `max_steps` (`lap_policy.py`). `off_road_s` = total seconds the rover was off the road during the lap (an event, not a stop). The last column is the same rover's lap under the **old rules (drag trap)**: constant 1.35 m/s^2 off-road drag that full throttle could not beat, plus a stop after 30 s off-road or with no progress.

### training_data = navsim_navtrain
| rover | arch_family | backbone | bev | temporal | progress_m (new) | stop_reason (new) | off_road_s (new) | old rules (drag trap) |
|---|---|---|---|---|---|---|---|---|
| hydra_mdp (camera only) | vocabulary scoring | V2-99 | no | no | 402 | out_of_bounds | 9.0 | 398 off_road |
| sgdrive | VLM + diffusion | InternVL3-2B | no | yes (4 frames) | 122 | out_of_bounds | 141.5 | 84 off_road |
| gtrs_dense | vocabulary scoring | V2-99 | no | no | 76 | out_of_bounds | 6.5 | 76 off_road |
| ego_mlp (blind control) | single regression | none | no | no | 62 | out_of_bounds | 31.0 | 22 stuck |
| gtrs_aug | vocabulary scoring | V2-99 | no | no | 58 | out_of_bounds | 8.5 | 56 off_road |
| drivor | proposal scoring | ViT-S DINOv2 + LoRA | no | no | 44 | out_of_bounds | 6.0 | 44 stuck |
| gtrs_dp | diffusion | V2-99 + BEV queries | yes | no | 38 | immobile | 95.0 | 34 off_road |
| recogdrive | VLM + diffusion | InternVL3-2B | no | yes (4 ego poses; 1 image) | 36 | out_of_bounds | 104.0 | 30 off_road |
| ltf | single regression | ResNet-34 | yes | no | 32 | out_of_bounds | 7.5 | 30 off_road |
| ipad | proposal scoring | ResNet-34 | no (sparse proposal queries) | no | 28 | out_of_bounds | 11.5 | 26 off_road |
| prix | diffusion | ResNet-34 + CaRT | no | no | 22 | out_of_bounds | 7.5 | 22 off_road |
| djepa | single regression (perception-free) | ViT-L V-JEPA 2 | no | yes (2 frames) | -56 | out_of_bounds | 28.5 | 30 off_road |
| diffusiondrive | diffusion | ResNet-34 + LiDAR | yes | no | skipped (needs LiDAR) | | | |

### training_data = nuscenes
| rover | arch_family | backbone | bev | temporal | progress_m (new) | stop_reason (new) | off_road_s (new) | old rules (drag trap) |
|---|---|---|---|---|---|---|---|---|
| law | world model (perception-free) | Swin-T | no | no | 38 | immobile | 137.5 | 14 off_road |
| uniad | modular perception + planning | ResNet-101-DCN | yes | yes (3 frames) | 36 | out_of_bounds | 13.5 | 28 off_road |
| vad | modular perception + planning | ResNet-50 | yes | yes (4 frames) | 26 | out_of_bounds | 10.0 | 22 off_road |
| ssr | sparse scene | ResNet-50 | yes | yes (3 frames) | 18 | out_of_bounds | 8.5 | 16 off_road |
| sparsedrive | sparse scene | ResNet-50 | no | yes (4 keyframes, replayed per call) | 10 | immobile | 107.0 | 12 stuck |

Rows are ordered by new progress inside each group. Notes on the new laps:
- 14 of 17 ended `out_of_bounds`, 3 `immobile` (gtrs_dp, law, sparsedrive), none finished (need 946.4 m), none `stalled`.
- djepa -56 m: signed along-route progress. It reached 30 m, left the road, turned around, came back on the road heading the wrong way and drove backwards along the route (30 -> -56) before leaving the road again and crossing the 25 m boundary.
- sparsedrive 10 m is below its own peak of 12 m (step 14): it drifted back slightly while stuck off-road.
- The three `immobile` laps and recogdrive spent long stretches off-road at v ~ 0 with the plan asking for throttle (off_road_s 95-141 s). The soft off-road drag lets a rover climb back only when it can build speed toward the road; the berm at the lane edge still holds a rover stopped at its foot (see JOB.md "Lap policy").

### training_data = bench2drive
| rover | arch_family | backbone | bev | temporal | turn-lap progress_m |
|---|---|---|---|---|---|
| tcp | waypoints + control | ResNet-34 | no | no | skipped (needs a target point) |

Viewer: every turn lap above is in `public/traces/hellas-laps.json` (keys `<rover>_turn`); screenshot of the lap-policy rerun: `/workspace/range-plans/viewer/turn-laps-lappolicy-legend.png` (earlier, old rules: `turn-laps-sparsedrive-legend.png`).

Ready for GPU sanity, not run: none (gtrs_aug and sparsedrive ran on the GPU). Queued, not built: momad (skipped: random NextTokenPredictor, see NEXT10.md). See NEXT10.md.
