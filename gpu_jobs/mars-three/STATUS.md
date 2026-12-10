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
hydra_mdp (camera only) 398 | sgdrive 84 | djepa 30 | ltf 30 | recogdrive 30 | uniad 28 | ipad 26 | vad 22 (all off_road)
skipped: DiffusionDrive, GoalFlow (LiDAR); TCP (target point); WoTE (LiDAR, not attempted)

## Turn-lap table grouped by training data (2026-12-10, ROUTE_CMD=turn, same start; progress_m of need_m 946.364)
Compare rows inside one group only: they were trained on the same data. Architecture columns come from `architecture.py` (paper or code; the full table with sources and the unverified marks is in NEXT10.md). All laps ended off_road unless noted.

### training_data = navsim_navtrain
| rover | arch_family | backbone | bev | temporal | turn-lap progress_m |
|---|---|---|---|---|---|
| hydra_mdp (camera only) | vocabulary scoring | V2-99 | no | no | 398 |
| gtrs_dense | vocabulary scoring | V2-99 | no | no | 76 (GPU Bot, Kaggle T4, 06c9327; sanity 4 pass + 2 warn) |
| sgdrive | VLM + diffusion | InternVL3-2B | no | yes (4 frames) | 84 |
| djepa | single regression (perception-free) | ViT-L V-JEPA 2 | no | yes (2 frames) | 30 |
| ltf | single regression | ResNet-34 | yes | no | 30 |
| recogdrive | VLM + diffusion | InternVL3-2B | no | yes (4 ego poses; 1 image) | 30 |
| ipad | proposal scoring | ResNet-34 | no (sparse proposal queries) | no | 26 |
| ego_mlp (blind control) | single regression | none | no | no | 22 stuck (GPU Bot, 3bc9dce; sanity pass 8/8) |
| prix | diffusion | ResNet-34 + CaRT | no | no | 22 off_road (GPU Bot, 78670a0; sanity 6/6; 11 model calls) |
| drivor | proposal scoring | ViT-S DINOv2 + LoRA | no | no | 44 stuck (GPU Bot, 8cd537c, code a66050a; sanity 4 pass + 2 warn: mirror, command_flip; 15 model calls) |
| gtrs_aug | vocabulary scoring | V2-99 | no | no | not run: GPU sanity at 83f89f6 stopped at load (teacher vocab = EMA-drifted copy of 8192.npy, max 7.1e-4 m); loader fixed to the official behaviour, re-run pending |
| gtrs_dp | diffusion | V2-99 + BEV queries | yes | no | 34 off_road (GPU Bot, ee97265, code 83f89f6; strict 777/777; sanity 3 pass + 2 warn (mirror, command_flip) + 1 fail: determinism only, fresh diffusion noise per call; 13 model calls) |
| diffusiondrive | diffusion | ResNet-34 + LiDAR | yes | no | skipped (needs LiDAR) |

### training_data = nuscenes
| rover | arch_family | backbone | bev | temporal | turn-lap progress_m |
|---|---|---|---|---|---|
| uniad | modular perception + planning | ResNet-101-DCN | yes | yes (3 frames) | 28 |
| vad | modular perception + planning | ResNet-50 | yes | yes (4 frames) | 22 |
| law | world model (perception-free) | Swin-T | no | no | 14 off_road (GPU Bot, 178d72d, code 9dc808b; strict 368/368; sanity 5 pass + 1 warn (straight_road); 15 model calls; inputs: 6 cameras + calibration + command only) |
| ssr | sparse scene | ResNet-50 | yes | yes (3 frames) | 16 off_road (GPU Bot, 92263f9, code 53060ce; strict 583/583; sanity 5 pass + 1 warn (mirror); 13 model calls) |
| sparsedrive | sparse scene | ResNet-50 | no | yes (4 keyframes, replayed per call) | ready for GPU sanity (adapter built; not run; inputs: 6 cameras + calibration + own pose + command) |

### training_data = bench2drive
| rover | arch_family | backbone | bev | temporal | turn-lap progress_m |
|---|---|---|---|---|---|
| tcp | waypoints + control | ResNet-34 | no | no | skipped (needs a target point) |

Viewer: every turn lap above is in `public/traces/hellas-laps.json` (keys `<rover>_turn`); screenshot `/workspace/range-plans/viewer/turn-laps-next10-legend.png`.

Ready for GPU sanity, not run: gtrs_aug (re-run after the vocab fix), sparsedrive (nuscenes); commands in JOB.md. Queued, not built: momad (skipped: random NextTokenPredictor, see NEXT10.md). See NEXT10.md.
