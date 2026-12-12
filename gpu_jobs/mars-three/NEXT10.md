# Phase 2: the next 10 models (camera only, ego status + turn command only)

Fairness rule for every rover: inputs are cameras, the rover's own ego status (velocity / acceleration / CAN bus from its own
pose and motion) and the turn-level command. No LiDAR (LiDAR-required models skipped), no target / goal / route point, nothing
derived from the centreline offset. Nothing in an adapter invents steer / throttle / brake.
Checked on 2026-12-10 (IST). "Verified" = repo commit, licence, weight URL, size, sha256 and tensor names/shapes read from the
HF zip index over HTTP Range (tools: `/workspace/range-plans/next10/remote_ckpt.py`).

## Built (ready for GPU; CPU-tested here)

| order | rover | repo @ commit (licence) | weights (size, licence) | trained on | inputs | command / horizon | CPU result here |
|---|---|---|---|---|---|---|---|
| 1 | `gtrs_dense` | NVlabs/GTRS @92a740de (Apache-2.0) | HF Zzxxxxxxxx/gtrs `gtrs_dense_vov.ckpt` 945,297,414 B, sha 8bab5fb8... (no licence on card) | NAVSIM navtrain (nuPlan) | l0+f0+r0 stitch 2048x512 + status | NAVSIM 4-way command, 40 x 0.1 s | strict 796+vocab load, deterministic forward (RIGHT -> end y -3.6 m) |
| 2 | `ego_mlp` | autonomousvision/navsim @0811876c (Apache-2.0) | HF autonomousvision/navsim_baselines `ego_status_mlp_seed_0.ckpt` 6,518,594 B, sha 87d75b0f... (Apache-2.0) | navtrain | none (blind control) | 4-way command, 8 x 0.5 s | sanity pass; turn lap stuck at 22 m |
| 3 | `prix` | KTH-RPL/prix branch prix @7e71545 (MIT) | HF maciejw94/prix512 `shared512.ckpt` 448,338,133 B, sha 658e9067... (MIT) | navtrain | l0+f0+r0 stitch 1024x256 + status (LiDAR arg discarded by the backbone) | 4-way command, 8 x 0.5 s | strict 442/442, lidar-independent; sanity pass 6/6; turn lap off_road at 20 m |
| 4 | `drivor` | valeoai/DrivoR @fc6e5aa1 (Apache-2.0) | GitHub release `model_weights` `drivor_Nav1_train_only_85k_25epochs.ckpt` 305,525,829 B, sha 0c4d66b0... (no weight licence stated) | navtrain only (85k, 25 epochs) | f0+b0+l0+r0 at 1148x672 + last ego status (pose 0, velocity, acceleration, command) | 4-way command, 8 x 0.5 s | strict 467/467, deterministic; sanity 4 pass + 2 warn (mirror, command_flip at rest); 2.5 s per forward on 8 CPU cores |
| 5 | `gtrs_aug` | NVlabs/GTRS @92a740de (Apache-2.0) | HF Zzxxxxxxxx/gtrs `gtrs_aug_vov.ckpt` 692,722,574 B, sha c1c433be... (no licence on card) | NAVSIM navtrain | l0+f0+r0 stitch 2048x512 + status | NAVSIM 4-way command, 40 x 0.1 s | READY FOR GPU SANITY. 846/846 names + shapes vs the remote index, teacher default (student: `GTRS_AUG_WEIGHTS=student`), first-stage plan; random-weight CPU forward ok; no DP candidates |
| 6 | `gtrs_dp` | NVlabs/GTRS @92a740de (Apache-2.0) | HF Zzxxxxxxxx/gtrs `gtrs_dp.ckpt` 1,390,685,430 B, sha c24aadb0... (no licence on card) | NAVSIM navtrain | l0+f0+r0 front stitch + l2+b0+r2 rear stitch (both 2048x512) + status | NAVSIM 4-way command, 8 x 0.5 s | READY FOR GPU SANITY. 777/777 names + shapes vs the remote index; 100 proposals, standalone pick = proposals[0]; random-weight CPU forward ok |
| 7 | `law` | BraveGroup/LAW @b2f6a784 (Apache-2.0) | Google Drive `LAW.pth` 475,149,415 B, file id 1lpSDtBv...; no published sha256 (the GPU run logs it) | nuScenes (6 cams, 1600x900 x 0.4) | 6 cameras at 640x360 + camera calibration + 3-way command ONLY (no ego status, no CAN bus, no target; the head never receives `ego_info`) | VAD (Right, Left, Straight) command, 6 x 0.5 s, heading derived_tangent | READY FOR GPU SANITY. 368/368 names + shapes vs the Range-read index (Drive honours HTTP Range) and vs the model built from LAW's own code; exact-size check + sha256 log + loud strict match in the adapter; random-weight CPU forward ok, plan bit-identical when ego status / target / CAN bus are poisoned |
| 8 | `ssr` | PeidongLi/SSR @9b17910e (Apache-2.0) | Google Drive `ssr.pth` 401,048,428 B, file id 190YmrH4...; no published sha256 (the GPU run logs it) | nuScenes (6 cams, 1600x900 x 0.4) | 6 cameras at 640x360 + camera calibration + the rover's own 18-value CAN bus (exactly as `vad`: pose / motion) + 3-way command. `ego_his_encoder=None`, `ego_lcf_feat_idx=None`: no ego-history / ego-status vector, no target, no centreline | VAD (Right, Left, Straight) command, 6 x 0.5 s, heading derived_tangent | READY FOR GPU SANITY. 583/583 names + shapes vs the Range-read index and vs the model built from SSR's own head / transformer code (HeadShell runs `SSRHead.forward` unbound, no mmdet DETRHead init); exact-size check + sha256 log + loud strict match; random-weight CPU forward 6 s; plan bit-identical when velocity / history / a target point / a route / a centreline offset are poisoned (ego dict raises on any other read); CAN bus and images do move the plan |
| 9 | `sparsedrive` | swc-17/SparseDrive @fbadea69 (MIT) | GitHub release v1.0 `sparsedrive_stage2.pth` 1,033,678,905 B (size re-checked by HEAD 2026-12-10, index read with HTTP Range, never downloaded here); no published sha256 (the GPU run logs it) | nuScenes (6 cams, 1600x900 x 0.44, bottom 256 rows) | 6 cameras at 704x256 + `projection_mat` + the rover's own pose (`T_global` from pos / yaw / pitch / roll) + timestamps + 3-way command. No ego-status vector (`ego_status` is a training target only), no velocity / acceleration read, no target, no centreline. The planning ego anchor's velocity is the model's own previous `plan_status` | VAD (Right, Left, Straight) command, 6 x 0.5 s, collision-rescored, heading derived_tangent | READY FOR GPU SANITY. 1324/1324 names + shapes vs the Range-read index and vs the model built from the official classes (inference-only: loss / sampler cfgs None); k-means anchors built as NaN placeholders and asserted overwritten by the strict load; `flash_attn` replaced by a plain fp32 softmax stand-in (= torch MultiheadAttention to 1.8e-7, with and without a key-padding mask); pure-torch DeformableAggregation (grid_sample, kernel border rule); VAD-style replay (banks reset, 4 keyframes per call); random-weight CPU forward 12 s per call (8 cores); poison test bit-identical (garbage target / route / centreline / velocity / acceleration / yaw rate, every other read raises); pose history and images move the plan |

## Queue (shortlisted, scoped 2026-12-10, not built) (orders 1-9 are built above)

| order | model | repo @ commit (licence) | weights (size; HTTP Range) | inputs / ego status / fairness | build effort |
|---|---|---|---|---|---|
| 10 | MomAD (SKIPPED for now, owner 2026-12-10) | adept-thu/MomAD @7d224760 (MIT; `open_loop/` is the nuScenes code) | HF ZI-YING/MomAD_nuScenes_stage2_planing_3s `iter_29300.pth` 1,037,425,791 B (sha256 2ff1cf97...; 6 s: `iter_11720.pth` 1,040,595,929 B, 1333e782...); no licence on the cards; Range works; 1342 tensors | SparseDrive + momentum: the head keeps its previous plan / plan queries and needs the previous sample (it calls `self.nusc.get('sample', token)['prev']`, i.e. the nuScenes devkit, to detect a scene start; in training it seeds the previous plan with `gt_ego_fut_trajs`, at eval with its own output). It also builds `NextTokenPredictor(256, 128)` inside `forward` on every call after the first frame (random weights, not in the checkpoint: **FLAG: any plan from the official MomAD code after the first frame depends on a randomly initialised `NextTokenPredictor`, so no MomAD number is trustworthy until that module is loaded from the checkpoint or removed; do not build MomAD without settling this**). Same inputs as SparseDrive otherwise | hardest: all of SparseDrive's blockers + the devkit lookup and the in-forward random module have to be patched, which departs from the official code |

### SparseDrive: built 2026-12-10 (the plan that stood here is done)

All six steps of the earlier plan are in `adapters/sparsedrive.py` (+ `adapters/sparsedrive_ops.py`), tested by `test_sparsedrive.py`
and `test_sparsedrive_ops.py`: (1) `flash_attn` stand-in (sys.modules entries, plain fp32 softmax per varlen segment, mask polarity
True = keep as in flash's `unpad_input`; FlashMHA keeps its own parameter names `in_proj_weight` / `out_proj`); (2) the official
`SparseDrive` detector and heads constructed with loss / sampler cfgs set to None (inference only, `InferenceSampler` with no
denoising groups); (3) the pure-torch op registered as `projects.mmdet3d_plugin.ops.deformable_aggregation`; (4) VAD-style replay:
each call resets both instance banks and the instance queue and runs the last 4 keyframes (0.5 s apart), so the ego anchor sees
the model's own `plan_status` from the replayed previous frame (asserted with hooks on `prepare_planning` / `cache_planning`);
(5) the test aug as a rendered rig (K x 0.44, cy - 140, 704x256), `projection_mat` = K' @ inv(cam2ego) @ lidar2ego; (6) strict
1324-tensor match vs the model and the committed index, exact size, sha256 log, NaN anchor placeholders asserted overwritten.
Approximation to log: the official test loop carries the banks across the whole scene; Range replays a fixed 2 s clip per call.

## Architecture of every rover (run and queued), grouped by training data

Long-term goal (owner, 2026-12-10): find which planner architecture generalises to unseen wild scenes, comparing models trained
on the same data. Compare inside one group: the rows of `navsim_navtrain` were all trained on the same navtrain split. Every
fact is from the model's paper or code (source column); a field listed under `unverified` was not confirmed and is a guess.
`bev` = a dense BEV grid feature map is built (a sparse or proposal-anchored query set counts as no). `uses_temporal_history`
= earlier camera frames or earlier ego poses are read. The data lives in `architecture.py` (checked by `test_architecture.py`;
this block is generated by `python3 gpu_jobs/mars-three/architecture.py table`).

<!-- arch-table:start -->
### training_data = navsim_navtrain

| rover | state | arch_family | backbone | bev | uses_temporal_history | extra data (not in the split) | unverified | source |
|---|---|---|---|---|---|---|---|---|
| `sgdrive` | built | VLM + diffusion: VLM with scene-to-goal world-knowledge heads feeds a diffusion planner (RL stage 3); 4 frames and 4 ego poses | InternVL3-2B | no | yes | stage-1 VLM world-cognition data: not recorded here | extra_data | SGDrive arXiv 2601.05640; LogosIntelligenceLab/SGDrive (code) |
| `recogdrive` | built | VLM + diffusion: driving-pretrained VLM hidden state conditions a DiT diffusion planner (DiffGRPO); images are the current front frame only; the prompt carries 4 past ego poses (so temporal = ego poses only) | InternVL3-2B | no | yes | VLM pretrained on a driving visual-QA dataset (paper); size not recorded here | extra_data | ReCogDrive arXiv 2506.08052; xiaomi-research/recogdrive (code) |
| `diffusiondrive` | built | diffusion: truncated diffusion from 20 anchors; the checkpoint reads LiDAR (our rover feeds a ray-cast LiDAR, so it is NOT a camera-only entry) | ResNet-34 (TransFuser camera + LiDAR) | yes | no | - | - | DiffusionDrive arXiv 2411.15139; hustvl/DiffusionDrive (code) |
| `prix` | built | diffusion: camera-only DiffusionDrive-style head (20 anchors, 2 DDIM steps); auxiliary BEV semantic head on image FPN features, no BEV grid in the planning path; the LiDAR argument is discarded | ResNet-34 + shared CaRT transformer (dim 512) | no | no | - | - | PRIX arXiv 2507.17596; KTH-RPL/prix @7e71545 (code) |
| `gtrs_dp` | built | diffusion: GTRS-DP: front + rear (l2|b0|r2) 16x64 image tokens + 8x8 learned BEV queries -> 3-layer fusion encoder -> 64 BEV tokens + status; 5-layer DDPM decoder samples 100 proposals (8 x 0.5 s); standalone pick = proposals[0]; single frame (use_temporal_bev_kv false) | V2-99 VoVNet (DD3D-pretrained init) | yes | no | - | - | GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de navsim/agents/dp (code) |
| `simscale_dd` | built | diffusion: DiffusionDrive truncated diffusion from 20 anchors, camera-only (latent=True) on a 2048x512 stitch; trained on navtrain plus SimScale's simulated pseudo-expert scenes | ResNet-34 (TransFuser, camera only: learned LiDAR latent) | yes | no | SimScale simulated scenes (3D-reconstruction re-renders of navtrain with pseudo-expert trajectories); size not recorded here | - | SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/diffusiondrive (code) |
| `ipad` | built | proposal scoring: iteratively refines sparse proposal-anchored BEV queries (ProFormer; paper: no dense BEV grid), scores proposals; single frame | ResNet-34 | no | no | - | - | iPad arXiv 2505.15111; Kguo-cs/iPad @78f990a (paper + bev_feature_build) |
| `drivor` | built | proposal scoring: 16 learned register tokens per camera (4 cameras, 1148x672) -> 64 trajectory proposals + a PDM sub-score head; ego_status[:, -1] only, current frame only (code); the checkpoint here is the navtrain-only one | ViT-S DINOv2-reg4 + LoRA (rank 32) | no | no | - | - | DrivoR arXiv 2601.05083; valeoai/DrivoR @fc6e5aa (code) |
| `veteranad` | built | proposal scoring: iPad's 20 iteratively refined BEV proposals, scored by predicted PDM sub-scores, re-refined by VeteranAD's autoregressive perceive-plan decoder on a lift-splat BEV of f0, l0, r0 | ResNet-34 (iPad image encoder + lift-splat BEV) | yes | no | ImageNet-1k (ResNet-34 init) | - | VeteranAD (LogosIntelligenceLab/VeteranAD @5f4efb5d navsim/agents/pad, on Kguo-cs/iPad) |
| `ltf` | built | single regression: TransFuser with a learned latent in place of the LiDAR BEV; transformer decoder regresses 8 poses; auxiliary BEV semantic and detection heads | ResNet-34 (TransFuser image branch) | yes | no | - | - | TransFuser arXiv 2205.15997; NAVSIM devkit-v1.1 navsim/agents/transfuser |
| `ego_mlp` | built | single regression: blind control: velocity + acceleration + command -> 8 poses, no camera | none (MLP on ego status) | no | no | - | - | NAVSIM devkit-v1.1 navsim/agents/ego_status_mlp_agent.py (code) |
| `djepa` | built | single regression: perception-free agent: image tokens avg-pooled to a grid + nn.Transformer decoder + MLP head (the proposal-centric planner of the paper is the perception_based agent, not this checkpoint); double_image=True: current + previous frame | ViT-L V-JEPA 2 encoder (driving-video pretrained) | no | yes | V-JEPA 2 encoder further pretrained on driving videos (vitl_merge_3dataset: three video sets, named in the paper as CoVLA, DrivingDojo and OpenScene) | - | Drive-JEPA arXiv 2601.22032; linhanwang/Drive-JEPA drive_jepa_perception_free (code) |
| `clapad` | built | single regression: CLAP-AD head: imitation-learned arc-length path plus speed-bin safety scores; a soft safe speed and a 0.7/1.4 m/s^2 ramp place 8 points along the path; 4-camera 1920x270 JPEG stitch | RegNetY-032 (LEAD TransFuser v6, LTF: no LiDAR) | yes | no | ImageNet-1k (timm regnety_032.ra_in1k init) | - | CLAP-AD arXiv 2610.36079; clap-ad/clap-ad @207cc22a lead/tfv6 + navsimv2.2 carla_transfuser_agent |
| `simscale_ltf` | built | single regression: Latent TransFuser regressing 8 poses on a 2048x512 stitch; trained on navtrain plus SimScale's simulated pseudo-expert scenes | ResNet-34 (TransFuser, camera only: learned LiDAR latent) | yes | no | SimScale simulated scenes (3D-reconstruction re-renders of navtrain with pseudo-expert trajectories); size not recorded here | - | SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/transfuser (code) |
| `hydra_mdp` | built | vocabulary scoring: scores a fixed 16384-trajectory vocabulary with PDM sub-score heads, camera tokens average-pooled (no BEV grid), current frame, num_ego_status=1 | V2-99 VoVNet (DD3D-pretrained init) | no | no | - | - | Hydra-MDP arXiv 2406.06978; NVlabs/GTRS navsim/agents/hydra (code) |
| `gtrs_dense` | built | vocabulary scoring: Hydra model + 16384-trajectory vocabulary, trained with the GTRS-Dense recipe (denser vocabulary supervision); 796 tensors, vocabulary read from traj_final/16384.npy | V2-99 VoVNet (DD3D-pretrained init) | no | no | - | - | GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de (code) |
| `gtrs_aug` | built | vocabulary scoring: GTRS-Aug: Hydra-style 8192-trajectory vocabulary scoring trained as a DINO student / EMA teacher with rotated and photometrically augmented views, plus a top-256 offset-refinement decoder; the checkpoint holds both halves (846 tensors each); official inference uses the teacher and the first-stage trajectory (docs/gtrs_inference.md); camera tokens average-pooled (no BEV grid), current frame | V2-99 VoVNet (DD3D-pretrained init) | no | no | - | - | GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de navsim/agents/gtrs_aug (code) |
| `ztrs` | built | vocabulary scoring: Hydra trunk + 16384-trajectory vocabulary trained by RL only (Exhaustive Policy Optimization on rule-based PDM rewards, no imitation target); vocabulary embedded with its step differences (extra_feat), rl policy head + sub-score heads | V2-99 VoVNet (DD3D-pretrained init) | no | no | - | - | ZTRS arXiv 2510.24108; woxihuanjiangguo/ZTRS @50a52f26 navsim/agents/ztrs (code) |
| `drivesuprim` | built | vocabulary scoring: Hydra trunk scoring an 8192-trajectory vocabulary (8 PDM sub-score heads + imitation), then a coarse-to-fine refinement decoder re-scores the top 256; DINO-style teacher/student self-distillation with rotation augmentation in training, teacher used at inference | V2-99 VoVNet (DD3D-pretrained init) | no | no | - | - | DriveSuprim arXiv 2506.06659; William-Yao-2000/DriveSuprim @80fe792d navsim/agents/drivesuprim (code) |
| `simscale_gtrs` | built | vocabulary scoring: GTRS-Dense: 16384-trajectory vocabulary scored by imitation + 7 PDM sub-score heads on a 2048x512 stitch; re-trained with SimScale's simulated scenes (reward pseudo-labels) | V2-99-eSE (VoVNet, DD3D init) | no | no | SimScale simulated scenes (3D-reconstruction re-renders of navtrain, pseudo-expert / reward labels); DD3D depth-pretrained V2-99 | - | SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/gtrs_dense (code) |

### training_data = nuscenes

| rover | state | arch_family | backbone | bev | uses_temporal_history | extra data (not in the split) | unverified | source |
|---|---|---|---|---|---|---|---|---|
| `diffusiondrive_nusc` | built | diffusion: SparseDrive trunk (sparse detection / map instance banks, 4-instance temporal queue) + truncated diffusion planner: the command's 6 k-means plan anchors noised to t=8, 2 DDIM steps of a trajectory decoder pooling image features along each path, collision rescoring; Range replays a 4-keyframe clip per call | ResNet-50 (4 FPN levels, 704x256) | no | yes | - | - | DiffusionDrive arXiv 2411.15139; hustvl/DiffusionDrive branch nusc @ae54fd87 (code) |
| `vad` | built | modular perception + planning: vectorized map + agent queries over a BEV, plans one trajectory per command; 4 keyframes | ResNet-50 | yes | yes | - | - | VAD arXiv 2303.12077; hustvl/VAD @1688c4b (code) |
| `uniad` | built | modular perception + planning: tracking + mapping + motion + occupancy queries feeding a planner; stage-2 clip of 3 keyframes | ResNet-101-DCN | yes | yes | - | - | UniAD arXiv 2212.10156; OpenDriveLab/UniAD @532fc33 (code) |
| `sparsedrive` | built | sparse scene: no BEV grid: 900 detection + 100 map instances in recurrent instance banks, sampled from the 6 camera feature maps with deformable aggregation; motion / planning queries (6 modes x 3 commands x 6 x 0.5 s) attend to the agents, map and a 4-instance temporal queue; the ego anchor's velocity is the model's own previous estimate; collision-aware rescoring picks the plan; no ego-status input at test time (ego_status is a training target); Range replays a 4-keyframe clip per call | ResNet-50 (4 FPN levels, 704x256) | no | yes | - | - | SparseDrive arXiv 2405.19620; swc-17/SparseDrive @fbadea6 projects/configs/sparsedrive_small_stage2.py (code) |
| `ssr` | built | sparse scene: VAD-style BEVFormer 100x100 BEV (temporal self-attention on the previous BEV, queue of 3 keyframes, spatial cross-attention over 6 cameras, CAN-bus shift) -> navigation-command gate -> TokenLearner compresses the BEV to 16 scene tokens -> latent + waypoint decoders -> 3 command modes x 6 offsets; no detection / map / motion head at test time and no ego-history or target-point input; the latent world model (next-BEV loss) is a training loss only | ResNet-50 (stride 32, one FPN level) | yes | yes | - | - | SSR arXiv 2409.18341; PeidongLi/SSR @9b17910 projects/configs/SSR/SSR_e2e.py (code) |
| `law` | built | world model: perception-free: 6 camera Swin-T features (stride 32) + a 3D position embedding from the camera calibration -> 6 view decoders -> a waypoint query decoder -> 3 command modes x 6 offsets; the latent world model (next-frame latent from the current latent + plan) is a training loss only; test time is single frame (earlier frames are encoded but never reach the head), no ego status | Swin-T (Video Swin 3D, 640x384) | no | no | - | - | LAW arXiv 2406.08481; BraveGroup/LAW @b2f6a78 projects/configs/law/default.py (code) |
| `momad` | queued | sparse scene: SparseDrive + momentum-aware planning (reuses its own previous plans) | ResNet-50 | no | yes | - | - | MomAD arXiv 2503.03125; adept-thu/MomAD (paper) |

### training_data = bench2drive

| rover | state | arch_family | backbone | bev | uses_temporal_history | extra data (not in the split) | unverified | source |
|---|---|---|---|---|---|---|---|---|
| `tcp` | built | waypoints + control: trajectory branch + control branch, conditioned on a target point (so NOT a fair entry; kept for the record, skipped in every lap) | ResNet-34 | no | no | - | - | TCP arXiv 2206.08129; Thinklab-SJTU/Bench2DriveZoo tcp/admlp (code) |
<!-- arch-table:end -->

## Rejected

| model | why |
|---|---|
| DiffusionDrive, GoalFlow, WoTE | need LiDAR (already skipped) |
| TCP | CARLA target point (unfair) |
| Odyssey `sdroute` checkpoints | SD-map route input |
| AutoE2E | no turn-command input |
| BridgeAD, World4Drive | no released checkpoint |
| UAD | no repository |
| DriveTransformer | not verified; likely a target point |

## Licence flags (the parent asks Sudesh)

- Every NAVSIM-trained checkpoint (gtrs_dense, ego_mlp, prix, DrivoR, GTRS-*) was trained on nuPlan / OpenScene data (non-commercial research data terms) even though the code and the HF cards say Apache-2.0 / MIT / nothing.
- `gtrs_dense_vov.ckpt` (and the other Zzxxxxxxxx/gtrs files): the HF card states no licence.
- nuScenes-trained queue items (LAW, SparseDrive, MomAD, SSR) inherit nuScenes' CC BY-NC-SA data terms.
- No new CC BY-NC-ND code (the VAD / UniAD Bench2DriveZoo runtime) is used by items 1-3.
