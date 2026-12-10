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

## Queue (shortlisted, not built yet), easiest first

| order | model | repo @ commit (licence) | weights | notes |
|---|---|---|---|---|
| 4 | DrivoR (valeoai) | valeoai/DrivoR @fc6e5aa1 (Apache-2.0) | GitHub Releases `drivor_Nav1_25epochs.pth` 305,523,131 B sha e1a678f2...; `drivor_Nav2_10epochs.pth` 305,522,875 B (also `drivor_Nav1_train_only_85k_25epochs.ckpt`); needs timm ViT-S DINOv2-reg4 (HF timm/vit_small_patch14_reg4_dinov2.lvd142m) | NAVSIM camera-only per paper; inputs / command interface still to be read from code |
| 5 | GTRS-Aug | NVlabs/GTRS @92a740de | same HF repo `gtrs_aug_vov.ckpt` 692,722,574 B sha c1c433be... | 1692 tensors with student.model + teacher.model: inference should use the student only (to confirm) |
| 6 | GTRS-DP | NVlabs/GTRS @92a740de | same HF repo `gtrs_dp.ckpt` 1,390,685,430 B sha c24aadb0... (just under the 1.5 GB limit) | different head: `_backbone.bev_queries` + fusion encoder (146 tensors differ from Hydra's) |
| 7 | LAW | BraveGroup/LAW @b2f6a784 (Apache-2.0) | Google Drive (size to check) | nuScenes, 6 cams, CAN bus + 3-way command (VAD-style rig) |
| 8 | SparseDrive | swc-17/SparseDrive @fbadea69 (MIT) | to check | nuScenes, 6 cams, CAN bus + command |
| 9 | MomAD | adept-thu/MomAD @7d224760 (MIT) | to check | SparseDrive derivative, nuScenes |
| 10 | SSR | PeidongLi/SSR @9b17910e (Apache-2.0) | Google Drive (size to check) | nuScenes, 6 cams, CAN bus + command (alt: GenAD) |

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
