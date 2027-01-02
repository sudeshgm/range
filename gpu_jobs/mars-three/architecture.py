#!/usr/bin/env python3
"""What each rover IS, for the long-term question "which planner architecture generalises to unseen wild scenes when the
models were trained on the same data?". Data only (no torch); registry.py says how to RUN a rover, this says what it is.

Every entry comes from the model's paper or code (`source`). A field the paper / code did not confirm is listed in
`unverified` and must be read as a guess. Rovers still in the queue (not in registry.py) are included, so the table
covers every model run or planned.

Fields
  training_data  the data the checkpoint was trained on: navsim_navtrain (nuPlan / OpenScene navtrain split, 85k
                 samples) | nuscenes | bench2drive | other. Pretraining of a frozen encoder on other data is `extra_data`.
  family         vocabulary scoring (scores a fixed trajectory vocabulary) | proposal scoring (learned proposals + a
                 scorer) | single regression | diffusion | VLM + diffusion | world model | modular perception + planning
                 | sparse scene | waypoints + control
  backbone       the image encoder
  bev            "yes" = a dense BEV grid feature map is built; "no" = none (a sparse / proposal-anchored query set is "no")
  temporal       "yes" = the model reads earlier camera frames or earlier ego poses; "no" = current frame + current ego
                 status only
  state          built (registry.py has an adapter) | queued (not built)

  python3 gpu_jobs/mars-three/architecture.py table      # the markdown in NEXT10.md (a test keeps the two equal)
  python3 gpu_jobs/mars-three/architecture.py check
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, fields

TRAINING_DATA = ("navsim_navtrain", "nuscenes", "bench2drive", "other")
FAMILIES = ("vocabulary scoring", "proposal scoring", "single regression", "diffusion", "VLM + diffusion", "world model",
            "modular perception + planning", "sparse scene", "waypoints + control")


@dataclass(frozen=True)
class Arch:
    training_data: str
    family: str
    backbone: str
    bev: str                    # "yes" | "no"
    temporal: str               # "yes" | "no"
    state: str = "built"        # built | queued
    detail: str = ""            # one line on what makes the head / pipeline what it is
    extra_data: str = ""        # other data the model saw (encoder pretraining, VLM pretraining)
    unverified: tuple[str, ...] = ()  # field names the paper / code did not confirm
    source: str = ""


NAVSIM_LTF = "TransFuser arXiv 2205.15997; NAVSIM devkit-v1.1 navsim/agents/transfuser"

ARCH: dict[str, Arch] = {
    # ---------------------------------------------------------------- NAVSIM navtrain
    "hydra_mdp": Arch("navsim_navtrain", "vocabulary scoring", "V2-99 VoVNet (DD3D-pretrained init)", "no", "no",
                      detail="scores a fixed 16384-trajectory vocabulary with PDM sub-score heads, camera tokens "
                             "average-pooled (no BEV grid), current frame, num_ego_status=1",
                      source="Hydra-MDP arXiv 2406.06978; NVlabs/GTRS navsim/agents/hydra (code)"),
    "gtrs_dense": Arch("navsim_navtrain", "vocabulary scoring", "V2-99 VoVNet (DD3D-pretrained init)", "no", "no",
                       detail="Hydra model + 16384-trajectory vocabulary, trained with the GTRS-Dense recipe "
                              "(denser vocabulary supervision); 796 tensors, vocabulary read from traj_final/16384.npy",
                       source="GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de (code)"),
    "ltf": Arch("navsim_navtrain", "single regression", "ResNet-34 (TransFuser image branch)", "yes", "no",
                detail="TransFuser with a learned latent in place of the LiDAR BEV; transformer decoder regresses 8 "
                       "poses; auxiliary BEV semantic and detection heads",
                source=NAVSIM_LTF),
    "diffusiondrive": Arch("navsim_navtrain", "diffusion", "ResNet-34 (TransFuser camera + LiDAR)", "yes", "no",
                           detail="truncated diffusion from 20 anchors; the checkpoint reads LiDAR (our rover feeds a "
                                  "ray-cast LiDAR, so it is NOT a camera-only entry)",
                           source="DiffusionDrive arXiv 2411.15139; hustvl/DiffusionDrive (code)"),
    "prix": Arch("navsim_navtrain", "diffusion", "ResNet-34 + shared CaRT transformer (dim 512)", "no", "no",
                 detail="camera-only DiffusionDrive-style head (20 anchors, 2 DDIM steps); auxiliary BEV semantic head "
                        "on image FPN features, no BEV grid in the planning path; the LiDAR argument is discarded",
                 source="PRIX arXiv 2507.17596; KTH-RPL/prix @7e71545 (code)"),
    "ego_mlp": Arch("navsim_navtrain", "single regression", "none (MLP on ego status)", "no", "no",
                    detail="blind control: velocity + acceleration + command -> 8 poses, no camera",
                    source="NAVSIM devkit-v1.1 navsim/agents/ego_status_mlp_agent.py (code)"),
    "ipad": Arch("navsim_navtrain", "proposal scoring", "ResNet-34", "no", "no",
                 detail="iteratively refines sparse proposal-anchored BEV queries (ProFormer; paper: no dense BEV "
                        "grid), scores proposals; single frame",
                 source="iPad arXiv 2505.15111; Kguo-cs/iPad @78f990a (paper + bev_feature_build)"),
    "djepa": Arch("navsim_navtrain", "single regression", "ViT-L V-JEPA 2 encoder (driving-video pretrained)", "no", "yes",
                  detail="perception-free agent: image tokens avg-pooled to a grid + nn.Transformer decoder + MLP head "
                         "(the proposal-centric planner of the paper is the perception_based agent, not this "
                         "checkpoint); double_image=True: current + previous frame",
                  extra_data="V-JEPA 2 encoder further pretrained on driving videos (vitl_merge_3dataset: three video "
                             "sets, named in the paper as CoVLA, DrivingDojo and OpenScene)",
                  source="Drive-JEPA arXiv 2601.22032; linhanwang/Drive-JEPA drive_jepa_perception_free (code)"),
    "sgdrive": Arch("navsim_navtrain", "VLM + diffusion", "InternVL3-2B", "no", "yes",
                    detail="VLM with scene-to-goal world-knowledge heads feeds a diffusion planner (RL stage 3); 4 frames "
                           "and 4 ego poses",
                    extra_data="stage-1 VLM world-cognition data: not recorded here",
                    unverified=("extra_data",),
                    source="SGDrive arXiv 2601.05640; LogosIntelligenceLab/SGDrive (code)"),
    "recogdrive": Arch("navsim_navtrain", "VLM + diffusion", "InternVL3-2B", "no", "yes",
                       detail="driving-pretrained VLM hidden state conditions a DiT diffusion planner (DiffGRPO); images "
                              "are the current front frame only; the prompt carries 4 past ego poses (so temporal = ego "
                              "poses only)",
                       extra_data="VLM pretrained on a driving visual-QA dataset (paper); size not recorded here",
                       unverified=("extra_data",),
                       source="ReCogDrive arXiv 2506.08052; xiaomi-research/recogdrive (code)"),
    "drivor": Arch("navsim_navtrain", "proposal scoring", "ViT-S DINOv2-reg4 + LoRA (rank 32)", "no", "no",
                   detail="16 learned register tokens per camera (4 cameras, 1148x672) -> 64 trajectory proposals + a "
                          "PDM sub-score head; ego_status[:, -1] only, current frame only (code); the checkpoint here is "
                          "the navtrain-only one",
                   source="DrivoR arXiv 2601.05083; valeoai/DrivoR @fc6e5aa (code)"),
    "chainflow_vla": Arch("navsim_navtrain", "VLM + diffusion", "ViT-S DINOv2-reg4 + LoRA (rank 32) + InternVL3-2B (ReCogDrive-VLM-2B)",
                       "no", "yes",
                       detail="DrivoR-style 16 register tokens per camera (4 cameras, 1148x672) -> autoregressive Chain proposals "
                              "(64) -> residual DDIM Flow refiner (12 steps) conditioned on the InternVL last hidden state of the front "
                              "camera prompt (4 past ego poses + turn command) -> PDM sub-score scorer picks the plan; the released eval "
                              "reads cached VLM hidden states, Range runs the same VLM forward online; stage-2 trainval checkpoint",
                       extra_data="VLM: ReCogDrive-VLM-2B (driving-pretrained InternVL3-2B)",
                       source="ChainFlow-VLA arXiv 2605.23270; AFARI-Research/ChainFlow-VLA @0f3565f6 (code + HF weights)"),
    "gtrs_aug": Arch("navsim_navtrain", "vocabulary scoring", "V2-99 VoVNet (DD3D-pretrained init)", "no", "no",
                     detail="GTRS-Aug: Hydra-style 8192-trajectory vocabulary scoring trained as a DINO student / EMA "
                            "teacher with rotated and photometrically augmented views, plus a top-256 offset-refinement "
                            "decoder; the checkpoint holds both halves (846 tensors each); official inference uses the "
                            "teacher and the first-stage trajectory (docs/gtrs_inference.md); camera tokens "
                            "average-pooled (no BEV grid), current frame",
                     source="GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de navsim/agents/gtrs_aug (code)"),
    "gtrs_dp": Arch("navsim_navtrain", "diffusion", "V2-99 VoVNet (DD3D-pretrained init)", "yes", "no",
                    detail="GTRS-DP: front + rear (l2|b0|r2) 16x64 image tokens + 8x8 learned BEV queries -> 3-layer "
                           "fusion encoder -> 64 BEV tokens + status; 5-layer DDPM decoder samples 100 proposals "
                           "(8 x 0.5 s); standalone pick = proposals[0]; single frame (use_temporal_bev_kv false)",
                    source="GTRS arXiv 2506.06664; NVlabs/GTRS @92a740de navsim/agents/dp (code)"),
    # ---------------------------------------------------------------- nuScenes
    "vad": Arch("nuscenes", "modular perception + planning", "ResNet-50", "yes", "yes",
                detail="vectorized map + agent queries over a BEV, plans one trajectory per command; 4 keyframes",
                source="VAD arXiv 2303.12077; hustvl/VAD @1688c4b (code)"),
    "uniad": Arch("nuscenes", "modular perception + planning", "ResNet-101-DCN", "yes", "yes",
                  detail="tracking + mapping + motion + occupancy queries feeding a planner; stage-2 clip of 3 keyframes",
                  source="UniAD arXiv 2212.10156; OpenDriveLab/UniAD @532fc33 (code)"),
    "law": Arch("nuscenes", "world model", "Swin-T (Video Swin 3D, 640x384)", "no", "no",
                detail="perception-free: 6 camera Swin-T features (stride 32) + a 3D position embedding from the camera "
                       "calibration -> 6 view decoders -> a waypoint query decoder -> 3 command modes x 6 offsets; the "
                       "latent world model (next-frame latent from the current latent + plan) is a training loss only; "
                       "test time is single frame (earlier frames are encoded but never reach the head), no ego status",
                source="LAW arXiv 2406.08481; BraveGroup/LAW @b2f6a78 projects/configs/law/default.py (code)"),
    "sparsedrive": Arch("nuscenes", "sparse scene", "ResNet-50 (4 FPN levels, 704x256)", "no", "yes",
                        detail="no BEV grid: 900 detection + 100 map instances in recurrent instance banks, sampled from "
                               "the 6 camera feature maps with deformable aggregation; motion / planning queries (6 modes x "
                               "3 commands x 6 x 0.5 s) attend to the agents, map and a 4-instance temporal queue; the ego "
                               "anchor's velocity is the model's own previous estimate; collision-aware rescoring picks the "
                               "plan; no ego-status input at test time (ego_status is a training target); Range replays a "
                               "4-keyframe clip per call",
                        source="SparseDrive arXiv 2405.19620; swc-17/SparseDrive @fbadea6 "
                               "projects/configs/sparsedrive_small_stage2.py (code)"),
    "diffusiondrive_nusc": Arch("nuscenes", "diffusion", "ResNet-50 (4 FPN levels, 704x256)", "no", "yes",
                                detail="SparseDrive trunk (sparse detection / map instance banks, 4-instance temporal "
                                       "queue) + truncated diffusion planner: the command's 6 k-means plan anchors noised "
                                       "to t=8, 2 DDIM steps of a trajectory decoder pooling image features along each "
                                       "path, collision rescoring; Range replays a 4-keyframe clip per call",
                                source="DiffusionDrive arXiv 2411.15139; hustvl/DiffusionDrive branch nusc @ae54fd87 (code)"),
    "momad": Arch("nuscenes", "sparse scene", "ResNet-50", "no", "yes", state="queued",
                  detail="SparseDrive + momentum-aware planning (reuses its own previous plans)",
                  source="MomAD arXiv 2503.03125; adept-thu/MomAD (paper)"),
    "ssr": Arch("nuscenes", "sparse scene", "ResNet-50 (stride 32, one FPN level)", "yes", "yes",
                detail="VAD-style BEVFormer 100x100 BEV (temporal self-attention on the previous BEV, queue of 3 keyframes, "
                       "spatial cross-attention over 6 cameras, CAN-bus shift) -> navigation-command gate -> TokenLearner "
                       "compresses the BEV to 16 scene tokens -> latent + waypoint decoders -> 3 command modes x 6 offsets; "
                       "no detection / map / motion head at test time and no ego-history or target-point input; the latent "
                       "world model (next-BEV loss) is a training loss only",
                source="SSR arXiv 2409.18341; PeidongLi/SSR @9b17910 projects/configs/SSR/SSR_e2e.py (code)"),
    "ztrs": Arch("navsim_navtrain", "vocabulary scoring", "V2-99 VoVNet (DD3D-pretrained init)", "no", "no",
                 detail="Hydra trunk + 16384-trajectory vocabulary trained by RL only (Exhaustive Policy Optimization on "
                        "rule-based PDM rewards, no imitation target); vocabulary embedded with its step differences "
                        "(extra_feat), rl policy head + sub-score heads",
                 source="ZTRS arXiv 2510.24108; woxihuanjiangguo/ZTRS @50a52f26 navsim/agents/ztrs (code)"),
    "drivesuprim": Arch("navsim_navtrain", "vocabulary scoring", "V2-99 VoVNet (DD3D-pretrained init)", "no", "no",
                        detail="Hydra trunk scoring an 8192-trajectory vocabulary (8 PDM sub-score heads + imitation), "
                               "then a coarse-to-fine refinement decoder re-scores the top 256; DINO-style teacher/student "
                               "self-distillation with rotation augmentation in training, teacher used at inference",
                        source="DriveSuprim arXiv 2506.06659; William-Yao-2000/DriveSuprim @80fe792d navsim/agents/drivesuprim (code)"),
    "simscale_dd": Arch("navsim_navtrain", "diffusion", "ResNet-34 (TransFuser, camera only: learned LiDAR latent)", "yes", "no",
                        detail="DiffusionDrive truncated diffusion from 20 anchors, camera-only (latent=True) on a 2048x512 "
                               "stitch; trained on navtrain plus SimScale's simulated pseudo-expert scenes",
                        extra_data="SimScale simulated scenes (3D-reconstruction re-renders of navtrain with pseudo-expert "
                                   "trajectories); size not recorded here",
                        source="SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/diffusiondrive (code)"),
    "clapad": Arch("navsim_navtrain", "single regression", "RegNetY-032 (LEAD TransFuser v6, LTF: no LiDAR)", "yes", "no",
                   detail="CLAP-AD head: imitation-learned arc-length path plus speed-bin safety scores; a soft safe "
                          "speed and a 0.7/1.4 m/s^2 ramp place 8 points along the path; 4-camera 1920x270 JPEG stitch",
                   extra_data="ImageNet-1k (timm regnety_032.ra_in1k init)",
                   source="CLAP-AD arXiv 2610.36079; clap-ad/clap-ad @207cc22a lead/tfv6 + navsimv2.2 carla_transfuser_agent"),
    "veteranad": Arch("navsim_navtrain", "proposal scoring", "ResNet-34 (iPad image encoder + lift-splat BEV)", "yes", "no",
                      detail="iPad's 20 iteratively refined BEV proposals, scored by predicted PDM sub-scores, re-refined "
                             "by VeteranAD's autoregressive perceive-plan decoder on a lift-splat BEV of f0, l0, r0",
                      extra_data="ImageNet-1k (ResNet-34 init)",
                      source="VeteranAD (LogosIntelligenceLab/VeteranAD @5f4efb5d navsim/agents/pad, on Kguo-cs/iPad)"),
    "simscale_gtrs": Arch("navsim_navtrain", "vocabulary scoring", "V2-99-eSE (VoVNet, DD3D init)", "no", "no",
                          detail="GTRS-Dense: 16384-trajectory vocabulary scored by imitation + 7 PDM sub-score heads "
                                 "on a 2048x512 stitch; re-trained with SimScale's simulated scenes (reward pseudo-labels)",
                          extra_data="SimScale simulated scenes (3D-reconstruction re-renders of navtrain, pseudo-expert "
                                     "/ reward labels); DD3D depth-pretrained V2-99",
                          source="SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/gtrs_dense (code)"),
    "simscale_ltf": Arch("navsim_navtrain", "single regression", "ResNet-34 (TransFuser, camera only: learned LiDAR latent)", "yes", "no",
                         detail="Latent TransFuser regressing 8 poses on a 2048x512 stitch; trained on navtrain plus "
                                "SimScale's simulated pseudo-expert scenes",
                         extra_data="SimScale simulated scenes (3D-reconstruction re-renders of navtrain with pseudo-expert "
                                    "trajectories); size not recorded here",
                         source="SimScale arXiv 2511.23369; OpenDriveLab/SimScale @07c3305c navsim/agents/transfuser (code)"),
    "ltfv7": Arch("navsim_navtrain", "single regression", "ResNet-34 (TransFuser, camera only: learned LiDAR latent)", "yes", "no",
                  detail="Latent TransFuser with a delta-trajectory head regressing 8 poses on a 1024x256 stitch; "
                         "trained on navtrain with BeyondDrive's negative samples",
                  source="BeyondDrive wjl2244/BeyondDrive @f0c6abe7 navsim/agents/transfuser (code; README PDMS 89.8)"),
    "rapdino": Arch("navsim_navtrain", "proposal scoring", "DINOv3 ViT-H+/16 (840 M)", "no", "no",
                    detail="64 learned proposals x 10 poses refined by 4 BEV-former decoders that cross-attend to the "
                           "4-camera DINOv3 tokens, then a learned PDM-style scorer picks the plan; single frame, "
                           "cameras + ego status + turn command only (the LiDAR builder is commented out)",
                    extra_data="DINOv3-H+ pretrained on LVD-1689M web images (weights bundled in the checkpoint); RAP "
                               "3D-rasterization-augmented views (counterfactual recoveries, cross-agent views) of the "
                               "navtrain scenes",
                    source="RAP arXiv 2510.04333; vita-epfl/RAP @5fd8630 navsim/agents/rap_dino (code); Lanl11/RAP_ckpts "
                           "RAP_DINO_navsimv1.ckpt (README PDMS 93.8)"),
    "rapdino_waymo": Arch("other", "proposal scoring", "DINOv3 ViT-H+/16 (840 M)", "no", "no",
                          detail="the same RAP-DINO network fine-tuned on Waymo Open Dataset end-to-end driving "
                                 "(1920x1280 front / front-left / front-right / rear cameras, intent command); starts "
                                 "from the NAVSIM-trained model",
                          extra_data="NAVSIM navtrain + RAP rasterization augmentation (initialisation); DINOv3-H+ "
                                     "pretrained on LVD-1689M web images",
                          unverified=("extra_data",),
                          source="RAP arXiv 2510.04333; vita-epfl/RAP @5fd8630 (dataset.WaymoDataset); Lanl11/RAP_ckpts "
                                 "RAP_DINO_waymo_seed1.ckpt (README RFS 8.04; fine-tune schedule read from the "
                                 "checkpoint's lr_schedulers)"),
    "vira": Arch("navsim_navtrain", "diffusion", "ResNet-34", "yes", "no",
                 detail="DiffusionDrive (TransFuser backbone, camera only: latent LiDAR, truncated-diffusion head over 20 "
                        "anchors) trained with a DINOv3 representation-alignment loss and without auxiliary perception "
                        "supervision; the alignment is training-only; single frame",
                 extra_data="DINOv3 teacher features (frozen, training-only alignment target; 198 teacher tensors ship "
                            "in the checkpoint)",
                 source="ViRA arXiv 2610.09695; OpenDriveLab/ViRA @1b8eb654 navsim/agents/diffusiondrive (code, README EPDMS 92.3 "
                        "NAVSIM v2 navtest); OpenDriveLab-org/ViRA ViRA_Diffusion.ckpt"),
    # ---------------------------------------------------------------- other
    "openpilot": Arch("other", "single regression", "convolutional + transformer vision backbone (61 Conv, 33 LayerNorm ONNX nodes)",
                      "no", "yes",
                      detail="comma.ai's shipped driving model (driving_supercombo.onnx): road + wide-road camera at 20 Hz "
                             "with a recurrent feature / frame / desire queue, regresses a 33-point 10 s plan (position, "
                             "velocity, acceleration, orientation), lane lines and road edges; no speed, route or goal input",
                      extra_data="comma fleet driving logs (the release notes describe on-policy / simulator training; "
                                 "the mix of the shipped checkpoint is not published)",
                      unverified=("training_data", "backbone", "extra_data"),
                      source="commaai/openpilot @64dce15d openpilot/selfdrive/modeld (modeld.py, parse_model_outputs.py) + the ONNX graph"),
    "argus_plus": Arch("other", "diffusion", "DINOv2-B/14-reg4 + LoRA (16 scene tokens per camera)", "no", "no",
                       detail="valeoai Argus+ : 4 cameras (front, back, left, right) read by a LoRA-tuned DINOv2 into 16 scene tokens each, a "
                              "frozen read-out transformer from the self-play-RL Argus-Raster and a flow-matching trajectory head (10 poses at 0.3 s); "
                              "a goal input exists: Range feeds ONE named constant straight-ahead point (ARGUS_CONSTANT_GOALS, Sudesh 16 Dec "
                              "00:31 IST), never a route point; the turn command is not an input",
                       extra_data="reinforcement learning in simulation (self-play) + encoder alignment on PhysicalAI-AV / NuRec and nuPlan",
                       unverified=("training_data",),
                       source="valeoai/Argus @b85aed61 (code, strict load of the release); Argus release asset + timm DINOv2-reg4 weights pinned by sha256"),
    "alpamayo2_edge": Arch("other", "VLM + diffusion", "Cosmos 3 Edge VLM (2.65 B with the action expert)", "no", "yes",
                           detail="NVIDIA Alpamayo 2 Edge: 6 cameras x 22 frames at 10 Hz and 20 ego poses into a VLM that writes a short reasoning "
                                  "text, then a 0.2 B flow-matching action expert emits 64 poses at 0.1 s; a navigation text is REQUIRED: Range "
                                  "sends only the fixed 'Turn left' / 'Go straight' / 'Turn right' of the turn command (Sudesh 16 Dec 00:31 IST)",
                           extra_data="about 115,000 h of multi-camera driving data with chain-of-causation reasoning and RL (model card)",
                           unverified=("training_data", "extra_data"),
                           source="NVlabs/alpamayo2-edge @02f55a7a (code); nvidia/Alpamayo2-Edge (OpenMDW-1.1; 907 / 907 tensors checked against the "
                                  "checkpoint headers)"),
    "alpamayo15": Arch("other", "VLM + diffusion", "Cosmos-Reason2 8.2 B (Qwen3-VL architecture) + 2.3 B action expert", "no", "yes",
                       detail="NVIDIA Alpamayo 1.5 (10 B): 4 cameras x 4 frames at 10 Hz and 16 ego poses into a VLM that writes chain-of-causation "
                              "reasoning, then a flow-matching action expert emits 64 poses at 0.1 s; navigation text is optional: EMPTY by default, "
                              "ALPAMAYO_NAV=command sends only the fixed turn-command strings",
                       extra_data="80,000 h of multi-camera driving data, 3 M chain-of-causation traces, Cosmos-Reason physical-AI data and public "
                                  "driving / VQA sets (NAVSIM-ReCogDrive, NAVSIM-Traj among them)",
                       unverified=("training_data",),
                       source="NVlabs/alpamayo1.5 @36aeb4c5 (code); nvidia/Alpamayo-1.5-10B @b12f9671 (card: 24 GB+ VRAM, tested on H100)"),
    "simwam_waymo_rl": Arch("other", "world model", "Wan2.2-TI2V-5B video DiT (30 layers) + 1024-d action DiT", "no", "no",
                            detail="SimWAM world-action model on Waymo end-to-end driving: ONE front frame (480 x 512) and [vx, vy, ax, ay, command(4)]; a "
                                   "video expert and an action expert flow-match jointly in training, action-only at inference (10 steps, 20 XY "
                                   "points at 0.25 s, no heading); this checkpoint is FlowGRPO fine-tuned on the official Rater Feedback Score",
                            extra_data="Wan2.2-TI2V-5B video pretraining (web video); Waymo E2E training scenes (333,537 IL rows) and RFS reinforcement learning",
                            unverified=("extra_data",),
                            source="H-EmbodVis/SimWAM @1433ee7e (code, eval_waymo_action_only.py); weights/SimWAM-Waymo-RL.pt"),
    "simwam_waymo_il": Arch("other", "world model", "Wan2.2-TI2V-5B video DiT (30 layers) + 1024-d action DiT", "no", "no",
                            detail="the imitation-learning control of simwam_waymo_rl: the same network, supervised on the Waymo end-to-end rows (step "
                                   "52140), without the RFS reinforcement-learning stage",
                            extra_data="Wan2.2-TI2V-5B video pretraining (web video); Waymo E2E training scenes (333,537 IL rows)",
                            unverified=("extra_data",),
                            source="H-EmbodVis/SimWAM @1433ee7e (code); weights/SimWAM-Waymo-IL.pt"),
    "mirror_tied": Arch("other", "single regression", "DINOv2 ViT-S/14 (frozen) + a 4 M-parameter head", "no", "no",
                        detail="B1: the image and its left-right flip go through the same frozen trunk, one shared head reads both, and the output is "
                               "averaged inside forward() as 1/2 [g(a, u) + M g(b, M u)] so the plan is odd under the mirror by construction "
                               "(command left <-> right, vy and ay negated); 8 poses at 0.5 s; counts as in the model (Sudesh 16 Dec 00:31 IST); "
                               "the checkpoint is trained on public OpenScene mini only",
                        extra_data="DINOv2 pretraining on LVD-142M (frozen trunk); OpenScene mini (64 logs) with camera-space recovery labels",
                        unverified=("training_data",),
                        source="range_iter/r4_b1_mirror_spec_20261216.md (Idea Creator); mirror_tied_model.py; kaggle_b1/train_b1.py; "
                               "timm/vit_small_patch14_dinov2.lvd142m @4610ca14"),
    "heading_mem_d1": Arch("other", "single regression", "DINOv2 ViT-S/14 (frozen) + a 4 M-parameter head", "no", "no",
                           detail="D1 v2: B1's mirror-tied head plus a heading-memory token (ego yaw rate and speed integrated since the last "
                                  "command change, reset on a change; LEFT/RIGHT turn prior capped at 45 deg, then half-follows the measured "
                                  "heading); trained with road-cue dropout, a pairwise restoring-gain loss and a LEFT > STRAIGHT > RIGHT hinge; "
                                  "one camera frame (the memory is ego state, not images); 8 poses at 0.5 s; public OpenScene mini only",
                           extra_data="DINOv2 pretraining on LVD-142M (frozen trunk); OpenScene mini (64 logs) with camera-space recovery labels",
                           unverified=("training_data",),
                           source="range_iter/r5_designs_20261216.md D1 + REVISION v2 (Idea Creator); heading_mem_model.py; kaggle_d1/train_d1.py"),
    "heading_mem_d1v3": Arch("other", "single regression", "DINOv2 ViT-S/14 (frozen) + a 4 M-parameter head", "no", "no",
                           detail="D1 v3: heading_mem_d1 with the heading memory fed by FiLM into the 8 pose queries (memory key removed, "
                                  "FiLM output zero-initialised), trained with 30 % memory-only rows (ground-degraded unperturbed view + "
                                  "perturbed memory), a bounded decaying reference (no follow / cap / wrap), and the command as onset intent "
                                  "(order hinge only on logged L/R rows with t < 6 s, long-command relabel, consistency hinge for t >= 6 s); "
                                  "8 poses at 0.5 s; public OpenScene mini only",
                           extra_data="DINOv2 pretraining on LVD-142M (frozen trunk); OpenScene mini (64 logs) with camera-space recovery labels",
                           unverified=("training_data",),
                           source="range_iter/r6_d1_v3_20261217.md (Idea Creator); heading_mem_v3_model.py; kaggle_d1v3/train_d1v3.py"),
    # ---------------------------------------------------------------- Bench2Drive
    "heading_mem_d1v31": Arch("other", "single regression", "DINOv2 ViT-S/14 (frozen) + a 4 M-parameter head", "no", "no",
                           detail="D1 v3.1: the D1 v3 FiLM-memory head with a position-anchored memory: ref_lat updated only by the onset "
                                  "command intent, lateral offset integrated against ref_lat with no leak and clipped to +-12 m, slow "
                                  "30 s heading reference clamped within +-60 deg of dpsi; raw state [dpsi, ref, lat, ref_lat, 0]; 1/3 of "
                                  "the memory-only rows use a full_flatten (whole-stitch mean colour) view; 8 poses at 0.5 s; public "
                                  "OpenScene mini only",
                           unverified=("training_data",),
                           source="range_iter/r6_d1_v3_1_20261217.md (Idea Creator); heading_mem_v31_model.py; kaggle_d1v31/train_d1v31.py"),
    "visual_b2": Arch("other", "single regression", "DINOv2 ViT-S/14 (top K=4 blocks + final norm trained) + the 4 M-parameter B1 head", "no", "no",
                           detail="Visual-First B2: memory-free mirror-tied planner, P = 1/2 [g(T(S), u) + M g(T(F S), M u)] inside forward(); "
                                  "domain-general appearance randomization shared by a frame's views and both mirror branches; imitation + "
                                  "pairwise restoring (W 1.0) + onset command hinge (W 0.5) + consistency hinge (W 0.5); 8 poses at 0.5 s; "
                                  "public OpenScene trainval (8 smallest camera shards, 49 logs) only; checkpoint carries the trained trunk",
                           unverified=("training_data",),
                           source="range_iter/r7_visual_b2_20261219.md (Idea Creator); visual_b2_model.py; kaggle_b2/train_b2.py"),
    "visual_b2_mem": Arch("other", "single regression", "frozen Visual-First B2 v5 DINOv2 ViT-S/14 trunk + B2 v5 kinematic unicycle head "
                               "with D1 v4 FiLM heading + lateral memory (HeadingMemoryV31)", "no", "no",
                           detail="Stage 3: B2 v5 seeing trunk (frozen) + kinematic unicycle head with D1 v4 FiLM memory on the 8 pose "
                                  "queries (7-D v3.1 memory token, yaw change from ego history); mirror tie on (ds, dpsi) before midpoint "
                                  "integration; centred zoom 1.30; (ax, ay) masked; 8 poses at 0.5 s; public OpenScene trainval (8 smallest "
                                  "camera shards, 49 logs) only; checkpoint carries the frozen trunk",
                           unverified=("training_data",),
                           source="range_iter/r8_b2v5_film_stage3_20261220.md (Idea Creator); visual_b2_mem_model.py; "
                                  "kaggle_b2v5_mem/train_b2v5_mem.py"),
    "visual_afp": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk + 2.1 M-parameter 140-bin azimuth-field decoder, command prior & coupled polar readout", "no", "no",
                       detail="Azimuth-Field Planner (AFP) v1.1: memory-free mirror-tied polar planner on unchanged frozen v6.3 trunk; "
                              "9-row learned attention -> 36 cols interpolated onto 140 uniform 1 deg azimuth bins (-69.5..+69.5 deg); "
                              "2-layer full-attention 1-D transformer (relative bias clamped +-70) + FiLM + zero-init command prior; "
                              "coupled range-weighted quadratic readout of local soft-argmax (+-3 bins) + softplus range head; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r19b_azimuth_field_planner_v1_1_20261229.md (Idea Creator); visual_afp_model.py; kaggle_b2_v6/kernel_afp_v1_1/train_afp_v1_1.py"),
    "visual_pcr": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 1.57 M-parameter projected curve refiner (2 rounds)", "no", "no",
                       detail="Projected Curve Refiner (PCR) v1: memory-free mirror-tied planner on unchanged frozen v6.3 trunk; "
                              "predicts one smooth two-curvature unicycle curve k=(k_start, k_end) rad/m over 4 s and refines it twice "
                              "by projecting 10 arc-length points (8 m to max(1.5*L, 20 m), +-2 m normals) into the 9x36 token grid; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r20_projected_curve_refiner_v1_20261229.md (Idea Creator); visual_pcr_model.py; kaggle_b2_v6/kernel_pcr_v1/train_pcr_v1.py"),
    "visual_scr": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 1.01 M-parameter split curve-recovery planner", "no", "no",
                       detail="Split Curve-Recovery Planner (SCR) v1: memory-free mirror-tied planner on unchanged frozen v6.3 trunk; "
                              "one pass, plan split into a sustained curve (kap, ramp) over normalised arc position and a bounded "
                              "heading correction off = 12 deg * tanh(...); two learned queries (curve, correction); "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r21_split_curve_recovery_planner_v1_20261229.md (Idea Creator); visual_scr_model.py; kaggle_b2_v6/kernel_scr_v1/train_scr_v1.py"),
    "visual_scr_cncb": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 1.01 M-parameter command-neutral split planner with command curvature bias", "no", "no",
                       detail="SCR-CNCB v1: SCR v1 with the four command slots zeroed before the status MLP, so ds, kap, ramp and off are "
                              "command-neutral, plus a bounded scene-independent odd command curvature bias "
                              "b = 0.02 * tanh(0.5 * (g(c, vx) - g(mirror(c), vx))) added to kap; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r22_scr_command_neutral_bias_20261230.md (Idea Creator); visual_scr_cncb_model.py; kaggle_b2_v6/kernel_scr_cncb_v1/train_cncb_v1.py"),
    "visual_cncb63": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 1.01 M-parameter command-neutral split planner with command curvature bias", "no", "no",
                       detail="SCR-CNCB v1: SCR v1 with the four command slots zeroed before the status MLP, so ds, kap, ramp and off are "
                              "command-neutral, plus a bounded scene-independent odd command curvature bias "
                              "b = 0.02 * tanh(0.5 * (g(c, vx) - g(mirror(c), vx))) added to kap; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r27_cncb_v63_clean_curve_20261231.md (Idea Creator); visual_scr_cncb_model.py; kaggle_b2_v6/kernel_cncb63_v1/train_cncb63_v1.py"),
    "visual_cncb63sn": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 1.01 M-parameter command-neutral split planner with command curvature bias", "no", "no",
                       detail="CNCB63-SN v1 (r28b): CNCB63 v1 with speed-neutral visual curvature; in the status that feeds the curve "
                              "readout (kap, ramp, offset) vx is replaced by the median vx of the public training split, computed once "
                              "from public labels and frozen before epoch 1; the ds branch keeps the true vx; no added params; "
                              "clean-only curve loss; train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval "
                              "(8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r28b_cncb63_speed_neutral_kap_20261231.md (Idea Creator); visual_cncb63sn_model.py; kaggle_b2_v6/kernel_cncb63sn_v1/train_cncb63sn_v1.py"),
    "visual_cncb63het": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + K=4 command-neutral split planner members with command curvature bias and log-variance readout (4.03 M params)", "no", "no",
                       detail="CNCB63-HET v1 (r29b): K=4 independent heteroscedastic members, each the r28b speed-neutral CNCB head plus an "
                              "even log-variance readout clamped to [-14, -2]; deployed kap = w * mean(kap_vis) + mean(bias) with "
                              "w = s2_prior / (s2_prior + mean(exp(lv)) + var(kap_vis)); s2_prior = command-neutral Var(kap_t) over moving "
                              "clean public train rows, frozen before epoch 1; members trained on raw plans with clean-only shifted Gaussian "
                              "NLL (W_NLL 0.1); train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval "
                              "(8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r29b_cncb63_het_ensemble_20261231.md (Idea Creator); visual_cncb63het_model.py; kaggle_b2_v6/kernel_cncb63het_v1/train_cncb63het_v1.py"),
    "visual_cncb63hetcal": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + K=4 command-neutral split planner members with command curvature bias and log-variance readout (4.03 M params) + one frozen public-held NLL temperature", "no", "no",
                       detail="CNCB63-HET-CAL v1 (r30): r29b CNCB63-HET v1 unchanged except the deployed shrinkage "
                              "w = s2_prior / (s2_prior + tau_cal * mean(exp(lv)) + var(kap_vis)), w on kap_vis only; tau_cal = "
                              "clamp(mean((kap_raw - kap_t)^2 / s2_ale), 0.05, 5) on all moving clean public held OpenScene rows of each "
                              "saved r29b epoch, frozen into checkpoint copies (no retraining); held-only selection rerun on the "
                              "calibrated plans; never set from Mars or sim data",
                       unverified=("training_data",),
                       source="range_iter/r30_cncb63_het_nll_cal_20261231.md (Idea Creator); visual_cncb63hetcal_model.py; kaggle_b2_v6/kernel_cncb63hetcal_v1/"),
    "visual_cncb63kin": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (9x36 grid) + 2.36 M-parameter command-neutral time-step kinematic decoder with 456-param additive odd command bias", "no", "no",
                       detail="CNCB63-KIN v1 (r31): command-neutral 8-query time-step kinematic decoder (ds_t mirror-even, dpsi_vis_t "
                              "mirror-odd, 2,359,042 params, fed neutral_status cmd=[0,1,0]) + 456-param image-independent odd "
                              "command bias dpsi_bias(cmd, vx) (0 on STRAIGHT, odd LEFT<->RIGHT); B2.unicycle_integrate; no shrinkage "
                              "(w=1); trained from scratch on public OpenScene human labels only (8 smallest shards, no teacher, no "
                              "warm start, 0 pure-dlat rows, mask_accel=True, train_zoom=input_zoom=1.00); 8 poses at 0.5 s; FP32 only",
                       unverified=("training_data",),
                       source="range_iter/r31_cncb63_kin_20261231.md (Idea Creator); visual_cncb63kin_model.py; kaggle_b2_v6/kernel_cncb63kin_v1/train_cncb63kin_v1.py"),
    "visual_v63bevkin": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 grid) + vehicle-calibrated ELR 33x25 ego ground-plane lift (0 lift params) + 99-token BEV conv tokeniser + command-neutral 2-layer cross-attention kinematic decoder (893,450 params)", "yes", "no",
                       detail="V63-BEV-KIN v1 (r33): metric ground-plane lift (ELR.SAMPLE_GRID, X 0..32 m, Y +-12 m, vis_mask, 0 learnable "
                              "lift params, calibration constants only) on frozen B2 v6.3 18x72 patch tokens + 1x1 conv 385->128 + two 3x3 "
                              "conv/GN/GELU blocks (stride 3 -> 99 BEV tokens + analytic metric coords) + command-neutral mirror-tied 2-layer "
                              "cross-attention decoder (d=128, 4 heads, status vx/vy only) -> unicycle (ds, kap, ramp; offset 0, w=1); "
                              "trained from scratch on public OpenScene human labels only (8 smallest shards, no teacher, no warm start, "
                              "0 pure-dlat rows, mask_accel=True, train_zoom=input_zoom=1.00); 8 poses at 0.5 s; FP32 only",
                       unverified=("training_data",),
                       source="range_iter/r33_v63_bev_kin_v1_20260101.md (Idea Creator); visual_v63bevkin_model.py; kaggle_b2_v6/kernel_v63bevkin_v1/train_v63bevkin_v1.py"),
    "visual_v63bevkin11": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk (18x72 grid) + vehicle-calibrated ELR 33x25 ego ground-plane lift (0 lift params) + 99-token BEV conv tokeniser + command-neutral 2-layer cross-attention kinematic decoder + r31 command-odd bias + SCR offset (894,035 params)", "yes", "no",
                       detail="V63-BEV-KIN v1.1 (r33b): metric ground-plane lift (ELR.SAMPLE_GRID, X 0..32 m, Y +-12 m, vis_mask, 0 learnable "
                              "lift params, calibration constants only) on frozen B2 v6.3 18x72 patch tokens + 1x1 conv 385->128 + two 3x3 "
                              "conv/GN/GELU blocks (stride 3 -> 99 BEV tokens + analytic metric coords) + command-neutral mirror-tied 2-layer "
                              "cross-attention decoder (d=128, 4 heads, status vx/vy only) -> unicycle (ds, kap, ramp) + r31 456-param command-odd heading bias + SCR/CNCB offset off*smoothstep(t/2 s), w=1; "
                              "trained from scratch on public OpenScene human labels only (8 smallest shards, no teacher, no warm start, "
                              "0 pure-dlat rows, mask_accel=True, train_zoom=input_zoom=1.00); 8 poses at 0.5 s; FP32 only",
                       unverified=("training_data",),
                       source="range_iter/r33b_v63_bev_kin_v1_1_20270101.md (Idea Creator); visual_v63bevkin11_model.py; kaggle_b2_v6/kernel_v63bevkin_v1_1/train_v63bevkin_v1_1.py"),
    "visual_v63bevkindec1": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk + r33b V63BevKin11Head (894,035 params); decoupled offset supervision and curvature invariance", "yes", "no",
                       detail="V63-BEV-KIN-DEC v1 (r38): same head as r33b; L_off_sup weight 5.0, clean curvature on off=0, kap invariance weight 1.0; seed 38; public OpenScene only",
                       unverified=("training_data",),
                       source="range_iter/r38_decoupled_off_v1_20270101.md (Idea Creator); visual_v63bevkin11_model.py; kaggle_b2_v6/kernel_v63bevkin_dec_v1/train_v63bevkin_dec_v1.py"),
    "visual_v63bevkinlat1": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk + unchanged V63BevKin11Head (894,035 params); public lateral and combined perturbations", "yes", "no",
                       detail="V63-BEV-KIN-LAT v1 (r39): r38 decoupling plus PERTURB_R39 lateral pairs; seed 39; public OpenScene only",
                       unverified=("training_data",),
                       source="range_iter/r39_lat_dec_v1_20270101.md (Idea Creator); kaggle_b2_v6/kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1.py"),
    "visual_v63bevkinlat1s40": Arch("other", "single regression", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk + unchanged V63BevKin11Head (894,035 params); public lateral and combined perturbations", "yes", "no",
                       detail="V63-BEV-KIN-LAT v1 (r39): r38 decoupling plus PERTURB_R39 lateral pairs; seed 40 replicate; public OpenScene only",
                       unverified=("training_data",),
                       source="range_iter/r39_lat_dec_v1_20270101.md (Idea Creator); kaggle_b2_v6/kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1.py"),
    "visual_r40bevkinrec": Arch("other", "single regression", "r40 BEV-KIN-REC v1 Branch A: frozen B2 v6.3 DINOv2 ViT-S/14 trunk + two-query metric-BEV decoder + cubic Hermite lateral recovery; symmetric border masking, public OpenScene only", "yes", "no",
                       detail="public OpenScene only (no sim data, no Hellas/Underwood selection)", source="gpu_jobs/mars-three/r40/PREREG_r40.md"),
    "visual_ppr1": Arch("other", "proposal fusion", "frozen B2 v6.3 DINOv2 ViT-S/14 trunk + r33b metric BEV tokeniser + 4 command-neutral queries decoded on both views (8 proposals) + zero-init score and float64 softmax fusion (894,676 params)", "yes", "no",
                       detail="PPR v1 (r36): r33b head up to the decoder memory, 4 learned queries on (vx, vy), 8 mirror-closed proposals, learned fusion; public OpenScene human labels only; seed 36; train_zoom=input_zoom=1.00; FP32 except float64 fusion softmax",
                       unverified=("training_data",),
                       source="range_iter/r36_ppr_v1_20270101.md (Idea Creator); visual_ppr1_model.py; kaggle_b2_v6/kernel_ppr_v1/train_ppr_v1.py"),
    "visual_cnxbevkin": Arch("other", "single regression", "end-to-end local ConvNeXt-Tiny stages 0-1 encoder (stride 8, 192 ch) + vehicle-calibrated ELR 33x25 ego ground-plane lift + r33b BEV kinematic head (2,104,499 params)", "yes", "no",
                       detail="CNX-BEV-KIN v1 (r35): public timm convnext_tiny.fb_in22k_ft_in1k (MIT) stages 0-1 only (no attention or "
                              "global pooling before the lift) on the 256x1024 stitch (no resize) + ELR.SAMPLE_GRID metric lift + exact r33b "
                              "V63BevKin11Head(in_dim=192) with SCR offset and r31 command-odd bias, w=1; trained end to end on public "
                              "OpenScene human labels only (encoder lr 1e-4, head lr 3e-4, no teacher, no distillation, "
                              "train_zoom=input_zoom=1.00); 8 poses at 0.5 s; FP32 only",
                       unverified=("training_data",),
                       source="range_iter/r35_cnx_bev_kin_v1_20270101.md (Idea Creator); visual_cnxbevkin_model.py; kaggle_b2_v6/kernel_cnxbevkin_v1/train_cnxbevkin_v1.py"),
    "visual_elr": Arch("other", "single regression", "end-to-end timm resnet34.a1_in1k (stride 8, 128 ch) + 33x25 ego ground-plane lift + 126k-param curve-only mirror-tied planner (1.47 M total)", "yes", "no",
                       detail="ELR v1 (r23): Ego-Lifted ResNet planner; new visual path with no B2/DINOv2 trunk and no distillation; "
                              "lifts stride-8 ResNet-34 features onto a 32 m x 24 m ego ground grid at 1 m using camera geometry only "
                              "(no road edges or markings); curve-only readout (ds, kap, ramp; no correction offset) with scene-independent "
                              "odd command curvature bias b(c, vx) on kap and exact mirror tie; train_zoom=input_zoom=1.00; 8 poses at 0.5 s; "
                              "public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r23_ego_lifted_resnet_planner_v1_20261230.md (Idea Creator); visual_elr_model.py; kaggle_b2_v6/kernel_elr_v1/train_elr_v1.py"),
    "visual_elr_tw": Arch("other", "single regression", "end-to-end timm resnet34.a1_in1k (stride 8, 128 ch) + 33x25 ego ground-plane lift + 126k-param curve-only mirror-tied planner (1.47 M total)", "yes", "no",
                       detail="ELR-TW v1 (r24), turn-weighted curve loss and held-only selection; Ego-Lifted ResNet planner; new visual path with no B2/DINOv2 trunk and no distillation; "
                              "lifts stride-8 ResNet-34 features onto a 32 m x 24 m ego ground grid at 1 m using camera geometry only "
                              "(no road edges or markings); curve-only readout (ds, kap, ramp; no correction offset) with scene-independent "
                              "odd command curvature bias b(c, vx) on kap and exact mirror tie; train_zoom=input_zoom=1.00; 8 poses at 0.5 s; "
                              "public OpenScene trainval (8 smallest shards, human labels only, no teacher)",
                       unverified=("training_data",),
                       source="range_iter/r24_elr_turn_weighted_curve_20261230.md (Idea Creator); visual_elr_model.py; kaggle_b2_v6/kernel_elr_tw_v1/train_elr_tw_v1.py"),
    "visual_dels": Arch("other", "single regression", "frozen timm vit_small_patch14_dinov2.lvd142m (18x72x384 tokens) + 1x1 to 64 ch + 33x25 ego ground-plane lift + 5x4 spatial readout + curve-only mirror-tied planner (22.30 M total, 269,931 trainable)", "yes", "no",
                       detail="DEL-S v1 (r25): frozen public DINOv2 ViT-S/14 ego-lift and 5x4 spatial readout; curve-only readout "
                              "(ds, kap, ramp; no correction offset) with scene-independent odd command curvature bias on kap and exact mirror tie; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher, no distillation)",
                       unverified=("training_data",),
                       source="range_iter/r25_dino_ego_lift_spatial_readout_20261231.md (Idea Creator); visual_dels_model.py; kaggle_b2_v6/kernel_dels_v1/train_dels_v1.py"),
    "visual_dels11": Arch("other", "single regression", "frozen timm vit_small_patch14_dinov2.lvd142m (18x72x384 tokens) + 1x1 to 64 ch + 33x25 ego ground-plane lift + 5x4 spatial readout + curve-only mirror-tied planner (22.30 M total, 269,931 trainable)", "yes", "no",
                       detail="DEL-S v1.1 (r26): frozen public DINOv2 ViT-S/14 ego-lift and 5x4 spatial readout; curve-only readout "
                              "(ds, kap, ramp; no correction offset) with scene-independent odd command curvature bias on kap and exact mirror tie; "
                              "train_zoom=input_zoom=1.00; 8 poses at 0.5 s; public OpenScene trainval (8 smallest shards, human labels only, no teacher, no distillation)",
                       unverified=("training_data",),
                       source="range_iter/r26_dels_dyaw_curve_exemption_20261231.md (Idea Creator); visual_dels_model.py; kaggle_b2_v6/kernel_dels_v1_1/train_dels_v1_1.py"),
    "tcp": Arch("bench2drive", "waypoints + control", "ResNet-34", "no", "no",
                detail="trajectory branch + control branch, conditioned on a target point (so NOT a fair entry; kept "
                       "for the record, skipped in every lap)",
                source="TCP arXiv 2206.08129; Thinklab-SJTU/Bench2DriveZoo tcp/admlp (code)"),
    "clover": Arch("navsim_navtrain", "proposal scoring", "ViT-S DINOv2-reg4 + LoRA (rank 32)", "no", "no",
                   detail="DrivoR-based (16 register tokens per camera, 4 cameras 1148x672 -> 64 trajectory proposals + "
                          "a PDM sub-score head); stage-2 checkpoint trained with closed-loop self-distillation from an EMA "
                          "teacher (student half only at inference); ego_status[:, -1] only, current frame only",
                   source="CLOVER arXiv 2605.15120; WilliamXuanYu/CLOVER @6aba8b7 (code)"),
    "world4scorer": Arch("navsim_navtrain", "proposal scoring", "ViT-S DINOv2-reg4 + LoRA (rank 32)", "no", "no",
                         detail="DrivoR-based 64 trajectory proposals whose scorer is one shared future predictor giving "
                                "every candidate a predicted state, read by the PDM sub-score heads; the NAVSIM-v2 inertial "
                                "re-ranking is an offline post-process, not used; ego_status[:, -1] only, current frame only",
                         source="World4Scorer arXiv 2609.36438; World4Scorer/World4Scorer @1014600 (code; README 94.0 PDMS NAVSIM-v1)"),
    "wa_jepa": Arch("navsim_navtrain", "world model", "V-JEPA 2.1 ViT-L/16 encoder + joint flow predictor", "no", "yes",
                    detail="4 cameras (l0 f0 r0 b0) x 4 history frames; flow matching jointly denoises future scene "
                           "tokens and the 8-pose ego trajectory (4 steps); reads past ego poses and ego status + command",
                    extra_data="V-JEPA 2.1 video pretraining (encoder)",
                    source="WA-JEPA arXiv 2608.20974; AFARI-Research/WA-JEPA @bec29660 (code)"),
    "da_wam": Arch("navsim_navtrain", "proposal scoring", "V-JEPA 2.1 ViT-L/16 (LoRA r32, frozen)", "no", "yes",
                   detail="front camera current + previous frame; 32 proposals from a Drive-JEPA trajectory head, each "
                          "gets a candidate-conditioned future latent, a scorer ranks proposal + future + scene",
                   extra_data="V-JEPA 2.1 video pretraining (encoder)",
                   source="DA-WAM arXiv 2608.19085; LeapWM/da-wam @2a97cafd (code)"),
    "dvgt2": Arch("navsim_navtrain", "diffusion", "DINOv3 ViT-L/16 patch embed + 24-block streaming aggregator", "no", "yes",
                  detail="streaming 3D geometry model with a diffusion trajectory head (20 anchors); 6 of 8 OpenScene "
                         "views (no l1/r1 rig here), 4 frames; cameras only",
                  extra_data="DINOv3 LVD-1689M pretraining; multi-dataset geometry pretraining (OpenScene, nuScenes, KITTI, Waymo, DDAD)",
                  source="DVGT-2 CVPR 2026 arXiv 2604.00813; wzzheng/DVGT @51cf3f6d (code)"),
    "sparsedrive_v2": Arch("navsim_navtrain", "vocabulary scoring", "ResNet-34 + FPN (camera only)", "no", "no",
                          detail="factorized vocabulary (1024 paths x 256 velocity profiles) scored by deformable aggregation over "
                                 "cam_l0, cam_f0, cam_r0; learned PDM metric heads pick the trajectory; 8 poses at 0.5 s",
                          source="SparseDriveV2 arXiv 2603.29163; swc-17/SparseDriveV2 @696ef779 (code; README PDMS 92.22 NAVSIM v1)"),
    "meanfuser": Arch("navsim_navtrain", "diffusion", "ResNet-34 (TransFuser, camera only: learned LiDAR latent)", "yes", "no",
                      detail="one-step MeanFlow sampling of 8 trajectory proposals from multi-Gaussian noise, ARM head "
                             "reconstructs the plan; 1024x256 stitch; 8 poses at 0.5 s",
                      source="MeanFuser arXiv 2602.20060; wjl2244/MeanFuser @8de8ba62 (code; README PDMS 89.0)"),
    "beyonddrive": Arch("navsim_navtrain", "diffusion", "ResNet-34 (TransFuser, camera only: learned LiDAR latent)", "yes", "no",
                        detail="MeanFuser + BeyondDrive: the MeanFuser network trained with BeyondDrive's negative-sample "
                               "(repulsive) loss, inference unchanged; 8 poses at 0.5 s",
                        source="BeyondDrive arXiv 2605.19771; wjl2244/BeyondDrive @f0c6abe7 navsim/agents/meanfuser (code; README PDMS 90.3)"),
    "genad": Arch("nuscenes", "world model", "ResNet-50 + FPN (BEVFormer, 100x100 BEV)", "yes", "yes",
                  detail="generative end-to-end driving: instance-centric scene representation + VAE latent future "
                         "distribution + GRU ego/agent trajectory rollout; 6 nuScenes cameras at 0.4 scale (640x360), "
                         "3-frame queue, CAN bus + 3-way command (ego_his_encoder=None, ego_lcf_feat_idx=None)",
                  extra_data="ImageNet ResNet-50 pretraining",
                  source="GenAD ECCV 2024 arXiv 2402.11502; wzzheng/GenAD @b16667f4 (code + nuScenes checkpoints.pth)"),
    "pwm": Arch("navsim_navtrain", "world model", "Compressive MAGVIT-v2 VQ (208M) + Show-o Phi-1.5 (1.49B)", "no", "yes",
                detail="collaborative state-action world model: tokenizes 2 s of 10 Hz cam_f0 history into context "
                       "(448x256) and dynamic (224x128) VQ tokens + ego status (vel, acc, 4-way command), autoregressively "
                       "forecasts 10 future dynamic frames then predicts 8 NAVSIM ego xyh poses at 0.5 s via action queries",
                extra_data="Phi-1.5 LLM + Show-o pretraining",
                source="PWM NeurIPS 2025 arXiv 2510.19654; 6550Zhao/Policy-World-Model @c67e4b90 (code + zzzz12334/Policy_World_Model NAVSIM ckpt)"),
    "worlddrive": Arch("navsim_navtrain", "world model",
                       "CogVideoX-2B 3D Causal VAE (216M) + Trajectory-aware Planner & Future-aware Rewarder (61.4M)", "no", "yes",
                       detail="unified vision-motion world model planner: 4 history frames of cam_f0 (1024x512, [28:-28] crop) "
                              "encoded by frozen CogVideoX-2B 3D Causal VAE + 8D ego status -> 256-anchor Transformer decoder "
                              "(imitation + 5 PDM metric heads) -> top-5 Future-aware Rewarder (distilled from frozen TA-DWM) "
                              "selects the best 8-pose NAVSIM ego xyh trajectory at 0.5 s",
                       extra_data="CogVideoX-2B 3D Causal VAE pretraining",
                       source="WorldDrive NeurIPS 2026 arXiv 2603.14948; TabGuigui/WorldDrive @5885f8af (code + tabguigui/WorldDrive stage2 89.2 PDMS ckpt)"),
    "impromptu_vla": Arch("nuscenes", "single regression", "Qwen2.5-VL-3B (ViT + 36-layer LLM, 3.75B)", "no", "yes",
                          detail="end-to-end driving VLA (Base+Impromptu+nuScenes 3B_AD_finetune): single nuScenes CAM_FRONT "
                                 "(max_pixels=262144 -> 672x364, 312 visual tokens) + 1.5 s ego pose/vel/acc history (command-free) "
                                 "autoregressively emits 6 NAVSIM ego FLU [x, y] waypoints at 0.5 s",
                          extra_data="Qwen2.5-VL-3B-Instruct pretraining + Impromptu-VLA 80k unstructured driving QA pretraining",
                          source="Impromptu-VLA arXiv 2505.23757; ahydchh/Impromptu-VLA @84f0f851 (code + aaaaaap/ImpromptuVLAModel 3B_AD_finetune)"),
    "unidrivevla": Arch("nuscenes", "diffusion", "Qwen3-VL-2B (ViT + 28-layer LLM + perception/action experts, 3.37B)", "no", "yes",
                        detail="unified perception + planning driving VLA: 6 nuScenes cameras (960x544) through Qwen3-VL ViT + 3-layer SparseDrive-style UnifiedPerceptionDecoder -> Qwen3-VL-2B + perception expert -> 3 stage-2 decoder layers -> 10-step Euler flow-matching action expert conditioned on 4-step ego history and 3-way turn command (no GT ego_status at test time); predicts 6 x 0.5 s LiDAR waypoints",
                        extra_data="Qwen3-VL-2B-Instruct pretraining + nuScenes driving QA co-training",
                        source="UniDriveVLA arXiv 2604.02190; xiaomi-research/unidrivevla @9ab5308c (code + owl10/UniDriveVLA_Nusc_Base_Stage3 2B)"),
    "resworld": Arch("nuscenes", "world model", "ResNet-50 + CustomFPN (RCSample / GeoBEV view transform)", "yes", "yes",
                     detail="temporal residual world model: per-frame BEV of 3 keyframes (current, t-1, t-2) from 6 nuScenes "
                            "cameras (704x256), CAN-bus and navigation-command SE gates, TokenLearner 16 scene tokens -> latent "
                            "decoder -> waypoint decoder (initial plan); residual tokens = differences of consecutive frame "
                            "tokens -> residual latent decoder conditioned on the initial plan -> TokenFuser predicted BEV -> "
                            "deformable refinement -> 3 command modes x 6 offsets",
                     extra_data="GeoBEV-pretrained ResNet-50 backbone (nuImage + nuScenes)",
                     source="ResWorld arXiv 2602.10884; mengtan00/ResWorld @a5ae9730 (code + resworld.pth)"),
    "uncad": Arch("nuscenes", "modular perception + planning", "ResNet-50", "yes", "yes",
                  detail="VAD-style vectorized map + agent queries over a 200x200 BEV on 4 keyframes; Laplace map "
                         "uncertainties; planning head outputs 3 command modes x 6 motion modes x 6 offsets; the official "
                         "uncertainty-aware select rescoring uses the model's own predicted map and agents",
                  source="UncAD ICRA 2025; pengxuanyang/UncAD @50dd4b58 (code + VAD_UncAD.pth)"),
    "curious_vla": Arch("navsim_navtrain", "single regression", "Qwen2.5-VL-3B", "no", "yes",
                        detail="4-task CoT driving VLA (critical objects, explanation, meta-behaviour, 8 normalized "
                               "[x, y, heading] poses at 0.5 s denormalized by navtrain stats); trained with IL + GRPO RL",
                        extra_data="Qwen2.5-VL-3B-Instruct pretraining",
                        source="Curious-VLA CVPR 2026 Findings arXiv 2603.06049; Mashiroln/curious_vla @692a6bb5 (MashiroLn/Curious-VLA)"),
    "wam_flow": Arch("navsim_navtrain", "diffusion", "FUDOKI / Janus-Pro (SigLIP + 1.5B LLM)", "no", "no",
                     detail="parallel coarse-to-fine discrete flow matching (MixtureDiscreteSoftmaxEulerSolver, 2 steps) "
                            "over quantized waypoint tokens + TrajectoryHeadingMLP -> 8 x 0.5 s poses from front cam + vel/acc + command",
                     extra_data="FUDOKI / Janus-Pro multimodal pretraining",
                     source="WAM-Flow CVPR 2026 arXiv 2512.06112; fudan-generative-vision/WAM-Flow @747dad92 (fudan-generative-ai/WAM-Flow)"),
    "drivema_2b": Arch("other", "single regression", "Qwen3.5-2B", "no", "yes",
                       detail="two-turn driving VLA with verifiable meta-actions: Turn 1 outputs longitudinal/lateral "
                              "meta-action from 3 front cams + 4 s 4 Hz history + intent; Turn 2 predicts 5 x 1.0 s waypoints",
                       extra_data="Qwen3.5-2B pretraining + Waymo Open Dataset / AD-VQA / WaymoQA",
                       source="DriveMA arXiv 2605.31271; Tsinghua-MARS-Lab/DriveMA @de20e6c6 (zwc2003/DriveMA-2B)"),
    "cordriver": Arch("nuscenes", "modular perception + planning", "ResNet-50", "yes", "yes",
                      detail="VAD-R50 200x200 temporal BEV (4 keyframes, 6 nuScenes cams) + corridor decoder + "
                             "CorridorClipper + differentiable corridor QP (qpth) -> 3 command modes x 6 x 0.5 s offsets",
                      source="CorDriver arXiv 2504.07507; Fudan-MAGIC-Lab/Drive-in-Corridors @5a0ef06c (CorDriver_stage2.pth)"),
    "minddrive_05b": Arch("bench2drive", "single regression", "EVA02-ViT + Qwen2-0.5B (dual LoRA)", "no", "no",
                          detail="online-RL driving VLA with Decision Expert & Action Expert LoRAs over 6 surround "
                                 "Bench2Drive cameras (640x640) + PETR 3D queries + CAN bus + 6-way command -> 6 x 0.5 s poses",
                          extra_data="Qwen2-0.5B + EVA02 pretraining + Chat-B2D-plus VQA",
                          source="MindDrive ECCV 2026 arXiv 2512.13636; xiaomi-mlab/MindDrive @1a4085da (poleyzdk/Minddrive)"),
    "latent_wam": Arch("navsim_navtrain", "world model", "DINOv2-Base", "no", "no",
                       detail="16 scene queries/view fused into DINOv2-Base + 4-layer Transformer trajectory decoder "
                              "(4 command modes, latent world-model training) -> 8 x 0.5 s poses from 3 front cams + ego status",
                       extra_data="DINOv2-Base LVD-142M pretraining; WorldMirror geometry teacher (train only)",
                       source="Latent-WAM arXiv 2603.24581; yukki555/Latent-WAM @504508a7 (ModelScope Jinhsi555/Latent-WAM)"),
    "vavam_b": Arch("nuscenes", "world model", "LlamaGen VQ-ds16 + MupGPT2-1024", "no", "yes",
                    detail="video world model (318M GPT2 over discrete front-cam tokens, up to 8 frames @ 2 Hz) + "
                           "38M flow-matching ActionExpert conditioned on high-level command -> 6 x 0.5 s waypoints",
                    extra_data="OpenDV-2K video pretraining + nuPlan / nuScenes action learning",
                    source="VaViM/VaVAM arXiv 2502.15672; valeoai/VideoActionModel @738050ec (v1.0.0 VAM_width_1024_pretrained_139k.pt)"),
    "nord": Arch("navsim_navtrain", "single regression", "Qwen2.5-VL-3B", "no", "yes",
                 detail="reasoning-free driving VLA predicting 8 K-Disc contour tokens (40 x 0.1 s poses) from 3 front "
                        "NAVSIM cams + 3 past K-Disc tokens + vel/acc + command (transformers FP16 + guided decoding)",
                 extra_data="Qwen2.5-VL-3B pretraining",
                 source="NoRD CVPR 2026 arXiv 2602.21172; Applied-Intuition-Open-Source/nord @a41506e4 (AppliedIntuitionResearch/nord)"),
    "minddriver": Arch("nuscenes", "single regression", "Qwen2.5-VL-3B", "no", "yes",
                       detail="progressive multimodal reasoning VLA over 4 past front + 6 surround nuScenes cams + "
                              "2 s ego history + vel/acc + mission goal -> CoT + future visual tokens + 6 x 0.5 s waypoints",
                       extra_data="Qwen2.5-VL-3B pretraining + MoVQGAN visual token supervision",
                       source="MindDriver CVPR 2026 arXiv 2602.21952; hotdogcheesewhite/MindDriver @24e5d5aa (zhangthu/minddrive)"),
    "loopdrive": Arch("navsim_navtrain", "proposal scoring", "DINOv2 ViT-S (Looped + LoRA)", "no", "no",
                      detail="DrivoR-based generate-then-select planner with selectively looped perception encoder (10) "
                             "and trajectory decoder (8) + 64 proposals scored over 4 NAVSIM cams (1148x672)",
                      extra_data="DINOv2 ViT-S ImageNet distillation + SimScale-134k synthetic scenes",
                      source="LoopDrive arXiv 2612.06316; AFARI-Research/LoopDrive @26262553 (navtest-simscale134k-max-best.ckpt)"),
    "hybriddrive_r50": Arch("navsim_navtrain", "diffusion", "ResNet-50", "no", "yes",
                            detail="ReCogDrive vision-only policy: ResNet-50 front-cam encoder (224x224) + small DiT "
                                   "DDIM diffusion planner (5 steps) with 4-pose ego history + GRPO RL -> 8 x 0.5 s poses",
                            extra_data="ImageNet-1K ResNet-50 pretraining",
                            source="HybridDriveVLA NeurIPS 2026 arXiv 2602.10719; WilliamXuanYu/HybridDriveVLA @374c7c26 (resnet50_grpo_8602.ckpt)"),
    "fpd_drive": Arch("navsim_navtrain", "diffusion", "DINOv2 ViT-S (LoRA)", "no", "no",
                      detail="FPDplanner 64-proposal generator over 4 NAVSIM cams (1148x672) + 12-layer DDIM Refiner "
                             "(12 steps) + native PDM scorer -> 8 x 0.5 s poses",
                      extra_data="DINOv2 ViT-S pretraining",
                      source="FPD-Drive arXiv 2610.13232; CountNemoChan/FPD-Drive @2c41d8e7 (countnemochan/FPD-Drive-ckpt base_v1.pt)"),
    "fastworld": Arch("navsim_navtrain", "proposal scoring", "ResNet-34", "yes", "no",
                      detail="4-cam BEVFormer + selective 64-proposal trajectory core + ActionFutureWorld calibrated "
                             "readout over top-16 branches -> 8 x 0.5 s poses",
                      source="FastWorld arXiv 2611.28779; MoyangSensei/FastWorld @79bd0f4d (fastworld_navsim_v1_92p2.pt)"),
    "momadv2": Arch("nuscenes", "modular perception + planning", "ResNet-50", "no", "yes",
                    detail="SparseDrive 6-cam 4-frame temporal perception + PureTorchSelectiveSSMQueryEncoder + "
                           "SSM planning head (no flow-matching head in checkpoint) -> 12 x 0.5 s poses (6 s horizon); NextTokenPredictor unused",
                    source="MomADv2 arXiv 2608.23405; ADEPT-ORG/MomADv2 @84e67af1 (MomADv2_small_stage2_6s.pth)"),
    "distilldrive": Arch("nuscenes", "modular perception + planning", "ResNet-50", "no", "yes",
                         detail="SparseDrive-based camera-only Student trained with isomorphic hetero-source "
                                "distribution distillation (GT teacher disabled at inference) -> 6 x 0.5 s poses",
                         source="DistillDrive ICCV 2025 arXiv 2508.05402; YuruiAI/DistillDrive @461f0722 (distilldrive_stage2_distribution.pth)"),
    "ladrive_dinov2": Arch("navsim_navtrain", "world model", "DINOv2 ViT-B/14-reg (frozen)", "no", "yes",
                          detail="frozen DINOv2 + tokenizer + world-action transformer, flow matching (1 Euler step) jointly "
                                 "predicting future scene latents and ego actions; front camera 4 history frames + past "
                                 "ego-motion deltas + vel/acc + command -> 8 x 0.5 s poses",
                          extra_data="DINOv2 ViT-B/14-reg pretraining",
                          source="LaDrive arXiv 2612.25437; Sta8is/LaDrive @4cd56d5f (Sta8is/LaDrive_dinov2 model.ckpt)"),
    "ladrive_vjepa": Arch("navsim_navtrain", "world model", "V-JEPA 2.1 ViT-L/16 (frozen)", "no", "yes",
                          detail="frozen V-JEPA 2.1 video encoder (2-frame tubelets) + tokenizer + world-action transformer, "
                                 "flow matching (1 Euler step); front camera 4 history frames + past ego-motion deltas + "
                                 "vel/acc + command -> 8 x 0.5 s poses",
                          extra_data="V-JEPA 2.1 ViT-L pretraining",
                          source="LaDrive arXiv 2612.25437; Sta8is/LaDrive @4cd56d5f (Sta8is/LaDrive_vjepa2.1 model.ckpt)"),
    "actworld_jepa": Arch("navsim_navtrain", "proposal scoring", "V-JEPA 2 ViT-L/16", "no", "yes",
                          detail="Drive-JEPA planner with 32 proposals; each candidate conditions a latent future rollout, "
                                 "current and predicted-future features interact, and learned selectors (R383) pick the "
                                 "trajectory; front camera previous + current frame + current ego status -> 8 x 0.5 s poses",
                          extra_data="V-JEPA 2 ViT-L pretraining (Drive-JEPA)",
                          source="ActWorld-JEPA arXiv 2611.16579; adept-thu/ActWorld-JEPA @a62f3f6d (shengkaizhang/ActWorld-JEPA R383 bundle)"),
    "bevad_m": Arch("bench2drive", "diffusion", "C-RADIOv3-B", "yes", "yes",
                    detail="streaming BEVFormer-style BEV memory with a RADIO backbone; disentangled diffusion planner "
                           "predicts a 30-point path and 15 speed steps, rolled out to 15 x 0.2 s poses; six Bench2Drive "
                           "cameras + ego dynamics + CARLA turn command",
                    extra_data="C-RADIOv3-B pretraining",
                    source="BevAD; dmholtz/bevad @9cd597f1 (dmhol/BevAD model.ckpt)"),
    "diffad": Arch("bench2drive", "diffusion", "RegNetX", "yes", "yes",
                   detail="latent diffusion (DiT, DPM 10 steps) over stacked BEV, obstacle and motion maps from a "
                          "temporal BEV encoder; a postprocess decoder reads the planning trajectory from the sampled "
                          "latent; six Bench2Drive cameras + ego status + command one-hot",
                   source="DiffAD arXiv 2503.12170; wantsu/DiffAD @816c4f13 (want95/DiffAD b2d-dpm-29k.pt)"),
    "drivesta": Arch("navsim_navtrain", "diffusion", "DINOv2 ViT-S",
                     "no", "yes",
                     detail="DriveSTA base: DINOv2 ViT-S scene tokens, autoregressive proposals refined by a "
                            "diffusion decoder conditioned on a JEPA video encoding of the previous and current front "
                            "frames, PDM-score selection; four NAVSIM cameras + previous front frame + four own ego "
                            "states + turn command -> 8 x 0.5 s poses",
                     source="DriveSTA arXiv 2611.27515; Rtwotwo/DriveSTA @1bddf45b (Rtwotwo/DriveSTA base_s2.ckpt)"),
    "orion_lite": Arch("bench2drive", "single regression", "EVA-02-L",
                       "yes", "yes",
                       detail="Orion-Lite: ORION perception (EVA ViT + memory queue) with the LLM replaced by a "
                              "6-layer distilled decoder that predicts the planning trajectory; six Bench2Drive "
                              "cameras + CAN bus ego status + command one-hot -> 6 x 0.5 s poses",
                       source="Orion-Lite arXiv 2604.08266; tue-mps/Orion-Lite @3c579413 (JG-GJ/Orion-Lite fused_ckpts/orion_lite.pth)"),
    "retrandrive": Arch("navsim_navtrain", "VLM + diffusion", "DINOv2 ViT-S + InternVL3-2B",
                        "no", "yes",
                        detail="ReTranDrive stage 3: ChainFlow-style autoregressive proposals refined by a residual "
                               "diffusion decoder conditioned on InternVL hidden states (run online) and scored; four "
                               "NAVSIM cameras + ego status + four own history poses + turn command -> 8 x 0.5 s poses",
                        source="ReTranDrive; AFARI-Research/ReTranDrive @5e8aa3cc (retrandrive_stage3.ckpt + owl10/ReCogDrive-VLM-2B)"),
    "navidrive_nav8b": Arch("nuscenes", "single regression", "Qwen3-VL-8B-Instruct + Qwen3-VL-2B",
                        "no", "yes",
                        detail="NaviDrive released two-model setup with the 8B Navigator: the Navigator writes reasoning "
                               "text from the six nuScenes cameras, ego status, own past poses and turn command every "
                               "call; the Qwen3-VL-2B driver reads that text, the front camera and the same ego status "
                               "and writes 12 waypoints at 0.5 s. Paper default is the 32B Navigator",
                        source="NaviDriveVLM arXiv 2603.07901; TAMU-CVRL/NaviDrive @f1065381 (Ximeng0831/NaviDrive-Qwen3-VL-2B-SFT + Qwen/Qwen3-VL-8B-Instruct)"),
    "scaledrive": Arch("navsim_navtrain", "proposal scoring", "frozen ScaleDrive V-JEPA 2 ViT-L",
                        "no", "yes",
                        detail="ScaleDrive navtrain policy: autoregressive proposals refined and scored; frozen video "
                               "encoder pretrained on action-free internet driving video; 4 front-camera history frames "
                               "+ current back / left / right cameras + ego status history + turn command -> 8 x 0.5 s poses",
                        source="ScaleDrive ICLR 2027 arXiv 2611.02853; TabGuigui/ScaleDrive @949f7ae4 (scaledrive_navtrain85k.ckpt + scaledrive_encoder.pt)"),
    "evodrivevla": Arch("nuscenes", "single regression", "Qwen2.5-VL",
                        "no", "yes",
                        detail="EvoDriveVLA student: Qwen2.5-VL writes 6 waypoints at 0.5 s from the six current nuScenes "
                               "cameras, own past trajectory and ego history, and the mission goal from the turn command",
                        source="EvoDriveVLA arXiv 2603.09465; hey-cjj/EvoDriveVLA @23d3018f (Paipai-zxa/EvoDriveVLA student_model)"),
    "geocotdrive": Arch("navsim_navtrain", "single regression", "Qwen2.5-VL-3B + Depth Anything 3",
                        "no", "yes",
                        detail="GeoCoTDrive: Qwen2.5-VL-3B grounds planning boxes, Depth Anything 3 geometric tokens are "
                               "ROI-sampled at those boxes, then the model writes 8 x 0.5 s poses; current front camera + "
                               "4 ego history poses + velocity / acceleration + turn command",
                        source="GeoCoTDrive; TabGuigui/GeoCoTDrive @fe1eda40 (tabguigui/geocotdrive_stage2 checkpoint-1606)"),    "autodrive_p3": Arch("navsim_navtrain", "single regression", "Qwen2.5-VL",
                        "yes", "yes",
                        detail="AutoDrive-P3 Run-then-Walk: Qwen2.5-VL reads a 4-frame video of the stitched left / front / "
                               "right cameras plus ego state, past poses and turn command, and writes perception, prediction "
                               "and 8 x 0.5 s planning poses as JSON",
                        source="AutoDrive-P3 arXiv 2609.25831; haha-yuki-haha/AutoDrive-P3_with_Run-then-walk @2f99d857 (RL_stage2_walk)"),
    "epona": Arch("other", "single regression", "DCAE tokenizer + spatiotemporal transformer + trajectory DiT",
                  "yes", "yes",
                  detail="Epona (command-free, nuPlan): 10 front-camera frames at 5 Hz and the past relative ego motions "
                         "condition a trajectory DiT that samples 15 poses at 0.2 s; no turn command, goal or route",
                  source="Epona; Kevin-thu/Epona @69b24c55 (HF Kevin-thu/Epona epona_nuplan.pkl + dcae_td_20000.pkl)"),
    "dreamerad": Arch("navsim_navtrain", "single regression", "DCAE tokenizer + spatiotemporal transformer + trajectory flow head",
                      "yes", "yes",
                      detail="DreamerAD (command-free): 4 front-camera NAVSIM frames at 2 Hz and the past relative ego "
                             "motions condition a flow head that samples 8 poses at 0.5 s; no turn command, goal or route",
                      source="DreamerAD; pengxuanyang/DreamerAD @9109b5ed (HF pengxuanyang/DreamerAD best_rl + Kevin-thu/Epona dcae_td_20000.pkl)"),
    "simvta": Arch("navsim_navtrain", "single regression", "DCAE tokenizer + spatiotemporal transformer + trajectory DiT",
                   "yes", "yes",
                   detail="SimVTA (command-free, Epona-based): 4 front-camera NAVSIM frames at 2 Hz and the past relative "
                          "ego motions condition a trajectory DiT that samples 8 poses at 0.5 s; no turn command, goal or route",
                   source="SimVTA; OpenDriveLab/SimVTA @0b211367 (HF OpenDriveLab-org/SimVTA simvta.pkl + Kevin-thu/Epona dcae_td_20000.pkl)"),
    "meteor2": Arch("other", "single regression", "ResNet-18 + BEV lift, multi-task heads",
                    "yes", "yes",
                    detail="METEOR2 Gather form (command-free): 8 surround cameras, ego speed, acceleration and ego-motion "
                           "history, route input all zeros; 3 candidate ego paths to 6 s, the top-scored one is the plan "
                           "(12 poses at 0.5 s, heading from the path tangent)",
                    source="METEOR2; tier4/METEOR @e791cdcf (HF AutowareFoundation/meteor2 meteor2_gather.onnx)"),
    "meteor": Arch("other", "single regression", "ResNet-34 + FPN + depth-gated IPM lift, multi-task heads",
                   "yes", "yes",
                   detail="METEOR v157 (command-free): 8 surround cameras at 768x432, calibration and ego speed only; "
                          "3 candidate ego paths to 3 s, the top-scored one is the plan (6 poses at 0.5 s, heading from "
                          "the path tangent)",
                   source="METEOR; tier4/METEOR @e791cdcf (HF AutowareFoundation/meteor meteor_v157c3Z.onnx)"),
    "coworld_vla": Arch("other", "single regression", "Qwen3-VL-2B + V-JEPA 2.1 ViT-g + VGGT, HMEF flow head",
                       "no", "no",
                       detail="CoWorld-VLA: current front camera, 4 past ego poses, ego velocity/acceleration and "
                              "the turn command; multi-expert world context, 8 poses at 0.5 s with the model's heading",
                       source="CoWorld-VLA; AFARI-Research/CoWorld-VLA @9fd2010d (HF hmq1211/CoWorld-VLA)"),
    "drivedreamer_policy": Arch("other", "single regression", "Qwen3-VL-2B world-action tokens + flow-matching DiT action head",
                       "no", "yes",
                       detail="DriveDreamer-Policy: current left/front/right cameras at 1024x576, previous-to-current ego "
                              "motion and the turn command in the instruction; Wan video head not loaded at planning; "
                              "8 poses at 0.5 s with the model's heading",
                       source="DriveDreamer-Policy; youngzhou1999/DriveDreamer-Policy @f35fe783 (HF yangzhou99/DriveDreamer-Policy)"),
    "drivewam": Arch("other", "single regression", "LingBot-VA / Wan2.2 autoregressive video-action DiT + umT5-xxl",
                       "no", "yes",
                       detail="DriveWAM: current front camera at 256x448, ego velocity/acceleration, 4 past ego poses "
                              "and the turn command as prompt and command embedding; 3 video + 10 action steps; "
                              "8 poses at 0.5 s with the model's heading",
                       source="DriveWAM; chenshi3/DriveWAM @3adfdf1e (HF chenchenshi/DriveWAM navsim)"),
    "negwam": Arch("other", "single regression", "LingBot-VA / Wan2.2 autoregressive video-action DiT + umT5-xxl",
                       "no", "yes",
                       detail="NegWAM: current front camera at 256x448, ego velocity/acceleration, 4 past ego poses "
                              "and the turn command as prompt and command embedding; 3 video + 10 action steps; "
                              "8 poses at 0.5 s with the model's heading",
                       source="NegWAM; Zizizi-hao/NegWAM @7ef835ed (HF Zizizi-hao/NegWAM)"),
    "autovla": Arch("other", "single regression", "Qwen2.5-VL-3B vision-language-action model + 2048-token action codebook",
                    "yes", "yes",
                    detail="AutoVLA: front, front-left and front-right cameras x 4 history frames as videos, ego speed and "
                           "acceleration and the turn command as instruction text, chain-of-thought prompt; sampled action "
                           "tokens decoded through the codebook; 10 poses at 0.5 s with the model's heading",
                    source="AutoVLA; ucla-mobility/AutoVLA @ba34eed7 (HF Zewei-Zhou/AutoVLA)"),
    "augustus": Arch("other", "VLM + diffusion", "Qwen3.5-2B vision-language backbone + flow-matching action head",
                     "no", "yes",
                     detail="AUGUstus: left, front and right cameras x 4 history frames stitched into a 2048x512 video, "
                            "ego velocity and acceleration, history poses and the turn command as prompt text; "
                            "3 flow-matching steps; 8 poses at 0.5 s with the model's heading",
                     source="AUGUstus; haha-yuki-haha/AUGUstus @cdec5527 (HF yuki-hahaha/AUGUstus)"),
    "svwam": Arch("other", "world model", "Wan2.2 world-action transformer + Wan VAE, flow-matching action tokens",
                  "no", "yes",
                  detail="SV-WAM: 6 surround cameras x 4 history frames, ego velocity and acceleration history and the "
                         "turn command; 10 flow-matching steps on 12 action tokens; 12 poses at 0.5 s with the model's heading",
                  source="SV-WAM; JinyangWang427/SV-WAM @5ff4b8ac (HF jinyang11111/svwam)"),
    "amc_drive": Arch("other", "proposal scoring", "V-JEPA 2 ViT-L video backbone + deformable decoder + proposal scorer",
                      "no", "yes",
                      detail="AMC-Drive: 4 NAVSIM cameras (back/front/left/right) plus front camera x 2 history frames, "
                             "ego status and the turn command; 32 proposals scored, best picked; 8 poses at 0.5 s with the model's heading",
                      source="AMC-Drive; lumen2023/AMC-Drive @d15fa539 (HF Lumen-SEU/AMC-Drive-NAVSIM-v1)"),
    "ad_e2e_jepa": Arch("other", "single regression", "DINOv3 ViT-L/16 (JEPA-pretrained projector) + transformer decoder",
                       "no", "yes",
                       detail="AD-E2E-JEPA: front camera x 4 history frames at 256x512, per-frame ego status "
                              "(driving command, velocity, acceleration); 8 poses at 0.5 s with the model's heading",
                       source="AD-E2E-JEPA; HaoranZhuExplorer/AD-E2E-JEPA @dc122f69 (HF HaoranZhu/AD-E2E-JEPA)"),
    "suv": Arch("other", "single regression", "Wan2.2-TI2V-5B video expert (RGB/depth/seg/instance slots) + action expert, umT5-xxl",
                       "no", "yes",
                       detail="SUV: 4 front-camera history frames at 384x640, current ego status, and the turn command "
                              "in the slot prompts; 10 joint denoising steps; 8 poses at 0.5 s with the model's heading",
                       source="SUV; ASH-2046/SUV @53c4cc4d (HF ASH-2046/SUV)"),
    "driveva": Arch("other", "single regression", "Wan2.2-TI2V-5B video DiT + trajectory tokens",
                    "no", "yes",
                    detail="DriveVA: front camera x 5 frames, ego speed and the turn command in the prompt; "
                           "joint video/trajectory flow matching (3 steps), 8 poses at 0.5 s with the model's heading",
                    source="DriveVA; xiaomi-mlab/DriveVA @a6e6b225 (HF mengmengliu1998/DriveVA + Wan-AI/Wan2.2-TI2V-5B)"),
    "reworld": Arch("other", "single regression", "LTX-Video 2B video DiT + action expert",
                    "no", "yes",
                    detail="ReWorld: front camera x 4 frames, ego velocity/acceleration/status and the turn command; "
                           "joint video/action flow matching, 8 poses at 0.5 s with the model's heading",
                    source="ReWorld; xiaomi-research/ReWorld @7dfacf35 (HF tz2026/ReWorld + Lightricks/LTX-Video-0.9.5)"),
    "lecdrive": Arch("other", "single regression", "Qwen2.5-VL-7B + motion tokens",
                     "yes", "yes",
                     detail="LECDrive: 3 front cameras, history motion tokens from past ego poses, steering, speed, "
                            "acceleration and the turn command; motion tokens plus offsets decoded to 8 poses at 0.5 s",
                     source="LECDrive; WJ-CV/LECDrive @1ce57afc (HF wang-jie825/LECDrive)"),
    "qwen_drive": Arch("other", "single regression", "Qwen3.5-4B VLM + flow-matching Planning Expert",
                       "yes", "yes",
                       detail="Qwen-Drive 1.0-4B (planner-sft, direct planning): 3 front cameras x 4 frames, history poses, "
                              "ego velocity/acceleration and the turn command; 8 poses at 0.5 s with the model's heading",
                       source="Qwen-Drive 1.0; QwenLM/Qwen-Drive-1.0 @28091c15 (HF Qwen/Qwen-Drive-1.0-4B + planner-sft)"),
    "rnbencore": Arch("nuscenes", "single regression", "Qwen3-VL-4B",
                      "yes", "yes",
                      detail="R&B-EnCoRe iteration 1 (command-free): Qwen3-VL-4B reads the current front camera and the "
                             "Agent-Driver ego-states text (no mission goal in the input) and writes reasoning plus 6 "
                             "waypoints at 0.5 s; heading from the path tangent",
                      source="R&B-EnCoRe; rnb-encore/RnB-EnCoRe-SelfDriving @3dd54548 (HF stanfordasl/nuscenes-rnbencore-reasoning-waypoints)"),
    "autodrive_r2": Arch("nuscenes", "single regression", "Qwen2.5-VL-7B",
                        "yes", "yes",
                        detail="AutoDrive-R2-7B (command-free): Qwen2.5-VL-7B reads the front camera and the past ego "
                               "status text (positions, velocity, acceleration, steering) and reasons before writing 6 "
                               "waypoints at 0.5 s; heading from the path tangent. CPU check uses a tiny random-init copy",
                        source="AutoDrive-R2; AMAP-ML/AutoDrive-R2 @928d951a (HF GD-ML/AutoDrive-R2-7B)"),
    "traj_vlm": Arch("navsim_navtrain", "vocabulary scoring", "Qwen3.5-4B vision-language backbone + LoRA, trajectory vocabulary head",
                     "no", "no",
                     detail="Trajectory-aware VLM planner: current-frame panorama of six cameras (L0, F0, R0, R1, B0, L1) "
                            "plus a front zoom, ego velocity and acceleration, and the turn command as prompt text; "
                            "scores the 16,384-trajectory vocabulary and picks by log p + 10 log predicted score; "
                            "8 poses at 0.5 s with the model's heading",
                     source="trajectory-aware VLM planner; BiroAd/trajectory-aware-vlm @a6e87bc8 (HF BiroAd/trajectory-aware-vlm)"),
    "care_drive": Arch("navsim_navtrain", "single regression", "Qwen3-VL-2B vision-language backbone + position residual expert + heading expert",
                       "no", "yes",
                       detail="CARE-Drive: three cameras (F0, L1, R1) over four history frames as videos, ego pose history, "
                              "velocity, acceleration and the turn command as prompt text; the backbone regresses 8 poses, "
                              "then a residual position expert and a heading expert refine them. CPU check uses a tiny "
                              "random-init copy",
                       source="CARE-Drive; marshal12138/CARE-Drive @94b8c68f (HF maxiao123/CARE-Drive)"),
    "coarse2refine": Arch("navsim_navtrain", "single regression", "Qwen3-VL",
                       "no", "yes",
                       detail="Coarse2Refine: current front camera, 1.5 s ego pose history and the turn command as prompt text; "
                              "the VLM writes a coarse 8-pose trajectory, audits critical objects, picks a meta-behaviour and "
                              "explains, then writes the refined 8 poses at 0.5 s (normalized, denormalized by navtrain stats). "
                              "CPU check uses a small random-init Qwen3-VL of the same architecture",
                       extra_data="Qwen3-VL pretraining",
                       source="Mashiroln/Coarse2Refine @a5796bf1 (HF MashiroLn/Coarse2Refine navtrain)"),
    "auto_e2e": Arch("other", "single regression", "ResNet-50 + BEVFormer V2 T8 camera BEV",
                  "yes", "yes",
                  detail="AutoE2E: six nuPlan cameras over 8 frames (7 history + current, 0.5 s apart) lifted to a BEV, "
                         "plus egomotion history; camera-only track with the map and route rasters empty (command-free). "
                         "The planner regresses 64 (acceleration, curvature) controls at 0.1 s, integrated to 64 poses. "
                         "CPU check uses a tiny random-init copy (64/128 px tiles, 30x20 BEV, 1 encoder layer)",
                  extra_data="ImageNet ResNet-50 pretraining",
                  source="Autoware Foundation AutoE2E; autowarefoundation/auto_e2e @75e48cbe (HF AutowareFoundation/auto_e2e nuplan-epoch-5)"),
    "lightwam_ad": Arch("navsim_navtrain", "world model", "Wan2.1-T2V-1.3B video DiT with LoRA + layer adapters",
                     "no", "no",
                     detail="LightWAM-AD: current front camera 384x672 encoded by the Wan VAE, one backbone pass with the "
                            "fixed-prompt umt5 context, tapped features decoded by a trajectory head conditioned on velocity, "
                            "acceleration and the turn command into 8 poses at 0.5 s. The umt5 prompt embedding is made once on "
                            "the GPU VM. CPU check uses a random-init copy of the release architecture",
                     extra_data="Wan2.1-T2V-1.3B pretraining",
                     source="L1ziang/LightWAM-AD @a6bf8af4 (HF l1ziang/LightWAM-AD-e100)"),
    "e2edriver": Arch("navsim_navtrain", "single regression", "SqueezeNet 1.1 + 2-block ViT tokens + camera fusion transformer",
                   "no", "yes",
                   detail="E2EDriver: 8 surround cameras, Waymo-style intent one-hot and 4 s of past position, velocity and "
                          "acceleration at 4 Hz; MLP regresses 20 xy points at 4 Hz (5 s), heading from the path tangent",
                   extra_data="ImageNet SqueezeNet 1.1 pretraining",
                   source="AdeelMufti/e2edriver @31811ee (HF MxN0620/NAVSIM-Frequency-Checkpoints E2EDriver 2 Hz)"),
    "dp_vla": Arch("navsim_navtrain", "VLM + diffusion", "Florence-2-large encoder + 12-block DiT diffusion decoder",
                 "no", "yes",
                 detail="DP-VLA (Hyper-Diffusion Planner base): left, front and right cameras at 384x384 plus a text prompt "
                        "of steering, speed, acceleration and navigation command; ego poses of the last 4 frames condition "
                        "the decoder; DPM-Solver++ samples 8 poses at 0.5 s",
                 extra_data="Florence-2-large pretraining",
                 source="ZhengYinan-AIR/Hyper-Diffusion-Planner @f37cb9f (HF ZhengYinan2001/DP-VLA)"),
    "jewam": Arch("navsim_navtrain", "world model", "V-JEPA 2.1 ViT-G/16 frame-causal encoder + MoT predictor", "no", "yes",
                  detail="front camera, 4 history frames resized to 240x320; one forward pass predicts the 8-pose ego "
                         "trajectory conditioned on the current ego dynamics and the NAVSIM driving command",
                  extra_data="V-JEPA 2.1 video pretraining (encoder)",
                  source="JEWAM arXiv 2612.45006; WU-CVGL/JEWAM @57444069 (code)"),
    "pace_dino": Arch("navsim_navtrain", "proposal scoring", "DINOv2 ViT-S/14 reg4 (Q/V adapters, first 8 blocks)", "no", "yes",
                      detail="4 cameras (f0 l0 r0 b0) x 4 history frames resized to 672x384; a one-step latent proposal "
                             "decoder draws 1536 candidates, a displacement VAE decodes them to xy waypoints and a "
                             "ray-augmented scorer ranks them with the ego state and the NAVSIM driving command",
                      extra_data="DINOv2 pretraining (encoder)",
                      source="YEENING111/PACE @0faabef (code); HF YEENING/PACE"),
    "da_wam_b2d": Arch("bench2drive", "proposal scoring", "V-JEPA 2.1 ViT-L/16 (LoRA, frozen) + 4-camera fusion", "no", "yes",
                       detail="checkpoint / camera variant of da_wam: CARLA front, front_left, front_right and back "
                              "cameras, current + 0.5 s previous frame; proposals ranked by the learned scorer, with the "
                              "CARLA route command (LANEFOLLOW) and the CARLA route target point",
                       extra_data="V-JEPA 2.1 video pretraining (encoder)",
                       source="LeapWM/da-wam @2a97caf (bench2drive/evaluation/final_4cam); HF Ruiguo1/DA-WAM"),
    "lagym": Arch("navsim_navtrain", "diffusion", "DINOv2 ViT-B/14 reg4 + latent world model", "no", "yes",
                  detail="3 cameras (l0 f0 r0) x 4 context frames resized to 448x224; diffusion planning head, with the "
                         "default NAVSIM reward-guided search (5 x 3 candidates scored by the world and reward models)",
                  extra_data="DINOv2 pretraining (encoder)",
                  source="OpenDriveLab/LaGym @bf65a35 (code); HF BobXie/LaGym-ckpts (gated)"),
}



def problems() -> list[str]:
    out = []
    names = {f.name for f in fields(Arch)}
    for name, a in ARCH.items():
        if a.training_data not in TRAINING_DATA:
            out.append(f"{name}: training_data {a.training_data!r}")
        if a.family not in FAMILIES:
            out.append(f"{name}: family {a.family!r}")
        for f in ("bev", "temporal"):
            if getattr(a, f) not in ("yes", "no"):
                out.append(f"{name}: {f} {getattr(a, f)!r}")
        if a.state not in ("built", "queued"):
            out.append(f"{name}: state {a.state!r}")
        if not a.backbone or not a.source:
            out.append(f"{name}: backbone and source are required")
        for u in a.unverified:
            if u not in names:
                out.append(f"{name}: unverified names unknown field {u!r}")
    return out


def table() -> str:
    """Markdown, grouped by training data (NAVSIM navtrain first); inside a group, built rovers then queued ones."""
    lines = []
    for data in TRAINING_DATA:
        rows = [(n, a) for n, a in ARCH.items() if a.training_data == data]
        if not rows:
            continue
        rows.sort(key=lambda r: (r[1].state != "built", r[1].family))
        lines += [f"### training_data = {data}", "",
                  "| rover | state | arch_family | backbone | bev | uses_temporal_history | extra data (not in the split) "
                  "| unverified | source |", "|---|---|---|---|---|---|---|---|---|"]
        for name, a in rows:
            lines.append(f"| `{name}` | {a.state} | {a.family}: {a.detail} | {a.backbone} | {a.bev} | {a.temporal} | "
                         f"{a.extra_data or '-'} | {', '.join(a.unverified) or '-'} | {a.source} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "table"
    if cmd == "table":
        print(table(), end="")
    elif cmd == "check":
        bad = problems()
        print("\n".join(bad) or f"OK {len(ARCH)} rovers")
        return 1 if bad else 0
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
