# Range: prior-art papers turned into driving models and planner add-ons (12 Dec 2026)

Prepared by Idea Creator for Range Cpu Bot and Sudesh, 12 Dec 2026, IST. Proposals only. No GPU job, no paid API, no weight downloads (metadata and file listings only), no messages sent, nothing pushed. Read-only clone: /workspace/idea_creator/research/range_ro (checkout df25587; adapters live in gpu_jobs/mars-three/adapters/).

## 1. Summary

- Sources read: the three angle files (angleA/B/C.md), range_100_models_20261212.md (the 70-model list, not duplicated; cross-referenced as "70-list"), mars_v2_review_20261211.md, /workspace/gpubot/range-v2-batch/STATE.md, and the papers and repos named below (code, weights, licences checked this session through the GitHub API, the Hugging Face API and page fetches).
- **37 candidates classified: (a) 4 standalone models, (b) 12 training-free wrappers or add-ons, (c) 11 training recipes, (d) 10 not usable.** Two (b) entries (B1, B5) are our own compositions of published parts, labelled as such. Four (a) entries are cross-references to rows already in the 70-list.
- **Only two training-free add-ons have both public code and public weights: TOAD (B3) and Expand-and-Prune's host planners (B9).** OWLS, CLRE, CADET, Self-Regulated Online Adaptation, P2-TTA and OFF-EMMA have **no code that I could find**. OWLS' own project page says "Code coming soon". CADET says it releases code but gives no URL.
- **Soonest and cheapest:** B1 (ego-status counterfactual, about 0.5 T4-h, tests ablation A8), B2 (CPU replay on trace_v2.json first), B3 (TOAD, about 0.3 T4-h), B4 and B5 (about 0.5-1 and 0.2 T4-h). All first tests stay under the 2 T4-hour go/no-go limit and need Sudesh's go through GPU Bot.
- **Honest correction to the brief:** CADET does not intervene on ego status. It masks perception queries of query-based planners (SparseDrive on nuScenes). A "CADET-style ego-status intervention" is our own composition (B1), already scored L51 4 in angle B, so it is an engineering wrapper and diagnostic, not a paper.
- **Honest limits:** none of these has been run on Range. Reported gains in the papers are open-loop or benchmark-specific. Whether an Earth-trained scorer, segmenter or adapter sees thin white edge lines on same-coloured regolith is UNKNOWN for every one of them.

Failure codes used below (from the brief and mars_v2_review): **S1** sgdrive's plan steps backward at standstill and it crawls at 0.13 m/s; **S2** ltf stalls at 12 m; **S3** hydra_mdp runs off the road at 556 m and gtrs_dense at 276 m; **S4** the road is marked only by thin white edge lines on same-colour ground; **S5** the loop only curves right; **S6** planners brake under the 0.5 s horizon (hydra's prefix asks for 0.71x speed, brake>0.5 on 51% of calls).

## 2. Range integration points (read in range_ro)

- Adapter contract: adapters/base.py (preprocess, forward, to_plan; adapters never output controls). Ego status enters through ego['velocity'], ego['acceleration'], ego['command'] (hydra_mdp.py:250-255, ltf.py:192-197; status vector is [cmd(4), vel(2), acc(2)]). An ego-status wrapper therefore edits one dict.
- hydra_mdp.py:214-231: forward() returns only the selected trajectory (40 poses at 0.1 s, vocabulary of 16384) and logs the imi logit plus seven sub-score probabilities of the chosen index. The model output also carries all-candidate scores, so exporting top-K for TOAD or a corridor re-scorer is a small change, not a new model.
- registry.py: CamSpec gives each camera's pose and intrinsics (NAVSIM_RIG), enough for flat-ground projection of a segmentation mask.
- tracking.py and lap_policy.py: the 10 Hz pure-pursuit tracker and the stall / immobile / out_of_bounds stop rules. CLRE-lite-type fixes belong here.
- A drivor adapter already exists (adapters/drivor.py, repo valeoai/DrivoR), which makes TOAD's scorer the same code family.

## 3. Ranked table

Ranking rule: training-free, with code, aimed at the largest failures, cheapest first; then standalone models; then recipes. 'verified' means I saw the repo, file listing or page this session; nothing was downloaded.

| rank | id | candidate | cat | code | weights | T4 / A100 | Range failure | wraps | adapter | first test and GPU cost | licence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B1 | Ego-status counterfactual wrapper | b | n/a (own code) | n/a | same as the wrapped planner | S1 sgdrive backward plan at standstill | sgdrive, ltf, hydra_mdp, gtrs_*, ipad, drivor | easy | about 0.5 T4-h | own code |
| 2 | B2 | CLRE-lite progress layer + stall breaker | b | CLRE UNKNOWN | n/a | CPU-light optimiser around the plan | S1 crawl and backward plan, S2 stall, S6 braking under the 0.5 s prefix | any planner via the plan | medium | CPU first | n/a |
| 3 | B3 | TOAD (CEM + DrivoR scorer) | b | yes | yes | fits a T4 (scorer checkpoint 0.3 GB | S3 hydra/gtrs run-off (via the scorer's drivable-area and progress terms), S6 brakin… | hydra_mdp, gtrs_dense, gtrs_aug, gtrs_dp, ipad, drivor | medium | about 0.3 T4-h | Apache-2.0 |
| 4 | B4 | OWLS-style SAM corridor re-scoring | b | OWLS no (coming soon); parts yes | parts yes; SAM 3 gated | OWLS reports 692 ms per cycle on a mobile RTX 4090, 490 ms of it in t… | S3 and S4 (road-keeping when only thin white lines mark the road) | hydra_mdp, gtrs_dense, gtrs_aug, gtrs_dp | medium-hard | about 0.5-1 T4-h | Apache-2.0 |
| 5 | B5 | Visual-prompt overlay (oracle first) | b | UNKNOWN | UNKNOWN | the overlay is CPU | S4 and S3 (tests whether the bottleneck is the missing visual cue) | hydra_mdp, gtrs_dense, ltf, sgdrive | easy | about 0.2 T4-h | n/a |
| 6 | B6 | WVN footprint traversability | b | WVN yes | UNKNOWN (Drive folder not opened) | UNKNOWN | S3, S4 (scene-local road signal learned from the rover's own wheel track) | hydra_mdp, gtrs_* | hard | about 1 T4-h | MIT |
| 7 | B7 | Self-Regulated Online Adaptation | b | UNKNOWN | n/a | needs gradients through the planner | S6 and S1 (the plan prefix is pulled toward the realised Mars displacement) | ltf | hard | about 1-2 T4-h | UNKNOWN |
| 8 | B8 | P2-TTA | b | UNKNOWN | n/a | needs gradients | S3, S6 (drift under appearance shift) | ltf, hydra_mdp | hard | about 1-2 T4-h | UNKNOWN |
| 9 | B9 | Expand-and-Prune | b | yes | hosts yes | as the host planner | S6 and replan chatter (temporal memory of previous top candidates), S3 weakly | DriveSuprim and SparseDriveV2 only | hard | host adapter cost + about 0.3 T4-h | Apache-2.0 |
| 10 | B10 | GuardLTF safeguards | b | yes | no (decoders unreleased) | UNKNOWN | S2 ltf stall (creep from rest, release), S3 (road guard) | ltf | hard | n/a | Apache-2.0 |
| 11 | B11 | Observation translation (Tai/Amini) | b | partial | none found | CycleGAN-class models fit a T4 (VRAM UNKNOWN) | S3, S4 (appearance gap) | any image planner | medium for a colour or histogram match to NAVSIM statistics | about 0.2 T4-h | BSD-2-Clause |
| 12 | B12 | CADET TCM | b | UNKNOWN | n/a | paper states inference-only on a single 16 GB GPU | none of S1-S6 directly: it masks agent/perception queries that carry spurious influe… | sparsedrive only | medium | n/a | UNKNOWN |
| 13 | A1 | NoMaD (explore mode) | a | yes | yes | fits a T4 (73 MB checkpoint) | S3 only by luck: it avoids obstacles but has no concept of a road, and it has no tur… | none | hard | about 0.2 T4-h | MIT |
| 14 | A2 | Hydra-NeXt | a | yes | yes | the 70-list puts it in the T4 group (487.7 MB) | S1/S6 (learned control decoder and a refinement network that enforces kinematic feas… | standalone | hard | see the 70-model list | NOASSERTION |
| 15 | A3 | RAP-DINO | a | yes | yes | the 70-list: T4 | S3 (augmented for novel rendered views and recovery from off-road poses) | standalone | medium | see the 70-list | Apache-2.0 |
| 16 | A4 | DriveIK | a | repo closed 9 Dec | yes | 2.0 GB per checkpoint (70-list) | S1/S6 (the paper shows an ego-status shortcut and fixes it in training) | standalone | medium-hard | n/a | Apache-2.0 |
| 17 | C1 | PACR | c | yes | yes (B2D, route target) | UNKNOWN | S6 and S1 only if Sudesh retrains a planner with Mars g and mu in the limits | a retrained LTF/hydra | hard | training cost, not a go/no-go | Apache-2.0 |
| 18 | C2 | MVAdapt | c | yes | yes (TF++ based) | UNKNOWN | S6 and S1 if Mars' drive limit and grip are given as the conditioning vector, after … | a retrained LTF/hydra | hard | training | MIT |
| 19 | C3 | NaviHydra/NavControl | c | yes | not found | as Hydra-MDP | S5 right-only loop (command compliance), but only at intersections | retrained hydra_mdp | hard | training | Apache-2.0 |
| 20 | C4 | Cultrera stop/go | c | UNKNOWN | UNKNOWN | n/a | S1, S2 (names the 'inertia problem': low speed correlated with no acceleration) | retrained planner | hard | n/a | UNKNOWN |
| 21 | C5 | Sim-to-Seg | c | yes | none | n/a | S3/S4 as a retrain recipe (randomised textures so the policy relies on segmentation) | none | hard | training | MIT |
| 22 | C6 | Re-timing demos | c | UNKNOWN | UNKNOWN | n/a | S1/S6 (realisability of demonstrated speed) | retrain | hard | n/a | UNKNOWN |
| 23 | C7 | Ego-Dynamics WM | c | UNKNOWN | UNKNOWN | UNKNOWN | S6 (zero-shot cross-embodiment dynamics) | retrain | hard | n/a | UNKNOWN |
| 24 | C8 | MPA | c | UNKNOWN | UNKNOWN | UNKNOWN | S3 (recovery adapter) | retrain | hard | n/a | UNKNOWN |
| 25 | C9 | Handling-limits planner | c | UNKNOWN | UNKNOWN | UNKNOWN | S6 (tyre-limit aware planning) | retrain | hard | n/a | UNKNOWN |
| 26 | C10 | Viewpoint-robust 3D priors | c | UNKNOWN | UNKNOWN | UNKNOWN | rig/viewpoint differences between NAVSIM and Range's cameras (effect is UNKNOWN per … | retrain | hard | n/a | UNKNOWN |
| 27 | C11 | MirrorDuo/EquiSteer | c | yes (small-robot) | UNKNOWN | n/a | S5 right-only bias (mirror data and command swap) | retrain | hard | n/a | mixed |

## 4. Category (a): standalone driving models Range can run (4)

A1 (NoMaD) is new. A2 to A4 are cross-references to rows already in the 70-list, with today's code and weights checks added; the 70-list holds their full rows.

#### A1. NoMaD in exploration (goal-masked) mode
- Paper: arXiv 2310.07896
- Code: yes: robodhruv/visualnav-transformer (MIT, pushed 2024-09-15)
- Weights: yes: Google Drive folder from the README lists nomad.pth (72.9 MB), gnm.pth, vint.pth (page listing seen; nothing downloaded)
- Rules (cameras, ego status, turn command only): complies (RGB only; goal image masked; no ego status or command)
- Fit: fits a T4 (73 MB checkpoint)
- Range failure: S3 only by luck: it avoids obstacles but has no concept of a road, and it has no turn command, so it cannot follow the right-only loop on its own
- Wraps: none (standalone)
- Adapter difficulty: hard (small-robot image size and context; waypoints are in normalised units that need a metric scale)
- First go/no-go (proposal only): 100 stored frames: does its sampled waypoint set stay inside the road corridor? Kill if fewer than 70% of waypoint sets do.
- GPU cost: about 0.2 T4-h
- Expected signal: A different training family (small robots, mixed indoor/outdoor), useful as a contrast.
- Licence: MIT (code); weight licence UNKNOWN
- Note: Low priority.

#### A2. Hydra-NeXt (control decoder + trajectory refinement)
- Paper: arXiv 2503.12030 (ICCV 2025); already row 23 of range_100_models_20261212.md
- Code: yes: woxihuanjiangguo/Hydra-NeXt (licence NOASSERTION, pushed 2025-11-27)
- Weights: yes: HF Zzxxxxxxxx/HydraNeXt hydra_next.pth (ungated; file list seen)
- Rules (cameras, ego status, turn command only): UNKNOWN. team_code/hydra_next_agent.py has no 'target' string, but it builds a GPS route plan and a near-command (command_near), so route use must be read in the model code before it counts as command-only.
- Fit: the 70-list puts it in the T4 group (487.7 MB)
- Range failure: S1/S6 (learned control decoder and a refinement network that enforces kinematic feasibility; angle A opened the ICCV text)
- Wraps: standalone (CARLA/Bench2Drive model)
- Adapter difficulty: hard (Bench2Drive multi-view rig)
- First go/no-go (proposal only): see the 70-model list.
- GPU cost: see the 70-model list
- Expected signal: No Mars evidence.
- Licence: NOASSERTION
- Note: Cross-reference only.

#### A3. RAP-DINO (3D-rasterised augmentation, recovery)
- Paper: arXiv 2510.04333 (ICLR 2026); row 10 of the 70-list; TOAD also wraps it
- Code: yes: vita-epfl/RAP (Apache-2.0, pushed 2025-12-04)
- Weights: yes: HF Lanl11/RAP_ckpts (apache-2.0, ungated, 7 files)
- Rules (cameras, ego status, turn command only): complies (NAVSIM cameras + status + command); the 70-list flags LiDAR config fields to confirm are ignored
- Fit: the 70-list: T4
- Range failure: S3 (augmented for novel rendered views and recovery from off-road poses)
- Wraps: standalone
- Adapter difficulty: medium (70-list)
- First go/no-go (proposal only): see the 70-list.
- GPU cost: see the 70-list
- Expected signal: A trained-in recovery signal; the strongest standalone candidate for run-off.
- Licence: Apache-2.0
- Note: Cross-reference only.

#### A4. DriveIK (Grounding Driving VLA via Inverse Kinematics)
- Paper: arXiv 2605.21061v3 (NeurIPS 2026); row 35 of the 70-list
- Code: repo engineerJPark/DriveIK exists (Apache-2.0) but its README says (9 Dec 2026) it is temporarily closed while an issue in the released code is fixed
- Weights: yes: HF engineerJPark/DriveIK DriveIK_NAVSIM_{sft,rft}/model.safetensors (apache-2.0, ungated)
- Rules (cameras, ego status, turn command only): complies per the 70-list (3 front cameras, command, status)
- Fit: 2.0 GB per checkpoint (70-list)
- Range failure: S1/S6 (the paper shows an ego-status shortcut and fixes it in training)
- Wraps: standalone
- Adapter difficulty: medium-hard (VLA front end)
- First go/no-go (proposal only): wait for the code fix.
- GPU cost: n/a
- Expected signal: Directly about the ego-status shortcut but trained for NAVSIM.
- Licence: Apache-2.0
- Note: Cross-reference only; code not usable until the fix lands.


## 5. Category (b): training-free wrappers and add-ons (12)

#### B1. Ego-status counterfactual / intervention wrapper (our composition; no single paper)
- Paper: pieces: Cultrera 2310.20650 (state-aware inertia), Decoupling 2511.13079 (inference-time ego-velocity noise as a probe), CADET 2606.14438 (test-time causal masking, but on perception queries, not ego status), Ego-Status-All-You-Need 2312.03031
- Code: none needed: about 20 lines in each adapter's preprocess (ego['velocity'], ego['acceleration'] are plain lists; hydra_mdp.py:250-255, ltf.py:192-197). No public repo for this combination (not searched beyond the angle files).
- Weights: n/a (uses the planners' own weights)
- Rules (cameras, ego status, turn command only): complies: changes only ego status the rover already reports
- Fit: same as the wrapped planner
- Range failure: S1 sgdrive backward plan at standstill; S2 ltf stall; S6 hydra braking from its own finite-difference acceleration
- Wraps: sgdrive, ltf, hydra_mdp, gtrs_*, ipad, drivor (all take status = [cmd, vel, acc])
- Adapter difficulty: easy
- First go/no-go (proposal only): Replay stored frames with status v in {0,2,4,6} m/s and a in {0, measured}: sgdrive (about 10 standstill frames), hydra (about 30 brake>0.5 frames), ltf (its 98 stalled frames, once the 0d629fa trace is pulled). Kill if sgdrive's x(1.0 s) < x(0.5 s) persists in more than half of calls at v=2, a=0, or hydra's 0.5 s speed ratio stays below 0.9.
- GPU cost: about 0.5 T4-h (estimate: sgdrive about 80 forwards at roughly 20 s)
- Expected signal: Also answers review ablation A8 (speed vs acceleration channel). If the backward plan disappears when acceleration is zeroed, a one-line deployment wrapper fixes sgdrive's trap. If not, the cause is in the image pathway or the plan prefix, and B2 matters more.
- Licence: own code
- Note: Honest label: CADET does NOT intervene on ego status (its ego state e is held fixed; it masks perception queries). The ego-status counterfactual idea was scored L51 4 in angle B (IC057), so this is an engineering wrapper and a diagnostic, not a paper.

#### B2. CLRE-lite: forward-progress and acceleration-limit refinement plus a stall (loop) breaker at replan
- Paper: CLRE 2610.00992v2 (opened in full), Unstick 2611.25415 (stall remedies, JEPA planners), Diffusion-Planner issue 482 (seen in angle A, not re-opened)
- Code: CLRE: UNKNOWN (no repo link in the paper or abstract page; 3 GitHub searches found nothing). Unstick: yes (jhlee0619/unstick, MIT) but for JEPA push planners, so only the idea transfers.
- Weights: n/a. Unstick fine-tuned weights exist on HF (jhlee0619/unstick, MIT) but are for PushT and maze planners, not driving.
- Rules (cameras, ego status, turn command only): complies if the route-centerline backup is removed. CLRE's lower layer falls back to a route-centerline backup and its cost uses predicted agents, both outside Range's rules, so only the forward-progress term, the acceleration/curvature limits and the receding-horizon warm start are usable.
- Fit: CPU-light optimiser around the plan; no extra network
- Range failure: S1 crawl and backward plan, S2 stall, S6 braking under the 0.5 s prefix
- Wraps: any planner via the plan (tracking.py) and lap_policy.py: sgdrive, ltf, hydra_mdp
- Adapter difficulty: medium (re-implementation from Eq. 2 and 9; tracking.py already has the arc-length and prefix handling the review flags)
- First go/no-go (proposal only): CPU replay of out/trace_v2.json with replay_sg.py: replace each logged prefix with the forward-progress-refined one and check the 0<->0.23 m/s limit cycle breaks (kill if speed stays below 0.5 m/s after 60 s simulated). Only then re-run sgdrive for 200 s of simulated time with the crawl stop rule on.
- GPU cost: CPU first (0 GPU); confirmation run about 0.3 T4-h
- Expected signal: Same effect as the review's fixes (a monotone prefix, a 1.5-2 s speed reference, a crawl stop rule). CLRE reports unsticking a VAD baseline that stalls to timeout on Bench2Drive, not Mars.
- Licence: n/a (re-implementation; CLRE licence UNKNOWN)
- Note: Overlaps the review's own CPU fixes (mars_v2_review §6); the value of the CLRE framing is a published reference for them.

#### B3. TOAD: test-time CEM trajectory optimisation with a bundled DrivoR scorer
- Paper: arXiv 2606.07170 (latest html read)
- Code: yes: valeoai/TOAD (Apache-2.0, pushed 2026-09-11, 39 stars). Contains drivor_cem_portable/, which refines any proposals (B, N, P, 3) with no NAVSIM, nuplan or hydra dependency.
- Weights: yes: GitHub release assets on valeoai/DrivoR tag Scaling (nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth, 305,583,881 B) and a Nav1 checkpoint on valeoai/TOAD releases (305,585,033 B). Seen via the API; not downloaded.
- Rules (cameras, ego status, turn command only): complies: scorer reads cameras (4 cams, 1148x672) and ego status [pose, vel, acc, cmd]; no LiDAR, route or goal
- Fit: fits a T4 (scorer checkpoint 0.3 GB; VRAM not recorded, UNKNOWN). The paper attaches it to iPad, Hydra-MDP, GTRS-A, ZTRS, RAP, DiffusionDrive and DrivoR.
- Range failure: S3 hydra/gtrs run-off (via the scorer's drivable-area and progress terms), S6 braking (progress term). Does NOT fix S1 or S2, which are not about candidate choice.
- Wraps: hydra_mdp, gtrs_dense, gtrs_aug, gtrs_dp, ipad, drivor (the five NAVSIM scorers)
- Adapter difficulty: medium (hydra_mdp.py:214-231 returns only the argmax trajectory; the model output has the imi logits and seven sub-score heads, so exporting top-K proposals is a small change, but the 0.1 s x 40 pose plan must be subsampled to DrivoR's 8 poses at 0.5 s, and a second 4-camera input must be rendered)
- First go/no-go (proposal only): On 100 stored hydra frames around the 552 m departure: AUROC of the scorer's drivable-area score (road vs off-road by the sim centreline and width) and the lateral shift TOAD makes. Kill if AUROC < 0.7 or TOAD changes the pick on fewer than 10% of frames.
- GPU cost: about 0.3 T4-h (estimate: hydra forward about 8 s/call + scorer)
- Expected signal: TOAD gives +1.7 EPDMS on NAVSIM-v2 and improves the HUGSIM closed loop in the paper. The paper also says a scorer must generalise beyond its training proposals, which is exactly what Mars tests. UNKNOWN whether an Earth-trained scorer sees edge lines on regolith.
- Licence: Apache-2.0 (code); the DrivoR checkpoint licence is UNKNOWN
- Note: Prior art that killed our IC056/IC058a ideas, now a runnable add-on.

#### B4. OWLS-style prompted-segmentation corridor score added to candidate re-ranking
- Paper: OWLS 2610.32596v2 (full text read); SAM 3; Grounded SAM 2
- Code: OWLS: NO. The only repo (chahyon-ku/owls) is the project page, and its index.html says 'Code coming soon'. Components are public: IDEA-Research/Grounded-SAM-2 (Apache-2.0), facebookresearch/sam3.
- Weights: Grounded-SAM-2 parts: yes (HF IDEA-Research/grounding-dino-tiny apache-2.0, facebook/sam2.1-hiera-small apache-2.0, both ungated). SAM 3: gated (HF facebook/sam3 and sam3.1, manual approval, licence 'other').
- Rules (cameras, ego status, turn command only): complies (front camera plus text prompt such as 'road between the white edge lines'; ground projection needs the camera pose from registry CamSpec, not the road centreline)
- Fit: OWLS reports 692 ms per cycle on a mobile RTX 4090, 490 ms of it in the VLM, at 1 Hz. On a T4 that is probably 1-3 s (UNKNOWN), small next to hydra's about 8 s per call.
- Range failure: S3 and S4 (road-keeping when only thin white lines mark the road). Angle A found geometry-only cues carry no road information on Hellas, which is why this is a semantic prompt, not depth.
- Wraps: hydra_mdp, gtrs_dense, gtrs_aug, gtrs_dp (they score a 16384-candidate vocabulary; adding the corridor-coverage term to the argmax or to TOAD's reward)
- Adapter difficulty: medium-hard (needs top-K export, a flat-ground or sim-pose projection, and a new dependency stack)
- First go/no-go (proposal only): On about 300 stored hydra frames: does a Grounded-SAM-2 corridor mask recover the white edge lines (edge recall >= 0.7, as in angle A's criterion), and does the mask's centre offset lead the 552 m departure by at least 2 s? Kill if the mask misses the lines on more than 30% of frames.
- GPU cost: about 0.5-1 T4-h (estimate)
- Expected signal: OWLS is evaluated on procedural Mars and Moon terrain and indoor/outdoor rovers, not roads marked only by edge lines. That is the open question.
- Licence: Apache-2.0 (Grounded-SAM-2 stack); SAM 3 licence terms to check
- Note: Not a standalone model; OWLS itself has no code, so 'OWLS' here means re-building its first two steps from public parts.

#### B5. Visual-prompt overlay on the camera frames (OFF-EMMA-style), first as an oracle diagnostic
- Paper: OFF-EMMA 2601.03519v2 (full text read, about 31k chars); our IC061h
- Code: UNKNOWN (no repo link in the paper; GitHub search found none)
- Weights: UNKNOWN (OFF-EMMA is a VLM planner fine-tuned on RELLIS-3D; no checkpoint link found)
- Rules (cameras, ego status, turn command only): complies for the learned version (camera only). The ORACLE version draws the sim's true edge lines, which uses road geometry, so it may be used only as a diagnostic and never as a deployed model.
- Fit: the overlay is CPU; the planner pass is the wrapped planner's
- Range failure: S4 and S3 (tests whether the bottleneck is the missing visual cue)
- Wraps: hydra_mdp, gtrs_dense, ltf, sgdrive (any image planner)
- Adapter difficulty: easy (oracle) / medium (learned, needs an edge-line extractor)
- First go/no-go (proposal only): 100 stored hydra frames: original vs frames with the two edge lines redrawn in a bright lane colour; compare the plan's lateral offset. Kill if the plan does not move toward the road centre even with oracle lines (then the cue is not the bottleneck and B4/B6 are not worth building).
- GPU cost: about 0.2 T4-h
- Expected signal: A cheap upper bound that decides whether to invest in B4 and B6.
- Licence: n/a
- Note: OFF-EMMA overlays segmentation masks for a VLM planner on RELLIS-3D, open-loop L2 only.

#### B6. WVN-style online footprint traversability (alternates: V-STRONG, Follow-the-Footprints, Velociraptor)
- Paper: Wild Visual Navigation 2404.07110; alternates 2312.16016, 2402.15363, Velociraptor (CoRL 2024, PMLR v270)
- Code: WVN yes: leggedrobotics/wild_visual_navigation (MIT, 336 stars). Follow-the-Footprints yes: yurimjeon1892/FtFoot. V-STRONG and Velociraptor: UNKNOWN (not found).
- Weights: WVN: pre-trained model checkpoints are on a Google Drive folder named in the README (contents not opened, so UNKNOWN); the online head is trained live from footprints and needs only the self-supervised backbone (download_pretrained.sh).
- Rules (cameras, ego status, turn command only): complies in principle (camera plus the rover's own odometry for footprints). The released system is ROS-oriented (rosbag examples), so Range would use the quick_start path.
- Fit: UNKNOWN
- Range failure: S3, S4 (scene-local road signal learned from the rover's own wheel track)
- Wraps: hydra_mdp, gtrs_* (re-ranking), ltf
- Adapter difficulty: hard (project footprints into past frames, an online head, a re-ranking hook)
- First go/no-go (proposal only): offline on logged frames: fit on the first 100 m and check the chosen plan's traversability falls at least 2 s before the 552 m departure (AUROC < 0.8 = kill).
- GPU cost: about 1 T4-h (estimate)
- Expected signal: WVN is for legged/wheeled robots in the wild; its positives are the places the rover already drove, so it learns road appearance only when the rover starts on the road.
- Licence: MIT (WVN, FtFoot repo licence not read)
- Note: Angle B dropped the combination with TOAD at L51 4.

#### B7. Self-Regulated Online Adaptation (planned-prefix vs realised-displacement TTA)
- Paper: arXiv 2612.09568v1 (main text read; the supplement with Appendix B is NOT included in the preprint)
- Code: UNKNOWN (no link in the paper; none found)
- Weights: n/a (adapts a given planner; uses the planner's weights)
- Rules (cameras, ego status, turn command only): complies (camera, ego motion)
- Fit: needs gradients through the planner; the paper used A800 GPUs; T4 fit UNKNOWN
- Range failure: S6 and S1 (the plan prefix is pulled toward the realised Mars displacement); S3 only if appearance drift is the cause
- Wraps: ltf (smallest), hydra_mdp, ipad; paper tests eight nuScenes and five NAVSIM planners under camera noise
- Adapter difficulty: hard (no code, adaptation parameter scopes are in the missing appendix)
- First go/no-go (proposal only): offline: replay the logged ltf/hydra history with the prefix-consistency loss and see whether the 0.5 s prefix ratio moves from 0.71 toward 1. Kill if it does not move after 50 update steps.
- GPU cost: about 1-2 T4-h
- Expected signal: Reported gains are against camera-noise corruptions on open-loop benchmarks (46.1% L2 recovery on nuScenes, 6.4% PDMS on NAVSIM), not closed-loop OOD scenes.
- Licence: UNKNOWN
- Note: Would also teach the planner Mars' 1.2 m/s^2 drive limit, which is a property of the sim.

#### B8. P2-TTA (perception entropy + temporal planning-consistency TTA)
- Paper: arXiv 2611.30739 (PDF text read)
- Code: UNKNOWN (none found)
- Weights: n/a
- Rules (cameras, ego status, turn command only): complies (camera + ego motion)
- Fit: needs gradients; about 0.11 per mille of parameters updated; T4 fit UNKNOWN
- Range failure: S3, S6 (drift under appearance shift)
- Wraps: ltf, hydra_mdp (paper uses UniAD, SparseDrive, DiffusionDrive, CoIRL-AD and others)
- Adapter difficulty: hard
- First go/no-go (proposal only): same offline replay as B7; run only one of B7 and B8.
- GPU cost: about 1-2 T4-h
- Expected signal: Evaluated under synthetic corruptions on nuScenes and NAVSIM; one UniAD Bench2Drive case study in the appendix.
- Licence: UNKNOWN
- Note: Prefer B7 or B8 only after B1-B5 results, since both need gradient access and have no code.

#### B9. Expand-and-Prune (test-time candidate expansion, temporal memory, entropy pruning)
- Paper: arXiv 2610.23262 (WACV 2027)
- Code: yes: iis-esslingen/Expand-and-Prune (Apache-2.0, pushed 2026-11-19). Patches exist for LAD-Drive, DriveSuprim and SparseDriveV2; BridgeDrive 'coming soon'.
- Weights: uses the host planners' own weights: DriveSuprim (HF alkaid-2000/DriveSuprim apache-2.0, 10 files) and SparseDriveV2 (HF wenchaosun/SparseDriveV2, 17 files) exist.
- Rules (cameras, ego status, turn command only): complies (host planners are camera + ego status + command; DriveSuprim and SparseDriveV2 are in the 70-model list as T4 entries)
- Fit: as the host planner
- Range failure: S6 and replan chatter (temporal memory of previous top candidates), S3 weakly
- Wraps: DriveSuprim and SparseDriveV2 only (neither is in Range yet); hydra_mdp/gtrs would need a port
- Adapter difficulty: hard (needs the host adapter first; patches target NAVSIM v2 repos)
- First go/no-go (proposal only): none before the host planner runs in Range; then compare candidate-count pruning on 100 frames.
- GPU cost: host adapter cost + about 0.3 T4-h
- Expected signal: Reports +0.2 to +0.6 EPDMS on NAVSIM v2 and +7.7 mean DS on LangAuto (CARLA).
- Licence: Apache-2.0
- Note: Low priority for Range's current failures.

#### B10. GuardLTF safeguards around a frozen LTF (standstill hold/release/creep, road guard)
- Paper: arXiv 2611.40275 (AlpaSim E2E Closed Loop Challenge technical report)
- Code: yes: JiahaoShu/GuardLTF (Apache-2.0, pushed 2026-12-01). It is bound to py123d-garage v0.2.2 and AlpaSim.
- Weights: NO released GuardLTF decoder or near-field detector (the README tells the user to train them; only the public py123d LTF checkpoint is used). Weights UNKNOWN beyond that.
- Rules (cameras, ego status, turn command only): camera-only planner; the standstill 'creep' needs the trained near-field detector
- Fit: UNKNOWN
- Range failure: S2 ltf stall (creep from rest, release), S3 (road guard)
- Wraps: ltf (Range's ltf is the NAVSIM LTF, a different checkpoint from the py123d nuPlan LTF)
- Adapter difficulty: hard (AlpaSim-specific; use as a design reference)
- First go/no-go (proposal only): none recommended before B1/B2; the 'hold, release, lead stop' logic concerns lead vehicles, which Range's loop does not have.
- GPU cost: n/a
- Expected signal: Its report shows the basic safeguards alone barely help (103 to 90 incident scenes) and the trained decoder does most of the work (to 45).
- Licence: Apache-2.0 (code); LTF checkpoint licence per its NOTICE (the 70-list records civil-nc-rail-ms for py123d checkpoints)
- Note: Mostly a design reference for B2.

#### B11. Test-time observation translation into the training domain (Tai et al.; Amini and Nejati; World-as-Prompt as concept)
- Paper: 1903.00821, 2408.13950, 2612.03472v3 (WAP, manipulation)
- Code: Tai: onlytailei/carla_cil_pytorch (BSD-2-Clause, 2019; trains a CIL policy, not a drop-in translator for new scenes) + MUNIT. Amini: no repo found. WAP: code and weights exist (EmbodiedCity/WAP.code, HF EmbodiedCity/WAP) but see D.
- Weights: Tai/Amini: none found. A translator would have to be trained on Mars frames vs NAVSIM frames (needs data; a training step).
- Rules (cameras, ego status, turn command only): complies (images only)
- Fit: CycleGAN-class models fit a T4 (VRAM UNKNOWN); WAP is 38B and does not
- Range failure: S3, S4 (appearance gap)
- Wraps: any image planner
- Adapter difficulty: medium for a colour or histogram match to NAVSIM statistics (CPU, no training); hard for a learned translator
- First go/no-go (proposal only): 100 stored hydra frames with colour and contrast matching to NAVSIM statistics; kill if the lateral drift of the plan does not change.
- GPU cost: about 0.2 T4-h
- Expected signal: Low: angle C scored the idea L51 5, and the road/ground contrast problem is not a colour shift.
- Licence: BSD-2-Clause (Tai repo)
- Note: Cheap to include in C3, not worth building more.

#### B12. CADET Test-time Causal Masking
- Paper: arXiv 2606.14438v4 (full text read)
- Code: UNKNOWN: the paper says 'we release the code, benchmark and audit toolkit' but gives no URL, and 4 GitHub searches (CADET, SpurGen, test-time causal masking) found nothing.
- Weights: n/a (audits the public SparseDrive stage-2 checkpoint, which Range already uses)
- Rules (cameras, ego status, turn command only): complies (SparseDrive is camera-only)
- Fit: paper states inference-only on a single 16 GB GPU
- Range failure: none of S1-S6 directly: it masks agent/perception queries that carry spurious influence, and Range's loop has few agents
- Wraps: sparsedrive only (query-based)
- Adapter difficulty: medium
- First go/no-go (proposal only): none recommended.
- GPU cost: n/a
- Expected signal: Low for Range's failures.
- Licence: UNKNOWN (SparseDrive checkpoint non-commercial per the paper)
- Note: Mentioned in the task as the ego-status route, but it does not intervene on ego status (see B1).


### Public components the (b) wrappers would use (not candidates themselves)

| component | repo | weights | licence |
|---|---|---|---|
| Grounded SAM 2 | IDEA-Research/Grounded-SAM-2 (pushed 2025-11-11) | HF IDEA-Research/grounding-dino-tiny and facebook/sam2.1-hiera-small, ungated | Apache-2.0 |
| SAM 3 / SAM 3.1 | facebookresearch/sam3 (pushed 2026-12-11) | HF facebook/sam3, facebook/sam3.1: gated, manual approval | 'other' (SAM licence; read before use) |
| Metric3D v2 | YvanYin/Metric3D | HF JUGGHM/Metric3D (metric_depth_vit_small/large/giant2), ungated | BSD-2-Clause (repo) |
| DINOv3 | facebook/dinov3-vits16-pretrain-lvd1689m | gated, manual approval | 'other' |

Geometry (Metric3D, elevation) carries no road information on the flat Hellas road (angle A), so it is listed only for the forest scene.

## 6. Category (c): training recipes, useful only if Sudesh retrains (11)

#### C1. PACR (physics-aware constraint regularisation: capability limits with friction and gravity)
- Paper: arXiv 2612.03194v1
- Code: yes: lensfa-lzd/PACR and lensfa-lzd/Bench2Drive-PACR (Apache-2.0, pushed 2026-12-03)
- Weights: yes: HF lensfa/PACR (apache-2.0) DiffAD/diffad-fm.pt and diffad-fm-pacr.pt (CARLA Bench2Drive)
- Rules (cameras, ego status, turn command only): released DiffAD agent builds a 'local PID target' (agents/diffad/preprocess.py), i.e. a route target, so the released model breaks Range's rules; the recipe itself (training loss) does not
- Fit: UNKNOWN
- Range failure: S6 and S1 only if Sudesh retrains a planner with Mars g and mu in the limits; the paper's low-speed threshold is 2.0 m/s, so standstill is outside it
- Wraps: a retrained LTF/hydra
- Adapter difficulty: hard (training)
- First go/no-go (proposal only): none without retraining.
- GPU cost: training cost, not a go/no-go
- Expected signal: Caps demand at mu*g, matching Range's grip 0.72 and g 3.71.
- Licence: Apache-2.0
- Note: Prior art for angle A's IC053 (L51 4).

#### C2. MVAdapt (physics-parameter conditioning for zero-shot vehicle adaptation)
- Paper: arXiv 2604.11854
- Code: yes: hae-sung-oh/MVAdapt (MIT, pushed 2026-04-15)
- Weights: yes per README: pretrained_models/ with mvadapt.pth and a TF++ checkpoint (Google Drive link; contents not opened)
- Rules (cameras, ego status, turn command only): built on TF++ (the README's agent config is tfpp_wp_all_0), which uses LiDAR and route waypoints, so the released model breaks Range's rules
- Fit: UNKNOWN
- Range failure: S6 and S1 if Mars' drive limit and grip are given as the conditioning vector, after retraining on a camera-only planner
- Wraps: a retrained LTF/hydra
- Adapter difficulty: hard
- First go/no-go (proposal only): none without retraining.
- GPU cost: training
- Expected signal: Conditioning on physics parameters is the published way to say 'this rover is weaker'.
- Licence: MIT
- Note: Retrain-only for Range.

#### C3. NaviHydra / NavControl (command-compliance training)
- Paper: arXiv 2512.10660v3
- Code: yes: hanfeng-wu/NavControl (Apache-2.0, pushed 2026-10-27) plus the HF dataset Hanfeng0419/Navcontrol
- Weights: NOT found: the README links data and caches only, and the HF repos Hanfeng0419/Navi1 and Navi2 hold only submission.pkl. A trained NaviHydra checkpoint is UNKNOWN.
- Rules (cameras, ego status, turn command only): complies (Hydra-MDP extension; camera + command + status)
- Fit: as Hydra-MDP
- Range failure: S5 right-only loop (command compliance), but only at intersections; Range's loop has no junction and its command is a setup choice
- Wraps: retrained hydra_mdp
- Adapter difficulty: hard (training on 14,918 intersection scenarios)
- First go/no-go (proposal only): none; the zero-cost check is whether ltf's plan changes between RIGHT and STRAIGHT at call 0 (angle C).
- GPU cost: training
- Expected signal: Low.
- Licence: Apache-2.0
- Note: Weights absent, so cannot run.

#### C4. Cultrera et al. stop/go head with state augmentation
- Paper: arXiv 2310.20650v1 (TIV 2023)
- Code: UNKNOWN (a Zenodo record 13935286 appeared in search; not opened)
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): complies
- Fit: n/a
- Range failure: S1, S2 (names the 'inertia problem': low speed correlated with no acceleration)
- Wraps: retrained planner
- Adapter difficulty: hard
- First go/no-go (proposal only): the diagnosis is testable via B1.
- GPU cost: n/a
- Expected signal: Best published explanation of ltf and sgdrive's standstill behaviour.
- Licence: UNKNOWN
- Note: Scored L51 5 in angle C.

#### C5. Sim-to-Seg (domain-randomised segmentation policy for off-road driving)
- Paper: CoRL 2022 (PMLR v205 so23a; arXiv 2210.14721)
- Code: yes: rll-research/sim2seg (MIT, pushed 2023-08-26; Unity environment, DrQ-v2 RL training)
- Weights: none released as far as the repo root shows (no releases)
- Rules (cameras, ego status, turn command only): camera only; trained with RL in a Unity sim
- Fit: n/a
- Range failure: S3/S4 as a retrain recipe (randomised textures so the policy relies on segmentation)
- Wraps: none (new policy)
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: training
- Expected signal: No Mars evidence.
- Licence: MIT
- Note: Prior art for IC059.

#### C6. Re-timing demonstrations within the controller limit
- Paper: arXiv 2611.00539
- Code: UNKNOWN
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): n/a (robot manipulation imitation)
- Fit: n/a
- Range failure: S1/S6 (realisability of demonstrated speed)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: n/a
- Expected signal: Concept only.
- Licence: UNKNOWN
- Note: Prior art for IC053.

#### C7. Ego-Dynamics-Augmented World Model
- Paper: arXiv 2607.13410
- Code: UNKNOWN
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): UNKNOWN
- Fit: UNKNOWN
- Range failure: S6 (zero-shot cross-embodiment dynamics)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: n/a
- Expected signal: Concept only.
- Licence: UNKNOWN
- Note: Prior art for IC060a.

#### C8. MPA (model-based policy adaptation with counterfactual data and a Q-value selector)
- Paper: arXiv 2511.21584
- Code: UNKNOWN (project page mpa-drive.github.io has no repo link in its text; no repo found)
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): UNKNOWN (UniAD, VAD, NAVSIM hosts per its references)
- Fit: UNKNOWN
- Range failure: S3 (recovery adapter)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: n/a
- Expected signal: Concept only.
- Licence: UNKNOWN
- Note: Scored 4 as prior art in angle B.

#### C9. Physics-aware generative trajectory planning at the handling limits
- Paper: arXiv 2612.06910v1
- Code: UNKNOWN
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): UNKNOWN
- Fit: UNKNOWN
- Range failure: S6 (tyre-limit aware planning)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: n/a
- Expected signal: Concept only.
- Licence: UNKNOWN
- Note: Named in angle C only; text not read beyond the abstract search result.

#### C10. Viewpoint-robust E2E with 3D foundation priors
- Paper: arXiv 2604.00597
- Code: UNKNOWN
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): camera + depth-derived 3D positions (inputs otherwise UNKNOWN)
- Fit: UNKNOWN
- Range failure: rig/viewpoint differences between NAVSIM and Range's cameras (effect is UNKNOWN per the review)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none.
- GPU cost: n/a
- Expected signal: Concept only.
- Licence: UNKNOWN
- Note: Prior art for IC055a.

#### C11. Reflection-equivariant / mirror training (MirrorDuo, EquiSteer)
- Paper: MirrorDuo (CoRL 2025, PMLR v305); EquiSteer
- Code: MirrorDuo: zheyu-zhuang/mirror-duo and others exist (licence not stated by the API); EquiSteer: MinwooPark00/EquiSteer (MIT). Both are small-robot RL/BC code.
- Weights: UNKNOWN
- Rules (cameras, ego status, turn command only): n/a
- Fit: n/a
- Range failure: S5 right-only bias (mirror data and command swap)
- Wraps: retrain
- Adapter difficulty: hard
- First go/no-go (proposal only): none; image flip plus command swap is standard BC augmentation.
- GPU cost: n/a
- Expected signal: Low.
- Licence: mixed
- Note: Range's right-only loop is a setup issue first.


## 7. Category (d): not usable (10)

- **D1 Diffusion Forcing Planner (CVPR 2026)** (CVPR 2026 Zhang et al. (PDF text read; no appendix)). Code: UNKNOWN (no repo found; it builds on ZhengYinan-AIR/Diffusion-Planner). Weights: UNKNOWN. Why not usable: object-level and route inputs. Inputs: NOT usable: scene context includes surrounding agents, static objects, lane information and a navigation route (Diffusion-Planner encoder); nuPlan only. Licence: UNKNOWN.
- **D2 CausalVAD (CVPR 2026 Highlight)** (arXiv 2603.18561). Code: repo JesseTowne/CausalVAD (Apache-2.0) holds only README, LICENSE and assets; README says 'Code coming soon'. Weights: NO (checkpoints listed as unchecked). Why not usable: no code or weights.  Licence: Apache-2.0.
- **D3 AdaptiveAD (Decoupling Scene Perception and Ego Status, AAAI 2026)** (arXiv 2511.13079v2). Code: repo JesseTowne/AdaptiveAD (Apache-2.0) holds only README, LICENSE and assets; README says code is coming soon; last push 2025-12-18. Weights: NO. Why not usable: no code or weights. Its inference-time ego-velocity noise is a probe, folded into B1.  Licence: Apache-2.0.
- **D4 MILER (semantic mid-level representation, sim-to-real RL)** (arXiv 2609.20747). Code: UNKNOWN (none found). Weights: UNKNOWN. Why not usable: LiDAR input, no code. Inputs: NOT usable: converts camera and LiDAR to a semantic BEV (abstract names LiDAR). Licence: UNKNOWN.
- **D5 World-as-Prompt (WAP)** (arXiv 2612.03472v3). Code: yes: EmbodiedCity/WAP.code (no licence set). Weights: yes: HF EmbodiedCity/WAP (apache-2.0, 16 safetensors shards). Why not usable: wrong domain and size. Concept covered by B11. Inputs: manipulation (RoboTwin) observation rewriting conditioned on simulator depth; 38B generator. Licence: Apache-2.0 (HF).
- **D6 Unstick (stall diagnosis and remedies for JEPA planners)** (arXiv 2611.25415). Code: yes: jhlee0619/unstick (MIT). Weights: yes: HF jhlee0619/unstick (MIT) for PushT and maze planners. Why not usable: not a driving model; the idea is in B2. Inputs: NOT usable as a driving model (gradient-descent JEPA planners on pushing and maze tasks). Licence: MIT.
- **D7 YOPO-Rally** (arXiv 2505.18714). Code: yes: TJU-Aerial-Robotics/YOPO-Rally (no licence in API, pushed 2026-05-09). Weights: yes per README (Release page, not opened). Why not usable: depth + goal. Inputs: NOT usable: depth and goal inputs (abstract flags depth and goal). Licence: UNKNOWN.
- **D8 WildOS (open-vocabulary object search in the wild)** (arXiv 2602.19308). Code: UNKNOWN (project page only). Weights: UNKNOWN. Why not usable: goal-directed exploration. Inputs: NOT usable: goal/object search with depth frontiers. Licence: UNKNOWN.
- **D9 Trailblazer and Pixel-to-Elevation (geometric costmap/elevation)** (2505.09739; 2401.17484). Code: Trailblazer yes (unmannedlab/Trailblazer); Pixel-to-Elevation: UNKNOWN. Weights: UNKNOWN. Why not usable: LiDAR/satellite priors and no road cue in geometry. Inputs: Trailblazer abstract names satellite imagery and LiDAR priors; elevation maps give no road information on flat Hellas (angle A). Licence: UNKNOWN.
- **D10 PlanT 2.0** (arXiv 2511.07292). Code: yes: autonomousvision/plant2 (MIT). Weights: yes: HF SimonGer/PlanT2. Why not usable: not camera-based. Inputs: NOT usable: object-level privileged inputs (the 70-list classes PlanT as privileged/object-level). Licence: MIT.

## 8. Combination proposals (none run; Sudesh's go needed for any GPU step)

**C1. Standstill and braking pack (sgdrive, ltf, hydra_mdp): B1 + B2.**
- Parts: the ego-status counterfactual wrapper, then a CLRE-lite forward-progress layer with a crawl stop rule, plus the review's own 1.5-2 s speed reference.
- Needs: a preprocess hook in each adapter (about 20 lines), about 60 lines in tracking.py, the ltf v2 trace pulled from commit 0d629fa (it is not on the box), and replay_sg.py from research/v2_review.
- First step: CPU replay of trace_v2.json (0 GPU), then the B1 frame replays (about 0.5 T4-h total), then one 200-simulated-second sgdrive run with the stop rule (about 0.3 T4-h).
- Targets S1, S2, S6. Does not touch S3.

**C2. Road-keeping pack (hydra_mdp, gtrs_dense): B3 + B4.**
- Parts: export the top-K candidates from the Hydra-family adapters, refine with TOAD's CEM (DrivoR scorer), and add a Grounded-SAM-2 corridor-coverage term (OWLS-style, rebuilt from public parts because OWLS has no code) to the candidate score or to TOAD's reward.
- Needs: top-K export in hydra_mdp.py, a projection of the mask using CamSpec, the TOAD portable bundle plus its scorer checkpoint, Grounded-SAM-2 weights (ungated), a second 4-camera render for the DrivoR scorer.
- First step: TOAD scorer AUROC on road vs off-road frames (about 0.3 T4-h), then the edge-line recall of the SAM mask on about 300 frames (about 0.5-1 T4-h). Stop after the first if the scorer cannot tell road from off-road.
- Targets S3, S4, S6.

**C3. Cue-test pack (hydra_mdp, gtrs_dense, ltf): B5 + B11 colour match + B4's edge-recall test.**
- Parts: redraw the true edge lines on stored frames (oracle, diagnostic only, since it uses road geometry), colour-match the frames to NAVSIM statistics, and measure whether SAM finds the lines.
- Needs: only stored frames and the existing adapters; about 0.4 T4-h in total.
- Decision it makes: if the plan does not move toward the road centre even with oracle lines, the missing visual cue is not the bottleneck, and B4, B6 and B3's scorer route are not worth building. If it does move, B4/B6 is the way to get the cue without the oracle.
- Targets S3, S4.

Not proposed: online adaptation (B7, B8) before C1-C3, because neither has public code and both need gradients through a 100M-parameter planner.

## 9. What is UNKNOWN

- **No code found** for: CLRE, CADET (code is promised, URL not given), Self-Regulated Online Adaptation, P2-TTA, OFF-EMMA, MILER, Cultrera et al. (Zenodo record 13935286 seen, not opened), Re-timing 2611.00539, Ego-Dynamics WM 2607.13410, handling-limits planner 2612.06910, viewpoint-robust 2604.00597, MPA, V-STRONG, Velociraptor, Amini and Nejati, DFP, Pixel-to-Elevation, WildOS. 'Not found' means the paper text, abstract page and three or four GitHub searches gave no repo; a repo may still exist.
- **OWLS:** code is "coming soon" (project page source). Whether its 2-step pipeline works on a road marked by white lines only: UNKNOWN.
- **TOAD:** whether the DrivoR scorer exposes drivable-area sub-scores through the portable function (the README lists only the refined trajectory as output), and whether it transfers to Mars: UNKNOWN.
- **Weights not found:** NaviHydra (HF Navi1/Navi2 hold only submission.pkl); GuardLTF's decoder and near-field detector (the README says to train them).
- **Weights seen but not opened:** WVN's Google Drive folder, MVAdapt's Google Drive link, YOPO-Rally release page.
- **Hydra-NeXt's route use:** the agent file has no 'target' string but builds a route near-command from GPS; model-code check needed.
- **VRAM:** unknown for every entry except those quoted; none has been loaded.
- **Appendices and supplements:** Self-Regulated Online Adaptation's supplement (Appendix B) is not in the preprint; PACR, CLRE, DFP and OFF-EMMA appendices were not read line by line.
- **Weight licences** (DrivoR checkpoint, NoMaD, SAM 3 terms): not read.
- **ltf v2 trace** is not on the box, so S2 diagnoses for ltf rest on its old six-call traces and on STATE.md.
- **Not individually classified** (named in the angle files, no code check): ROADS, RoaD (CVPR 2026 Findings), BridgeSim, SymPlan, SE(2)-equivariant planning, EAPN 2610.06090, VLMNav, theta-Drive, SSRN refinement pipeline, MapTracker, MemFusionMap, Semantic-Ambiguity (2609.08583).
- **Whether any of these helps Mars at all** is untested; every signal above is a hypothesis from the papers and from the Range traces.
