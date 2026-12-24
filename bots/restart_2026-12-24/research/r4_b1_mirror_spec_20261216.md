# B1 spec: mirror-tied planner (16 Dec 2026, IST)

Status: design only. Nothing was trained or run on a GPU. No agent or user was messaged. No ideas.csv / ledger / tracker writes.
Range repo: sudeshgm/range, branch generic-adapters, read-only clone range_ro fast-forwarded to 80e9e69 (no local changes).
Files made for this spec (all under range_iter/):
- r4_b1/mt_head.py: reference head + property tests. RAN on CPU with random weights (torch 2.15.0+cpu from /workspace/range-venv): oddness error 0.0, symmetric-scene STRAIGHT output exactly 0, recovery-target checks pass.
- r4_scratch/b1_baseline.py: hydra restoring baseline computed from out/probe_grid/full.csv (read only).
- r4_scratch/flipgrep/: shallow clones used for the "does any released planner mirror-augment" grep.

Rulings applied (Sudesh, 16 Dec 00:31 IST, via card): a mirror-symmetric architecture counts as in the model; MIRROR_AVG as an inference wrapper stays out. Constant straight-ahead goal and navigation text are both fine; route, target and centreline-derived points stay banned. B1 uses neither a goal nor a route, only the turn command.

---

## 0. Read this first: what B1 can and cannot fix

Lap data (all NAVSIM-trained, RIGHT command on every call): hydra 558 m, sgdrive 346, clapad 334, ltfv7 298, veteranad 174, simscale_ltf 126, drivesuprim 52, ztrs 28.

- B1 removes the part of a planner's lateral behaviour that does not come from the image: a side prior in the trunk-to-plan mapping. That is the "STRAIGHT also curves right" failure (F1).
- B1 does NOT by itself fix an over-turn that is a function of the RIGHT command. ztrs and drivesuprim died at 28 m and 52 m with RIGHT on every call. A symmetric model treats RIGHT exactly as the mirror of LEFT, so if the data say "RIGHT = turn hard", B1 turns hard right. The over-turn (plan curvature 2–8.5x the road's, from my Round 2 diagnosis) is therefore a second hypothesis that B1 tests but does not address. Section 8 has a check that separates the two.
- B1 does not create a lateral-restoring response. It only stops a one-sided bias from posing as one (section 3). Restoring must come from the data, so the recipe has a restoring-label stage (section 5, S1). That stage is public-data augmentation, and the prior art for it (RAP) is already released. It is not a new idea either.
- My expectation, not a measurement: B1 is cheap (about 2 T4-hours) and informative, but its expected lap gain is lower than running RAP-DINO or Argus+ from the A-list. Run those in parallel if compute allows.

---

## 1. Architecture (symmetric by construction)

Notation. S = the stitched camera image fed to LTF-style planners, [l0 | f0 | r0] at 272 + 480 + 272 = 1024 px wide, 256 high (registry ltfv7 cams: l0 and r0 cropped 416 columns on both sides, f0 uncropped). u = status [cmd(4), vx, vy, ax, ay], cmd = [left, straight, right, unknown].

Mirror operators (exact, all in Range already as pure data helpers: mirror_avg.py mirror_frame / mirror_ego / mirror_plan; B1 imports those three only, never average_plans):
- F on the image: horizontal flip of the WHOLE stitch. Because the crops are symmetric, this equals "flip each camera and swap l0 and r0" (mirror_avg.py docstring, same geometry argument).
- M on status: cmd (L, S, R, U) -> (R, S, L, U); vy -> -vy; ay -> -ay; vx, ax unchanged.
- M on plans: (x, y, heading) -> (x, -y, -heading).

Model (one network, one forward, one checkpoint):

    a = T(S)                       T = frozen public trunk, no grad
    b = T(F S)                     same T, same weights, flipped input
    P(S, u) = 1/2 [ g(a, u)  +  M g(b, M u) ]       g = the one trainable head (weights shared by both terms)

By construction P(F S, M u) = M P(S, u) for ANY weights of g and ANY trunk T, because M is an involution. The property test in mt_head.py checks this with a deliberately non-equivariant trunk that has a built-in bias: the unsymmetrised branch alone is 18.9 off from odd, P is off by 0.0. It also checks that a left-right symmetric image with STRAIGHT and zero lateral status gives exactly zero lateral and heading output.

Head g (reference, about 4 M parameters, in mt_head.py): status MLP -> one token; trunk tokens (2x2 pooled to 9 x 36 = 324 tokens x 384, linear projection + learned position) ; 8 learned pose queries; 2 transformer-decoder layers (d = 256, 4 heads) cross-attending to the 325 memory tokens; linear to 3 per pose; per-pose deltas cumulated (the same delta idea as LTFv7's use_delta_traj head); output (1, 8, 3), poses 0.5 s apart in the NAVSIM ego frame. That is exactly the Range plan format (PlanSpec default: navsim_ego, xyh, dt 0.5, 8 poses), so to_plan is the identity.

Equivariant-layer alternative (V2, not for the first test): replace the second trunk pass by a spatial flip of the token grid, b := flip_x(a). That makes P exactly equivariant w.r.t. the feature flip and removes the second trunk pass, but it equals the image flip only if the trunk is flip-equivariant, which a ViT with positional embeddings is only approximately. Measure the residual before using it.

Resize note: the stitch (256 x 1024) is resized to 252 x 1008 (18 x 72 patches of 14 px) with a plain bilinear resize. Resize, ImageNet mean/std normalisation and the 2x2 pooling all commute with the horizontal flip, so exactness is kept. Do not add cropping or padding that is not left-right symmetric.

---

## 2. Why this is not MIRROR_AVG, stated precisely

The algebra of the final output is the same shape as MIRROR_AVG: the average of a plan and the mirrored-back plan of the mirrored scene. I will not claim otherwise. What differs is what is averaged and what was trained.

1. MIRROR_AVG (R3.1) took an already trained hydra model f that was trained without symmetry and returned 1/2 [f(S,u) + M f(F S, M u)]. It keeps only the equivariant part of f and throws away f's odd-under-mirror part, including whatever useful response lived there. The model never had a chance to put its useful response in the part that survives.
2. B1 trains g through the symmetrised output. The loss is on P. Gradients flow through both terms. There is no pre-existing asymmetric component: every parameter of g is optimised to make the symmetric combination match the data. If the data contains a restoring response, g can only store it in a form that is already equivariant.
3. In B1 the symmetry is a property of the shipped model class and checkpoint: forward() returns the symmetric plan, one call, no wrapper in the Range loop, no test-time choice. In MIRROR_AVG it is a switch around somebody else's model.
4. The Range adapter will not import average_plans and will not run any other model twice. The two trunk passes are inside the model's forward.

Why the old test looked like "lost restoring" (evidence from the files, not guessed). In out/probe_grid/full.csv (hydra, STRAIGHT command, mean over v = 2, 4, 6 m/s) the plan's heading at +1 s relative to the road tangent responds to lateral offset like this (positive gain = turns toward the road centre):

| s (m) | restores from right offset (G-minus, deg/m) | restores from left offset (G-plus, deg/m) | heading-error restoring index RI |
|---|---|---|---|
| 40 | -0.90 | +1.30 | +0.23 |
| 100 | -0.02 | +1.77 | -0.32 |
| 200 | +0.63 | -0.19 | +0.36 |
| 350 | +0.96 | -3.41 | +0.01 |
| 450 | +0.76 | -0.01 | -0.08 |
| 540 | -0.58 | +0.85 | -0.11 |

(G-plus = (h(0) - h(+4 m)) / 4, G-minus = (h(-4 m) - h(0)) / 4, RI = 1 - (h(+10 deg) - h(-10 deg)) / 20; RI = 1 full correction, 0 keeps its heading, below 0 amplifies. b1_baseline.py reproduces the table.) Hydra restores from both sides at 0 of 6 stations. Where one side looks like restoring, it is the same right-turning bias that acts on the other side too. Averaging with the mirror cancelled exactly that part, which is why it "lost restoring": there was no two-sided restoring to keep. B1 can only keep a restoring response that is two-sided, because oddness forces response(+offset) = -response(-offset) for a mirrored scene. A one-sided bias cannot pass through P. A genuine restoring response can, and it is image-dependent: the rover 3 m right of centre and the rover 3 m left of centre give mirrored images, and P returns mirrored plans, i.e. opposite steering. The model still responds asymmetrically to an off-centre image; it just cannot respond asymmetrically to a symmetric one.

---

## 3. Inputs (constraints check)

- Cameras: l0, f0, r0 exactly as the ltfv7 registry entry (navsim_rig_cam, same sizes and crops). l0 and r0 swap under F. An f0-only variant (no side cameras) is a simpler first option (F is then a plain flip of f0); the 3-camera stitch is the default because it matches the NAVSIM rig the Range renderer already produces.
- Status: command (turn level, 4-way), vx, vy, ax, ay (Range ego dict keys command, velocity, acceleration). Mars g is not an input to any NAVSIM-format planner and is not used.
- No route, goal, target point, centreline, LiDAR or map. The head never sees anything but the above.

---

## 4. Public pretrained parts and training data (access checked 16 Dec)

Trunk (frozen), options in order of preference:
1. DINOv2 ViT-S/14 (default) or ViT-B/14: HF timm/vit_small_patch14_dinov2.lvd142m and timm/vit_base_patch14_dinov2.lvd142m (apache-2.0, not gated, safetensors present; HF API) and facebook/dinov2-small (apache-2.0, not gated). Code facebookresearch/dinov2: Apache-2.0 (GitHub API). The Range venv has neither timm nor transformers installed (checked), so the adapter's setup() must pin and install one; versions UNKNOWN until chosen.
2. DINOv3 (facebook/dinov3-vits16-pretrain-lvd1689m): gated "manual", licence "other". Not used for the first test.
3. The image encoder of a public NAVSIM planner (for example the LTFv7 ResNet34 trunk the Range ltfv7 adapter already pins by SHA-256). It carries NAVSIM's training bias in its features, which is fine for B1 because the symmetric head still cannot add a side prior, but it is not the cleanest control. Fallback only.

Training data (public):
- OpenScene / NAVSIM v1.1 mini: HF dataset OpenDriveLab/OpenScene, licence cc-by-nc-sa-4.0 per the HF API, not gated, anonymous download works (HTTP 200 on the mini metadata, 534 MB, and on mini camera shard 0). openscene_sensor_mini_camera is 32 shards, 90.0 GB total; the camera shards I listed are 2.6-3.5 GB each. The trainval camera set is 200 shards, 1,242 GB (not needed for go/no-go).
- The metadata mini split: 64 logs, 5,213 sampled frames as counted in registry.py's rig comment (that count is the registry's, not mine).
- nuPlan terms apply to the underlying data (nuscenes.org terms of use: "nuScenes, nuPlan ... non-commercial use", CC BY-NC-SA 4.0 with extra terms). Treat the trained head as research-only; whether CC BY-NC-SA share-alike attaches to weights trained on it is UNKNOWN.
- nuScenes (optional second source, registration required): same terms page. I did not register and cannot confirm Sudesh's access: UNKNOWN. Not needed for the first test.
- NAVSIM repo: autonomousvision/navsim, Apache-2.0 (GitHub API), used only for the data loaders and command definition.
- No Range or Mars scene is used for training, tuning or selecting checkpoints. Range frames are used only for the final evaluation and the diagnostic probes.

Disk: /workspace on this box has 12 GB free (df, 90% used). The go/no-go does not fit here (about 25 GB of shards + 11 GB of cached features). Run it on Sudesh's T4 or A100, or Kaggle via GPU Bot with his go.

---

## 5. Training recipe

Targets: NAVSIM human future ego trajectory, 8 poses at 0.5 s (x, y, heading), ego frame, the same as LTF-family agents. Command: OpenScene driving_command one-hot [left, straight, right, unknown] (same index order as Range's route.py navsim4 kind, per the mirror_avg.py docstring).

Loss: L1 on x, y and 0.5 x L1 on heading, on P (the symmetrised output). Optimiser AdamW, lr 3e-4, cosine, 30 epochs on cached features, batch 128. Hyper-parameters are my starting guesses, untuned.

Stage S0 (plain labels): original frame and its human label. Mirrored samples need not be added: P is odd by construction, so the mirrored sample has identical loss.

Stage S1 (recovery labels, camera-space perturbation, public data only): for each training frame draw one or two perturbations.
- Yaw dyaw in [-3, +3] degrees: a pure camera rotation about the body vertical, applied as the homography K R K^-1 to each of the three cameras (rotation about the ego up axis expressed in each camera frame, using the NAVSIM_RIG medians in registry.py). This needs no depth and is exact for any scene. Limited to 3 degrees because f0 uses the full 1920 px width at f = 1545 px: 3 degrees shifts about 81 px, filled by border replication.
- Lateral shift dlat in [-1.0, +1.0] m: ground-plane homography K (R - t n^T / d) K^-1, d = camera height above ground (about 1.5 m per the rig table). Valid on road surface only; upright objects are distorted. This is an approximation and I treat it as one.
- Label in the new ego frame (code: perturb_target in mt_head.py, tested): q(t) = R(-dyaw) (p(t) - (0, dlat)); target(t) = q(t) - (1 - w(t)) q(0); heading likewise; w = smoothstep(t / 3 s). The target starts at the new origin and converges onto the original human path within 3 s. For a rover 1 m left of a straight road it gives lateral targets -0.07, -0.26, -0.50, -0.74, -0.93, -1.0, -1.0, -1.0 m (steer right).
- Perturbation signs are sampled symmetrically, so the data stay symmetric (mirror of a perturbed frame is a perturbed frame).
- Prior art for S1: RAP (counterfactual recovery manoeuvres via 3D rasterisation, opened README and model card) and ChauffeurNet-style perturbation. S1 is not new.

---

## 6. Has any released checkpoint been mirror-equivariant by design? (checked, not invented)

I found none.
- The four NAVSIM-family repos I cloned and grepped (autonomousvision/navsim 0a380a9, hustvl/DiffusionDrive 9b52ed0, vita-epfl/RAP 5fd8630, wjl2244/BeyondDrive f0c6abe): the only flip hits in the agent code are np.flip in the visualisation callbacks (and bevformer transform docstrings in RAP). No training-time mirror augmentation and no equivariant layer found. That means their side priors are not cancelled by training.
- SimWAM, DriveVA, DVGT, Orion and Bench2DriveZoo (uniad/vad branch) clones: no mirror or hflip augmentation in the Python and YAML hits I grepped, except the base mmdet3d dataset config nus-3d.py with RandomFlip3D (flip_ratio_bev_horizontal=0.5) in the uniad and Orion trees. Whether the shipped UniAD/VAD/ORION training configs actually enable it, and whether the command is swapped when it flips, is UNKNOWN. I did not trace it. Even if enabled, it is augmentation, not equivariance by design.
- Literature searches (SE(2)/reflection-equivariant planners, mirror-consistency planners, flip augmentation with swapped command): equivariant planners exist for vector-input planning (2403.11304, 2206.03674, snippets) and MirrorDuo for manipulation policies (opened, below). I found no released camera-based driving checkpoint. The search was five phrasings plus the repo greps, not exhaustive. Answer: UNKNOWN beyond these, none found, so no plain-inference substitute for B1 exists.

---

## 7. Range integration (generic-adapters)

Contract (adapters/base.py): setup() -> load() -> preprocess(frames, ego) -> forward(inputs) -> to_plan(raw). Adapters never compute steer, throttle or brake; the inverter does that from the plan.

New files (no edits to existing adapters):
- adapters/mirror_tied.py: class MirrorTiedAdapter(Adapter)
  - setup(): check cache/weights/mirror_tied/head.pt size and SHA-256 (the first test copies the file in by hand; the registry known_sha256 is filled after training); check the DINOv2 weights by a pinned revision (HF revision SHA to be recorded at download; UNKNOWN today).
  - load(): build trunk (frozen, eval, fp16 on GPU), head fp32; strict state-dict match (same n/n check style as ltfv7); store info with the weights' SHA, trunk revision, parameter counts.
  - preprocess(): reuse LTF.camera_feature([frames[-1][n] for n in CAMS]) -> (1, 3, 256, 1024) in [0, 1], then bilinear resize to (252, 1008) and ImageNet normalisation; status = [command(4), velocity(2), acceleration(2)] exactly as the ltfv7 adapter builds it.
  - forward(): MirrorTied(S, u) under torch.no_grad(): trunk(S), trunk(flip(S)), head twice, combine. Returns (1, 8, 3) and extras (adds mirror_tied: true and the oddness residual if MIRROR_TIED_CHECK=1).
  - to_plan(): base class identity.
- registry.py: new entry "mirror_tied", cams copied from ltfv7 (navsim_rig_cam l0 272x256 / f0 480x256 / r0 272x256 with crops 28 / 28 / 416 / 416), history_frames=1, spawn_back=16.0, route="navsim4", default PlanSpec, lidar="", route_target="", ego_can_bus=False. WeightSource: for the first test a local file (no download kind exists for a private file); publishing the head (HF repo or GitHub release) is an externally visible action and needs Sudesh's approval.
- test_mirror_tied.py (CPU): registry entry; preprocess equals ltfv7's stitch byte for byte before the resize; the oddness property on rendered Hellas frames (see 8.1); no key other than camera, command, velocity, acceleration reaches the model.
- Optional: probe_grid.py currently fixes ROVER to hydra_mdp (header: "ROVER is always hydra_mdp"). Generalise it to read ROVER, default unchanged, so the same 20-point slice and 324-point grid run on mirror_tied. This is a code change, not made.

Estimated VRAM (unmeasured; to be measured in step 0): DINOv2-S/14 22 M parameters, 1,296 tokens per image, two passes in fp16, plus a 4 M parameter head: under 2 GB per call. ViT-B/14: under 3 GB. Both fit a T4 (16 GB) with a large margin; the two trunk passes are the cost, not the memory. Training the head on cached features: under 4 GB at batch 128. UNKNOWN until measured.

---

## 8. First go/no-go (target at most about 2 T4-hours, GPU only after Sudesh's go)

Budget (estimates, to be replaced by step 0 timing):

| step | what | est. T4 time |
|---|---|---|
| 0 | download mini metadata + about 8 camera shards (about 25 GB); time 200 stitches through the trunk to fix the plan; measure VRAM | 10 min |
| 1 | cache trunk features (DINOv2-S, 2x2 pooled, fp16, 324 x 384 per pass = 0.25 MB): train frames about 4,000 x {orig, 2 perturbed} x {plain, flipped} = about 24,000 passes; held-out frames about 1,000 x {orig, 4 fixed perturbations} x 2 = about 10,000 passes. About 11 GB of cache. CPU JPEG decode and warps probably dominate | 40 min |
| 2 | train 3 arms on the cache: (A) symmetric + S0, (B) symmetric + S1, (C) control: same head, single branch (no symmetrisation) + S1 | 30 min |
| 3 | offline checks (8.1) | 5 min |
| 4 | one plain Hellas lap (8.2) | dominated by the renderer; UNKNOWN |

If step 0 projects over 2 T4-hours, cut to 2,500 train frames before anything else. Split by log (about 48 train / 16 held-out logs of the 64), never by frame.

### 8.1 Offline checks (no Range training; Range frames only as inputs)
All thresholds are my proposals, not measured values.
1. Oddness (implementation test). 200 held-out frames plus 30 rendered Hellas frames: max |P(F S, M u) - M P(S, u)| below 1e-4 m and 1e-4 rad in fp32 (fp16 trunk: below 5e-3). Also run on the real Range spawn frame. Fails only if the flip, the l0/r0 swap or the command/vy/ay mirror is wrong.
2. Command order. On held-out frames: y at 4 s ordered left > straight > right with left minus right above 2 m on at least 90% of the frames with a non-straight human future (same idea as sanity.py's t_command_flip).
3. Straight bias. Held-out STRAIGHT frames with a near-straight human path: signed y at 4 s, mean over frames within +/-0.15 m, and the mean over the flipped copies equal and opposite (the second part holds by construction). Reference: hydra's mirror test on a straight gave y_end -0.85 m (ROUNDS.md R2.1 note).
4. Restoring on synthetic off-centre inputs (the sign check you asked for). Held-out frames with STRAIGHT command and near-straight human path (a few hundred). Apply fixed perturbations not used in training: dyaw in {-3, -2, +2, +3} degrees, dlat in {-1.0, -0.5, +0.5, +1.0} m. Take R = (y_pred(3 s) - y_pred_unperturbed(3 s)) / (-dlat) for lateral and R_h = (h_pred(3 s) - h_pred_unperturbed(3 s)) / (-dyaw) for yaw (label value is about 1 in both). Pass for arm B: sign correct on at least 90% of cases for EACH sign of the perturbation separately (this is the two-sided test hydra fails), and median R and R_h at least 0.4. Arm A (no recovery labels) is expected to be weak here; arm C is the control showing what symmetry alone adds. If B fails this, B1 has no restoring and the trunk or data are the problem.
5. Over-turn calibration (separates the two failure hypotheses). On held-out RIGHT-command frames, report plan curvature over the first 2 s divided by the human curvature, median and IQR. If this is above about 2 on real NAVSIM data, the over-turn is learned from the command semantics and B1 will not fix it.

### 8.2 Hellas lap (plain zero-shot; SETUP=v3 same-start, plain loop, no GOV, no MIRROR_AVG, no centreline; the numbers come from the run manifest)
- GO: out_of_bounds distance above 558 m (hydra) or at least no steady right drift: mean signed lateral offset over the first 300 m within +/-1.5 m and no exit in the first RIGHT segment (s 20-58 m, where ztrs and drivesuprim died) .
- PARTIAL (continue to a trainval-scale run with DINOv2-B): lap above 346 m (sgdrive), or offline check 4 passes and the lap fails only in a RIGHT segment (points to over-turn, check 5).
- NO-GO: lap below 150 m with check 4 failing, or oddness check failing.
- Also read with the generalised probe_grid slice: G-plus and G-minus both above 0 at at least 4 of the 6 stations in the full grid, STRAIGHT command (hydra: 0 of 6; table in section 2), and RI above 0.5 at at least 4 of 6.

---

## 9. Risks (plain)

1. RIGHT over-turn is command-driven (ztrs 28 m, drivesuprim 52 m): B1 mirrors it rather than removing it. Check 5 reads this on real NAVSIM data before any lap.
2. Domain gap: DINOv2 features of a Mars render can differ from nuPlan roads; the head has only seen NAVSIM roads (lane-marked, urban). Restoring labels from S1 teach the response on real roads, not on a plain dirt road. Not tested.
3. Coarse tokens: 2x2 pooling of 18 x 72 patches may blur the lateral cues. If check 4 fails with good oddness, try 1x1 tokens (1,296) before concluding.
4. S1's lateral shift is a ground-plane approximation; dyaw is exact. If dlat degrades results, drop it and keep dyaw.
5. Licence: OpenScene is cc-by-nc-sa-4.0 and nuPlan is non-commercial. The head is research-only. Whether share-alike reaches the weights is UNKNOWN.
6. Two trunk passes double inference cost; with a small head this is not a problem on a T4.

## 10. Prior art opened, and the novelty score

Closest, opened this session:
- MirrorDuo (CoRL 2025, PMLR 305:2391-2408; abstract page opened): mirrors image, proprioception and actions to make a mirrored demonstration pair, and offers it "as a structural prior for reflection-equivariant policy networks". Manipulation, not driving. This is the closest match to the whole mechanism (mirror pair, action reflection, reflection-equivariant policy network).
- Saliency-Guided Domain Adaptation for Left-Hand Driving (arXiv 2511.01223, abstract opened): trains PilotNet on flipped right-hand data for left-hand driving. Data flip with label flip for a camera steering model.
- Also in earlier passes (search-result abstract excerpts only, not opened in full): SE(2)-equivariant trajectory planning (2403.11304), SymPlan reflection symmetry for differentiable planning (2206.03674), flip-and-negate-steering augmentation lessons, Echo Planning's reversed command (2505.18945). RAP (opened README and card) for the recovery-label stage.

De-jargoned steps: (1) pass the image and its left-right flip through the same frozen encoder; (2) in the flipped pass swap left/right command and negate the lateral state; (3) mirror the second plan back and average inside the model so the output is odd by construction; (4) train the shared head on public driving logs, with optional recovery labels.
Map: steps 1-3 are the reflection-equivariant policy structure in MirrorDuo plus classical group averaging, applied to a driving camera model in the flip-with-label-flip line of the PilotNet work; step 4 is ordinary; the recovery labels are RAP. Two or three papers cover every step.

**L51 score: 4. By Lesson 51 this is DROP as a paper idea.** I did not move it to 3. Residual unpublished piece: weight-tied reflection symmetry in a camera end-to-end driving planner with command swap; I found no paper doing exactly this, but the search was not exhaustive (Semantic Scholar was rate-limited earlier). It is an engineering candidate for the Range problem, not an Archive proposal.

## 11. What I need before anything runs
- Sudesh's go for GPU time (his T4 / A100 manually, or GPU Bot's free tiers) and for the roughly 25 GB shard download plus 11 GB cache. This box has 12 GB free.
- A decision on where to put the trained head if it works (publishing needs approval).
- Optional: approval to generalise probe_grid.py to take ROVER.
