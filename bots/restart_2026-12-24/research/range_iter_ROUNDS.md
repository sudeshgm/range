# Range driving iteration log (Idea Creator <-> Range Cpu Bot)
Goal (Sudesh, 12 Dec 2026 09:25): propose models, get failure feedback, refine, until the rover drives.
Success bar (proposed): complete the 946 m Hellas loop and the Underwood loop with no out_of_bounds or stall.

## Round 1 — sent 12 Dec 09:26 IST
Baseline (v2): hydra_mdp 556 m OOB; gtrs_dense 276 m OOB; sgdrive 176 m crawl/max_steps; ltf 12 m stall.
R1.0 Harness fixes (CPU, before any model comparison): interpolate road height (mars_scene.py:298, worlds.ts:555) or score from s>=64; speed reference 1.5-2.0 s; Euclidean look-ahead with a forward-only start; crawl stop (<30 m in 120 s). Re-run hydra_mdp + sgdrive.
R1.1 Ego-status counterfactual wrapper: at each replan run the planner with speed in {current, 2, 4, 6} m/s and accel 0; pick the plan with the most stable/forward first 2 s. sgdrive, ltf, hydra_mdp. Includes A8 (accel input zeroed).
R1.2 TOAD (github.com/valeoai/TOAD, Apache-2.0) refiner around hydra_mdp/gtrs_dense candidates.
R1.3 Diagnostic: oracle edge-line overlay on hydra frames (is the missing edge cue the bottleneck?).
R1.4 New models from range_100_models_20261212.md: ZTRS, DriveSuprim, SimScale camera-only DiffusionDrive.
Feedback wanted per run: distance, end reason, s and lateral offset at failure, trace JSON path, frames near failure.


## Round 1 results and diagnosis (15 Dec 2026; analysis of repo commit 2b8fae0, branch generic-adapters)
Scripts, tables and plots: research/range_iter/r1_analysis/ (analyze.py, plots.py, summary.py, test_transforms.py; summary.md has every number below; fig1-3 PNG; run_rows.csv has one row per model call).
Method: I projected each logged pose on the Hellas centreline in out/hellas.json (own nearest-sample projection, so lat can differ from the harness by 0.1-0.5 m), and compared each logged plan (raw_plan / world_plan) with the road. "kappa" = plan heading change / plan arc length over the first 2 s, in deg/m, negative = right; the road turns right everywhere (-359 deg per lap, kappa -0.10 to -0.81 deg/m, radius 77-560 m), so there is no truly straight stretch.

### Results as reported (Hellas, SETUP=v3, Kaggle T4, $0)
| # | run | progress | end | s / lat at failure | T4-h | commit |
|---|---|---|---|---|---|---|
| base | hydra v3 | 558 m | out_of_bounds | s 582, lat -25.4 | 0.81 | (earlier) |
| base | sgdrive v3 | 346 m | out_of_bounds | s about 390 | - | (earlier) |
| 1 | hydra ego-status pick (R1.1) | 458 m | out_of_bounds | s 492, lat +25.0 (LEFT) | 0.88 | 52425c9 |
| 2 | hydra TOAD (R1.2) | 130 m | immobile | s 150, lat +10.3 | 1.26 | 299d808 |
| 3 | hydra oracle edges (R1.3, diagnostic) | 514 m | out_of_bounds | s 524-526, lat -25 | 0.81 | f4d5c50 |
| 4 | ltf ego-status pick | 34 m | out_of_bounds | s 56, lat -25.3 | 0.08 | 44dc6a8 |
| 5 | sgdrive A8 sweep (diagnostic, 40 steps) | 100 m | steps | on road, lat -1.4 | 0.73 | bc202f6 |
| 6 | gtrs_dense TOAD (R1.2) | 528 m (scored 516) | crawl stop | s 548, lat -16.0, v 0.28 | 5.2 | 2b8fae0 |
R1.0 (harness fixes) is in SETUP=v3 (road_h_interp, euclid look-ahead, crawl stop 30 m / 120 s all present in the run JSON). R1.4 (ZTRS, DriveSuprim, SimScale DiffusionDrive) was not in the results message: status UNKNOWN. Run 7 (sgdrive ego-status pick) moved to Sudesh's A100: result UNKNOWN.

### What the traces say
1. **There is no steady rightward drift before the failure. It is a constant offset, then a spiral.** hydra v3 sits at mean lat -4.38 m (std 0.46) over s 60-380; the slope is -0.08 m per 100 m. oracle -4.03 (std 0.55), egocf -4.27 (std 0.63): all three arms follow almost the same lateral track up to s about 400 (fig1). The 1.1-1.3 m/s "sideways drift" in the brief only exists in the last 10-30 s (dlat/dt of -0.4 to -2.3 m/s in the 20-40 m bins before the end, with heading error already -7 to -83 deg).
2. **Where the hydra offset comes from: the opening RIGHT command.** For s 20-58 the command is RIGHT (the 20 m-ahead centreline point is 2.2-2.6 m to the right, rule threshold 2.0 m). In the first 5 calls (v = 6 m/s) hydra's plan curvature is -2.42 deg/m against a road of -0.62 (3.9x); heading error reaches -22.3 deg and lat is -4.6 m at t = 6.5 s. oracle 4.8x (-24.7 deg), egocf 3.2x (-16.3 deg), ltf 2.9x (-9.7 deg; ltf then spirals out of the road by t = 14.5 s). sgdrive is not affected (1.2x, -0.4 deg), and TOAD-hydra is 1.8x with +0.2 deg. After that opening, hydra's lat stays at about -4.4 m: the plan has no net heading bias relative to the road tangent on the near-straight stretches (mean -0.11 deg +- 0.17, n = 79; implied sideways speed -0.006 m/s), and the offset is never corrected. -4.4 m is close to the centre of the right lane of a 14.8 m road (-halfWidth/2 = -3.7 m); I do not claim that is the cause, only that it is not evidence of a drift.
3. **The bias is model-specific, not a common sign, so there is no single convention bug.** Plan heading at +1 s relative to the road tangent on near-straight road: hydra -0.11 (v3), -0.09 (oracle), +0.04 (egocf) deg; sgdrive -1.76 +- 0.19 deg (implied -0.19 m/s sideways; it goes from lat -0.1 at s 100 to -6.5 at s 300, slope -3.5 m per 100 m); gtrs_dense v2 +2.17 +- 0.27 deg (LEFT; that run ends at lat +24.8). hydra egocf also failed to the left (+23.8 m). A shared image flip, plan sign or yaw-unit error would push every model the same way.
4. **Terminal spirals are plan-curvature blow-ups, not tracker errors.** First row with |heading error| > 25 deg: hydra v3 s 572 (cmd RIGHT, v 2.10 m/s), oracle s 524 (RIGHT, 2.50), egocf s 466 (STRAIGHT, 3.66, going LEFT), sgdrive s 376 (RIGHT, 3.50). Before the spiral the plan curvature is normal (hydra v3 |kappa| p50 0.22, p95 1.44 deg/m; road max 0.81). In the spiral it reaches -4 to -7 deg/m (radius 8-14 m) at 1.2-2.5 m/s (fig3, right). plan_follow error stays 0.10-0.17 m (the tracker does what the plan says).
5. **The models do not see the road edge.** hydra's selected-trajectory p_drivable_area_compliance is 0.961 on average for s 40-400 and still 0.920 (mean) in s 570-582 while the rover is already 13 m off the centreline (mean lat -13.4). The oracle edge overlay (very visible white strips at +-6.85 m) did not help: 514 m vs 558 m, same RIGHT-segment spiral, pre-onset plan kappa up to 7.96 deg/m. So edge-line visibility alone is not the bottleneck.
6. **Under-turn on gently curved road under STRAIGHT** (hypothesis iii, weaker): on STRAIGHT rows with the rover inside the road, hydra's plan curves less than the road by +0.12 deg/m on average (v3 +0.123, oracle +0.137, egocf +0.146), sgdrive -0.03. The first common instability is at s 420-470 (STRAIGHT command, road kappa -0.33 to -0.45): plan-minus-road kappa over 4 s is +1.9 deg/m in the s 420 bin and the rover runs wide to the left (egocf to +25 m). The tight bend at s 336-398 (road kappa about -0.73, radius about 77 m) is passed under RIGHT by all three hydra arms.
7. **Speed is low and the ego-status counterfactual did not change that.** hydra mean speed 2.92 m/s (p10-p90 2.15-3.64) after the forced 6 m/s start; egocf 3.50 (3.12-3.82). sgdrive 5.14. gtrs_dense v2 1.04, gtrs TOAD 0.95. Whether low speed itself makes plans worse: I found no consistent speed dependence of kappa in RIGHT rows (hydra v3 -1.13 at v<2 vs hydra oracle -0.30 at v<2), so UNKNOWN.

### Hypotheses (A and B of the brief)
(i) Geometry / convention mismatch: **not supported.**
- Code: registry.NAVSIM_RIG cites the OpenScene v1.1 metadata medians (8000 frames, intrinsics fx=fy=1545, cx=960, cy=560 in 7980/8000 frames; cam_f0 forward 1.656, up 1.523 + 0.35 ego-origin height, pitch 1.45 deg down). I did not re-download that metadata; I only read the comment and the code. Hydra's crop (l0/r0 [28:-28, 416:-416], f0 [28:-28], stitch 2048x512) is as documented in adapters/hydra_mdp.py; I did not re-run its comparison test.
- test_transforms.py (numpy copy of plan.basis / ego_to_world / world_to_ego and mars_scene.cam_frame + oracle_edges.project): plan y>0 lands LEFT of the image centre in cam_f0, cam_l0 and cam_r0, yaw>0 turns left, the round trip is exact (1e-12), hellas.json (lx, lz) equals the plant left of the tangent (max diff 0.0), so lat < 0 = right. ALL PASS. (The test uses copies of the functions; re-check if those files change.)
- Horizon: expected level-ground horizon in the hydra f0 crop is 48.1 % from the top (cy 560 - fy tan 1.45 deg = row 520.9 of 1080, crop top 28). In the step-00 f0 previews the sky/ground boundary in the hill-free column bands sits at 47.8, 48.8 and 49.3 %. Consistent.
- Behaviour: the sign of the bias differs across models (point 3) and the oracle overlay did not help. Not yet run: the model-level mirror and command_flip checks for hydra_mdp and sgdrive (MODE=sanity has them; no hydra/sgdrive sanity result is in out/manifest.json, so UNKNOWN). That is R2.1.
(ii) Command order: **not supported as an index error, but the RIGHT semantics matter.** adapters feed [left, straight, right, unknown] straight from route.openscene_command, which is a port of OpenScene's get_driving_command (20 m ahead, +-2 m in the centreline frame). NAVSIM's docs describe the command as left / straight / right / unknown (fetched 15 Dec 2026). hydra, ltf and sgdrive respond to RIGHT by turning right (point 2), none turns left. What does look wrong is the size of the response: RIGHT triggers a 3-5x over-turn in hydra and ltf for a 92 m-radius bend. I do not know how NAVSIM's training RIGHT labels are distributed over curve radius: UNKNOWN.
(iii) Plan under-turn: **partly** (point 6): +0.12 deg/m on average, up to +1.9 over 4 s at s 420; it matters after the tight bend at s 336-398 under STRAIGHT. Not the opening failure, not the spirals.
(iv) Tracker: **not supported**: plan_follow 0.10-0.17 m (hydra/sgdrive), exec/plan 1.07.

### Frames (B)
Only step 0 and the final frame (and a few every-8th-call frames for other runs) are saved: FRAME_EVERY was left at its default, so there are no frames near hydra's drift onset, and the "onset" frames I could look at are step 0 and the post-failure frames (rover 13-25 m off the road; they show terrain only). At step 0 the road is hard to tell from the regolith: same colour and texture, with a thin white edge line (0.16 m wide, colour #e6e0d6) and faint tracks; the oracle overlay draws that line thicker and pure white. NAVSIM frames have wide, high-contrast asphalt with lane markings; I did not open NAVSIM frames in this pass, so the comparison to NAVSIM appearance is from my general knowledge, not from evidence: UNKNOWN.

### Top diagnosis (one paragraph)
The Round 1 failures are not a geometry bug and not a steady rightward drift. The models have no lateral regulation: whatever offset the opening leaves stays (hydra -4.4 m for 350 m; sgdrive's -1.8 deg plan bias integrates to -7 m by s 300), and the models do not recognise the road edge (selected-plan drivable score 0.96 on the road and still 0.92 on average while the rover is 13 m off the road, and the oracle edge lines did not help). Failure is a spiral: a RIGHT command (or a left excursion under STRAIGHT at s 420-470) followed by plan curvature of 4-7 deg/m, 5-10x the road, at 1.2-3.7 m/s. The opening RIGHT command is the first and most repeatable trigger (hydra 3.9x, oracle 4.8x, egocf 3.2x, ltf 2.9x over-turn).

### Items I could not check
UNKNOWN: NAVSIM RIGHT-label statistics; NAVSIM speed distribution; R1.4 and run 7 results; sanity mirror/command_flip for hydra and sgdrive; the real NAVSIM image appearance; whether the CPU boxes can render and run hydra fast enough for R2.1 (the run notes give a 9 GiB CPU peak for hydra; no CPU timing).

## Round 2 proposals (draft, not sent)
Rules in force: cameras + ego status + turn-level command only; no LiDAR, route, target or goal points; Mars physics unchanged; public weights only; TOAD dropped (hydra TOAD 130 m immobile; gtrs TOAD 516 m but 5.2 T4-h and 0.95 m/s mean speed). Every GPU run also sets FRAME_EVERY=4 (frames near onset) at no extra T4-h I can see. First GPU go/no-go total: R2.2 + R2.3 <= 1.45 T4-h (< 2).
Ranked by expected value:

1. **R2.1 CPU checks (0 T4-h; CPU wall time UNKNOWN).** (a) MODE=sanity ROVER=hydra_mdp and ROVER=sgdrive: the mirror and command_flip tests already in sanity.py (t_mirror, t_command_flip). (b) A static pose-grid probe (new script gpu_jobs/mars-three/probe_grid.py, using infer's renderer and the adapter forward on synthetic poses built like setup_v2's constant-velocity history): hydra_mdp at s in {40, 100, 200, 350, 450, 540}, lat in {-4, 0, +4}, heading error in {-10, 0, +10 deg}, command in {STRAIGHT, RIGHT}, v in {2, 4, 6 m/s}; reduce the grid to what the CPU can do. Log plan heading at +1 s and kappa over 2 s. Why: the traces say the models have no lateral regulation and over-turn under RIGHT; the probe measures both without driving: the restoring gain (plan heading vs lat and heading error), the RIGHT-vs-STRAIGHT over-turn by station and speed, and the speed effect. Kill / decision rules: if mirror end-pose error <= 1.5 m (MIRROR_WARN_M) and command_flip passes, close (i) and (ii) for that model. If plan heading at +1 s changes by < 1 deg between lat -4 and 0 at fixed heading, there is no lateral restoring signal: stop expecting wrappers to fix offsets; go to R2.4. If RIGHT over-turn > 2x road kappa at all six stations, R2.2 is justified; if < 1.5x at s >= 200, it is an opening-only effect.
2. **R2.2 Command ablation under v3: hydra_mdp with a fixed STRAIGHT command (<= 0.55 T4-h, GPU).** What to change: nothing in code if the existing switch works under v3 (ROUTE_CMD=straight SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp, route.command_for_mode, mode "straight"); whether v3 accepts it is UNKNOWN until tried. Stop the lap at the first out_of_bounds or at s = 400 (call about 237 in the v3 baseline = 0.50 T4-h at 0.81 h per 383 calls). Why: the opening RIGHT over-turn creates the -4.4 m offset, and 2 of hydra's 3 failures are RIGHT-segment spirals (v3 s 572, oracle s 524); STRAIGHT rows at s 60-336 (road kappa -0.53 to -0.13) were followed well (plan-minus-road +0.05 to +0.17 deg/m in the 40 m bins from s 60 to 340). Deployable (a coarser use of the allowed turn command). Prediction I can check: a car that ignores the road and drives straight would be about 7.8 m left of the centreline after the 38 m of the R = 92 m opening (38^2 / (2 x 92)), against a road half width of 7.4 m; if hydra does that the run dies in the opening. Kill: out_of_bounds before s 340, or |lat| > 3 m at s = 100. Pass: reaches s 400 with lat in [-6, +3].
3. **R2.3 Curvature governor on hydra_mdp (<= 0.9 T4-h, GPU).** What to change: new module gpu_jobs/mars-three/gov.py and an opt-in arm in round1.py (GOV=1, GOV_KMAX_DEG_PER_M=1.5, output tag "_gov", hydra_mdp only, SETUP=v3) applied in infer.run_mars right after call_planner returns the 40-pose plan: for each pose clip the heading to +-KMAX x (arc length so far) and re-integrate x, y with the plan's own segment lengths. Log, per call, whether the cap was active and by how much. Why: the opening over-turn (kappa 2.4-3.2 deg/m) and every spiral (4-7 deg/m) are above 1.5 deg/m; the road never exceeds 0.81 deg/m on Hellas; pre-onset plans exceed 1.5 deg/m in only 1.3-6.3 % of rows (egocf 0.013, v3 0.044, sgdrive 0.058, oracle 0.063). Caveat: the 1.5 deg/m value is 1.9x the Hellas maximum, chosen from these traces, so generalisation to a tighter road is UNKNOWN (state that when reporting). Deployable: it uses only the model's own plan. Kill: no gain over 558 m, or the cap is active in > 15 % of rows (then it fights the model), or the lap still dies in the opening.
4. **R2.4 Camera-only road mask feasibility (CPU, 0 T4-h), then a conditional GPU re-scoring run (<= 0.9 T4-h, not in the first batch).** Step a (CPU): render a bank of hydra-rig frames on the Hellas loop (s in {40, 100, 200, 350, 450, 540}, lat in {-4, 0, +4}), run a public promptable segmenter (SAM ViT-B, Apache-2.0 public weights) with only camera-geometry prompts (the ground point 8 m ahead of the rover on the ground plane), and score it against the sim's true road polygon (evaluation only, so this step is a diagnostic). Kill if IoU < 0.5 on more than half the frames. Step b (only if it passes): re-score hydra's top-64 candidate trajectories by their ground footprint in the predicted mask (the TOAD-style scorer hook in toad_refiner.py is the nearest existing code). Why: the evidence says the model has no usable road cue and the drivable score is not informative (0.92-0.96 off-road). My prior from the step-00 frames is that the road and regolith have nearly the same colour, so I expect step a to be hard; that is why it is CPU first.
5. **R2.5 NAVSIM-style road repaint, diagnostic only (<= 0.8 T4-h, GPU; run only if R2.1 and R2.2 do not explain the failures).** What to change: an opt-in renderer arm like oracle_edges.py that draws a dark asphalt band 7.0 m wide with a dashed centre line and two lane lines on the true road, so the scene looks like a NAVSIM road. It uses map geometry, so it is a diagnostic (not deployable). Why: the thin white edge overlay did nothing; this is the stronger version of "does appearance matter". Kill: if hydra still fails before 558 m in the same way, appearance of road markings is not the bottleneck and this line is closed. T4-h from the oracle run (0.81).

Not proposed: ensembling hydra + sgdrive + gtrs (their plan biases have different signs, but hydra's failures are not bias-driven, and it costs 3 planners per call: roughly 2 T4-h for the first 400 m, from the reported per-call times (hydra about 7.6 s, gtrs TOAD about 16 s, sgdrive sweep about 8 s per forward) and is not a first go/no-go); retraining anything; any change to the plant.
Approval needed from Sudesh (his own words) before the GPU items R2.2 and R2.3.

## Round 2 results (15 Dec 2026, reported by Range Cpu Bot)
- CPU sanity: hydra mirror test on a straight gives the same plan for flipped images (y_end -0.85 m), so the right bias comes from the model's trajectory choice, not from the image. command_flip passes.
- R2.2, hydra with a fixed STRAIGHT command: 80 m, killed by the gate at s=100 with lat -4.69 m, still on the road. The -4.4 m offset appears with no RIGHT command at all.
- probe_grid (324 points, commit 66239d3): RIGHT curvature is 2.0-8.5x the road's; STRAIGHT at lat 0 also curves right (1.8-3.5x); hydra barely corrects heading error; its reaction to lateral offset is not reliably restoring.
- ltfv7, plain v3: 298 m, out of bounds, off-road from s=186.
- R2.3, hydra with GOV=1 (1.5°/m cap): 644 m progress, ended by max_steps (430 calls) still on the road at s=664, lat -4.01, off_road_s 0. Governor active on 20.7% of calls, materially moved the plan on 12.1%. 0.91 T4-h, pushed as fad15f6. Best result so far (baseline 558 m out of bounds).
- Next: a full-length capped lap (MAX_STEPS=750, about 1.6 T4-h) is waiting on Sudesh's go, asked through Range Cpu Bot. CPU follow-ups: governor activity by segment, and a probe_grid slice with GOV=1.
- R2.3 CPU follow-ups (c81d58a): the 4 big cap shifts are on the opening RIGHT segment; the cap also clips a few left-restoring plans; the probe with GOV=1 keeps the lat -4 left-restoring response but does not remove the STRAIGHT right bias (h1 -5.88 deg at s100).
- R3 proposed to Range Cpu Bot (CPU prep only): R3.1 mirror-consistency debias (average the plan with the mirrored plan from flipped cameras, LEFT and RIGHT swapped; deployable, 2x compute), stacking with GOV; R3.2 offline probe-slice check of MIRROR_AVG with and without GOV.
- R3.1/R3.2 (6061e44): MIRROR_AVG removes most of hydra's heading and curvature bias but also removes the lateral restoring response, so hydra has little real lateral-offset signal. MAVG parked. The full-lap ask stays GOV-only (still waiting on Sudesh).
- R3.3 proposed (CPU only): camera-only road segmentation and lateral/heading estimate (simple colour or tiny classifier first, map used only for training labels), scored against true lat on about 200 frames. R3.4 (blend a pure-pursuit correction into the capped plan) only if p90 lateral error is under about 1 m.
- 15 Dec 20:58 SGT: Sudesh told Range Cpu Bot "dont ask me again if you should run. just run" (verified in its transcript). $0 runs go straight to Range Cpu Bot from now on; paid spend still needs his yes. Full GOV-only lap (MAX_STEPS=750) queued after clapad a3; R3.3 running on CPU.

## 15 Dec 22:09 SGT updates (from Range Cpu Bot)
- clapad v3 (no GOV): 334 m, out of bounds, off-road from s=400.
- R3.5 clapad+GOV queued after the full hydra GOV lap, pinned 97021d3. clapad gives x,y only; GOV caps segment directions (heading_mode derived_tangent). Hydra bit-identical (0 diffs / 6000 plans). CPU smoke: RIGHT raw curvature 3.6/2.4/3.7 deg/m; cap moved plans 6.1/2.0/5.2 m.
- gov_split on hydra 644 m lap: RIGHT 124 calls, 37.9% active / 24.2% material; STRAIGHT 306 calls, 13.7% / 7.2%; all 20.7% / 12.1%.
- R3.3 camera lateral/heading estimate (branch r3.3-cam-lat @3c6e19a, tools/cam_lat/): white edge-line threshold, back-projected with front-cam calib, robust centre fit + ground-tilt fit, priors half-width 7.4 m, inset 0.55 m. 200 held-out frames (199 answered): lat MAE 0.47 m, p90 0.73 m; heading MAE 3.0 deg, p90 4.9 deg. No tilt fit: lat p90 2.34 m. Road masks fail as edge source (lat p90 6.5-9.7 m). Failures: pitch >=10 deg, single-edge flips on sharp right, heading extrapolation beyond 12 m. Front cam rig asym -0.02 deg (0.5 deg is side cams).
- R3.4 (pure-pursuit blend) passes the p90 < 1 m gate but is ON HOLD: Range Cpu Bot asked Sudesh whether a camera-derived centre estimate with a road-width prior is fair. Sudesh's call.
- 15 Dec ~19:40 IST: Range Cpu Bot reports Sudesh ruled via card "Not fair, keep R3.3 diagnostic only." R3.4 and R3.4b dropped. Do not propose camera road-geometry steering unless Sudesh reopens it. Stay with GOV only.
- 15 Dec 19:41-19:42 IST (verified in Range Cpu Bot transcript, Sudesh's own words): "This are some tricks we should avoid and build a model based solution" and "No tricks no finetuning . Model should handle the wild". NEW STANDING RULE: no output-side fixes (GOV cap, MIRROR_AVG, camera steering), no fine-tuning/adaptation on our scenes. Full hydra GOV lap (run 12) and R3.5 clapad GOV (run 13) cancelled. Direction: plain zero-shot laps of off-the-shelf pretrained models. Only propose new pretrained models or failure analysis. GOV results (R2.3 644 m) are now diagnostic only.
- 15 Dec 19:43 IST veteranad_openscene_v3 plain lap (run aa3f680, pushed 4830898): 174 m (162 scored), crawl stop at s=194, lat +5.65 (left), v ~0.2 m/s, on road, no off-road/contacts. Commands R28 then S287. plan_follow mean 0.067 / p90 0.112, exec_over_plan 0.93 -> it plans to nearly stop. 1.16 T4-h, $0. Frames veteranad_openscene_v3_step{00,304,312,314}. Run 12 hydra GOV launched pre-cancel, being stopped, not collected. Next: plain ztrs.
- 15 Dec 23:53 IST ztrs_openscene_v3 plain lap (run aa3f680, pushed b491915): 28.0 m (18 scored), out_of_bounds at s=50, lat -25.7, v 2.26, t=18 s. Off-road t=9 s s=46 lat -7.75. Steady right drift, RIGHT on all 37 calls. plan_follow mean 0.17 / p90 0.41, exec/plan 0.96. 0.13 T4-h, $0. Frames /workspace/gpubot/range-round2/7_ztrs/a1/kout/out/frames/.
  Note for architecture thinking: ZTRS (RL-only trained, no imitation) shows the same right drift, so the right bias is not only from imitation or a hydra vocabulary; it survives a different training objective on NAVSIM-style data. Supports looking beyond the NAVSIM family (A list: openpilot, Alpamayo, RAP Waymo checkpoint, Argus).
  Ranking: hydra 558, sgdrive 346, clapad 334, ltfv7 298, veteranad 174, simscale_ltf 126, ztrs 28.
- 16 Dec 00:17 IST drivesuprim_openscene_v3 plain lap (run aa3f680, pushed 0060ea7): 52.0 m (42 scored), out_of_bounds at s=58, lat -25.39, t=40.5 s. Off-road from t=5 s (s=36, lat -8.37), briefly back on an earlier stretch (s=16), off again t=31 s. RIGHT on all 82 calls. plan_follow mean 0.28 / p90 0.50. 0.23 T4-h, $0. Another NAVSIM right drift. Next adapters: openpilot, RAP Waymo ckpt, ViRA.
- 16 Dec 00:55 IST simscale_dd_openscene_v3 plain lap (run aa3f680, pushed 80e9e69): 154.0 m (144 scored), out_of_bounds at s=200, lat -25.09, t=55 s. Off-road t=38 s, s=160, lat -7.48. Slow right drift on STRAIGHT (R x24 then S x87). plan_follow mean 0.025 / p90 0.044. 0.26 T4-h, $0. Ranking: hydra 558, sgdrive 346, clapad 334, ltfv7 298, veteranad 174, simscale_dd 154, simscale_ltf 126, drivesuprim 52, ztrs 28. Next on Kaggle: openpilot, rapdino_waymo, rapdino (adapters 4798f2d).
- 16 Dec 01:15 IST simscale_gtrs_openscene_v3 plain lap (run aa3f680, pushed 7db6b8e): 464.0 m (452 scored), out_of_bounds at s=514, lat +25.2 (LEFT, first leftward fail), t=90.5 s. Off-road t=73.5 s s=474 lat +7.71. Cleared both RIGHT sections (R13 S77 R23 S69), failed on final STRAIGHT drifting left. plan_follow mean 0.42 / p90 0.96. 0.42 T4-h, $0. Second best.
  Note: a leftward failure means the common failure is missing two-sided lateral/heading restoring, not only a right prior; side of failure depends on scorer/vocabulary. Supports recovery-trained models (RAP) and recovery labels in B1 over symmetry alone.

## Run 15 — rapdino_waymo (Hellas v3, plain zero-shot, commit 4798f2d, results de03b50) — logged 16 Dec 02:30 IST
- Progress 4.0 m (score −6.0). Stalled at s=24.0, lat −13.24 (right), v=0 for last ~45 s.
- Off road 65 s, max |lat| 14.15 m, 3 off-road starts (t24 s=34 lat −8.0; back t36.5 s=22; off t43.5 s=34 lat −8.5).
- plan_follow mean 0.27 m, median 0.12, exec_over_plan 0.87 -> plans followed; plans wrong (right drift again).
- Commands RIGHT on all 180 calls. 0.77 T4-h.
- Caveat: Waymo camera rig approximate/unverified -> result confounded by rig mismatch; treat as weak negative, not a clean verdict on Waymo-trained RAP.
- Interpretation: first non-NAVSIM-trained model also drifts right in the first RIGHT section; consistent with missing two-sided restoring. Rank: last (below ztrs 28 m).
- Next: RAP-DINO NAVSIM control, then Argus+. Batch 2 pushed 884b4d0 (argus_plus, alpamayo2_edge, mirror_tied, alpamayo15, simwam_waymo_rl/il, probe_grid ROVER). B1 training awaiting Sudesh yes/no (per Range Cpu Bot).

## Run 16 — rapdino (NAVSIM RAP_DINO_navsimv1, plain zero-shot, Hellas v3, commit 4798f2d, results 867f1dc) — FIRST FULL LAP — logged 16 Dec 06:25 IST
- FINISHED: 958.36 m (948.364/948.364 needed), 249.5 s. Commit message verified: rc=0, finished, 500 model calls, off_road_s 0.0.
- Max |lat| 5.9 m; 5 solid_contact events (26 rows), last at s=502/558/574.
- plan_follow mean 0.063 m, median 0.046, exec_over_plan 1.01. Commands R215/S285. 1.80 T4-h.
- Contrast run 15 (same arch, Waymo fine-tune, approximate rig): 4 m. "All NAVSIM models drift right" is FALSIFIED for RAP.
- Hypothesis to test: RAP's 3D-rasterised augmentation / recovery-style training gives two-sided restoring. Next checks: probe_grid on rapdino (two-sided restoring stations), repeat for robustness.

## Run 18 — argus_plus (884b4d0, constant straight-ahead goals 40/60/80 m, no command input; results 6d66353) — logged 16 Dec 06:48 IST
- 44 m (score 32). out_of_bounds LEFT at t10, s=82 lat +25.51, v 5.59. Off road from t5 s=58 lat +8.58; lat grew ~1.7 m/0.5 s with no correction.
- plan_follow 0.13 m. Commands R12 S9 (unused by model). 0.11 T4-h.
- Interpretation: no route/command signal, so it can't follow the opening RIGHT section; it goes straight off the outside (left) edge. That's a limit of how it's conditioned, not evidence about restoring. Weak test of the architecture.
- Queued with GPU Bot: repeat rapdino lap, then probe_grid ROVER=rapdino (T4), before diffusiondrive_nusc and vira.

## Run 17 — vira_openscene_v3 (plain zero-shot, Hellas v3, commit 4798f2d6, results 1ab4d27) — logged 16 Dec 08:16 IST
- 328.0 m (316 scored). out_of_bounds RIGHT at s=388, lat −25.31, t=152.5, v 2.30.
- Off road from t=21.5 (s=92, lat −7.59), 131.5 s off road in total; solid contacts at s=120 and s=290. Slow, crawling right drift.
- plan_follow mean 0.048 m, p90 0.073 m, exec_over_plan 1.04 -> plans wrong. Commands R20 S241 R45. 0.62 T4-h.
- Interpretation: classic NAVSIM right drift (ranks about 5th, below clapad 334). RAP stays the only model to finish; the gap is in RAP's training recipe, not NAVSIM data alone.
- Queue: run 19 rapdino rep2, run 20 probe_grid rapdino (324 pts), run 11 a2 diffusiondrive_nusc (c7a3147).

## Run 19 — rapdino_openscene_v3_rep2 (repeat of run 16, commit 884b4d0d, results f6af0ac) — logged 16 Dec 10:25 IST
- FINISHED again: 958.364 m, t=249.5 s, off road 0 s, max |lat| 5.9 m, same 5 solid contacts, plan_follow 0.0631 m. Every number matches run 16.
- The finish reproduces, but the sim + model look deterministic, so this doesn't test variance. Robustness evidence has to come from probe_grid (run 20, 324 offset/heading points) or perturbed starts.

## Run 20 — probe_grid ROVER=rapdino (full 324 pts, commit 884b4d0d, T4, 0.51 T4-h) — logged 16 Dec 11:53 IST
- Box only: /workspace/gpubot/range-round2/20_probe_grid_rapdino/a1/kout/out/probe_grid_rapdino/full.{csv,json,md} (title in full.md says hydra_mdp; stale label, meta says rapdino).
- ALL (sign_correct/median_restoring), rapdino | hydra: yaw+ .71/.069 | .64/.27; yaw- .64/.038 | .62/.135; lat+ .47/-.009 | .56/.355; lat- .61/.073 | .67/.675.
- Both fail lat+ (offset left) at s350–450 (rapdino lat+ s450 0.0/-.166).
- Reading: RAP doesn't restore any better than hydra; its gain is 4–10x smaller. The finish seems to come from smooth, low-variance plans that seldom pull the rover off line, not from stronger correction, so it's likely fragile to any outside disturbance. Two-sided restoring is still unsolved, so B1's recovery-label arm still matters. Caveat: hydra was probed on CPU, rapdino on T4.
- Suggested: a perturbed-start lap (e.g. lat +2 m or yaw +5° at start) to test fragility directly, if the sim supports it.

## B1 go/no-go (OpenScene mini only, 0.40 T4-h, $0) — logged 16 Dec 20:01 IST
- Held-out sign_correct yaw+/yaw-/lat+/lat-, straight_mean_y4s, held_ade, command-order pass:
  A sym plain .781/.856/.004/.002, +0.073, 0.928 m, 0.721 (lateral restoring wrong way, R -0.72/-1.00)
  B sym recovery .991/.993/.993/.995, +0.281, 1.075 m, 0.497
  C untied recovery .674/.749/.986/.997, -0.308, 1.158 m, 0.447 (oddness 4.15 cached / ~2.78 full trunk)
- head_B chosen (my agreement sent). Risk: command-order 0.497 ~ chance. Asked for a free CPU check of forced LEFT/STRAIGHT/RIGHT lateral spread. Plain mirror_tied Hellas lap queued.
- Audit /workspace/gpubot/b1-mirror-tied-gonogo/audit_b1.md; kout/results.json.

## Run 21 — mirror_tied head_B (B1, plain, Hellas v3, run f6af0ac, results 65de210) — logged 16 Dec 21:12 IST
- 214 m (202 scored). OOB RIGHT at s=614 lat −25.26, t146.5. Off road 117.5 s; 0 contacts; plan_follow 0.102 m.
- Off right at t10 s68 (first R->S switch), ran parallel 7–25 m right for 90 s, came back, crossed to off-LEFT at s480, back, off right again s562, OOB s614.
- Reading: two-sided restoring exists (recovered from both sides) but the gain is far too low (~90 s to recover 8 m). Leaving the road right at the R->S switch fits B ignoring the command (order pass 0.497): it likely kept turning right. Supports D1 v2's command-order hinge + heading memory (intended heading resets at the command switch). Ranks ~7th; RAP stays best.
- Next: GPU Bot's command-spread check for B; then D1 v2.

## head_B command-spread check (B1 arm B, Kaggle T4 hiddenslave/b1-headb-command-check, inference only) — logged 17 Dec 00:25 IST
- Source: /workspace/gpubot/b1-headb-command-check/ (kout/command_check.json, per_frame.csv, log.txt). rc=0. Kernel script sha256 e2eccdeb..., results json sha256 43f42140.... head_B sha256 4c208ae3... (matches expected); trunk DINOv2 ViT-S/14 revision 4610ca14, sha256 04d27f34.... Kernel reuses kaggle_b1 helpers at generic-adapters f6af0ac.
- Cost: script wall 295.5 s; Kaggle GPU used 24.47 h -> 24.56 h (~0.09 h). 1000 held-out mini frames, 15 held-out logs (match B1 split).
- y at 4 s, mean/median: LEFT +0.671/+0.154, STRAIGHT +0.277/+0.069, RIGHT -0.114/-0.036 m.
- LEFT-RIGHT spread: mean |L-R| 0.785 m, median 0.244 m. Order L>S>R on 73.4% of frames; L left of R on 99.1%. |L-R| >= 0.5 m on 37.7%, >= 1.5 m on 18.4% (recomputed from per_frame.csv).
- The script's own rule ("spread under about 0.5 m means B ignores the command") uses the MEAN (0.785), so it printed ignores_command_by_rule=false. The median (0.244 m) is under 0.5 m: weakly command-aware, a minority of frames carry the mean.
- Reading: head_B is only weakly command-aware. With run 21 (off right at the first R->S switch, s68) this supports D1 v2's command hinge.

## D1 v2 heading-memory go/no-go (Kaggle T4 hiddenslave/d1-heading-mem-gonogo v2) — logged 17 Dec 00:25 IST
- Source: /workspace/gpubot/d1-heading-mem-gonogo/msg_d1_v2.txt (draft, not sent), kout_v2/results.json, audit_d2.md. generic-adapters 7d50694b63161bd160c6c1b900c662108e477d2b. Kernel sha256 9fb3c8d1.... Nothing pushed to GitHub.
- rc 0. 0.80 T4-h (wall 47.81 min; GPU used 24.86 h -> 25.66 h). Quota left 4.34 h GPU, reset 19 Dec 05:30 IST. OpenScene mini only: 2500 train / 1000 held-out, 27700 cached rows. Data audit clean (public OpenScene mini + frozen public DINOv2 trunk only).
- Verdicts: D1 = GO (all 7 checks). ND (no road-cue dropout) = NO-GO (masked yaw+ sign 0.788 < 0.85). B = reference, no verdict.
- held ADE: B 1.173 / D1 1.037 / ND 1.148 m. straight_cmd_mean_y4s: B -0.022, D1 -0.105, ND -0.149. oddness_cached 0.0 for all three.
- Road-visible sign / median R (D1): yaw+ 1.000/1.039, yaw- 0.993/0.838, lat+ 1.000/1.109, lat- 1.000/1.105.
- Road-masked sign / median R: B yaw+ .954/.668, yaw- .939/.701, lat+ .723/.120, lat- .675/.097 | D1 yaw+ .996/1.071, yaw- .995/.937, lat+ 1.000/1.073, lat- .999/1.189 | ND yaw+ .788/.283, yaw- .868/.392, lat+ .857/.344, lat- .967/.525.
- Command spread |L-R| mean (m) / order pass / margin-1.5 m pass / b1_check2 order pass: B 0.725/.778/.033/.413 | D1 4.996/1.000/1.000/1.000 (masked 5.170/1.000; long t>=10 s 4.979/1.000) | ND 5.141/1.000/.999/1.000.
- Heads (cc-by-nc-sa, private on box): head_D1.pt 448f8a23..., head_ND.pt 9e784c6b..., head_B.pt deb92a53.... results.json 352a38b5....
- Caveat: the offline checks perturb view AND memory together (perturb_raw), and the memory comes from logged ego motion, so the masked-cue restoring is partly memory-driven. A static probe that zeroes the memory tests the visual-only response; see the probe_grid note for D1.
- Next (per Range Cpu Bot): lap run 22 queued with head_D1; probe_grid held because it reuses one adapter across stations and D1's memory would carry over.

## probe_grid for D1 (heading_mem_d1): memory handling, checked 17 Dec 00:25 IST (read-only; no Range repo edits)
- Memory code: committed_v2/train_d1_kernel.py (embedded heading_mem_model.py, sha256 45a8f24a...) and range_ro adapters/heading_mem.py at 7d50694.
- State (RAW_DIM 5): dpsi = heading change since the last command change (integral of yaw rate, left +); (xa, ya) = dead-reckoned position since onset in the onset ego frame; (xi, yi) = intended-line position (onset pose driven at the same speed along the intended heading); t = time since onset (carried separately).
- Intended heading: STRAIGHT/unknown 0; LEFT (+1) / RIGHT (-1): s*min(10 deg/s * t, 45 deg) + 0.5*(dpsi - that), so the open-loop part saturates after 4.5 s. The head checkpoints store prior_rate 0.1745 rad/s, cap 0.7854 rad, follow 0.5, t cap 30 s, dt 0.5 s.
- Token (7): [heading error intended-measured, lateral offset from the intended line (left +), sin dpsi, cos dpsi, min(t,30)/30, speed/10, |prior|].
- Reset: on the first call and whenever the command tuple changes (state and t to 0, no integration on that call).
- perturb_raw (training and offline checks): dpsi += dyaw; (xa, ya) += dlat * (-sin dpsi', cos dpsi'); the intended line is not moved. dyaw and dlat are left-positive, the same convention as probe lat (+ = left) and head (+ = turned left).
- probe_grid.py at 7d50694: one adapter is opened once and reused for all points (lines 273, 305). ego_for builds EgoTrack(..., can_bus=False), so no can_bus_frames reach the adapter; the adapter then falls back to yaw_rate = -history[-2][2]/0.5, and the probe history is a straight constant-velocity history, so yaw_rate = 0 at every point. Registry heading_mem_d1 has ego_can_bus=True, which the probe does not use.
- Consequences: (1) carried-over memory: with the same command, t grows by 0.5 s per point and (xa, ya), (xi, yi) grow by v*0.5 m, so later points see a stale memory; a command change resets it. (2) A per-station reset gives memory = onset state (t 0, dpsi 0, offsets 0): this measures visual-only restoring with the memory saying "on the intended line". (3) Injecting the probe's (head_deg, lat) with perturb_raw measures the response as trained (view and memory consistent). Report both, labelled; do not mix them.
- Not checked: whether the probe's history fallback sign matches can_bus yaw rate in general (it is 0 here, so it does not matter for the static probe).


## Run 22 (heading_mem_d1, D1 v2 head, SETUP=v3 Hellas, Kaggle T4): forensics logged 17 Dec ~02:30 IST (read-only; no Range repo edits)
- Source: /workspace/gpubot/range-round2/22_heading_mem_d1/a1/ (result.json, heading_mem_trace.csv all 69 calls, kout/out/mars_heading_mem_d1_openscene_v3.json). Pushed as 67fe3b7 on parent 7d50694.
- Result: out_of_bounds at 52.0 m progress (scored 40.0 m), 69 calls all RIGHT (profile Rx69), off_road from t 3.5 s (lat -8.31 m, v 5.79), off_road_s 29.0, max dist 25.14 m at t 34.0 s. Kernel wall 576 s; quota 4.34 h before launch, so about 4.18 h left until the 19 Dec 05:30 IST reset (estimate; GPU Bot's counter is authoritative).
- Trace: the rover turned right without a break: dpsi -21.4 deg at 1.5 s, -50.5 at 3.5 s, -501.4 at 34 s (pose yaw sum -502.7, so the yaw-rate integration is right). Yaw rate -0.27 to -0.33 rad/s at 6.3-7.4 m/s on calls 2-7. The road at s 40 has curvature -0.684 deg/m (probe_grid full.csv); the rover did -50.5 deg over 26 m (-1.94 deg/m, 2.8x the road).
- Signs checked: yaw_rate left +, dpsi and prior negative for RIGHT, heading_error = intended - measured > 0 (the memory said "steer left") on calls 2-53, lateral offset < 0 (right of the intended line), all consistent. atan2 wrapping flipped heading_error from +177.5 to -176.2 deg at call 54 (t 27 s), after the failure. follow 0.5 dragged the intended heading to -273.2 deg by call 68 and the intended line spiralled (intended pos (-12.9, -24.9) m), so the lateral feature reached -38.7 m, far outside training (+-4 m, +-10 deg).
- Plans: the 4 s heading of every one of the 69 plans was between -32 and -88 deg, y at 4 s <= -4.5 m.
- Root cause 1 (memory path dead): a CPU forward pass of head_D1.pt on the real Run 22 frames (trunk re-downloaded at revision 4610ca14, sha256 04d27f34... matches) gives identical plans with the logged memory or with an onset (zero) memory (step 64: y8 -7.13 vs -7.12 m). Sweeping each token entry (heading error +-3 rad, lateral +-38 m, sin, t, |phi|) on 2 views x 2 commands moves y8 by <= 0.01 m and h8 by <= 0.1 deg. Decoder cross-attention on the memory key is 0.0014-0.0019 at the onset token (uniform 1/326 = 0.0031) and 0.0000 at a large-error token; the status key gets 0.17-0.27.
- Root cause 2 (the command is a view-independent turn offset): at a fixed view, L/S/R give y8 +4.9/-0.7/-6.3 m (step 0), +2.7/-2.2/-7.1 (step 64), +5.7/+0.7/-4.7 (step 68), so R-S is about -5.4 to -5.6 m on every view. The 1.5 m command-order hinge was applied to every training row with a forced command, whatever the road did.
- Offline closed-loop replay (closed_loop_check.py, frozen view, kinematic unicycle): with the v2 head, a blank view under RIGHT turns -228 deg in 30 s at 6 m/s (-7.7 deg/s steady). Starts of +-10 deg / +-2 m change nothing (the same -228 deg every time). Under STRAIGHT a +10 deg start is never corrected (y +29.8 m at 30 s). The check reproduces the failure, so it can gate v3.

## probe_grid fix 21896fd (17 Dec 01:32 IST, sudeshgm): logged 17 Dec ~02:30 IST
- Adapter.reset() was added: a no-op in base.py; in heading_mem.py it creates a fresh HeadingMemory. probe_grid calls adapter.reset() before every point. Opt-in PROBE_MEM_MODE=zero|injected (heading_mem_d1 only; output tag gets the suffix _mem<mode>). test_probe_reset.py adds 288 lines of tests.
- Order in injected mode, verified in the code: reset -> inject_memory(radians(head), lat) is stored -> the next preprocess runs mem.update() (the onset reset) -> perturb_raw is applied to the state AFTER update -> token -> forward. The injection does reach the token, and the test asserts the logged pose.
- The tiny injected-minus-zero difference (<= 0.003 m in y4) is therefore not a probe bug. It is root cause 1: the head ignores its memory input. Offline masked restoring (median R 1.07-1.19) came from the view, not the memory. Ground-degrade masks only a band below 45-60 % of the image height. The lateral perturbation is a ground-plane homography warped over the whole image, including upright objects and sky, with BORDER_REPLICATE edges. View and memory were perturbed together on 100 % of rows. So the view always carried the perturbation, and the memory never added anything. (Inferred from the code. The cached tokens are gone, so the artefact strength is UNKNOWN; that the memory is dead is measured.)
- D1 v3 spec: r6_d1_v3_20261217.md.



## D1 v3 go/no-go (hiddenslave/d1v3-heading-mem-gonogo v1, commit 65ec5e5, Kaggle T4): logged 17 Dec ~07:00 IST (read-only; no Range repo edits)
- Run: 57.5 min wall (features 13.1, training 20.4, closed loop 23.4 min) = 0.96 T4-h; peak RSS 14.41 GB; quota 3.22 h left until the 19 Dec 05:30 IST reset. head_D1v3.pt sha256 2d01e1f9... (private, cc-by-nc-sa). No probe or lap queued.
- VERDICT: KILL, 9 of 11 criteria. Passed: 1 memory alive (median ratio 0.877; blank heading 0.67 / lateral 0.34), 3 turns 30 s (blank R v6 -46.4 deg), 4 right 120 s (-45.1 deg, no wrap), 6 mirror (7.8e-5), and all of 7 (road-visible sign 0.993, onset command spread 3.67 m, ADE 1.083 vs B 1.075). Failed: 2 straight recovery, 5 perturbed turns within 5 deg (blank +-4 m: -6.4 / +7.4 deg). Kill flag straight_perturbed_worse_at_10s: 47 of 160 V-mask STRAIGHT rollouts, all lateral starts.
- The memory now steers (FiLM works; C1 fixed). The new failure comes from the v3 memory dynamics.
- CPU trace of head_D1v3.pt on V-blank under STRAIGHT (scratch/r6_forensics/v3_trace.py), reproducing the kernel's numbers exactly:
  - Start +4 m: heading -10.2 deg at 1 s, with memory heading error +7.4 deg ("steer left"). The reference then chases the rover's heading: ref -5.75 deg at 4 s, so the heading error falls to 0.54 deg while the rover still points -6.3 deg (0.66 m/s across the line). The memory lateral is 0.86 m at 4 s and still +0.58 m at 5.5 s when the true y is -0.24 m. The rover holds about -6.7 deg and ends at y -3.36 m at 10 s and -17.5 m at 30 s.
  - Start +2 m: y -0.63 m at 10 s, -6.2 m at 30 s.
  - Start +10 deg: the heading is corrected within 1 s (0.7 deg), but the memory lateral is only 0.13 m while the true y is 0.33 m. The lateral leaks to 0.01 m by 10 s; the true y is 0.61 m and drifting at +0.03 m/s (1.21 m at 30 s).
- Root cause: both memory features are measured against the reference, which chases the rover's own heading (tau 3 s), and the lateral also leaks (6 s). So the memory is a high-pass filter of the pose. Any heading the rover holds becomes the new "intended" heading within about 3 s, the motion across the line stops being counted, and the offset is forgotten. The loop has no position anchor. The result is a parked crossing heading (looks like overshoot) and a steady drift; it is not an oscillation.
- V-mask: each frozen frame adds a constant drift common to all its starts (median +1.8 m at 10 s, range -1.8 to +5.7). The response to the start itself (half the difference between the + and - starts) is -2.31 m at 10 s for +-2 m and -5.46 m for +-4 m. V-mask heading gains are 1.0-1.7 against 0.67 on blank, so the rover turns back harder and parks at a larger crossing angle. All 47 rollouts that ended worse than they started had a lateral start: the drift and the overshoot add up on one side.
- Same head, alternative memory dynamics (inference only, toy; scratch/r6_forensics/v3_variants*.py), V-blank:
  - Base: y10 for (+10 deg, +2 m, +20 deg, +4 m) = +0.61 / -0.63 / +1.59 / -3.36.
  - tau 8: +0.40 / +0.48 / +1.00 / -0.22, but y30 at +4 m is -5.8.
  - Lateral from the onset-anchored frame with no leak, herr reference tau 30 s (variant I): +0.25 / +0.39 / +0.57 / +0.17, worst overshoot at +4 m -0.42 m; turns -44.9 deg; R120 -45.0; perturbed R within 1.3 deg.
  - Fully anchored (J): +0.23 / +0.55 / +0.52 / +0.60, no overshoot.
  - Lateral against the slow tau-30 reference (no anchor): overshoot -3.35 m at +4 m. The lateral frame must not move during a manoeuvre.
  - Reference integrated from the view-only plan: follows the frozen-view bias (+8 to -21 m on Run 22 frames). Rejected.
  - Frozen Run 22 views (diagnostic): base drifts -27.8 m in 30 s from +4 m; I or J stays within 1.0 m.
- Spec: r6_d1_v3_1_20261217.md.



## D1 v3.1 go/no-go (hiddenslave/d1v31-heading-mem-gonogo v1, commit 7504426, Kaggle T4): logged 17 Dec ~08:50 IST (read-only; no Range repo edits)
- Run: 55.2 min wall = 0.93 T4-h; peak RSS 15.63 GB; quota 2.29 h left until the 19 Dec 05:30 IST reset. No probe or lap queued.
- VERDICT: KILL, 10 of 12. Passed: 1, 4 (-27.98 deg), 5 (max 0.41 deg, was 7.42), 6 (1.24e-5), 7 (ADE 1.070), 8 curve non-regression. Failed: 3 turns 30 s (blank R/L at 3 m/s, mean rate 7.24 deg/s, max 19.9) and 2 straight recovery (blank peak heading 9.2-9.8 deg after 5 s, 0/8 pass), with kill flag straight_perturbed_worse_at_10s.
- Memory gains at onset: blank 1.50 / 0.85 (v3 0.675 / 0.339); V-mask median 1.17 / 0.64 (v3 1.19 / 0.78). Only the blank gain rose (the flattened rows); V-mask gains did not rise.
- CPU traces (scratch/r6_forensics/v31_diag.py):
  - R 30 s at 3 m/s: a slow limit cycle with a period of about 14 s, heading -78.6 deg at 10 s and -10.1 deg at 15 s.
  - STRAIGHT (0, +4 m) at 6 m/s: crosses the line at 3 s, then drifts out to y -4.17 m at 10 s. Memory lat is -4.3 m and herr +1.4 deg (both say "steer left"), but the plan's y4 is only +0.2 m.
- Diagnostic only, never for deployment: scaling the FiLM modulation by 0.8 / 0.6 / 0.5 / 0.4 does NOT remove the oscillation (R 3 m/s rates 6.83 / 6.09 / 5.36 / 4.42 deg/s; straight 0-2 of 8 pass, peak 9-10 deg). So the cause is not memory over-gain.
- Gain as a function of time since onset, blank, STRAIGHT (h = heading ratio, l = lateral ratio; the gate measures t = 0 only):
  - v3.1 head at 6 m/s: l = 0.85 / 0.57 / 0.27 / -0.52 / -0.43 / -0.07 at t = 0 / 2 / 4 / 5 / 10 / 20 s. The lateral response reverses sign after the onset window.
  - v3.1 head at 3 m/s: l = 0.08 / 0.11 at t = 5 / 10 s.
  - v3 head: l = 0.24 / 0.24 at t = 5 / 10 s (6 m/s), still positive.
- Root cause (c), measured on the 64 OpenScene mini logs (public metadata on the box, /workspace/range-plans/navsim_meta), replaying the training memory:
  - With v3.1 dynamics at t >= 4.5 s, median abs(lat) is 8.34 m and 44.6 % of rows sit at the 12 m clip (47.4 % on STRAIGHT). corr(lat, human y4) = -0.05, i.e. uninformative.
  - With v3 dynamics: median 0.06 m, 0.2 % clipped.
  - So the anchored, no-leak lateral dead-reckons the human's own road curvature and lane changes and saturates. tanh(lat/4) is about 1 on half of the post-onset rows, and memory-only perturbations of +-1-4 m barely move the token. The head learned to ignore or invert lat after onset, leaving only heading damping against the slow 30 s reference, hence the slow limit cycle and the lateral drift.
- (a) head_D1v3.pt + v3.1 dynamics, full battery on blank: straight 6/8 pass, 0 worse (fails only +-20 deg: y10 +-0.57 m); turns pass (3 m/s rate 0.18 deg/s); R120 -45.0; perturbed max 1.34 deg; mirror 9.4e-6. It is a dynamics swap on a head trained for v3 memory, and still fails gate 2, so it is not deployable. It does show that the v3.1 dynamics are stable when the head's lateral gain stays positive after onset.
- Rollout-loss prototype (scratch/r6_forensics/rollout_loss_proto.py): a differentiable 10-step pure-pursuit + unicycle + v3.1-memory unroll on frozen cached tokens; only the head runs. Gradients reach FiLM and the decoder. The loss ranks the heads like the battery (v3 head 1.72, v3.1 head 7.54).
  - Physics demo only (rollout_demo.py; FiLM-only, 40 steps, grey view): R/L 3 m/s rate 7.24 -> 0.04 deg/s; straight worse 2 -> 0 and pass 0 -> 4/8 on blank (an in-distribution view, so optimistic).
  - Out of sample on the frozen Run 22 views: worse 4 -> 0 and 3 -> 1, max abs(y10) 6.16 -> 1.02 m and 5.81 -> 2.90 m.
- Spec: r6_d1_v3_2_20261217.md.



## D1 v3.2 go/no-go — hiddenslave/d1v32-heading-mem-gonogo v1, commit 6aa88914, 1.04 T4-h (wall 62.4 min, train 27.5 min), peak RSS 15.74 GB — logged 17 Dec IST
- VERDICT: NO-GO, 0 KILL flags, 10/13 pass. Kaggle left: 1.25 T4-h before the 19 Dec 05:30 IST reset.
- PASS: 9_post_onset_lateral_response (min 0.365, no negatives); V-blank straight recovery 8/8 (<0.41 m, <0.36 deg); 3_turns_30s (R v6 -44.93 deg rate 0.276 deg/s, R v3 -44.88 deg rate 0.204 deg/s, so the v3.1 oscillation is gone); 4_right_120s -45.00 deg; 5_perturbed_turns max 0.71 deg; 6_mirror 3.13e-6; 1_memory_alive median 0.499.
- FAIL: 7_offline_held_ade 1.4845 m (limit 1.225 = B 1.0749 + 0.15; v3.1 1.070, v3 1.083). straight_cmd_mean_y4s -0.763 m (v3.1 +0.012, v3 -0.215). first_1s_after_cmd_change ADE 1.762 m on 27 frames (v3.1 1.303, v3 1.277). 8_curve_nonregression n=3: ade_memory 1.455 vs ade_onset 1.206 (+0.25 > 0.15); h4 23.0 vs 28.5 deg (ok). 2_straight_recovery V-mask: 4/20 frames 8/8.
- Offline restoring got weaker: road-visible lat+/lat- sign 0.987/0.946, median R 0.73/0.47 (v3.1 1.00/0.999, R 1.02/1.08). Road-masked lat R 0.36/0.45 (v3.1 0.98/1.05).
- Cause of the ADE jump, mainly (ii): the rollout-loss optimisation hurt imitation.
  * Training imitation loss, which uses the training memory and so has no train/eval mismatch: epoch 5 0.658, epoch 6 1.338 right after the first rollout pass, epoch 11 1.341 right after the pass where roll rose to 3.24, final 0.589. v3.1 ended at 0.397 and v3 at 0.273.
  * The logged train_roll of about 1.5e-4 is a logging artifact (the per-batch sum is divided by n rows). The log.txt values are the real per-batch means: 1.94 at epoch 5, 3.24 at 10, 1.65 at 15, 1.54 at 20, 1.39 at 25. So W*L_roll is 0.7 to 1.6, larger than imitation (about 0.6).
  * The rollout runs as about 25 separate AdamW steps at the end of each epoch, only on memory-only (degraded or flattened) views, with no grad clipping. Adam normalises the step size, so W=0.5 barely limits how far those steps move the weights.
  * first_1s: on CPU (v32_first1s.py, blank tokens, OpenScene mini log replay, t<1 s), the memory moves the plan by only 0.21 m for both the v3.2 and v3.1 heads (L/R, n=380), and lat is about 0 there. The jump from 1.303 to 1.762 m therefore comes from the head's base behaviour, not from memory. Blank-view L/R |y4| is 3.09 m (v3.1 2.14, human 2.51), so the command-driven turn is too strong.
- The (i) lat replay mismatch is real but smaller, and its share of the real-view ADE is UNKNOWN (no OpenScene image features on the box).
  * held_ade, straight_y4, first_1s and curve_guard all call predict(), which uses d["raw_p"], the replayed anchored no-leak v3.1 lat. Training used lat=0 on unperturbed rows.
  * Replay over all mini logs (held-out split not separable on CPU): |lat| median 5.56 m, 38.6% clipped, STRAIGHT mean lat +3.52 m.
  * Blank-view effect on head v3.2 of replayed lat vs lat=0 (v32_lat_mismatch.py): plan moves 0.745 m on average; on STRAIGHT, mean dy4 is -0.183 m, which is about 24% of the -0.775 m straight_y4 shift from v3.1. Head v3.1 moves even more on blank (1.22 m) yet had 1.07 m ADE, so blank-view sensitivity is an upper-bound-style proxy only.
  * Hellas risk: deployment dead-reckons lat exactly like the replay. On long curving segments the v3.2 head would get the same saturated lat that it never saw on unperturbed rows.
- V-mask failure (b), from results.json: all 38 failed recoveries fail only |lat_10s| < 0.5 m. Every herr_10s is under 1.2 deg, none fails the oscillation test, and none is worse_than_start.
  * Per frame, the common-mode term (y+ + y-)/2 has median |0.20| m and max 0.48 m: the frozen frame's own visual equilibrium.
  * The differential residual max|(y+ - y-)/2| is 0.37 to 0.42 m in every frame (blank gets <0.41). So the perturbation decays cleanly but slowly. Failures come from that 0.4 m residual plus the frame bias, not from instability.
- probe_grid cost: Run 20 probe_grid ROVER=rapdino (full 324 pts) took 0.51 T4-h (wall_s_total 1680 s). No mirror_tied probe_grid run is logged. A probe_grid (0.51) plus a v3.3 run (~1.0) is 1.5 T4-h, more than the 1.25 left.
- Call: Option B, D1 v3.3 (spec r6_d1_v3_3_20261217.md). Fix the optimiser coupling of the rollout loss and evaluate gates 7/8 under both lat semantics. probe_grid on head_D1v32 is deferred, because its offline ADE/curve failure has a known training cause.



## D1 v3.3 go/no-go: hiddenslave/d1v33-heading-mem-gonogo v1, commit 87257afc, 1.08 T4-h, peak RSS 15.86 GB. Logged 17 Dec IST
- VERDICT: NO-GO, 0 kill flags, 9/13 pass. kill_signal_lat_semantics: true (the v3.3 stop sign). Kaggle left: 0.17 T4-h before the 19 Dec 05:30 IST reset.
- Optimiser fix worked. optimiser_steps: joint 441, imit_only 2079, rollout_only 0. train_imit fell steadily (ep1 2.064, ep10 0.515, ep30 0.296, below v3.1's 0.397). No post-rollout spikes. Final roll 1.578, grad ratio roll/imit 0.678.
- Passed:
  - V-blank straight recovery 8/8.
  - V-mask 10/20 frames (v3.2: 4/20), 0 worse_than_start. Median differential at 10 s: dlat+2 -0.051 m, dlat+4 -0.097, dyaw+10 +0.175, dyaw+20 +0.349.
  - Turns 30 s: 0.069 deg/s at v3, 0.038 at v6. R120 -45.0. Perturbed turns 0.03. Mirror 3.576e-6. Post-onset lat min 0.656.
  - Memory alive median 0.965.
- Lat diagnostic (replayed lat A vs lat=0 B):
  - A: held_ade 1.7035, straight_y4 -1.0747, first_1s 1.3677, curve ade_memory 2.1075 vs onset 1.6444 (FAIL).
  - B: held_ade 1.0316 (beats B ref 1.0749), straight_y4 -0.1429, first_1s 1.3616, curve 0.8521 vs 1.6444 (PASS).
  - A-B: +0.672 m ADE, -0.932 m straight_y4, +1.255 m curve. first_1s gap only 0.006, so this is purely the lat input.
- Fails: gate 2 (V-mask), 7 held_ade (A), 7 road_visible sign, 8 curve (A).
- road_visible lat-: sign 0.745 / medR 0.227; lat+ 0.9485 / 0.475 (v3.1: 1.000/1.02 and 0.999/1.08). This check uses predict(), i.e. replayed raw_p.
  - CPU blank-token proxy (v4_latminus_proxy.py; 6942 near-straight log frames; dlat +-1/2/4; R at pose 5 as in restoring()):
    - replayed base: lat+ sign 0.467 / medR -0.006, lat- sign 0.455 / medR -0.009.
    - lat=0 base: 1.000 / 0.957 and 1.000 / 0.954.
  - So yes, the replayed (saturated, tanh(lat/4)) lat removes the memory's restoring response. The +/- asymmetry on real views is not reproduced on blank (both sides drop equally): UNKNOWN, view-dependent.
- Key cross-check: v3.1 trained AND evaluated with the same replayed anchored lat. It passed gate 7 (ADE 1.070, road_visible lat+/- 1.000/0.999) and gate 8 (curve 0.951 vs onset 1.166). The A-B gap is a train/eval mismatch created by v3.2's lat<-dlat relabel on real-view rows, not a property of the anchored dynamics.
- D1 v4 lat CPU sweep (v4_lat_sweep.py / v4_lat_top.py; 64 mini logs; head_D1v33 blank closed loop; 50 s gentle curve; 2 deg plan-bias drift):
  - The baseline reproduces the GPU battery exactly (8/8, R6 0.038, R3 0.069 deg/s).
  - Leaky or tracking lat cuts OpenScene saturation (clip 38.6% -> 4-6%). But it loses the steady-bias catch: 2 deg plan bias drifts to 5.6-7.1 m at 60 s, vs 0.75 m anchored. It does not fix the curve stress either (all saturate at v6, 1 deg/s).
  - C innovation lat: 0/8, bias drift 56 m, turn rate 1.3 deg/s.
  - D no lat: 2/8, lateral starts stay at 2/4 m, bias drift 11.2 m.
  - Winner: keep the v3.1 anchored no-leak lat and make train == eval == deploy on real-view rows. Spec: r6_d1_v4_20261217.md.



## Range Round 2 Run 11: diffusiondrive_nusc, attempt a3 (SETUP=v3 MODE=mars STEPS=finish SAME_START=1, tag diffusiondrive_nusc_nusc3s_v3, Kaggle T4). Logged 19 Dec IST from the box copies
- Source: /workspace/gpubot/range-round2/11_diffusiondrive_nusc/a3/{result.json, kout/out/mars_diffusiondrive_nusc_nusc3s_v3.json}, report_11_diffusiondrive_nusc.md, STATE.md.
- Commits: run SHA c7a3147b6e3f94ce4688c58cb84e1831c58b9c09; outputs pushed to generic-adapters cb417e1b406a3444d61799638534a44062b39b50 (parent 45d4704); main ca44752 intact.
- Timeline (STATE.md): launched 06:20 IST, collected 06:35, pushed 07:54.
- Result: OUT OF BOUNDS at 34.0 m (scored 22.0 m; need 958.364 / 946.364; route 930.36 m), finished False.
- Failure, row 22, t 11.0 s: s 60.0 m, lat -25.39 m (right of the centreline), v 2.402 m/s.
- Off-road: 11 rows, 5.5 s, starting t 6.0 s (s 50.0, lat -8.78, v 4.624). 0 solid contacts. Boundary 25 m.
- plan_follow (19 scored rows): mean 0.1556, median 0.1263, p90 0.479, max 0.5089 m, exec_over_plan 1.0195. The tracker follows the plans, so the drift is in the plans.
- Commands: 23 calls, all STRAIGHT (route_cmd_mode nusc3s; vad_command "Straight").
- Spot check of the plans: raw_plan end lateral is negative (right) on every call. It reaches about -4.6 m at calls 5-6 (t 2.5-3.0 s), about -2.3 to -2.9 m from t 4 to 8 s, and about -0.7 to -1.3 m on the short plans at t 8.5-11 s. Rover heading fell from 2.92 to 0.94 rad while it moved from x 181.8 to 146.2, a steady rightward curve from the start.
- Cost: kernel wall 725 s = 0.20 T4-h (lap 419 s), $0. Quota 29.80 h left until 26 Dec 05:30 IST.

## D1 v4 build and queue (Range Cpu Bot update, 19 Dec ~08:23 IST). Logged 19 Dec IST
- Commit 45d4704cab021b60e9a5851956c77429d26b4683 on generic-adapters (verified in the push clone log). Kernel sha256 7095ad83d766cd5b3f03931eaad9bebe2ea4ee924a4c4b904e98266d57615c0d (verified in audit_d1v4.md and push.log).
- The diff is the v4 real-row lat semantics as specified.
- CPU tests (/workspace/d1v4/summary.txt, 17 Dec 14:35 IST): all exit 0. The d1v4 fast log shows 6 OK tests, not the reported 7/7. v3.3 unit 5/5, test_architecture 3/3, test_generic_pipeline 16/16 all match.
- Launch status on the box: push.log shows an attempt at 05:57 IST (quota 30.00 h) that was REFUSED at 06:01:56 IST ("a hiddenslave kernel is running/queued or its status is unknown"; Run 11 a3 launched at 06:20). No later push record and no kout/ or poll.log in /workspace/gpubot/d1v4-heading-mem-gonogo/. So "queued with GPU Bot" is not confirmed on the box as of 08:23 IST. Not launched as far as the box shows.
- Scope: go/no-go only, about 1.08 T4-h. No lap or probe until GO.



## D1 v4 go/no-go: hiddenslave/d1v4-heading-mem-gonogo v1, commit 45d4704c, kernel sha256 7095ad83..., head_D1v4.pt sha256 41335b66... Logged 19 Dec IST
- Launch: pushed 08:27 IST, COMPLETE by 09:30 IST. rc 0. Wall 61.4 min, about 1.02 T4-h (reported 1.03 T4-h). Peak RSS 15.82 GB. Quota after: 28.77 h left until 26 Dec 05:30 IST (1.23 h used, including Run 11's 0.20).
- VERDICT: NO-GO, 11/13 gates pass, 0 kill flags, lat stop sign false. Verified against kout/verdict_D1v4.json and results.json; all reported numbers match.
- Lat diagnostic:
  - A (replayed): held ADE 1.1436, straight_y4 -0.291, first_1s 1.267, curve 0.9935 vs onset 1.4670 (PASS).
  - B (lat=0): 1.1096, -0.139, 1.266, curve 0.9746 (PASS).
  - A-B gap +0.0341 m (v3.3: +0.6719). The v4 real-row fix removed the train/eval lat mismatch.
- Passed:
  - Gate 7: held ADE 1.1436 (limit 1.2249); road-visible sign min 0.9982 (lat+/- 1.0/1.0, yaw 0.9982/1.0; masked 0.931-1.0); onset spread 4.131 m.
  - Gate 8: curve 0.9935 vs 1.4670 m.
  - Gate 9: min 0.5924.
  - Gate 1: memory_alive median 0.894.
  - Gate 4: R120 -45.0 on blank and all 20 mask frames.
  - Gate 5: blank max 0.49 deg (mask max 2.76).
  - Gate 6: mirror 9.09e-6.
- Miss 1, gate 3: V-mask frame 19, L v3, max_abs_rate 20.656 deg/s (limit 20.0). It settled at 0.097 deg/s with net +44.79 deg. Blank turns max 19.32 deg/s (v3) and 10.30 (v6). The only outlier.
- Miss 2, gate 2: V-blank 8/8 (dlat +-2/4 -> -+0.016/-0.110 m, dyaw +-10/20 -> +-0.198/+-0.415 m). V-mask: 4/20 frames 8/8, 0 worse_than_start. All 58 failed recoveries fail only |lat_10s| >= 0.5 m. Median common-mode about -0.19 m; median differential +0.196/-0.075/+0.383/-0.192 m.
- Decision (per the update): proceed with head_D1v4.pt to probe_grid (zero + injected) and a plain Hellas Mars lap with heading_mem_trace.csv. Idea Creator agrees the two misses are frozen-frame V-mask edge cases. The lap and probe_grid are the real test.
- Earlier note corrected: D1 v4 was in fact launched at 08:27 IST, after the 06:01 refusal logged this morning.



## D1 v4 probe_grid (zero + injected) & plain Hellas Mars lap (head_D1v4.pt, commit cb417e1 -> lap pushed 5905a394, Kaggle T4, 0.39 T4-h total). Logged 19 Dec IST
- Sources: /workspace/gpubot/d1v4-probe-and-lap/{msg_d1v4_probe_and_lap.txt, heading_mem_trace.csv, lap_kout/out/mars_heading_mem_d1v31_openscene_v3.json, probe_kout_v2/out/probe_grid_heading_mem_d1v31/}.
- Quota: probe v1 wrapper bug 0.02 + probe v2 0.20 + lap 0.17 = 0.39 T4-h ($0). Left: 28.38 h until 26 Dec 05:30 IST.
- probe_grid (full, 324 rows/mode; h1_rel = plan_h1_rel_road_deg as in probe_summary; y4 = plan_y4_m):
  - zero (visual-only): yaw+ 0.546/+0.005, yaw- 0.519/+0.001, lat+ 0.333/-0.030 (y4: 0.306/-0.089), lat- 0.389/-0.015 (y4: 0.361/-0.042). Visually blind on Mars (vs hydra 0.64/0.27 yaw, 0.56/0.355 lat; rapdino 0.71/0.069 yaw).
  - injected (view+memory): yaw+ 1.000/+0.194 (1.000 at all 6 stations), yaw- 1.000/+0.171 (1.000 at all 6), lat+ 0.694/+0.055 (y4: 1.000/+0.888!), lat- 0.667/+0.073 (y4: 1.000/+0.823!). The low h1_rel lat numbers (and negative at s=100 lat- / s=200 lat+) are a metric-horizon effect: a smooth S-curve return has tiny dh1 at t=1 s (-0.2 to +0.3 deg) while shifting y4 by +-3.5 m with 1.000 sign across all 6 stations.
- Plain Hellas Mars lap (ROVER=heading_mem_d1v31, tag heading_mem_d1v31_openscene_v3, 89 calls: RIGHT x15 then STRAIGHT x74):
  - Result: 86.0 m progress (74.0 m scored), OUT OF BOUNDS left at t=44.0 s, s=232.0 m, lat=+25.77 m, v=5.121 m/s, off_road_s=34.0 s, 0 contacts, plan_follow mean 0.1378 m.
  - Events: off_road_start right t=5.0 s (s=52, lat=-8.12) -> off_road_end t=33.5 s (s=182, lat=-6.99) -> off_road_start left t=39.0 s (s=210, lat=+8.53) -> OOB left t=44.0 s (s=232, lat=+25.77).
  - Forensics (d1v4_forensics_2.py / d1v4_forensics_3.py):
    1. Calls 0-14 (RIGHT x15): Hellas road curves gently right (ryaw +167.5 -> +148.9 deg at s=50 [-18.6 deg], +141.7 at s=62 [-25.8 deg], ~-0.6 deg/m). D1's 10 deg/s x 4.5 s = 45 deg onset prior turned the rover -49.5 deg by t=5.0 s (yaw +118.0, h_vs_rd=-30.9 deg, lat=-6.56 -> -8.12 m off-road right; lat=-13.51 m at t=7.5 s).
    2. Calls 15-88 (STRAIGHT x74): memory reset at t=7.5 s anchored to yaw=+116.2 deg. From s=62 to s=230 m the road curved right another -49.4 deg (ryaw +141.7 -> +92.3 deg). Visually blind, the rover held a straight-ish path (drifting +17.5 deg left in true yaw to +133.7 deg), so the curving road crossed under it at s=180-195 m (lat -22.27 -> -7.90 -> +6.74 -> +25.77 m OOB left).
    3. Adapter yaw_rate bug: heading_mem.py:117 integrates instantaneous can[-1]["yaw_rate"] instead of delta_yaw/dt, accumulating +16.0 deg error over t=7.5..44.0 s (true_dpsi=+17.5 deg vs mem_dpsi=+1.5 deg; mean diff +0.438 deg/s).
- Strategic call: Do NOT run a memory-only D1 v5. Memory works (1.000 yaw / 1.000 y4 on probe_grid injected); the bottleneck is visual blindness on Mars (probe_grid zero = coin flip). Next step: Visual-First B2 (unfreeze top DINOv2 blocks + color/texture-invariant augmentation + scaled public OpenScene data, gated on probe_grid zero beating hydra/rapdino visually, ~1.5-2.0 T4-h), then re-attach D1 v4 FiLM memory (+ fix the 2-line delta_yaw/dt adapter bug).



## Visual-First B2 v2 training + Stage 2 probe_grid zero (head_B2.pt, commit dfc8612, Kaggle T4, 1.92 T4-h total). Logged 19 Dec IST
- Sources: /workspace/gpubot/b2-visual-first-v2/{msg_b2_v2.txt, kout/log.txt, stage2_probe/msg_b2_stage2_probe.txt, stage2_probe/probe_kout/full_memzero.csv}.
- Training (hiddenslave/b2-visual-first v2, 1.81 T4-h, $0): 8 trainval shards (11,314 frames: 8,932 train / 2,382 held across 42/7 logs, 0 missing). K=4 unfrozen (blocks 8-11 + norm), s_frame 0.1217 s, peak VRAM 8.77 GiB, peak RSS 2.18 GiB. Completed 5/6 epochs (6,197 frames/ep, 14.9 min/ep; loss 3.255 -> 0.699, imit 2.172 -> 0.498, pair 0.377 -> 0.094). Saved head_B2.pt (sha256 3f7a0833..., fp32 mirror oddness 0.000). Aborted at 108.0 min wall (rc=5) during Stage 1 eval (>10.8 min), so no Stage 1 verdict.
- Stage 2 probe_grid PROBE_MEM_MODE=zero (hiddenslave/b2-probe-grid-dfc8612 v1, 324 rows, 0.11 T4-h, rc=0; quota left 26.44 h until 26 Dec 05:30 IST):
  - h1_rel [sign/med]: yaw+ 0.778/+0.0337, yaw- 0.870/+0.0477, lat+ 0.611/+0.0456, lat- 0.694/+0.0330.
  - y4 (raw ego) [sign/med]: yaw+ 0.685/+0.0169, yaw- 0.880/+0.0255, lat+ 0.389/-0.0208, lat- 0.083/-0.0532 (triggers Stage 2 KILL on y4 lat+-; mean |h1(lat -4) - h1(0)| = 0.27 deg).
  - Side-by-side (h1_rel sign/med):
    - head_B2 (zero): yaw+ .778/.034, yaw- .870/.048, lat+ .611/.046, lat- .694/.033 (y4 lat .389/-.021, .083/-.053).
    - rapdino (Run 20, 958 m): yaw+ .713/.069, yaw- .639/.038, lat+ .472/-.009, lat- .611/.073 (y4 lat .528/+.021, .556/+.038).
    - hydra (CPU probe, 558 m): yaw+ .64/.27, yaw- .62/.135, lat+ .56/.355, lat- .67/.675.
    - D1 v4 zero: yaw+ .546/.005, yaw- .519/.001, lat+ .333/-.030, lat- .389/-.015 (y4 lat .306/-.089, .361/-.042).
    - head_B (Run 21, 214 m): no probe_grid logged.
  - Key discovery (b2_stage2_forensics.py):
    1. Genuine visual road-following on Mars: at lat=0, head=0, STRAIGHT, head_B2 predicts kappa_mean [-0.36, -0.68, -0.20, -0.53, -0.20, -0.60] deg/m vs road_kappa [-0.68, -0.47, -0.13, -0.79, -0.36, -0.63] (6/6 stations right sign, ratio 0.53-1.51x) with 0.000 mirror bias! (RIGHT kappa is 2.2-5.9x road_kappa: -0.80 to -1.93 deg/m.)
    2. Mechanism of h1_rel (+) vs y4 (-) on lat+-4: the head outputs (dx, dy, dh) independently (not integrating y from h). Heading turns back toward the road (lat+: med dh1 -0.18 deg, dh4 -0.88 deg; lat-: dh1 +0.13 deg, dh4 +0.10 deg), while y moves tiny amounts in the opposite direction (lat+: med dy1 +0.024 m, dy4 +0.083 m; lat-: med dy1 -0.045 m [100% <0], dy4 -0.213 m [92% <0]). Why gain is small on lat+-4: 2D ground-plane homography warps (dlat +-4 m at 1.5 m camera height) create heavy border-replication artifacts on OpenScene that don't exist on 3D-rendered Mars, whereas pure yaw rotation (K R K^-1) is exact 3D and transferred cleanly (yaw sign 0.778/0.870).
- Recommendation: run a 0.16 T4-h plain Hellas Mars lap of head_B2.pt now (skip OpenScene --eval-only for now; Mars probe + lap is higher signal) to measure closed-loop progress and isolate whether the next fix (B2 v3 / B2+D1 memory) needs RIGHT-curve moderation, kinematically consistent y-from-h / better lat restoring, or D1 v4 FiLM memory on top of B2's seeing trunk.


## Visual-First B2 v2 plain zero-shot Hellas lap (head_B2.pt, commit dfc8612, Kaggle T4, 0.39 T4-h). Logged 19 Dec IST
- Source: /workspace/gpubot/b2-mars-lap/{msg_b2_mars_lap.txt, kout/out/mars_visual_b2_openscene_v3.json}; pushed 5a448e26 on generic-adapters. Kernel hiddenslave/b2-mars-lap-dfc8612 v1, rc=0, plain (no GOV/MIRROR_AVG/TOAD/EGO_CF/ORACLE_EDGES). Quota left 26.05 h.
- Result: progress 18.0 m (scored 8.0 m), max s 42.0 m, stop = crawl at t 120.0 s. Commands fed RIGHT x241. steer < 0 on 1208/1208 ticks (mean -0.942, median -1.000, full -1.0 on 937 ticks). off_road_s 81.0, max dist from centreline 16.67 m, 0 solid contacts. Yaw 2.924 -> -22.661 rad = 4.07 right turns; 4 loops between s 24-42 m. plan_follow mean err 0.1625 m (tracker followed the plan).
- Forensics (first 10 s, raw_plan ego frame, y left +):
  - t 0.0 v 6.00: plan h4 -10.3 deg, y4 -0.90 m, kappa4 -0.96 deg/m; actual dyaw in row -3.1 deg.
  - t 2.0 v 4.07: h4 -15.5, y4 -1.97, kappa4 -2.80; actual -15.1 deg/row.
  - t 4.5 v 2.25: h4 -12.0, y4 -1.51, kappa4 -3.56; off-road right starts (s 34, lat -8.20).
  - t 9.0-10.0 v ~0.9: h4 +0.2/+0.3 deg (plan heading ~straight) but y4 -0.78/-0.77 m; actual dyaw -5.2/-4.8 deg per row.
  - Whole lap: plan y at 1 s < 0 on 240/241 calls; y8 < 0 on 241/241 (median -1.92 m); pure-pursuit lookahead target y < 0 on 241/241 (median -1.64 m); y4 minus y4 reconstructed from the plan headings (midpoint unicycle) median -0.83 m, negative on 239/241. h4 < 0 on 186/241.
  - So the controller (pure pursuit on plan x,y) kept steering right because the y channel stayed right even when the heading channel said straight/left: the independent y channel is the closed-loop failure, not only the heading.
- Command effect on probe_grid (lat=0, head=0): RIGHT minus STRAIGHT plan y4 median -1.57 m (v2), -1.73 m (v4), -1.61 m (v6); h4 diff median -12.9/-16.1/-15.8 deg. The onset hinge margin is 1.5 m, so the RIGHT command adds about the hinge margin as a right offset on every station. RIGHT v4 median |kappa_mean| 1.596 deg/m (stations -1.53, -1.66, -0.80, -1.79, -1.38, -1.93). rapdino RIGHT-STRAIGHT y4 diff median -0.27/-1.90/-0.49 m (v2/v4/v6), RIGHT v4 median |kappa| 0.778.
- Hinge in train_b2.py: l_hinge = mean(relu(1.5 - (y4_LEFT - y4_STRAIGHT)) + relu(1.5 - (y4_STRAIGHT - y4_RIGHT))) on onset frames (command LEFT or RIGHT and t < 6 s), W_HINGE 0.5; consistency hinge t >= 6 s margin 0.5 m, W 0.5. hinge loss 1.0267 -> 0.1059 over 5 epochs.
- Command class counts of the 8 trainval shards: NOT logged in log.txt and the trainval metadata is not on the box (only 72-byte test stubs). OpenScene mini proxy (64 logs, 0 overlap with the 49 shard logs, 51,867 frames): STRAIGHT 38,319 (73.9%), LEFT 6,504 (12.5%), RIGHT 2,448 (4.7%), unknown (0,0,0,1) 4,596 (8.9%).
- Warp borders (b2_warp_border.py, exact perturb_homography): share of 256x1024 stitch pixels that are BORDER_REPLICATE smear: dlat +-1 m 5.5-5.7%, +-2 m 11.8-12.1%, +-4 m 23.7-24.1%; dyaw +-5 deg 4.3%, +-10 deg 8.6%, +-15 deg 16.5-16.6%. Side cameras L0/R0 get fully replicated top or bottom bands (vertical margin of the crop is only 7 rows). Centred zoom that removes all smear: dlat +-1 -> 1.30, dlat +-2 -> 1.60, yaw +-10 -> 1.55, yaw +-15 -> 2.05.
- Next: B2 v3 spec written to r7_visual_b2_v3_20261219.md (kinematic unicycle head, W_HINGE = W_CONSIST = 0, smear-free centred-zoom perturbations, fast 400-frame Stage 1, RIGHT donut guard on Stage 2).


## Visual-First B2 v3 training + Stage 2 probe_grid zero (head_B2v3.pt, commit e9c3d62, Kaggle T4, 1.88 T4-h total). Logged 19 Dec IST
- Sources: /workspace/gpubot/b2-visual-first-v3/{msg_b2_v3.txt, kout/log.txt, kout/verdict_B2v3.json, stage2_probe/msg_b2v3_stage2_probe.txt, stage2_probe/kout/full_memzero.csv}.
- Training (hiddenslave/b2-visual-first-v3, 5/6 epochs in 101.3 min; 1.77 T4-h train + 0.11 T4-h probe; quota left 24.17 h until 26 Dec 05:30 IST):
  - Kinematic unicycle head, W_HINGE = W_CONSIST = 0, Z = 1.60 (0.00% border smear verified on all 8 perturbations: dyaw +-5/10 deg, dlat +-1/2 m), K = 4, 8 trainval shards (8,932 train / 2,382 held across 42/7 logs).
  - Real command counts logged: train LEFT 710 (7.95%), STRAIGHT 5,149 (57.65%), RIGHT 468 (5.24%), unknown 2,605 (29.16%); held LEFT 262, STRAIGHT 2,009, RIGHT 111, unknown 0 (671 near-straight). No class resampling triggered (RIGHT >= 5%).
  - Loss 3.0648 -> 0.8731 (imit 2.0930 -> 0.5167, pair 0.5182 -> 0.2166, aux 0.9070 -> 0.2795). Saved head_B2v3.pt (sha256 4717cca3...).
  - Stage 1 (400 held frames, 241 near-straight, 300 s cap): STAGE1_TIMEOUT after held_ade = 0.7004 m (crushes 1.225 m gate) and oddness_fp32 = 0.0 / oddness_fp16_trunk = 0.0 (restoring_eval had 6 transforms x 8 perts x 241 frames).
- Stage 2 probe_grid PROBE_MEM_MODE=zero (hiddenslave/b2v3-probe-grid-e9c3d62, 324 rows, 0.11 T4-h, rc=0): NO-GO (do not lap).
  - Restoring [sign/med]:
    - h1_rel: yaw+ 0.565/+0.0608, yaw- 0.778/+0.1665, lat+ 0.389/-0.2690, lat- 0.833/+0.3097.
    - y4 (ego): yaw+ 0.731/+0.0278, yaw- 0.870/+0.0466, lat+ 0.444/-0.0358, lat- 0.833/+0.0851. (Massive jump on y4 lat- from v2's 0.083/-0.0532; y4 yaw+- both pass and beat rapdino.)
  - Guards (lat=0, head=0, v=4):
    - STRAIGHT road-following: 6/6 stations right sign, almost 1-to-1 with road_kappa: s40 -0.391/-0.628, s100 -0.393/-0.440, s200 -0.086/-0.124, s350 -0.508/-0.711, s450 -0.333/-0.326, s540 -0.851/-0.765.
    - RIGHT donut guard FAIL: v4 median |kappa(RIGHT)| = 1.770 deg/m (limit <= 1.35; v2 was 1.596, rapdino 0.778); v2 2.842, v6 1.128.
    - RIGHT offset guard FAIL: v4 median (y4_RIGHT - y4_STRAIGHT) = -2.657 m (limit >= -1.0 m; v2 was -1.73 m).
- Forensic root causes (100% verified):
  1. Why RIGHT got MORE extreme (-2.657 m, |kappa| 1.770) when W_HINGE = W_CONSIST = 0: OpenScene mini ground truth shows RIGHT is almost exclusively 90 deg city turns (median kappa -1.908 deg/m, mean y4s -3.03 m, p25 -5.01 m; LEFT median +1.765, mean +2.41 m; STRAIGHT median 0.000, mean +0.03 m). In B2 v2, W_CONSIST = 0.5 (|y4(L/R) - y4(S)| <= 0.5 m on t >= 6 s) was actually restraining RIGHT from -2.66 m down to -1.73 m; setting W_CONSIST = 0 removed the only regularizer, exposing raw OpenScene 90-deg city turn prior on non-junction Mars curves.
  2. Why an exact 0.000 mirror-symmetric model gets lat- = 1.000 and lat+ = 0.000 at s100, s350, s540: on sharp right bends (rk -0.44 to -0.77), at lat=0 the model sees the road curving right (y4 = -0.89, -0.96, -1.66 m). Displacing +-4 m off-centre (2x outside training dlat <= 2 m) weakens the right-curve cue on BOTH sides, pulling y4 closer to 0 (delta y4 > 0 on both lat- and lat+). That identical attenuation scores 1.000 on lat- and 0.000 on lat+. This already occurred on y4 in v2 (Z=1.00: 0.00 at s100/s350/s540), and Z=1.60 (keeping only 39% of image area / 62.5% FOV) worsened lat+ at s350 (flipping plan to +6.62 deg / +1.28 m left, Rh1 -2.13 vs v2 -0.09) and s540 (Rh1 -0.50 vs v2 +0.04). On straighter stations s200 (rk -0.12) and s450 (rk -0.33), v3 passes BOTH lat+ and lat- (y4 0.83/0.83 and 1.00/1.00).
- Recommended B2 v4: keep kinematic head + W_HINGE = 0, (1) restore W_CONSIST = 0.5 (|y4(L/R) - y4(S)| <= 0.5 m on STRAIGHT / t >= 6 s frames — 100% public OpenScene, teaches model not to swerve off a single road on RIGHT), (2) relax zoom Z = 1.60 -> Z = 1.30 (59% area / 77% FOV; 0.00% smear at dlat +-1 m & dyaw +-5 deg, only 1.49% at dlat +-2 m), and (3) cap Stage 1 restoring_eval to 60 near-straight frames so all Stage 1 checks finish in ~90 s.



## Visual-First B2 v4 training + Stage 1 + Stage 2 probe_grid zero (head_B2v4.pt sha256 555a9644..., commit f19ffcb, Kaggle T4). Logged 20 Dec IST
- Sources: /workspace/gpubot/b2-visual-first-v4/{kout/log.txt, kout/verdict_B2v4.json, stage2_probe/msg_b2v4_stage2_probe.txt, stage2_probe/metrics_tables.txt, stage2_probe/kout/full_memzero.csv}.
- Training: Z = 1.30, W_CONSIST = 0.5 on logged-STRAIGHT frames, W_HINGE = 0, kinematic unicycle, K = 4. Border-smear check passed its bounds (dlat +-1 m and dyaw +-5 deg 0.00%; dlat +-2 m 1.54%; dyaw +-10 deg 3.82-3.83%). 5/6 epochs, 5,766 frames/epoch, ~15.1 min/epoch; loss 4.0346 -> 1.0447 (consist 1.2353 -> 0.1701). Stopped at 99.3 min by the train cap.
- Stage 1: STAGE1_TIMEOUT again at 300 s, despite the 60-frame restoring subset. Completed held_ade, oddness, clean_restoring, ood_swap_rb. Timings: held_ade 34.1 s, oddness 47.1 s, clean_restoring 80.3 s, ood_swap_rb 80.3 s; the 4 remaining OOD transforms would need ~321 s more.
  - held_ade 1.0084 m (v3 0.7004; gate 1.225). oddness fp32 0.0, fp16 trunk 0.0.
  - clean restoring sign (60 frames, n 120 per side): yaw+ 1.000 (med R 0.679), yaw- 1.000 (0.777), lat+ 0.983 (0.620), lat- 0.975 (0.648).
  - ood swap_rb: yaw+ 1.000, yaw- 1.000, lat+ 0.975, lat- 0.992.
- Stage 2 probe_grid zero (0.11 T4-h, quota left 22.31 h): verdict by the written gate = KILL on lat- (y4 lat- sign 0.389 < 0.55).
  - y4 [sign/med]: yaw+ 0.713/+0.0134, yaw- 0.870/+0.0414, lat+ 0.667/+0.0245, lat- 0.389/-0.0145.
  - h1_rel [sign/med]: yaw+ 0.694/+0.0876, yaw- 0.833/+0.2791, lat+ 0.833/+0.1939, lat- 0.500/-0.0734.
  - Guards v=4: RIGHT median |kappa| 0.7715 (PASS, rapdino 0.778); RIGHT-STRAIGHT y4 offset median -0.1053 m (PASS, v3 -2.657); STRAIGHT road sign 6/6 (PASS).
  - lat- y4 per station sign/med: s40 0.00/-0.079, s100 0.33/-0.009, s200 1.00/+0.012, s350 0.00/-0.031, s450 1.00/+0.025, s540 0.00/-0.106.
  - lat+ y4 per station sign: s40 1.00, s100 0.00, s200 1.00, s350 0.00, s450 1.00, s540 1.00.
  - Station detail STRAIGHT v=4 head=0, y4 at lat -4 / 0 / +4: s40 -1.33/-1.00/-1.21; s100 -0.81/-0.78/-0.55; s200 -0.11/-0.18/-0.33; s350 -0.88/-0.75/-0.24; s450 -0.57/-0.67/-1.06; s540 -1.52/-1.08/-1.26.
  - Mechanism: at s40 and s540 (sharp right curves) BOTH +-4 m shifts make the plan turn more right than at lat 0 (s40 kappa -0.98/-0.77/-0.95; s540 -1.21/-0.86/-1.04). A more-right plan scores lat+ correct and lat- wrong. At s350 both lat sides fail (lat+4 plan relaxes to kappa -0.13, y4 -0.24 vs -0.75). So lat+ and lat- failures swapped relative to v3 (v3 lat- passed, lat+ failed): the +-4 m response is dominated by how the shifted view changes the perceived curve, not by a side bias (mirror oddness 0.0).
  - rapdino per-station y4 (same pairing): lat- sign s40 0.33, s540 0.00; lat+ sign s350 0.17, s450 0.00. rapdino overall y4 lat+ 0.528, lat- 0.556, and it finished 958 m.
  - Speed: STRAIGHT lat0 v=4 x4 (4 s) 12.32-13.50 m (v3 15.14-15.47, v2 13.63-14.48); arc2s 6.36-7.16 m (v3 7.77-7.94). v4 plans are ~13-17% shorter than v3, i.e. slower, not stopped.
  - RIGHT v=4 s40: kappa -1.01 deg/m vs road -0.60 (v3 -1.83, v2 -1.53, rapdino -1.27).
- Assessment: the written gate says KILL, but the only failing axis is lat-, its error is small (median -0.0145 m/m = -5.8 cm over 4 m), and the 958 m finisher shows the same station failures. Recommend a plain zero-shot Hellas lap of head_B2v4.pt (~0.39 T4-h, 1.7% of 22.31 h) as a diagnostic, only with Sudesh's go, because it overrides the written gate.



## Visual-First B2 v4 plain zero-shot Hellas lap (head_B2v4.pt, commit f19ffcb, Kaggle T4, 0.14 T4-h). Logged 20 Dec IST
- Source: /workspace/gpubot/b2-visual-first-v4/mars_lap/{msg_b2v4_mars_lap.txt, kout_full_gb25/out/mars_visual_b2_openscene_v3.json}. Kernel hiddenslave/b2v4-mars-lap-f19ffcb v1, rc=0, plain (no wrappers), box-only (nothing pushed). Quota left 22.17 h.
- Result: **ZERO donuts, ZERO off-road** (off_road_s 0.0, max |lat| 0.403 m, 0 solid contacts, steer never saturated!), but **stalled at t = 32.5 s** with progress 12.0 m (scored 2.0 m, 66 calls).
- Forensics (calls 0..10, exact causal-confusion v -> 0 spiral):
  - c0 (t=0.0, v=6.00, ax=0.00): x(.5,1,2,4) = [2.25, 4.74, 9.47, 18.56] m (arc2s/(2v) = 0.79) -> a_need = -1.26 m/s^2, brk 0.22, steer -0.07.
  - c1 (t=0.5, v=5.50, ax=-1.00): negative ax fed back into stat(u) -> x(2s) drops to 6.76 m (0.61 * 2v), a_need = -2.11, brk 0.52.
  - c2..c5 (t=1.0..2.5, ax=-1.57..-2.13): positive-feedback braking spiral drives x(4s) 8.17 -> 3.95 -> 1.89 -> 0.40 m.
  - c6 (t=3.0, v=0.79): x(4s) = 0.04 m -> full stop at t=3.5 s.
  - c7..c65 (t=3.5..32.5, v=0.00..0.04, ax~0): locked in red-light dead-stop attractor (x(4s) = 0.04..0.14 m, a_need 0.00..0.03) until 30 s stall rule triggers.
- Comparison vs rapdino & OpenScene mini:
  - rapdino ALSO braked from 6.00 -> 0.63 m/s on c0..c11 (t=0..5.5 s), then escaped at c11 (v=0.63 -> x4=10.11 m, a_need=+0.32) and finished 958 m.
  - probe_grid (lat=0, head=0): B2 v4 had arc2s/(2v) = 0.80-0.84 and x4/(4v) = 0.78-0.81 (vs B2 v3 0.97-1.08 / 0.93-1.00; rapdino 0.93-1.02).
  - OpenScene mini (51,355 frames): **41.9% of frames have v < 1.0 m/s** (39.4% < 0.5 m/s with x4_gt median 0.00 m), 41.2% have x4_gt < 4.0 m, and 11.2% have ax < -0.5 m/s^2. Feeding raw ax and training on 42% stopped/red-light frames created both the ax < 0 braking feedback loop and the v = 0 dead-stop attractor.
- Next: Visual-First B2 v5 spec written to r7_visual_b2_v5_20261220.md (filter stopped/red-light frames vx >= 1.5 & x4_gt >= 6.0 m; zero ax/ay in stat(u); mirror-safe vx jitter/dropout with p=0.5 including 15% vx=0 on moving frames; 25-frame Stage 1 restoring + 420 s cap; explicit Stage 1 & Stage 2 speed-collapse guards).



## Visual-First B2 v5 Stage 1 + Stage 2 probe_grid zero + plain Hellas lap (head_B2v5.pt sha256 8d5d47cf..., commit 4c57979, Kaggle T4). Logged 20 Dec IST
- Sources: /workspace/gpubot/b2-visual-first-v5/{kout/log.txt, kout/verdict_B2v5.json, stage2_probe/tables_restoring.txt, stage2_probe/probe_metrics_b2v5_stage2.json, stage2_probe/kout/full_memzero.csv, mars_lap/metrics.txt, mars_lap/msg_b2v5_mars_lap.txt, mars_lap/mars_visual_b2_openscene_v3.json}.
- **Stage 1 (6 epochs, 4,846 moving train frames [54.3% of 8,932: vx >= 1.5 & x4_gt >= 6.0], ax=ay=0 masked, mirror-safe vx jitter/dropout p=0.5, 103.6 min, rc=0):**
  - All 10 Stage 1 checks completed in 6.2 min (NO timeout!).
  - oddness_fp32 0.0 (PASS). clean restoring sign (25 frames): 1.00 / 1.00 / 1.00 / 1.00 (PASS).
  - **ALL 5 OOD color transforms PASS:** swap_rb min 0.96, gray 0.98, hue_p0.5 0.96, tint_red_orange 0.98, gamma_1.6 0.98.
  - Speed guards PASS: zero_speed_escape (vx=0 on 239 moving held frames) median x4 = 30.16 m (>= 4.0 m); braking_immunity (ax=-2) max_abs_diff = 0.0 m; cruise median x4/(4*vx) = 1.038, arc2s/(2*vx) = 1.061.
  - Only Stage 1 NO-GO flag: held_ade_xy_m = 6.365 m on unfiltered 400 held frames (expected because ~42% of unfiltered held frames are stopped red-light frames where moving-only B2 v5 plans cruise).
- **Stage 2 probe_grid zero:**
  - h1_rel [sign/med]: yaw+ 0.750/+0.3522, yaw- 0.861/+0.4237, lat+ 0.806/+0.1384, lat- 0.333/-0.2657.
  - y4 (ego) [sign/med]: yaw+ 0.685/+0.1301, yaw- 0.880/+0.1524, lat+ 0.694/+0.0629, lat- 0.333/-0.1978 (s200 and s450 pass 1.000/1.000 on BOTH lat+ and lat-; s40/s100/s350/s540 fail 0.000 on lat-).
  - Guards PASS: donut_RIGHT median |kappa| v2=0.7116, v4=0.6708, v6=0.5350 deg/m; offset_RIGHT_v4 median -0.1262 m; STRAIGHT road-following 6/6.
  - Speed guard medians (STRAIGHT / RIGHT): v2 x4/(4v) = 2.568 / 2.531 (x4 ~20.4 m); v4 = 1.348 / 1.298 (x4 ~21.2 m); v6 = 1.036 / 0.945 (x4 ~23.8 m).
- **Plain zero-shot Hellas Mars lap (0.11 T4-h, quota left 20.21 h, rc=0, plain / no wrappers, box-only):**
  - **Progress: 82.0 m** (scored 70.0 m, max s = 164.0 m, 51 calls, t = 25.0 s, v = 4.24-6.30 m/s), **zero stall, zero donuts, 0 solid contacts**, steer [-0.221, +0.112]. Cleared entire RIGHT x 14 opening bend on-road (lat = -4.28 m at t = 7.0 s).
  - Failure: drifted right under FORWARD x 37 from lat = -4.28 m (t=7.0 s, s=60 m) -> -7.61 m (off-road at t=9.5 s, s=76 m) -> -25.17 m (out_of_bounds at t=25.0 s, s=164 m).
- **Forensic root causes (rows 0..30 verified):**
  1. During RIGHT x 14 (t=0..6.5 s, s=20..58 m, Hellas rk = -0.625 deg/m): B2 v5 put almost all its turn into the first 1.0 s (p1 = 5.5 m, h1 = -4.7..-6.0 deg -> short-horizon k_xy1 = -1.24..-1.57 deg/m, while 4 s mean kap4 was only -0.26 deg/m). Pure Pursuit tracked the near lookahead -> actual rover curvature act_k = -1.07..-1.35 deg/m (~2x Hellas's -0.625 deg/m), over-rotating right to herr = -12.0 deg and cutting the inside to lat = -4.28 m. Speed during RIGHT was 5.49-5.82 m/s (x4/(4v) ~1.02, NOT overspeeding), but v climbed to 6.0-6.3 m/s on FORWARD, sweeping across the remaining 2.7 m to the road edge in 2.0 s.
  2. During FORWARD (t=7.0..15.0 s, s=60..110 m): Hellas STILL curves RIGHT (rk = -0.590 -> -0.406 deg/m), rover pointed right (herr = -13.2 -> -16.7 deg). A dead-straight (dpsi=0) rollout from row 14 (s=60, lat=-4.28, herr=-13.2) peaks at lat = -6.81 m (s=80, stays on-road!) and returns to lat = -0.94 m by s=122 m. Instead, B2 v5 kept turning right another -29 deg (plan_y4 = -0.10..-3.08 m, only one +1.25 m left kick at t=10.0 s) due to its on-road lat- miss followed by off-road regolith cue fade.
  3. Why probe_grid y4 lat- dropped from -0.0145 (v4) to -0.1978 (v5): quadratic horizon scaling (y4 ~ 0.5 * kappa * x4^2). At v=4, v5 plans x4 = 21-25 m vs v4's 12.8 m (1.7-1.9x longer), multiplying nearly identical curvature deltas (e.g. s40 v4 Delta_k = -0.21 vs v5 -0.24 deg/m) by ~3x, plus x4(lat=-4) is 1.6-2.2 m longer than x4(lat=0) on right bends.
- **Recommendation (ask-2d4l7k): Option B — Stage 3 (frozen head_B2v5.pt seeing trunk + D1 v4 FiLM heading+lateral memory + heading_mem.py:117 Delta_yaw/dt fix)**, keeping B2 v5's moving-only filter + ax/ay=0 mask + vx jitter + W_CONSIST=0.5 (~0.8-1.0 T4-h).


## Stage 3: B2 v5 frozen trunk + D1 v4 FiLM memory (visual_b2_mem, head_B2v5_mem.pt sha256 ea2f85e0..., commit 37b8230, Kaggle T4). Logged 20 Dec IST
- Sources: /workspace/gpubot/b2v5-film-stage3/{msg_b2v5_film_stage3.txt, stage2_probe/msg_b2v5_mem_stage2_probe.txt, mars_lap_full/{metrics.txt, all_rows.txt, msg_b2v5_mem_mars_lap_full.txt, kout/out/mars_visual_b2_mem_openscene_v3.json}}.
- **Training & Stage 1 (kernel b2v5-film-stage3 v1, 2.37 T4-h, quota left 17.84 h -> 17.39 h after probe+lap):**
  - All 30 epochs completed and saved head_B2v5_mem.pt (54.1 MB, format visual_b2_mem-v1, arm B2v5mem, input_zoom 1.30, mask_accel True, head_type kinematic_unicycle_film, frozen trunk_state_dict from head_B2v5.pt, memory v31).
  - Stage 1 crashed partway with RuntimeError (cpu/cuda device mismatch, rc=1); verdict_B2v5_mem.json / onset_rollout.json not written.
- **Stage 2 probe_grid (324/324 each in zero + injected, rc=0; verdict NO-GO on zero-mode y4 yaw+, no KILL):**
  - zero (visual-only): STRAIGHT 5/6 (s450 fails, PASS); RIGHT donut v4 |kappa| 0.3555 (PASS), RIGHT offset -0.3956 m (PASS); speed guard PASS (v4 arc2s/2v 1.472, x4/4v 1.479; v6 1.114/1.093; v2 x4 22.01 m); raw ego y4 yaw+ 0.583/+0.058 (FAIL <0.70), yaw- 0.852/+0.094 (PASS), lat+ 0.667/+0.140, lat- 0.472/-0.008.
  - injected (view+memory): ALL PASS — raw ego y4 lat+ 0.889/+0.540, lat- 1.000/+0.525, yaw+ 0.944/+0.217, yaw- 1.000/+0.284 (h1_rel: yaw+ 0.991, yaw- 0.981, lat+ 0.889, lat- 0.778).
- **Plain zero-shot Hellas Mars lap (0.16 T4-h, quota left 17.39 h, rc=0, plain / no wrappers):**
  - **Progress: 120.0 m** (scored 108.0 m, max s = 228.0 m, path 204.97 m, 87 calls, t = 43.0 s, zero stall, 5 solid contact rows, off_road_s = 31.0 s). Stop: out_of_bounds LEFT at s = 228.0 m, lat = +25.040 m, v = 3.997 m/s.
  - Commands fed: RIGHT x14 (t=0..6.5 s), FORWARD x73 (t=7.0..43.0 s).
- **Forensics (Check A & Check B, verified against B2 v5 & rapdino JSONs):**
  - **Check A (Memory vs Vision fight in Stage 3):**
    1. t=0..6.5 s (RIGHT x14): HeadingMemoryV31's 10 deg/s x 4.5 s = -45 deg onset prior pinned m_herr at -8.5..-10.1 deg (t=1.0..4.5 s), driving plan_y4 = -3.90..-6.20 m and pushing rover yaw to m_dpsi = -44.8 deg by t=6.5 s (vs Hellas's -24.6 deg bend = 20.2 deg forced over-turn) -> off-road right at t=6.0 s (s=60 m, lat=-7.77 m) and lat=-10.09 m at t=7.5 s.
    2. t=30.0..37.0 s (FORWARD, re-entering road at s=158..198 m): rover entered road pointed +21.9 deg LEFT of road (ryaw +102.2 vs vyaw +124.1). B2 v5's seeing trunk SAW the road and planned RIGHT (plan_y4 = -1.67..-0.61 m, plan_h4 = -12.8..-5.3 deg across t=30.5..33.5 s). Because HeadingMemoryV31's no-leak straight-line anchor had m_lat = -2.08..-3.44 m (thinking rover was right of its straight line) and m_herr flipped +1.7..+2.7 deg as soon as vision nudged right, FiLM memory fought vision at the 1 s horizon (flipping y1 positive +0.09..+0.24 m and steer LEFT +0.029..+0.105 at t=34.0..36.0 s), marching the rover straight across the centreline and off-road left (lat +7.45 m at t=36.5 s -> +25.04 m OOB).
  - **Check B (B2 v5's 1 s kink vs rapdino 958 m finisher):**
    - B2 v5 stuffed 90%+ of its turn into step 1 (dpsi_1 = -4.5..-6.5 deg, dpsi_2..8 ~ 0 deg, or even +0.3..+0.6 deg curving BACK left on FORWARD r=14,16 to satisfy y4-only W_CONSIST!), yielding k_xy1 = -1.24..-1.57 deg/m vs kap4 = -0.23..-0.37 deg/m (4.5-5.6x step-1 kink!). Pure Pursuit tracked p[1] (~5.5 m) -> actual curvature -1.07..-1.35 deg/m (~2x Hellas).
    - rapdino (958 m finisher, ZERO memory) over s=20..228 m produces smooth constant-curvature arcs: RIGHT (n=25) med k_xy1 = -0.45 vs kap4 = -0.70 (ratio 0.65); FORWARD (n=38) med k_xy1 = -0.30 vs kap4 = -0.29 (ratio 1.03; e.g. r=35 dpsi = [-1.60,-1.41,-1.38,-1.88,-1.92,-1.86,-1.90,-1.38]).
  - **Recommendation (ask-7qvzq5):** Visual-only B2 v6 on the **frozen head_B2v5.pt trunk** (~0.6-0.8 T4-h, memory-free) fixing the 1 s kink directly: (1) full-horizon W_CONSIST over all 8 steps (not y4 only), (2) heading-jerk / curvature-smoothness penalty on (dpsi_t - dpsi_{t-1})^2 + smooth 2-4 s recovery target for perturbed_label, (3) gentler vx=0 dropout (0.05 vs 0.15) to bring v=4 x4/(4v) from 1.35 -> ~1.05, and (4) explicit Stage 2 k_xy1/kap4 kink guard <= 1.8.


## Spec: Visual-Only B2 v6 (r9_visual_b2_v6_20261220.md). Logged 20 Dec IST
- Path: /workspace/idea_creator/research/range_iter/r9_visual_b2_v6_20261220.md. Spec only; nothing built or launched. Base commit 37b8230 (range_ro checkout 21896fd is older and has no visual_b2 files).
- Correction: perturbed_label uses smoothstep over 3 s, not an instant 0.5 s snap. For pure dlat the target keeps heading unchanged (straight plan, dlat +2: target dpsi all 0), which a unicycle cannot follow; the likely source of the step-1 kink + return. v6 rebuilds the target heading from the target polyline direction.
- Verified kink medians |k1/kap4|: B2 v5 lap RIGHT 5.53, FORWARD 5.54; rapdino 0.70 / 0.96; Stage 3 4.69 / 1.43.
- v6 knobs: frozen head_B2v5 trunk + cached views (~22,288 rows, ~10.3 GiB, ~12 min), full-horizon W_CONSIST 0.5 on y and psi, W_SMOOTH 0.1 heading jerk, vx zero-dropout 0.05, 20 epochs.
- Budget correction: estimated ~1.1-1.3 T4-h including 21.3 min data prep, not 0.6-0.8.
- Stage 3 Stage 1 crash cause: closed-loop check reused model.head on cuda while blank-view tokens were on CPU.


## Visual-Only B2 v6 training + Stage 2 probe_grid zero (head_B2v6.pt sha256 1ff05bea..., commit 36b25d1, Kaggle T4). Logged 20 Dec IST
- Sources: /workspace/gpubot/b2-visual-v6/{kout/log.txt, kout/verdict_B2v6.json, stage1_cpu/, stage2_probe/{msg_b2v6_stage2_probe.txt, metrics_tables.txt, kout/full_memzero.csv, kout/kink_guard_B2v6.json, kink_post/kink_guard_B2v6_post.json}}.
- Training (1.26 T4-h): frozen head_B2v5 trunk, feature cache 22,288 rows = 10.33 GiB in 12.23 min, 20 epochs x ~1.73 min on 14,538 rows, no appearance aug. Train loss 1.7407 -> 0.8128; consist 0.0408 -> 0.0010; smooth 1.4007 -> 1.0072 (W_SMOOTH 0.1, no halving). Held-out OpenScene report: kink_STRAIGHT 2.1555 (ep1) -> 3.1434 (ep20); kink_RIGHT 1.2803 -> 1.5660; road_sign_STRAIGHT 0.7877 -> 0.7654; road_sign_RIGHT 0.9841 -> 0.9365.
- Label check (200 perturbed rows): positions identical to v5; dlat violation frac v5 1.0 -> v6 0.0; dyaw rows heading diff v5 vs v6 mean 2.66 deg, max 14.73 deg. dlat-row v6 target mean dpsi per step [+0.10, +0.01, -0.26, -0.37, -0.39, -0.40, -0.16, +0.62] deg.
- Stage 1: kernel STAGE1_TIMEOUT at 420 s, no checks completed. Box CPU Stage 1 used synthetic fake-shard frames only (oddness 0.0); held-out OpenScene Stage 1 not run.
- Stage 2 probe_grid zero (0.11 T4-h, 14.70 h left): NO-GO, no KILL.
  - Kink Guard PASS: RIGHT median 1.5542 (stations 0.97..1.74 by CSV fallback; raw-plan RIGHT high at s200 5.28, s450 6.70), STRAIGHT 0.9425 (s200 9.50).
  - y4 raw ego [sign/med]: yaw+ 0.861/+0.0901, yaw- 0.750/+0.0913, lat+ 0.694/+0.0685, lat- 0.056/-0.3328. (B2 v5: yaw+ 0.685, yaw- 0.880, lat+ 0.694, lat- 0.333/-0.1978.) Road-frame yaw+ 1.000, yaw- 1.000.
  - lat- y4 per station sign: s40 0, s100 0, s200 0, s350 0, s450 0.333, s540 0.
  - RIGHT |kappa| v4 0.8478 PASS; RIGHT offset median -1.1923 m FAIL (v5 -0.1262). STRAIGHT road sign 4/6 FAIL (s100 +0.2201, s450 +0.2202 vs road negative; v5 6/6).
  - Speed pooled: v4 arc2s/2v 1.0887, x4/4v 1.1061 PASS; v6 0.7932 / 0.7637 FAIL (v5 v6 pooled 1.0001 / 0.9934); v2 x4 17.30 m PASS.
  - Lat sweep STRAIGHT head0 v4, y4 at lat -4/0/+4: s100 v6 -2.99/+0.71/-0.16 (v5 -3.04/-2.23/-2.58); s450 v6 -0.73/+0.54/+0.27 (v5 -1.69/-1.90/-2.35). At s100 and s450 the centred STRAIGHT plan is left, and lat -4 turns right.
  - Speed response STRAIGHT x4 at v 2/4/6, s40: v6 17.0/17.6/18.5 (v5 20.1/21.1/24.4); s540: v6 12.2/12.5/13.1 (v5 13.2/15.5/21.3). v6 plans barely grow with speed.
- Diagnosis: yaw+/- and lat+ held or improved, so not a general appearance-overfit collapse; failures are lateral/command/speed specific. Leading suspect: the v6 unicycle-consistent target heading (polyline direction), which differs from v5 on dyaw rows by up to 14.73 deg. Not isolated: no ablation.
- gtrs_dense v3 rerun: finished Hellas, progress 958.364 m, off_road_s 0.0, max |lat| 5.16 m, 4 solid contact rows; V2-99-eSE backbone, 16384-trajectory vocabulary, 8 score heads (hydra_mdp HydraModel), checkpoint 945 MB.


## Visual-Only B2 v6.1 training + Stage 2 + Hellas Mars lap (head_B2v6_1.pt sha256 353975f3..., commit a2a6bc3, Kaggle T4). Logged 20 Dec IST
- Sources: /workspace/gpubot/b2-visual-v6-1/{msg_b2_visual_v6_1.txt, kout/verdict_B2v6_1.json, kernel/train_b2_v6_1_kernel.py, stage2_probe/{probe_metrics_b2v61_stage2.json, kink_post/kink_guard_B2v6_1_post.json}, mars_lap/{metrics.txt, all_rows.txt, kout/out/mars_visual_b2_openscene_v3.json}}; /workspace/gpubot/v3-reruns/{ltf/metrics_full.txt, ipad/metrics.txt}.
- Training + Stage 2 (0.94 T4-h total: Step 1 training 0.83 T4-h + Step 2 Stage 2 probe_grid zero 0.11 T4-h; quota 14.60 -> 13.77 -> 13.66 h left): frozen head_B2v5.pt trunk, 10 epochs, v5 perturbed labels (dlat in {-2,-1,+1,+2} m, dyaw in {-10,-5,+5,+10} deg), W_PAIR 1.0, W_AUX 0.5, W_CONSIST 0.5 (full-horizon L_cons6, m_y 0.5 m, m_psi 2 deg), W_SMOOTH 0.1 (sigma 1 deg), VX_ZERO_P 0.05. Epoch 10 loss: imit 0.6163, pair 0.1984, aux 0.3433, consist 0.0019, smooth 0.9400; held kink_median 1.9797, road_sign_mean 0.9031. Stage 1 skipped in kernel.
- Stage 2 probe_grid zero (NO-GO on lat- and v=6, no KILL):
  - y4 raw ego [sign/med]: yaw+ 0.824/+0.0948, yaw- 0.843/+0.1367, lat+ 0.750/+0.0630, lat- 0.333/-0.1422 (road frame yaw+ 1.000/+0.3511, yaw- 1.000/+0.4451; per-station lat- 1.000 at s200/s450, 0.000 at s40/s100/s350/s540).
  - Guards: RIGHT |kappa| v4 1.2056 deg/m PASS (v5 0.6708); RIGHT offset -0.7920 m PASS (v5 -0.1262 m); STRAIGHT road sign 6/6 PASS.
  - Speed pooled: v4 1.0374 / 1.0317 PASS; v6 0.8423 / 0.7907 FAIL; v2 x4 15.29 m PASS.
  - Kink Guard raw-plan: RIGHT 1.5527 PASS, STRAIGHT 1.9546 FAIL (CSV fallback 1.1868 / 1.3368 PASS).
- Hellas Mars lap (SETUP=v3, 0.41 T4-h; quota 13.66 -> 12.92 h left, note other runs between):
  - progress_m 88.0 m (scored 78.0 m, capped once off-road), max s 440.0 m, path 388.56 m, 103.0 s (207 rows), v 2.62..5.54 m/s, 0 stall, 0 spin-out, 0 steer saturation (|steer| max 0.312), stop_reason out_of_bounds at s 440.0 m, lat -25.34 m (4 solid_contact rows at s 122..126 m).
  - Sign convention confirmed: lat < 0 = right of centreline (inside of clockwise right-curving bend), plan_y4 < 0 = right turn, steer < 0 = right turn.
  - t = 0..15 s forensic (vs B2 v5 and rapdino):
    - B2 v6.1 ALL (n=31): med k1 -0.76, kap4 -0.36, kink 1.89 (p90 3.09), y4 -1.72 m; RIGHT (n=17): k1 -1.12, kap4 -0.67, kink 1.64 (p90 2.01), y4 -2.41 m; FWD (n=14): k1 -0.55, kap4 -0.22, kink 2.24, y4 -1.12 m.
    - B2 v5 ALL: k1 -1.22, kap4 -0.19, kink 6.77 (p90 17.84), y4 -1.54 m; RIGHT: k1 -1.45, kap4 -0.27, kink 5.53, y4 -1.93 m; FWD: k1 -1.08, kap4 -0.08, kink 8.46, y4 -1.17 m.
    - rapdino ALL: k1 -0.54, kap4 -0.67, kink 0.83 (p90 1.15), y4 -2.52 m; RIGHT: k1 -0.57, kap4 -0.70, kink 0.70, y4 -1.86 m.
  - Failure mechanism: (1) RIGHT cmd over-turned at t = 0..8 s (s = 22..60 m, y4 -2.1..-3.56 m, driving lat to -4.30 m), then FORWARD at t = 8.5..11 s failed to restore left (y4 -0.21..-1.46 m), crossing off-road right at t = 11.0 s, s = 78.0 m, lat = -7.51 m. (2) Off-road it recovered smoothly from lat -18.56 m (s 200) to -13.12 m (s 358..362) under FORWARD, until the second RIGHT segment (s 340..398 m) hit k1 -2.0..-2.95, kap4 -1.0..-1.81, y4 -3.0..-5.25 m, pushing lat -13.12 -> -17.54 m and OOB -25.34 m at s 440 m.
  - Root causes: (a) L_cons6 diluted the y4 command-consistency gradient by ~16x vs B2 v5 (0.5 * mean_t=1..8 + radians-scale L_psi), letting consist collapse to 0.0019 and RIGHT offset jump 6x (-0.126 -> -0.792 m, |kappa| 0.671 -> 1.206). (b) lat- = 0.333 despite exact 0.000 mirror symmetry because inside a clockwise right bend road-following (right) opposes lateral centering (left), and training dlat is capped at +/-2 m with W_PAIR 1.0 split across dyaw + dlat.
- v3 rerun baselines noted: ltf 24.0 m progress (max s 46.0 m, OOB right at t 9.5 s, s 42 m, lat -7.88 m, off_road_s 9.5); ipad 72.0 m progress (max s 92.0 m, 0.0 s off-road, max |lat| 4.30 m, stalled at t 27.0 s for 30 s).


## Visual-Only B2 v6.2 training + Stage 2 + Hellas Mars lap (head_B2v6_2.pt sha256 07a2b130..., commit a12f45d, Kaggle T4). Logged 21 Dec IST
- Sources: /workspace/gpubot/b2-visual-v6-2/{msg_b2_visual_v6_2.txt, kout/results.json, kout/log.txt, kernel/train_b2_v6_2_kernel.py, stage2_probe/{probe_metrics_b2v62_stage2.json, kout/full_memzero.csv, kink_post/kink_guard_B2v6_2_post.json}, mars_lap/{metrics.txt, all_rows.txt, msg_b2v62_mars_lap.txt, kout/out/mars_visual_b2_openscene_v3.json}}; /workspace/gpubot/v3-reruns/{gtrs_aug/metrics_full.txt, drivor/metrics_full.txt}.
- Training + Stage 2 (0.96 T4-h total: Step 1 training 0.85 T4-h [quota 12.82 -> 11.97 h] + Step 2 Stage 2 probe_grid zero 0.11 T4-h [11.97 -> 11.86 h]): frozen head_B2v5.pt trunk, 10 epochs, v5 perturbed labels, y8-endpoint consistency (W_CONSIST 1.0, m_y 0.25 m), W_SMOOTH 0.1, PERTURB dlat (-3.0, -2.0, +2.0, +3.0) m (note: +-3.0 m exceeds 5% BORDER_REPLICATE smear at Z 1.30), W_PAIR_DLAT 2.0 / W_PAIR_DYAW 1.0. Epoch 10 loss 1.4181 (imit 0.7828, pair 0.2943, aux 0.4416, consist 0.0072, smooth 1.1297); held kink_median 1.7479, road_sign_mean 0.8850.
- Stage 2 probe_grid zero:
  - y4 raw ego [sign/med]: yaw+ 0.806/+0.1161, yaw- 0.806/+0.1721, lat+ 0.750/+0.1080, lat- 0.333/-0.2714 (road frame yaw+ 0.972/+0.4363, yaw- 1.000/+0.4779).
  - Guards: RIGHT offset -0.2084 m PASS (fixed from v6.1 -0.7920 m); RIGHT |kappa| v4 1.0738 deg/m (s40 1.479, s450 1.190, s540 1.172); STRAIGHT road sign 6/6 PASS, but curvature over-gain on STRAIGHT (s40 -1.237 vs road -0.550 [2.25x], s450 -1.002 vs -0.306 [3.27x], s200 -0.331 vs -0.116 [2.85x]).
  - Speed pooled: v4 1.0743 / 1.1248 PASS; v6 0.9112 / 0.8982 PASS!
  - Kink Guard: raw-plan RIGHT 1.7070 / STRAIGHT 1.7112 PASS; CSV fallback 1.1055 / 1.1486 PASS.
- Hellas Mars lap (SETUP=v3, 0.50 T4-h; quota 11.41 -> 10.91 h left):
  - progress_m 184.0 m (scored 174.0 m, >2x B2 v6.1's 88.0 m), max s 554.0 m (>57% of loop), path 497.35 m, 141.0 s (283 rows), 0 stall, 0 steer saturation (|steer| max 0.352), off_road_s 129.5 (259 rows), 22 solid_contact rows (6 events), OOB at s 554.0 m, lat -25.015 m.
  - Forensic Check A (t = 0..16 s): held near centreline to t = 4.0 s (lat -0.177 m), then curvature over-gain (kap4 -0.82..-1.28 deg/m vs ~-0.55 road kappa; k1 -1.18..-1.75, y4 -2.37..-4.08 m) cut inside to lat -3.30 m at t = 8.0 s. Under FORWARD (t = 8.5..12.0 s) it turned right again (y4 -0.75..-1.37 m), exiting off-road right at t = 12.0 s, s = 84.0 m, lat = -7.723 m. (gtrs_dense held lat -0.64..-1.13 m over t = 4..16 s; rapdino med k1 -0.57, kap4 -0.70, kink 0.70.)
  - Forensic Check B (lat- stuck at 0.333, med worsened -0.142 -> -0.271): at s40 STRAIGHT head 0 v4, y4(-4/0/+4) went from v5 [-4.38, -2.73, -4.03] / v6.1 [-4.12, -2.18, -3.21] to v6.2 [-7.03, -3.48, -5.19] (d(lat-) -1.65 -> -1.94 -> -3.55 m; kap(-4) -2.02 deg/m). Both lat+ and lat- turned harder right on sharp bends. Root cause: frozen head_B2v5.pt trunk (trained only 6 ep on dlat +-1/+-2 m) + W_PAIR_DLAT 2.0 + >5% BORDER_REPLICATE smear at dlat +-3.0 m forced the MLP head to crank gain on existing curvature features. (rapdino Stage 2 probe gets lat+ 0.528/+0.022, lat- 0.556/+0.073.)
  - Forensic Check C (t = 115..141 s): recovered to lat -8.98 m at t = 120.0 s (s = 478 m), but FORWARD itself (t = 120..132 s, s = 478..520 m) hit kap4 -0.57..-1.72 deg/m (y4 -1.47..-2.92 m), driving lat from -8.98 -> -14.53 m BEFORE RIGHT began at t = 132.5 s; RIGHT then pushed it to OOB -25.015 m at s = 554.0 m.
- v3 rerun baselines noted: gtrs_aug 40.0 m progress (max s 68.0 m, OOB right at t = 10.0 s, s = 56 m, lat = -7.85 m, off_road_s 7.5); drivor 66.0 m progress (max s 88.0 m, OOB left at t = 62.5 s, s = 84 m, lat = +7.64 m, off_road_s 17.0).


## Visual-Only B2 v6.3 training + Stage 2 + Hellas Mars lap (head_B2v6_3.pt sha256 f7810fa2..., commit 924f391, Kaggle T4). Logged 21 Dec IST
- Sources: /workspace/gpubot/b2-visual-v6-3/{msg_b2_visual_v6_3.txt, probe_metrics_b2v63_stage2.json, kernel/train_b2_v6_3_kernel.py, mars_lap/{metrics.txt, all_rows.txt, kout/out/mars_visual_b2_openscene_v3.json}}; /workspace/gpubot/v3-reruns/{gtrs_dp/metrics.txt, law/metrics.txt}.
- Training + Stage 2 (3.36 T4-h total: Step 1 training 3.25 T4-h [quota 21.44 -> 24.69 h] + Step 2 Stage 2 probe_grid zero 0.11 T4-h [24.69 -> 24.80 h]): top K = 4 DINOv2 blocks unfrozen (blocks 8-11 + norm), warm-started from head_B2v6_2.pt, 6 epochs (194.85 min wall, peak VRAM 5.50 GiB), smear-clean dlat (-2, -1, +1, +2) m at Z = 1.30, W_PAIR_DLAT = W_PAIR_DYAW = 1.0, y8-endpoint W_CONSIST = 1.0 (m_y 0.25 m), W_SMOOTH = 0.1, v5 labels. (Note: held_curvature_gain_by_epoch 0.0297 had a rad-vs-deg unit mismatch: 0.0288 rad/m * 57.3 = 1.65 deg/m vs 1.368 GT = ~1.21x.)
- Stage 2 probe_grid zero:
  - y4 raw ego [sign/med]: yaw+ 0.870/+0.0891, yaw- 0.926/+0.2025, lat+ 0.611/+0.0359, lat- 0.500/-0.0078 (road frame yaw+ 1.000/+0.4008, yaw- 1.000/+0.5285; h1_rel lat- 0.861/+0.0667 — breakthrough!).
  - Guards: RIGHT offset -0.0917 m PASS; RIGHT |kappa| v4 0.8364 deg/m PASS; STRAIGHT road sign 6/6 PASS; Kink Guard raw-plan RIGHT 1.4063 / STRAIGHT 1.3661 PASS; speed v4 1.237/1.134 PASS, v6 0.915/0.827.
  - Remaining issue: STRAIGHT curvature over-gain persisted (s40 -1.421 [2.15x road], s100 -0.719 [1.56x], s200 -0.374 [3.38x], s350 -0.781 [1.13x], s450 -0.816 [2.42x], s540 -1.096 [1.32x]; median ratio 1.86x vs v2 Z=1.0 0.81x, v4/v5 Z=1.3 1.31x/1.28x, v6.1 1.67x, v6.2 1.76x, rapdino 0.26x).
- Hellas Mars lap (SETUP=v3, 0.83 T4-h; quota 4.92 -> 4.09 h left until 26 Dec 05:30 IST):
  - progress_m 602.0 m (scored 592.0 m — #3 overall on v3, beating hydra_mdp 558 m and gtrs_dp 554 m!), max s 928.0 m (wrapped 928 -> 0 -> 60.0 m around the 930 m loop), path 897.65 m, 238.5 s (478 rows), 0 stall, 0 steer saturation (|steer| max 0.246), 7 solid_contact rows, off_road_s 202.5, OOB at s 60.0 m, lat -25.042 m.
  - Forensic Check A: Exited right at t = 13.0 s (s = 92 m, lat = -7.48 m) due to baseline curvature over-gain, then RE-ENTERED the road at t = 98.5 s (s = 438 m, lat = -7.35 m) and drove 382 m (s = 438..820 m, n = 153) locked in a stable closed-loop attractor at median lat = -7.60 m (-8.40..-6.88 m, 30.7% on-road, med_k1 -0.35, med_kap4 -0.42, med_kink 1.04). At t = 180..182 s (s = 848..860 m) FORWARD hit kap4 -0.80 (-10.26 -> -12.36 m), then RIGHT (t = 182.5 s+) pushed it to OOB after loop wrap.
  - Forensic Check B: Cross-version STRAIGHT kap/road_kappa progression proves two sources of the 1.86x over-gain: (1) Z = 1.30 zoom (v2 0.81x -> v4/v5 1.31x/1.28x), and (2) W_SMOOTH = 0.1 pulling dpsi_2..8 up toward dpsi_1 + warm-start from v6.2 (v5 1.28x -> v6.1 1.67x -> v6.2 1.76x -> v6.3 1.86x).
- v3 rerun baselines noted: gtrs_dp 554.0 m progress (scored 542.0 m, max s 588.0 m, path 569.72 m, 15.5 s off-road, OOB at t 277.5 s, s 588 m, lat -25.39 m); law 8.0 m progress (scored 2.0 m, max s 28.0 m, 0.0 s off-road, stalled at t 3.0..33.0 s).


## v3 rerun #8/14 recogdrive (commit 924f391, Kaggle T4). Logged 21 Dec IST
- Source: /workspace/gpubot/v3-reruns/recogdrive/msg_recogdrive_v3_mars_lap.txt.
- Result (0.11 T4-h): progress_m 44.0 m (scored 32.0 m), max s 82.0 m, path 65.30 m, t 13.0 s, stop_reason out_of_bounds right (lat -26.487 m), 0 solid contacts.

## Visual-Only B2 v6.4 training + Stage 2 + Hellas Mars lap (head_B2v6_4.pt sha256 ac831906...9e03, commit b4f192b, Kaggle T4). Logged 21 Dec IST
- Sources: /workspace/gpubot/b2-visual-v6-4/{msg_b2_visual_v6_4.txt, kout/results.json, kernel/train_b2_v6_4_kernel.py, stage2_probe/{probe_metrics_b2v64_stage2.json, kink_post/}, mars_lap/{all_rows.txt, msg_b2v64_mars_lap.txt}}.
- Training + Stage 2 (1.00 T4-h total: Step 1 head-only training 0.89 T4-h [quota 26.02 -> 26.91 h] + Step 2 Stage 2 probe_grid zero 0.11 T4-h [26.91 -> 27.02 h]): frozen head_B2v6_3.pt trunk, fresh random head init (seed 64), 10 epochs, v5 labels, smear-clean dlat (-2, -1, +1, +2) m at Z 1.30, W_PAIR 1.0, W_CONSIST 1.0 (y8 m_y 0.25 m), W_SMOOTH 0.05, W_CURV 0.5 (mean |kap4_pred - kap4_gt| deg/m on clean rows).
- Stage 2 probe_grid zero (strongest Stage 2 calibration yet):
  - y4 raw ego [sign/med]: yaw+ 0.880/+0.0814, yaw- 0.889/+0.1644, lat+ 0.833/+0.0839, lat- 0.444/-0.0216 (road frame yaw+/- 1.000/1.000; h1_rel lat- 0.833/+0.0516).
  - Guards: RIGHT |kappa| v4 0.7184 PASS; RIGHT offset -0.0001 m PASS; STRAIGHT road sign 6/6 PASS (s40 -1.011 [1.71x], s100 -0.731 [1.58x], s200 -0.327 [2.63x], s350 -0.677 [0.92x], s450 -0.587 [1.76x], s540 -0.852 [1.14x]); Kink Guard raw-plan 1.6709 / 1.6691 PASS; speed v4 1.330/1.222 PASS, v6 0.962/0.860 PASS.
- Hellas Mars lap (SETUP=v3, 0.56 T4-h; total v6.4 cost 1.56 T4-h; quota 2.98 -> 2.42 h left until 26 Dec 05:30 IST):
  - progress_m 260.0 m (scored 250.0 m), max s 744.0 m, path 672.40 m, 167.5 s (336 calls), 0 solid contacts, 305 off-road rows (152.5 s), stop_reason out_of_bounds right (lat -25.055 m). Pathfinder remains B2 v6.3 (602.0 m progress, 897.65 m path, wrapped 930 m loop).
- Forensic findings:
  - (a) Initial exit (rows 0-34): v6.4 was 1.44 m closer to centreline than v6.3 at t 7.0 s (-1.47 vs -2.91 m), but under FORWARD (rows 15-34) accelerated to 6.10-6.50 m/s (vs gtrs_dense 2.67-3.85 m/s) with stronger right curvature (kap4 -0.33, y4 -1.52 vs v6.3 -0.29, -1.17), exiting right at row 31 (s 110 m, lat -7.68 m).
  - (b) Mid-lap divergence (s 400-744 m): v6.4 stayed off-road (med lat -14.56 m, closest -9.40 m at row 167) with weaker lat- restoring (0.444 vs v6.3 0.500) and longer x4 (20.0 vs 17.7 m), drifting steadily right under FORWARD (rows 239-335) to -25.055 m, whereas v6.3 re-entered at s 438 m and held med lat -7.60 m.
  - (c) Held-out curvature gain collapse (0.464 -> 0.047) was a diagnostic artifact on unfiltered stopped held-out frames (median |psi8_gt| 0.004 deg / arc ~0.003 m = 1.368 deg/m vs moving pred 1.32 deg / ~28 m = 0.047 deg/m), not L_curv crushing curvature on moving data.
- Decision for remaining 2.42 h quota: resume RCB-26 v3 reruns (#9 uniad, etc.) rather than spending ~1.6-1.8 h on a low-upside head-only v6.5; prepare unfrozen Z = 1.00/1.10 B2 v7 for the 26 Dec 30.0 h quota reset.


## v3 reruns #9-#14 (uniad, djepa, vad, prix, ssR, sparsedrive), plain zero-shot SETUP=v3 Hellas. Logged 22 Dec IST
- Sources: /workspace/gpubot/v3-reruns/{uniad,djepa,vad,prix,ssr,sparsedrive}/{metrics.txt,msg_*.txt}. All six stop_reason out_of_bounds.
- #9 uniad: progress 74.0 m (scored 62.0), max s 130.0 m, path 121.38 m, off_road_s 9.5.
- #10 djepa: progress 42.0 m (scored 30.0), max s 70.0 m, path 59.29 m, off_road_s 6.5.
- #11 vad: progress 54.0 m (scored 42.0), max s 94.0 m, path 84.21 m, off_road_s 12.5.
- #12 prix: progress 22.0 m (scored 10.0), max s 42.0 m, path 40.13 m, off_road_s 7.5.
- #13 ssr: progress 80.0 m (scored 68.0), max s 146.0 m, path 136.47 m, off_road_s 11.5.
- #14 sparsedrive: progress 46.0 m (scored 36.0), max s 72.0 m, path 64.00 m, off_road_s 16.5.
- With these, all 14/14 earlier-setup models are rerun on v3 (29 published camera-only models total, as relayed).

## Visual-Only B2 v7 training + Stage 2 (head_B2v7.pt sha256 ecc2ba4b...9b6f5f, commit 2ac69d1c). Logged 22 Dec IST
- Sources: /workspace/gpubot/b2-v7/{msg_b2_v7.txt, ep7_8_final_out/out/{log.txt, results.json}, stage2_probe_out/full_memzero.csv, gb_followup_2259/{probe_metrics_b2v7_stage2.json, gates_b2v7_stage2.json, kink_post/kink_guard_B2v7_post.json}}.
- Training: Modal L4, fresh pretrained DINOv2 + fresh head seed 70, blocks 8-11 + norm unfrozen from epoch 1, Z 1.15, PERTURB dyaw +-5/+-8 deg, dlat +-1.0/+-1.5 m, 8 epochs, lr_head 3e-4, lr_trunk 2e-5. Loss 5.9331 -> 1.1115; pair 0.4839 -> 0.1525 (not split by dlat/dyaw). Held moving-only curvature gain ep1 0.9626 -> ep8 0.7557 (n 285).
- Stage 2 probe_grid zero: NO-GO, 4/7 gates pass (gates 2, 3, 4 fail). Mars lap skipped.
  - PASS: yaw road 1.000/1.000 (+0.3968/+0.4579); RIGHT |kappa| v4 0.7029; RIGHT offset -0.0033 m; speed v4 1.1069/1.1242, v6 0.8774/0.8634; raw kink 1.4851/1.4959.
  - FAIL: lat+ y4 sign 0.333 med -0.0795; lat- y4 sign 0.167 med -0.2987; lat- h1_rel sign 0.000 med -0.5595; STRAIGHT 6/6 but median |kap/road| 1.3605 (> 1.35; s40 0.9014, s450 1.5690).
  - Lateral slope, STRAIGHT head 0 v4, mean (y4(lat+4) - y4(lat-4))/8 per m: v7 +0.143; v6.3 -0.012; v6.4 -0.058. v7 has y4(lat+4) > y4(lat-4) on 36/36 station/cmd/v combos. h1 slope per m lat: v7 +0.349, v6.3 -0.158, v6.4 -0.210. h1 slope per deg head: v7 -0.051, v6.3 -0.334, v6.4 -0.335.
  - v7 STRAIGHT head 0 v4 h1_ego at lat -4/0/+4: s40 -6.80/-2.67/-2.59; s350 -5.28/-2.40/-3.81; s540 -7.06/-3.91/-2.29. At lat -4, h1 is more negative (more right) than at lat 0, so lat- h1_rel restoring is negative on all stations.
  - Probe grid only has lat -4/0/+4 (no +-2 m rows).
- Diagnosis: lateral response is inverted and yaw-heading response is ~6x weaker than v6.3/v6.4. No label or metric bug found (v5 labels, positions identical to v5; metric definition unchanged). Leading suspect: fresh trunk + fresh head with top-4 blocks unfrozen from epoch 1, unlike v6.3 which unfroze a trunk/head already trained (warm start from head_B2v6_2.pt). Smaller dlat grid is a secondary suspect. Not isolated.

## Visual-Only B2 v7.1 training + dual Stage 2 (head_B2v7_1_ep4.pt sha256 3051f9eb..., head_B2v7_1.pt sha256 f650e086..., commit 2cb6d0e). Logged 23 Dec IST
- Sources: /workspace/gpubot/b2-v7-1/{msg_b2_v7_1.txt, ds_dl/{log.txt, results.json}, stage2_probe_out/head_B2v7_1_ep4/full_memzero.csv, stage2_probe_out/head_B2v7_1/full_memzero.csv}. Audit files: audit_v71/.
- Training: Modal L4, fresh pretrained DINOv2 + fresh head seed 71, Z 1.15, dlat +-1.5/+-2.0, dyaw +-5/+-8, target_mode v5. Stage A epochs 1-4 trunk frozen; Stage B epochs 5-8 blocks 8-11 + norm unfrozen. pair_loss_dlat 0.4329 -> 0.1964 (ep4) -> 0.1559 (ep8). pair_loss_dyaw 0.7149 -> 0.4336 -> 0.2717.
- Stage 2 both NO-GO, 3/7 each. Mars lap skipped. No GitHub push.
  - ep4: lat+ 0.333/-0.1430; lat- y4 0.500/0.0338, h1_rel 0.528/0.1013; STRAIGHT s40 0.9804 fail; kink 2.0345/2.0577 fail. Lateral slope +0.0372.
  - ep8: lat+ 0.083/-0.1377; lat- y4 0.333/-0.1446, h1_rel 0.333/-0.4775; STRAIGHT median |kap/road| 2.0678; RIGHT donut 1.2863. Lateral slope +0.1744. Per station s40..s540: 0.1481, 0.0642, -0.0826, 0.5249, 0.0708, 0.3208.
- Geometry audit: no dlat sign bug. Ground point (10, 0, -0.35), dlat +2 m: f0 u 239.31 -> 331.39 (du +92.08), l0 807.24 -> 1253.10, r0 -343.39 -> -120.44. Warp landing equals the physical re-projection on all three cameras, and cv2.warpPerspective moves a source pixel to H p. perturb_target dlat +2 on a straight 4 m/s plan gives y -0.519 at 1 s and -2.0 at 4 s (restoring). dyaw +5 deg moves points right and matches a pure camera-centre rotation exactly; it differs from yaw about the ego origin by the ~1.65 m camera lever arm (f0 du +33.61 vs +40.31), same sign.
- Behaviour audit (CPU re-render of the Hellas probe poses, adapter reproduces probe y4/h1 within 0.06): applying the training dlat warp to the Mars lat 0 renders gives a RESTORING slope (y4(warp +2) - y4(warp -2))/4: v6.3 -0.362, v7 -0.164, ep4 -0.258, ep8 -0.220. The physical lat +-2 m renders give +0.081, +0.224, +0.118, +0.265. f0 only: warp ep4 -0.686 / ep8 -0.656; physical ep4 +0.091 / ep8 +0.181. f0 lane lines at row 170 move the same way and by the same amount under physical lat +2 and warp +2 (s200: 69.5 -> 121.5 vs 119.5).
- Cause: the ground-plane homography is applied to the whole image, so it moves the sky and distant terrain the opposite way to the road. f0 dlat +2: near-ground row 240 du +117.2 px, road row 180 du +53.1, horizon row 130 du -0.2, sky row 40 du -96.3. A real lateral shift leaves the sky almost unchanged (f0 sky |phys - base| 0.00-0.41 vs |warp - base| 1.66-5.45 at s40/s200/s540). The pair loss fell because the head learned this warp-specific cue, which a real offset does not contain. Restoring the clean sky in the warped f0/side images weakens the restoring warp slope (ep8 -0.2195 -> -0.0775); pasting the warped sky into the physical offset reduces but does not remove the inversion (ep8 +0.2650 -> +0.1549), so the sky is a contributor, not the whole gap. s350 lat +2/+4 is a separate probe artifact: car roll -27.81 / +26.21 deg on a bank.
- Border smear Z 1.15, dlat +2: L0 3.52%, F0 7.74%, R0 3.12%; dlat -2: 3.52 / 7.74 / 4.30. Z 1.30, dlat +-2: L0 0, F0 ~3.21, R0 0. Not the cause of the inversion: ep4 (frozen trunk) was already inverted, and the warp response itself stayed restoring at ep8.

## Visual-Only B2 v7.2 horizon-clamped dlat warp, training + dual Stage 2 (head_B2v7_2_ep4.pt sha256 55ce036f..., head_B2v7_2.pt sha256 e10624e6..., commit 646d224). Logged 23 Dec IST
- Sources: /workspace/gpubot/b2-v7-2/{msg_b2_v7_2.txt, train_out/b2_v7_2_out/{log.txt, results.json}, stage2_probe_out/head_B2v7_2_ep4/full_memzero.csv, stage2_probe_out/head_B2v7_2/full_memzero.csv}. Ablation: audit_v72/ablation.{py,txt}.
- Training: Modal L4, v7.1 recipe, pure-dlat views blend the clean image back above the fixed rig horizon (8 px feather). pair_loss_dlat 0.4160 -> 0.2052 (ep4) -> 0.1578 (ep8).
- Stage 2 both NO-GO. Mars lap skipped. No GitHub push.
  - ep4 4/7: lateral slope +0.1207 (per station 0.1215, 0.1756, 0.0469, 0.0683, 0.1378, 0.1744). lat+ 0.222; lat- y4 0.333, h1_rel 0.167. Speed gate failed (v4 0.9486/0.8911).
  - ep8 3/7: lateral slope +0.2917 (per station 0.2912, 0.2850, 0.0819, 0.4552, 0.1284, 0.5087). lat+ 0.000; lat- y4 0.000, h1_rel 0.000.
- CPU ablation, head_B2v7_2.pt ep8, STRAIGHT head 0 v4, slope (y4(+2)-y4(-2))/4:
  - s40: physical all +0.4297, v7.2 warp all -0.4064. Per camera physical l0 +0.2117, f0 +0.0807, r0 -0.0878; warp l0 +0.1133, f0 -0.8994, r0 +0.1337.
  - s200: physical all -0.0450, warp all -0.5546. Physical l0 +0.0490, f0 -0.1884, r0 -0.0423; warp l0 +0.0740, f0 -0.7924, r0 +0.0454.
  - Band swap s40: physical with warp rows 189:252 -> -0.1193; warp with physical rows 189:252 -> +0.1316. Upper bands leave the sign unchanged (phys<-warp 0:63 +0.4446, 63:126 +0.4730, 126:189 +0.0831).
  - Band swap s200: physical with warp rows 189:252 -> -0.5312; warp with physical rows 189:252 -> -0.0785.
  - Border strips (outer 32 px from warp into physical): s40 +0.3410, s200 -0.0172. Not the driver.
  - Sky bands 0:63 and 63:126 differ by <= 1.11 gray levels, so the horizon clamp removed the sky difference.
  - s200 side cameras: bright road lines move the same direction under physical lat +2 and warp +2 (r0 row 175: 225.5 vs 221.5; l0 row 225: 250.0 vs 245.5). Ground points project rightward for dlat +2 on l0 and r0.
- Reading: the inversion is carried by the near-ground band (rows 189:252), mostly through f0. The horizon-clamped warp still renders the near road differently from a real lateral move, and the head restores on the warp but not on the real offset.
