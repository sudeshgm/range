# Underwood (woods) hydra_mdp v2 lap — working notes (2026-12-12 01:25 IST)

Commits: 939c1a9 (local, not pushed; code: infer.py, route.py, test_underwood_lap.py), based on 0d629fa (Hellas GPU results).
Uncommitted: JOB.md (woods section + Kaggle command), woods_three_timing.py (adds hydra_mdp rig timing).
Range Graphics ford/pit physics NOT on origin/generic-adapters as of 01:23.

Tests so far (on 939c1a9 code):
- test_underwood_lap OK; test_setup_v2 OK; test_lap_policy passed; test_mars_finish passed; test_route_command passed (no error lines)
- test_generic_pipeline: my run pid 925978 still running, past 15 of 16 tests, last = test_sanity_end_to_end_standin (box overloaded)
- other test_generic_pipeline procs in /workspace/rg-worlds and /workspace/range-graphics belong to other bots; not touched.

Timing (box CPU, SwiftShader, heavily loaded, load ~80-90):
- three.js via headless Chrome, hydra_mdp 3-cam rig (544+960+544 x 512): ~52.5 s wall / ~26 s CPU per model call
- torch port: grid bake + init 249 s; renders did not finish within 1500 s timeout (>625 s per call, upper bound) 
pushed c7cfd22 (939c1a9 + JOB.md/timing) fast-forward 0d629fa..c7cfd22 to origin/generic-adapters

## Final report (01:30 IST)

Commits pushed (fast-forward, 0d629fa..c7cfd22, branch generic-adapters, main untouched):
- 939c1a9 woods output/trace bookkeeping + test_underwood_lap
- c7cfd22 JOB.md woods Kaggle section + woods_three_timing.py hydra_mdp rig / torch timing  <- head
Range Graphics ford/pit physics (8e3bce2, fea60f3 local branch rg-ford-shallow) is NOT on origin yet.

Output key: hydra_mdp_openscene_v2_underwood
  mars_hydra_mdp_openscene_v2_underwood.json, frames/hydra_mdp_openscene_v2_underwood_step*.png,
  manifest.rovers.hydra_mdp_openscene_v2_underwood, run_meta_hydra_mdp_openscene_v2_underwood.txt (adds world=underwood, renderer_backend=...),
  out/trace_v2_underwood.json (cars.hydra_mdp_openscene_v2_underwood). v1 woods: out/trace_underwood.json.

Underwood: centreline 778.2 m, start s=32 (finish posts s=48, 16 m back), need 794.2 m, MAX_STEPS 2076 (Hellas 2481), g 9.81, half-width 4.5 m.
openscene profile from the same start: RIGHT 0-26, STRAIGHT 28-232, RIGHT 234-296, STRAIGHT 298-376, RIGHT 378-444, STRAIGHT 446-656, RIGHT 658-778; RIGHT 36.0 % (Hellas 27.6 %).
turn 30 m/8 deg: RIGHT 0-80, STRAIGHT 82-204, RIGHT 206-454, STRAIGHT 456-606, RIGHT 608-778.
nusc3s at 6 m/s: STRAIGHT 0-240, RIGHT 242-286, STRAIGHT 288-384, RIGHT 386-440, STRAIGHT 442-670, RIGHT 672-768, STRAIGHT 770-778.

Checks (verified, not rewritten): route.py openscene/nusc3s use world samples/length; warm start uses centreline_spawn_fields(world) with FINISH_S=48 (same as plant.ts lineS); update_progress uses world.length; mars_step_limit uses world.length; lap_policy 25 m bound is absolute, no Hellas-only numbers. port check underwood passes. woods.json has 9 pits, 2 fords, 24 stones.

Kaggle command:
```
cd /kaggle/working && rm -rf range && git clone https://github.com/sudeshgm/range.git
cd range && git checkout generic-adapters && git log -1 --format=%H > /kaggle/working/commit.txt
pip install -q playwright && python3 -m playwright install --with-deps chromium
ROVER=hydra_mdp bash gpu_jobs/mars-three/download_weights.sh 2>&1 | tee /kaggle/working/gpu_job.log
cd gpu_jobs/mars-three && RANGE_WORLD=underwood python3 woods_three_timing.py 12 2>&1 | tee -a /kaggle/working/gpu_job.log
cd ../.. && SETUP=v2 RANGE_WORLD=underwood MODE=mars STEPS=finish SAME_START=1 ROVER=hydra_mdp \
  python3 gpu_jobs/mars-three/infer.py 2>&1 | tee -a /kaggle/working/gpu_job.log
echo "rc=${PIPESTATUS[0]} paid=0" > /kaggle/working/run_meta.txt
```
(fallback: add WOODS_RENDERER=torch to the infer line)

Runtime (box CPU, Chrome SwiftShader, box heavily loaded: load 80-90 on 8 cores):
- three.js hydra_mdp 3-camera call: ~52 s wall, ~26 s CPU. hydra_mdp needs 3 camera images per call; history 1.
- calls = rows = ~2 x lap seconds. A finished lap at ~5 m/s ~ 320 calls; the 2076-row cap = 2076 calls.
- torch port: init/bake 249 s; the two timed calls did not finish before the 1500 s timeout, i.e. > ~600 s per 3-camera call on CPU.
- No T4 measurement. On Kaggle, three.js may get the GPU (RANGE_CHROME_GL=auto tries EGL then Vulkan) - the timing script prints the backend and per-frame time; use it.

Tests: test_underwood_lap OK, test_setup_v2 OK, test_lap_policy passed, test_mars_finish passed, test_route_command passed.
test_generic_pipeline: my single run (pid 925978) passed 15 of 16 tests with no failures; the last test (test_sanity_end_to_end_standin) was still running after ~56 min on the overloaded box. Not re-run.
