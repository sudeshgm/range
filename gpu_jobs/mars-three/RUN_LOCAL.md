# Run the pending Range laps on your own T4 / A100 (one script, results pushed to GitHub)

`gpu_jobs/mars-three/run_all_local.sh` runs every pending closed-loop lap back to back on this machine. After **each** lap it
commits and pushes that lap's predictions, trace, metrics and a few frames to the **`results-local`** branch of
`sudeshgm/range` (never to `generic-adapters` or `main`, so it cannot conflict with code pushes). It continues when a lap fails,
skips laps that already have results (yours, another machine's, or GPU Bot's on Kaggle), and can be stopped and re-run at any time.

It runs the repo's own lap command, unchanged. It does not touch the physics, the fairness rules or the models (Mars gravity 3.71,
grip 0.72, `hellas.json`, the 0.45 drive factor, cameras + ego status + turn command only):

```
SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=<r> [RANGE_WORLD=underwood] [EGO_CF=pick|sweep] [TOAD=1] [ORACLE_EDGES=1] python3 gpu_jobs/mars-three/infer.py
```

The only extra setting is `FRAME_EVERY=4` (save a camera frame every 2 s so the last seconds before the end exist; frames never affect the lap).

## 1. Prerequisites

| | |
|---|---|
| OS | Linux (Ubuntu 22.04 / 24.04) or WSL2 with GPU passthrough |
| GPU | T4 16 GB **or** A100; NVIDIA driver >= 535 (`nvidia-smi` works) |
| Python | 3.10 - 3.13 with `python3-venv` (`sudo apt install python3-venv`) |
| git | any recent git; a GitHub login that can **push** to `sudeshgm/range` (section 2) |
| RAM | 16 GB minimum, 32 GB recommended (TOAD laps ~9 GB, sgdrive laps ~11-14 GB in FP32) |
| Disk | >= 60 GB free: venv with CUDA torch ~8 GB, weights ~12 GB (sgdrive ~5.3 GB, hydra / gtrs_dense ~1 GB each, TOAD 0.3 GB, ltf), repo clones, ~0.3 GB of frames per running lap (deleted after the push) |
| sudo | once, for the Chromium system libraries of the woods renderer (`playwright install-deps`). Without sudo: `SKIP_CHROME_DEPS=1` and point `RANGE_CHROME` at an installed Chrome / Chromium |
| Network | GitHub, Hugging Face (all weights used here are public, no HF token needed; `HF_TOKEN` is used if set), no Kaggle / Modal / Drive |

## 2. Push access (do this first)

The script pushes with **your own git credentials**; it never stores or reads a token itself. Pick one:

**HTTPS + token** (simplest): create a GitHub token that can write to `sudeshgm/range` (classic token with the `repo` scope, or a
fine-grained token with *Contents: Read and write* on that repo). Then
```bash
git clone https://github.com/sudeshgm/range.git range-local
cd range-local
git config credential.helper store      # or: gh auth login && gh auth setup-git
git ls-remote origin                    # username = your GitHub user, password = the token; it is remembered
```

**SSH**: add your key to GitHub, then `git clone git@github.com:sudeshgm/range.git range-local`.

The script proves the push works in the first minute (it pushes the empty results branch) and stops with a clear message if it cannot.
Use `--no-push` to commit results locally only.

## 3. Clone, checkout, setup (once per machine)

```bash
git clone https://github.com/sudeshgm/range.git range-local      # skip if already cloned in section 2
cd range-local
git checkout generic-adapters && git pull --ff-only
bash gpu_jobs/mars-three/run_all_local.sh setup
```

`setup` creates `.local-run/venv`, installs CUDA torch + the Python dependencies + Playwright Chromium (the woods renderer; on a
GPU machine it uses EGL/Vulkan, with a software SwiftShader fallback exactly like the Kaggle path), downloads the weights for every
pending lap (the repo's own `download_weights.sh`, with its size / sha256 checks), and runs the CPU sanity check `mars_scene.py --check`.
Different CUDA? `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 bash .../run_all_local.sh setup`.
Use a **dedicated clone** for this: laps write into `gpu_jobs/mars-three/out/` and `git pull` while a run is going is not supported.

## 4. Dry run (no GPU needed, runs nothing)

```bash
bash gpu_jobs/mars-three/run_all_local.sh plan -v
```

Prints the machine (GPU / RAM / disk), whether Chrome and torch are ready, whether the results remote is reachable, every lap with its
exact command, output tag, estimated hours and status (`pending`, `done-results`, `done-gpubot`, `claimed`, `skip-a100`, ...), which weights are still
missing, and the new adapter rovers found in this checkout.

## 5. Run

Copy-paste, **T4**:
```bash
cd range-local && git pull --ff-only          # picks up newly pushed adapters
nohup bash gpu_jobs/mars-three/run_all_local.sh run --machine sudesh-t4 --profile t4 > run-t4.log 2>&1 &
tail -f run-t4.log
```

Copy-paste, **A100** (starts with the longest laps; also runs the A100-only models):
```bash
cd range-local && git pull --ff-only
nohup bash gpu_jobs/mars-three/run_all_local.sh run --machine sudesh-a100 --profile a100 > run-a100.log 2>&1 &
tail -f run-a100.log
```

(`tmux` / `screen` work as well as `nohup`.) `--profile` is auto-detected from `nvidia-smi` (>= 30 GB = a100), so it can be left out.

**Two machines at once.** Before each lap the script pushes a small claim file to the results branch; the other machine sees it and takes the next
lap, so the T4 and the A100 never run the same lap. If you want a fixed split instead: A100 `--only 'sgdrive.*'`, T4 `--skip 'sgdrive.*'`.

### Subsets and options

| Want | Add |
|---|---|
| one scene only | `--scenes hellas` or `--scenes underwood` |
| some laps only | `--only 'hydra_mdp.*'`, `--only 'ltf.egocf@hellas,hydra_mdp.toad@hellas'` (globs on the lap id or the output tag; ids are in `plan`) |
| leave laps out | `--skip 'sgdrive.egocf*'` |
| only the first N laps / a time budget | `--limit 3`, `--max-hours 20` (no new lap starts after that) |
| cold-start arm (START_V=0) | `--cold-start` (tags get the `_sv` suffix) |
| mark a model A100-only | `--a100-only name1,name2` or `A100_ONLY=name1,name2`; the T4 profile then skips it, the A100 profile runs it |
| a model not in the registry list | `EXTRA_ROVERS=name` |
| re-run something that already has results | `--force` |
| retry a lap that failed twice here | `--retry-failed` |
| results to a different remote or branch | `--remote <name-or-url>`, `--results-branch <name>` |
| no pushing, no claims | `--no-push`, `--no-claims` |
| kill a hung lap after N hours | `--timeout-h N` (default 30) |

### Resume

Just run the same command again. Finished laps are found on the results branch (and in your local `.local-run/results-wt` if a push had failed;
it is re-pushed), laps GPU Bot pushed to `generic-adapters` `out/` also count as done, a lap that failed is retried up to 2 times per machine,
and a lap interrupted with Ctrl-C releases its claim. A lap that is killed (power loss) keeps its claim for 40 h (`CLAIM_TTL_H`); `--force` ignores it.
`bash gpu_jobs/mars-three/run_all_local.sh status` shows done / claimed / pending at any time.

## 6. The lap list (default order) and which machine runs what

All laps fit a T4 16 GB (so a T4 runs everything). `--profile a100` additionally runs anything marked A100-only; nothing is marked yet because the
new adapters have not had a GPU run (first run of an adapter is its first GPU test: a failure is recorded, pushed and skipped).

| # | Lap id (scene = hellas and underwood unless noted) | Output tag (Hellas) | Round-1 label | T4 h (Hellas) |
|---|---|---|---|---|
| 1 | `hydra_mdp.v3` | `hydra_mdp_openscene_v3` | baseline | 2.1 (derived) |
| 2 | `sgdrive.v3` | `sgdrive_openscene_v3` | baseline | 4.6 (derived) |
| 3 | `hydra_mdp.egocf` | `hydra_mdp_openscene_v3_egocf` | R1.1 method, `EGO_CF=pick` | 3.3 |
| 4 | `hydra_mdp.toad` | `hydra_mdp_openscene_v3_toad` | R1.2 method, `TOAD=1` (~9 GB RAM) | 3.5 |
| 5 | `hydra_mdp.oracle` (**Hellas only**, the code refuses the woods) | `..._oracleedges_diag` | R1.3 **diagnostic only** | 2.1 |
| 6 | `ltf.egocf` | `ltf_openscene_v3_egocf` | R1.1 method | 1.9 |
| 7 | `sgdrive.a8sweep` (`EGO_CF_CALLS=20 STEPS=40`) | `..._a8sweep_diag_n20` | R1.1 A8 **diagnostic** | 0.6 |
| 8 | `gtrs_dense.toad` | `gtrs_dense_openscene_v3_toad` | R1.2 method | ~3.5 (assumed = hydra TOAD) |
| 9 | `sgdrive.egocf` (last of Round 1) | `sgdrive_openscene_v3_egocf` | R1.1 method | 16 |
| 10+ | new adapters found in `registry.py`: any rover that is not one of the 19 built ones (expected: ZTRS, DriveSuprim, SimScale camera-only DiffusionDrive, DiffusionDrive-nuScenes, CLAP-AD LTFv6, VeteranAD+, SimScale GTRS-Dense, SimScale LTF, LTFv7, RAP-DINO); `plan` prints which are present and logs the ones missing | `<rover>_openscene_v3` or `<rover>_nusc3s_v3` | new adapter baseline | unmeasured |

Woods (`_underwood`) tags add the suffix `_underwood`. All laps: ~38 h of T4 time for Hellas plus about as much again for the woods
(the Hellas hours are measured / derived from the per-call costs in JOB.md; woods laps are not measured; an A100 should be quicker, also unmeasured).
`plan` prints the total for exactly what is left. `--scenes hellas` halves it.

## 7. Where the results land

Branch **`results-local`** of `https://github.com/sudeshgm/range` (created by the first run). Per lap, one commit:

```
results/<tag>__<machine>/summary.json          rover, scene, status, finished, stop_reason, distance_scored_m, end_s_m, end_lateral_m,
                                               plan_follow_*, wall_clock_gpu_h, model_calls, off_road_s, load/render/forward seconds, trace_path, command, code sha
results/<tag>__<machine>/mars_<tag>.json[.gz]  the full lap log (every model call, every row), same file GPU Bot commits as out/mars_<tag>.json
results/<tag>__<machine>/predictions_<tag>.json[.gz]   the model's plan (raw_plan, world_plan, selected_index) at every call
results/<tag>__<machine>/trace_<tag>.json[.gz] controls, same shape as out/trace_v3[_underwood].json
results/<tag>__<machine>/run_meta_<tag>.txt, manifest_<tag>.json, lap.log.gz
results/<tag>__<machine>/frames/               the first frame + the frames in the last ~5 s + the last two saved ones (stride 2 s), 3 cameras each
results/summary_<machine>.csv / .md            one row per lap: rover, scene, distance scored, end reason, s and lateral offset at the end, plan_follow, wall-clock GPU hours, trace path
failed/<tag>__<machine>__<time>/               a lap that errored: summary.json, failure_tail.txt, lap.log.gz
claims/                                        who is running which lap (temporary)
```

Files over 8 MB are gzipped; if a file would still pass 60 MB it is slimmed (per-call provenance and per-tick controls dropped, noted in `summary.json`).
Videos and all frames are never pushed. `end_s_m` / `end_lateral_m` are the rover's position on the centreline at the last row (lateral > 0 = left in the sim's convention);
`wall_clock_gpu_h` is the whole `infer.py` run (model load, render, forward).

Read them from anywhere: `git fetch origin results-local && git log origin/results-local --stat | head`, or browse the branch on GitHub.

## 8. Troubleshooting

* *push rejected / auth prompt in a background run*: fix credentials (section 2), then re-run; unpushed commits stay in `.local-run/results-wt` and go out on the next push.
* *a lap ends `failed`*: `failed/<tag>__.../failure_tail.txt` holds the traceback. The script moves on; after 2 failures on a machine the lap is skipped (`--retry-failed`).
* *"headless chrome MISSING"*: run `setup`; without sudo set `SKIP_CHROME_DEPS=1` and `RANGE_CHROME=/path/to/chrome`. Hellas laps do not need Chrome (`--scenes hellas`).
* *out of GPU memory*: laps are tested for a T4 16 GB; do not run anything else on the GPU.
* Nothing here edits tracked files except `gpu_jobs/mars-three/out/` (manifest and trace files) in your clone; do not commit from this clone.
