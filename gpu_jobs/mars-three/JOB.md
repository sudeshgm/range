# GPU job: three Mars rovers, one model each

CPU Bot does not run this. GPU Bot does. Free only: Kaggle first, then Modal, then Colab. `paid=0`. No auto top-up.

## Who drives

| Rover id | Family | Model | Card |
|---|---|---|---|
| `djepa` | Latent future, then a path | Drive-JEPA, perception-free, ViT-L, one front camera, 307M | T4 B, shared |
| `ipad` | Propose paths, score, pick one | iPad, ResNet-34, camera only | T4 B, shared, not at the same time as Drive-JEPA |
| `sgdrive` | Vision-language model | SGDrive-2B (InternVL3-2B) plus its small decoder | T4 A, alone |

A T4 is 16 GB, FP16 and INT8, and it has no BF16. Cast any BF16 checkpoint to FP16. Do not use FlashAttention. Do not put all three forwards on one card.

## Run

```bash
git clone https://github.com/sudeshgm/range.git && cd range
python3 gpu_jobs/mars-three/infer.py --smoke
```

If `gpu_jobs/mars-three/inbox/clip.json` is present, drop `--smoke` and write the lap.

Official code and weights only. If a download 404s, that rover is `blocked`. Do not substitute another model. SGDrive's checkpoint was still marked "coming soon" when this job was written. A blocked rover is a valid result.

## Output

Commit only these, on `main`, message starting with `gpu-bot:`:

- `gpu_jobs/mars-three/out/run_meta.txt` — `nvidia-smi`, torch version, `paid=0`
- `gpu_jobs/mars-three/out/manifest.json` — per rover: loaded or blocked, and why
- `gpu_jobs/mars-three/out/trace.json` — only if at least one rover produced real commands
- `gpu_jobs/mars-three/STATUS.md` — `DONE` or `BLOCKED`

`trace.json` shape:

```json
{"world":"hellas","dt":0.5,"cars":{"djepa":[[0,0.2,0]],"ipad":[[0,0.2,0]],"sgdrive":[[0,0,1]]}}
```

Each row is `[steer, throttle, brake]`. Steer is -1..1, positive left. Do not write poses. Do not commit weights, datasets, or the Mars rover mesh.

## Mars closed loop (MODE=mars)

```bash
ROVER=djepa bash gpu_jobs/mars-three/download_weights.sh
MODE=mars STEPS=20 ROVER=djepa python3 gpu_jobs/mars-three/infer.py   # or ROVER=ipad / ROVER=sgdrive
```

- Scene: `mars/hellas.json` is baked from `src/range/worlds.ts`, `plant.ts` and `view.ts` by
  `node --experimental-strip-types --import ./scripts/mars-world/register.mjs scripts/mars-world/export.ts`.
  `infer.py` refuses to run if those sources changed since the bake. `mars_scene.py --check` proves the Python port
  of heightAt and stepCar matches the TypeScript reference values.
- Cameras (official feature builders): djepa cam_f0 512x256 (crop 28 px top/bottom, current + previous frame);
  ipad cam_b0/f0/l0/r0 768x432 each (0.4 x 1920x1080, padded to 448, BGR order as the official normalize does);
  sgdrive cam_f0 1920x1080 files, 4 history frames.
- Control (NAVSIM style, "Option A"): the model is called at t = 0, 4, 8 s (rows 0, 8, 16; `PLAN_HOLD` poses, default
  8 = the full 4 s plan) from the simulated state at that moment. The 8-pose plan is held, anchored in the world.
  Each 0.5 s row inverts the viewer's plant (slope, drag, rolling, off-road terms, throttle/brake gains, the 0.14 s
  input lag, true arc length, wheel = atan(kappa L)) so the rover reaches the plan's pose for that row's end time
  from where it actually is. No gains, no tuning. A plan the plant cannot follow shows up as `saturated` commands
  and `tracking_error_m` in the log; nothing is hidden. Rows go to `out/trace.json` under `cars.<rover>`; other
  rovers are kept. `out/mars_<rover>.json` has `calls` (raw plan, world plan, ego, frames, which rows each call
  fed) and `steps` (per row: call, plan index, target, raw/applied/saturated command, poses, tracking error).
  Frames of every model-call step are in `out/frames/`.
- Weights: manifest `weights_matched` is `n/total` tensors (djepa 396/396, ipad 423/423, sgdrive vlm + planner).
  Anything under 100%, or extra checkpoint tensors, fails the run.
- `scripts/mars-world/replay.ts out/trace.json` replays a trace through the viewer's own simulate.ts.
