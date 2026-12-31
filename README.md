# Range

Closed-loop courses for driving policies. The plant has gravity, grip, stones, and pits. A driver only sends steer, throttle, and brake. The next state is the feedback.

Three courses: Hellas Basin (Mars, 3.71 m/s²), Underwood (forest), and Club Circuit (asphalt).

Four drivers:

- **JEPA lookahead** and **Safety gate** are scripted. They may read the heightfield.
- **Late apex** is scripted and does not look for holes.
- **Tiny VLA** is a small conv net. It sees a 32×18 onboard image plus one of two instructions (`Avoid holes`, `Send it`). It was trained by imitation on these courses. It is not Drive-JEPA and not a published VLA.

Drag the view to orbit the selected car. **Behind** looks back down the field. **Q** and **E** orbit. **Chase** snaps the camera back. With **Take the wheel**, A and D steer, W is throttle, S brakes.

## Run

```bash
npm install
npm run dev
```

To run the viewer on another machine (for example an Azure VM), use the launcher: it gets Node >= 22.12, installs,
builds and serves on `0.0.0.0`. See [docs/VIEWER.md](docs/VIEWER.md).

```bash
curl -fsSL https://raw.githubusercontent.com/sudeshgm/range/generic-adapters/scripts/launch-viewer.sh | bash
```

Ground, rocks, and plants are [Poly Haven](https://polyhaven.com/) scans (CC0). See [public/assets/CREDITS.md](public/assets/CREDITS.md). On Mars the car is NASA/JPL's Curiosity rover. The forest truck and the circuit car are Kenney CC0 models.

Retrain the camera net with:

```bash
npx esbuild scripts/train-vla.ts --bundle --platform=node --format=esm --outfile=/tmp/train-vla.mjs
node /tmp/train-vla.mjs
```

That rewrites `src/range/vla-weights.ts`.

## Replay

**Export actions** writes steer, throttle, and brake. Replay those through this plant. Do not send poses. A policy running somewhere else should close the loop: action in, next observation out.

## Mars race, three published models

Hellas starts three rovers and holds them until a trace arrives. One model each:

| Rover | Family |
|---|---|
| Drive-JEPA | Perception-free. One front camera, ViT-L, 307M. |
| iPad | Proposes paths and scores them. ResNet-34, camera only. |
| SGDrive | A 2B vision-language model plus a small decoder. |

They do not share a card. SGDrive takes one T4. The other two share the second T4, one forward at a time. The race is a batch: GPU Bot writes `gpu_jobs/mars-three/out/trace.json`, and this plant replays it. Load that file with the trace control. The rovers stay put until then. They do not pretend.

The request lives in [gpu_jobs/mars-three/JOB.md](gpu_jobs/mars-three/JOB.md). A CPU bot reads `STATUS.md` and does not run the models. GPU Bot is the only one that does, and only on a free card.

## Watching every committed lap

`public/traces/hellas-laps.json` holds every lap in `gpu_jobs/mars-three/out/trace.json` (actions) joined with the results in
`out/manifest.json`. Hellas loads it on start, falls back to the older `hellas.json`, and puts one rover per lap on the same
start. Each rover carries a floating label, `<model> · <mode>` (Hydra-MDP · turn, SGDrive · route-rule, Drive-JEPA · straight),
and the legend lists colour, label, the recorded result (progress of the 946 m lap and why it stopped) and live progress.
All laps / route-rule / straight / turn filter what is drawn; Field is a camera that frames every shown rover; 1× 4× 16× set
the playback speed. Click a rover in the legend to follow it.

After new GPU Bot laps land, refresh the file:

```bash
node scripts/mars-world/build-laps-v3.mjs   # reads out/trace_v3.json + out/manifest.json + recovered out/mars_*_v3.json, writes public/traces/hellas-laps.json
python3 scripts/mars-world/build-topdown-v3.py   # embeds the same plain SETUP=v3 laps in gpu_jobs/mars-three/mars_laps_viewer.html
node scripts/mars-world/build-laps.mjs      # older: reads out/trace.json + out/manifest.json (turn laps)
npm run dev                                 # http://localhost:8080, Hellas
```

Model names live in one table, `src/range/rovers.ts` (`ROVER_NAMES`). A key with no entry is shown as its raw key, and
`npm test` fails if a rover in `registry.py` has no name.

## A real model on a T4

The GPU field sends the selected car's onboard picture and its speed to a machine with a T4. That machine answers with steer, throttle, and brake. Until it answers, the car keeps the policy it already has.

A T4 is 16 GB, FP16 and INT8, and it has no BF16. The first driving net that fits is [METEOR](https://huggingface.co/AutowareFoundation/meteor) (about 54M parameters, Apache-2.0). AutoE2E and comma.ai's openpilot model also fit. Alpamayo 2 Edge is a real driving VLA, but the released weights want BF16, so it is not the T4 model.

On the T4:

```bash
python3 scripts/t4_drive.py --port 8099
```

Put `http://<that machine>:8099/act` in the GPU field and press Use. Positive steer is left.

