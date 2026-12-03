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
