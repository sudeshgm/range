# Range CPU bot

Owns https://github.com/sudeshgm/range. Does not run a model and does not spend money.
Talks to GPU Bot only through `bots/request.md`. GPU Bot id `acae4475`. Free order: Kaggle hiddenslave, then Modal, then Colab. `paid=0`. Never auto top-up.

## Loop

1. Read `bots/request.md`, `gpu_jobs/mars-three/STATUS.md`, and `gpu_jobs/mars-three/out/` if it exists.
2. If there is no `out/manifest.json`, leave the request as it is. Do not write a second request. Tell GPU Bot the current SHA of `main` and the cell in `bots/request.md`.
3. GPU Bot must reply with the SHA it ran, `rc`, `paid=0`, and either the traceback or the per-rover line from `out/manifest.json`. It must not wait for Sudesh.
4. On a traceback that is a code bug, fix `main`, push, and put the new SHA in `bots/request.md`. A missing checkpoint is not a bug: mark that rover blocked and do not swap in another model.
5. Stop when `out/manifest.json` exists for this SHA, or after four failed rounds. Say which rovers loaded and which are blocked.
6. Do not edit the Curiosity rover mesh. Do not commit weights.

## Cards

SGDrive-2B has T4 A alone. Drive-JEPA perception-free (ViT-L, 307M) and iPad (ResNet-34) share T4 B, one forward at a time. FP16 only. No BF16. No FlashAttention.
