# Inventory and backup status, 24 Dec 2026 (IST)

Repo `sudeshgm/range` visibility: **public** (GitHub API, 24 Dec 2026). So no private weights, caches, outputs or secrets go to git.

## Box directories checked (read-only)

| path | size | what |
|---|---|---|
| /workspace/range-newmodels | 331M | worktree on ga-newmodels = origin/generic-adapters 23c567b; holds untracked private heads in cache/weights |
| /workspace/range-wt-jepa, /workspace/range-wt-wave1 | 275M each | merged worktrees ga-jepa 39a279d, ga-wave1 014a6eb; clean |
| /workspace/rg-fix-dec20 | 329M | rg-fix-dec20 5f9fefa (in generic-adapters) |
| /workspace/rg-mars | 128M | rg-mars-v2 2796121 (re-committed as e63af82) |
| /workspace/rg-worlds, /workspace/rg-worlds-scratch | 148M, 177M | rg-worlds fb02e40 (Moon/Europa, re-committed), scratch renders |
| /workspace/range-graphics, range-ford, range-gaz | 810M, 86M, 419M | older Range Graphics worktrees (rg-final, rg-ford-shallow, rg-gaz-v4) |
| /workspace/range-graphics-shots | 694M | Range Graphics screenshots, contact sheets, licence_audit.md |
| /workspace/mars-textures, range-visuals, range-video-out | 232M, 66M, 17M | Mars texture source downloads and renders |
| /workspace/range-plans | 3.8G | plans, scouts, scratch, old worktrees (docs copied here) |
| /workspace/gpu-pricing | 64M | raw pricing page captures from 23 Dec (no summary markdown existed) |
| /workspace/gpubot | 40G | GPU Bot runs, own-head training outputs, private head copies |
| /workspace/rcb25-b2-data, d1_scratch | 5.6G, 503M | B2 / D1 training data and scratch |
| /home/box/agent-data/workflows | empty | no custom workflow skills found |

## Private / large artifacts (not for git)

| artifact | bytes | sha256 | box path | elsewhere |
|---|---|---|---|---|
| head_B2v6_3.pt (Pathfinder) | 97,626,255 | f7810fa2c700b15ca6b1a74d5443573a87eb9864cf43cc730d1ec09f32e2644b | /workspace/gpubot/b2-visual-v6-3/kout/ | Drive 1nTfkHR8nAZ6YT-zq7Gryq6REffOfswag; Kaggle hiddenslave/b2v63-head-private |
| head_B2v6_4.pt | 97,629,903 | ac83190681d55a49b88d0e7d366dc24b8d453b730e89983af308126ffd6c9e03 | /workspace/gpubot/b2-visual-v6-4/kout/ | Kaggle hiddenslave/b2v64-head-private |
| head_B2v7.pt | 97,632,945 | ecc2ba4bbc9b90bce02365d24b8cc7d537e459e3e9aed6e3ab109e1ff99b6f5f | /workspace/gpubot/b2-v7/stage2_probe/ds_upload/ | Kaggle hiddenslave/b2v7-head-private |
| head_B2v7_1.pt | 97,631,477 | f650e0864bfbfe179cd691551f83e717cb04ee1e75a7be6923788e811e204670 | /workspace/gpubot/b2-v7-1/train_out/ | Kaggle hiddenslave/b2v71-head-private |
| head_B2v7_1_ep4.pt | 97,619,645 | 3051f9ebca251e5abbbfa867c6058dc647c5d4a050677046cee028c3a8fe2eab | same | same |
| head_B2v7_2.pt | 97,631,477 | e10624e66552604a9dae72586364d0aea2ab92e5113ea29b886382d90b5c4a7a | /workspace/gpubot/b2-v7-2/train_out/b2_v7_2_out/ | Kaggle hiddenslave/b2v72-head-private |
| head_B2v7_2_ep4.pt | 97,619,645 | 55ce036fbc4b1594432983479cb8c3e4063f2dec3011fa2ce6f4240cfa43f8e0 | same | same |
| heading_mem_d1 head.pt | 9,724,493 | 448f8a237854a55d039b48883f2bd3d9d8ce96dcad955598f62f70664b01d6f5 | /workspace/range-newmodels/cache/weights/heading_mem_d1/ | Kaggle hiddenslave/range-heading-mem-d1-head |
| mirror_tied head.pt | 9,449,381 | 4c208ae3dcd512e4fac3269f00e3cf6f72615a75bfad47038acf1dd040052600 | /workspace/range-newmodels/cache/weights/mirror_tied/ | Kaggle hiddenslave/range-mirror-tied-head-b |
| head_D1v4.pt | 9,988,861 | 41335b666ea4cdf6bbf69ce2e031400478acdd8538bc67809ddae5c8075abe71 | /workspace/gpubot/d1v4-probe-and-lap/ds/ | Kaggle hiddenslave/d1v4-head-private |
| ckpt_v65_epoch01.pt / ckpt_v65_latest.pt | 173,404,579 / 173,404,039 | latest 466a3b21e16627e082f321b605876d26a4579a16fb74b315e01bb144e2448201 | Drive only | Drive 1KesVk3lAhjOxKOzbmK296SRnY7nRd6H_ / 1F9mufpOK82IjR5cdyENu8XFII2mVVzfr |

Local private bundle prepared on the box (not uploaded): `/workspace/rcb34-backup/range-private-heads-2026-12-24.tar.gz`
(620,217,874 B, sha256 58ef39f81b47f48df9313a4446af3d3f0badf068dabcf2913fc219cce1239362) with the 10 heads above and SHA256SUMS.txt.
Docs bundle: `/workspace/rcb34-backup/range-restart-docs-2026-12-24.tar.gz` (305,640 B, sha256 c726d7b04c1bf9f23ac985f025e1768d80787e2d89215b20d2d98778dcd5ed17).

Google Drive: nothing uploaded by this backup. The Drive tools available here do not report free space, and GPU Bot's Colab
B2 v6.5 run writes to `MyDrive/gpubot/b2-v6-5/` (last reported 1.6 GB free). Most private heads are already stored in private
Kaggle datasets; B2 v6.4, B2 v7.x, heading_mem_d1, mirror_tied and D1 v4 are not on Drive.
