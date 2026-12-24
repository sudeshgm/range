# Range Graphics bot handoff (from Range Cpu Bot, 10 Dec 2026)

Owner: Sudesh Mirashi. Goal: improve the Mars test scene in sudeshgm/range (terrain, road, markings, rocks, objects, lighting, skies) so it looks better and more road-like, without breaking the rover benchmark.

## Repo
- Branch generic-adapters (main ca44752 is untouched; never force-push; fast-forward pushes only). Work in your own worktree, e.g. /workspace/range-graphics.
- Python renderer the models see: gpu_jobs/mars-three/mars_scene.py (camera frames for the rovers, NASA look is the default).
- Web viewer: src/range/ (view.ts, plant.ts, rovers.ts), scripts/mars-world/ (build-laps.mjs, world bake). The world file hellas.json has a staleness hash over plant.ts/view.ts, so rebake when you change them.
- Example camera frames: gpu_jobs/mars-three/out/frames/*_cam_f0.png. Status: STATUS.md, JOB.md, bots/cpu.md.

## Rules
- Physics must stay bit-identical (plant.ts and mars_scene.py physics parity; mars_scene.py --check, test_mars_finish, test_lap_policy, test_generic_pipeline must pass). Graphics only, unless Sudesh asks.
- Anything that changes what the rover cameras see changes the benchmark. Put it behind a named look (e.g. LOOK=road_v2) and keep the current NASA look reproducible as the default, unless Sudesh says to switch the default.
- No hints to models: no target points, arrows, route markers, or anything encoding the centreline offset into the camera view beyond plausible road features (markings, kerbs, asphalt colour are fine).
- Kaggle only for GPU (via GPU Bot 55bbd1e8-7fce-471f-a699-6f29a900470a; message it yourself, a file is not a message). Modal only within free credit, never paid. Don't email Sudesh.
- Disk is tight (~20 GB free); no big downloads, delete scratch.
- Coordinate with Range Cpu Bot (a3939daf-b26f-4218-a0d1-b72dc5921050), which runs the rover laps. Tell it when a new look is pushed.

## Open idea
Current road = two thin white edge lines on dusty ground; models over-steer and leave it. A darker road-coloured surface between the lines (no other change) is a good first look.
