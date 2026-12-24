# nasa_v2 (marslook=nasa_v2 / MARS_LOOK=nasa_v2), branch rg-mars-v2 in /workspace/rg-mars, local commit only
- Default nasa byte-identical: all 68 Hellas --sample frames (every rover/camera) sha256-equal between base df25587 and the nasa_v2 commit; the 9 rg9 recorded hashes also match. classic ltf cam_f0 frame identical (f04f25a1f78e1e28).
- Parity (viewer vs mars_scene.py, 10 poses, mean MAD /255): nasa 7.08 (baseline), nasa_v2 6.36. Per-pose in parity_nasa*.json.
- Render s/frame at 960x540 (render_times.json): nasa 1.3-1.7, nasa_v2 1.4-1.8 (about +8%).
