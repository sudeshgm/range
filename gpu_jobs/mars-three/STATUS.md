status: DONE
run: 2026-12-06 11:40 UTC
by: gpu-bot
platform: Kaggle T4
range_main_sha: 97c6fe66e2e0bae6d47aade617c445b4a85d066d
command: ROVER=ipad MODE=mars STEPS=20 python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, steps=20, distance_m=14.0, final_v=2.558, command [0.0, 0.0, 0.0112], tracking_error_m mean=0.613 max=2.677, model_calls=3
  ipad: loaded, mode=mars, steps=20, distance_m=6.37, final_v=1.469, command [0.0, 0.779, 0.0], tracking_error_m mean=0.462 max=2.959, model_calls=3
  sgdrive: loaded, command [-0.016, 0.13, 0.0]
trace: out/trace.json holds the djepa commands from the real forward on Hellas (4 s plan hold, NAVSIM style). ipad mars closed-loop also complete (4 s plan hold).
note: manifest matches SHA 5be5d610330162703ff519d766dcc323ef6bb816 (inference unchanged). Every rover loaded. Mars closed-loop for djepa and ipad complete with plan hold. Viewer replay commit 97c6fe66 is post-processing only.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
