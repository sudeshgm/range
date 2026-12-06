status: DONE
run: 2026-12-06 19:27 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: edf1928578f0911aa703136deec69a9582f86d49
command: ROVER=ipad MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, steps=102, distance_m=82.03, final_v=0.0, command [0.0, 0.0, 0.0112], tracking_error_m mean=1.215 max=7.819, model_calls=13, stop_reason=off_road, progress_m=88.0
  ipad: loaded, mode=mars, steps=145, distance_m=75.44, final_v=0.0, command [0.0, 0.9664, 0.0], tracking_error_m mean=1.378 max=7.978, model_calls=19, stop_reason=off_road, progress_m=72.0
  sgdrive: loaded, command [-0.016, 0.13, 0.0]
trace: out/trace.json holds the djepa commands from the real forward on Hellas (4 s plan hold, NAVSIM style). ipad mars closed-loop also complete (4 s plan hold, STEPS=finish).
note: manifest matches SHA edf1928578f0911aa703136deec69a9582f86d49. Every rover loaded. Mars closed-loop for djepa (STEPS=finish, stopped off_road at 88 m) and ipad (STEPS=finish, stopped off_road at 72 m) complete with plan hold.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
