status: DONE
run: 2026-12-06 18:01 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: 35e88c1b33bbf1ad2fb55120c35b803835f04dae
command: ROVER=djepa MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, steps=102, distance_m=82.03, final_v=0.0, command [0.0, 0.0, 0.0112], tracking_error_m mean=1.215 max=7.819, model_calls=13, stop_reason=off_road, progress_m=88.0
  ipad: loaded, mode=mars, steps=20, distance_m=6.37, final_v=1.469, command [0.0, 0.779, 0.0], tracking_error_m mean=0.462 max=2.959, model_calls=3
  sgdrive: loaded, command [-0.016, 0.13, 0.0]
trace: out/trace.json holds the djepa commands from the real forward on Hellas (4 s plan hold, NAVSIM style). ipad mars closed-loop also complete (4 s plan hold).
note: manifest matches SHA 35e88c1b33bbf1ad2fb55120c35b803835f04dae. Every rover loaded. Mars closed-loop for djepa (STEPS=finish, stopped off_road at 88 m) and ipad complete with plan hold.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
