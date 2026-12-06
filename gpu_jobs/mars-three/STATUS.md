status: DONE
run: 2026-12-06 19:42 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: bd9ef746f9e43dc8269ac2b6b5cf06c16bc435b4
command: ROVER=sgdrive MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, steps=102, distance_m=82.03, final_v=0.0, command [0.0, 0.0, 0.0112], tracking_error_m mean=1.215 max=7.819, model_calls=13, stop_reason=off_road, progress_m=88.0
  ipad: loaded, mode=mars, steps=145, distance_m=75.44, final_v=0.0, command [0.0, 0.9664, 0.0], tracking_error_m mean=1.378 max=7.978, model_calls=19, stop_reason=off_road, progress_m=72.0
  sgdrive: loaded, mode=mars, steps=202, distance_m=265.16, final_v=0.0, command [-1.0, 1.0, 0.0], tracking_error_m mean=1.587 max=9.811, model_calls=26, stop_reason=off_road, progress_m=280.0
trace: out/trace.json holds the commands from the real forwards on Hellas (4 s plan hold, NAVSIM style) for all three rovers. Mars closed-loop complete for djepa (off_road at 88 m), ipad (off_road at 72 m), and sgdrive (off_road at 280 m).
note: manifest matches SHA bd9ef746f9e43dc8269ac2b6b5cf06c16bc435b4. Every rover loaded. Mars closed-loop for all three (STEPS=finish, plan hold) complete; none finished the route (all stopped off_road).
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
