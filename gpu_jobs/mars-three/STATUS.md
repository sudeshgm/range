status: DONE
run: 2026-12-06 20:13 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: 42de99e530290e80623055a10496525e2c5e98ab
command: ROVER=ipad MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py (NASA look)
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, look=nasa, steps=85, distance_m=29.21, final_v=0.0, command [0.0, 0.0, 0.0004], tracking_error_m mean=1.81 max=9.611, model_calls=11, stop_reason=off_road, progress_m=22.0
  ipad: loaded, mode=mars, look=nasa, steps=81, distance_m=21.33, final_v=0.0, command [0.0, 1.0, 0.0], tracking_error_m mean=2.128 max=7.829, model_calls=11, stop_reason=off_road, progress_m=18.0
  sgdrive: loaded, mode=mars, steps=202, distance_m=265.16, final_v=0.0, command [-1.0, 1.0, 0.0], tracking_error_m mean=1.587 max=9.811, model_calls=26, stop_reason=off_road, progress_m=280.0
trace: out/trace.json holds the commands from the real forwards on Hellas (4 s plan hold, NAVSIM style) for all three rovers. Mars closed-loop complete for djepa (NASA look, off_road at 22 m), ipad (NASA look, off_road at 18 m), and sgdrive (off_road at 280 m).
note: manifest matches SHA 42de99e530290e80623055a10496525e2c5e98ab. Every rover loaded. Mars closed-loop for all three (STEPS=finish, plan hold) complete; none finished the route (all stopped off_road).
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
