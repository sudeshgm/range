status: DONE
run: 2026-12-06 20:05 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: 5d8bab1bf40bdb8de2038e50f5b80fa7bc75af94
command: ROVER=djepa MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py (NASA look)
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, look=nasa, steps=85, distance_m=29.21, final_v=0.0, command [0.0, 0.0, 0.0004], tracking_error_m mean=1.81 max=9.611, model_calls=11, stop_reason=off_road, progress_m=22.0
  ipad: loaded, mode=mars, steps=145, distance_m=75.44, final_v=0.0, command [0.0, 0.9664, 0.0], tracking_error_m mean=1.378 max=7.978, model_calls=19, stop_reason=off_road, progress_m=72.0
  sgdrive: loaded, mode=mars, steps=202, distance_m=265.16, final_v=0.0, command [-1.0, 1.0, 0.0], tracking_error_m mean=1.587 max=9.811, model_calls=26, stop_reason=off_road, progress_m=280.0
trace: out/trace.json holds the commands from the real forwards on Hellas (4 s plan hold, NAVSIM style) for all three rovers. Mars closed-loop complete for djepa (NASA look, off_road at 22 m), ipad (off_road at 72 m), and sgdrive (off_road at 280 m).
note: manifest matches SHA 5d8bab1bf40bdb8de2038e50f5b80fa7bc75af94. Every rover loaded. Mars closed-loop for all three (STEPS=finish, plan hold) complete; none finished the route (all stopped off_road). djepa re-run with NASA visuals.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
