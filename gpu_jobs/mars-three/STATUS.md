status: DONE
run: 2026-12-06 20:33 UTC
by: gpu-bot
platform: Modal T4
range_main_sha: 0c871e50ffaf4b92edf28117d01cb4202626538d
command: ROVER=sgdrive MODE=mars STEPS=finish python3 gpu_jobs/mars-three/infer.py (NASA look)
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, look=nasa, steps=85, distance_m=29.21, final_v=0.0, command [0.0, 0.0, 0.0004], tracking_error_m mean=1.81 max=9.611, model_calls=11, stop_reason=off_road, progress_m=22.0
  ipad: loaded, mode=mars, look=nasa, steps=81, distance_m=21.33, final_v=0.0, command [0.0, 1.0, 0.0], tracking_error_m mean=2.128 max=7.829, model_calls=11, stop_reason=off_road, progress_m=18.0
  sgdrive: loaded, mode=mars, look=nasa, steps=301, distance_m=305.43, final_v=0.0, command [-1.0, 1.0, 0.0], tracking_error_m mean=1.813 max=14.566, model_calls=38, stop_reason=off_road, progress_m=570.0
trace: out/trace.json holds the commands from the real forwards on Hellas (4 s plan hold, NAVSIM style) for all three rovers. Mars closed-loop complete for djepa (NASA look, off_road at 22 m), ipad (NASA look, off_road at 18 m), and sgdrive (off_road at 570 m).
note: manifest matches SHA 0c871e50ffaf4b92edf28117d01cb4202626538d. Every rover loaded. Mars closed-loop for all three (STEPS=finish, plan hold) complete; none finished the route (all stopped off_road).
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
