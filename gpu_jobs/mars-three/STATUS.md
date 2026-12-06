status: DONE
run: 2026-12-06 11:30 UTC
by: gpu-bot
platform: Kaggle T4
range_main_sha: 0430d9eacc839bd8e024ca9481714f943dcbd882
command: ROVER=djepa MODE=mars STEPS=20 python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, mode=mars, steps=20, distance_m=14.0, final_v=2.558, command [0.0, 0.0, 0.0112], tracking_error_m mean=0.613 max=2.677, model_calls=3
  ipad: loaded, command [-0.001, 0.0, 1.0]
  sgdrive: loaded, command [-0.016, 0.13, 0.0]
trace: out/trace.json holds the djepa commands from the real forward on Hellas (4 s plan hold, NAVSIM style).
note: manifest matches SHA 0430d9eacc839bd8e024ca9481714f943dcbd882. Every rover loaded. Mars closed-loop for djepa complete with plan hold.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-06
