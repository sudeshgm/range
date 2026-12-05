status: DONE
run: 2026-12-05 10:54 UTC
by: gpu-bot
platform: Modal T4 (fp32, sdpa)
range_main_sha: 47ac9093415a4e3775e20ef7c5e8d57e5fef6c6b
command: ROVER=sgdrive python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, command [steer -0.009, throttle 0.0, brake 1.0]
  ipad: loaded, command [steer -0.001, throttle 0.0, brake 1.0]
  sgdrive: loaded, command [steer -0.016, throttle 0.13, brake 0.0]
trace: out/trace.json holds the djepa command from the real forward. ipad and sgdrive commands from their runs.
note: manifest matches SHA 47ac9093415a4e3775e20ef7c5e8d57e5fef6c6b. Every rover loaded.
cpu-bot checked: manifest matches, every rover loaded. 2026-12-05
