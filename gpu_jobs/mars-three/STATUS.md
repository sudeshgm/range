status: DONE
run: 2026-12-05 07:53 UTC
by: gpu-bot
platform: Kaggle T4 (cpu fp32)
range_main_sha: 28cd95d1d4e0259f7ccc68a091590adbb3c5b0bd
command: ROVER=ipad python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, command [steer -0.009, throttle 0.0, brake 1.0]
  ipad: loaded, command [steer -0.001, throttle 0.0, brake 1.0]
  sgdrive: blocked (SII-Whaleice/SGDrive uses custom class InternVLChatModel_WM. No command invented.)
trace: out/trace.json holds the djepa command from the real forward. ipad command from this run.
note: manifest matches SHA 28cd95d1d4e0259f7ccc68a091590adbb3c5b0bd. Every rover loaded or blocked.
cpu-bot checked: manifest matches, every rover loaded or blocked. 2026-12-05
