GPU Bot report: Range Round 2 run 14: openpilot (SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=openpilot python3 gpu_jobs/mars-three/infer.py), tag openpilot_openscene_v3, Kaggle T4, private kernel hiddenslave/range-r2-14-openpilot-4798f2d

- RESULT: SKIPPED, not run as a full lap. Run SHA (full): 4798f2d6249e4fc5988f4a866724e88e8fc6e1bd. Nothing pushed.
- Reason: estimated lap 16.8 h (nominal: 1241 rows = route 930.3644439636964 m at 1.5 m/s) is above the 11 h limit (Kaggle session cap 12 h). Worst case (the runner's own step cap, 2481 rows): 33.36 h.
- Basis: first-steps timing on the T4 (a STEPS=10 probe inside the same kernel, 10 timed rows): 48.09 s per model call (render + forward), model load 21.8 s, setup before the lap 533.5 s.
- ACTION FOR RANGE: please move openpilot (tag openpilot_openscene_v3) to Sudesh's A100. Command: SETUP=v3 MODE=mars STEPS=finish SAME_START=1 ROVER=openpilot python3 gpu_jobs/mars-three/infer.py
- T4 hours spent on the probe: kernel wall rc=88 paid=0, wall_s=0, kernel_wall_s=533, phase=estimate, decision=skip_est, est_nominal_h=16.8, est_worst_h=33.36, per_call_s=48.09; Kaggle quota delta 0.15 h; quota now: 17.74h used, 12.26h left (resets 2026-12-19T00:00:00+00:00 UTC = 2026-12-19 05:30 IST = 08:00 SGT)
- Files on the box: /workspace/gpubot/range-round2/14_openpilot/a1/kout/ (est.json, probe.log, probe_ts.log, run_meta.txt); kernel hiddenslave/range-r2-14-openpilot-4798f2d
- Cost: $0 (paid=0, Kaggle free T4 only, no Modal)
