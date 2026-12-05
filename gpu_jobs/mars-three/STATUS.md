status: DONE
run: 2026-12-05 08:10 IST
by: gpu-bot
platform: Modal suduec74, 1x Tesla T4, pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime (Python 3.11, torch 2.5.1+cu124)
range_main_sha: df6f7ad1fbfada115b845c993e643992500c7dbb
requested_sha_ancestor: 0a34cd99f779c1d42794ce7f8f116400e9f408b6 (verified ancestor)
command: python3 gpu_jobs/mars-three/infer.py
rc: 0
paid: 0
rovers:
  djepa: loaded, command [steer -0.009, throttle 0.0, brake 1.0]
  ipad: blocked (weights are on Google Drive, but PadModel is not wired. No command invented.)
  sgdrive: blocked (SII-Whaleice/SGDrive uses custom class InternVLChatModel_WM. No command invented.)
trace: out/trace.json holds the single djepa command from the real forward. No commands for ipad or sgdrive.
note: Kaggle T4x2 (Python 3.13) fails this runner: Drive-JEPA StateSE2Index (@classmethod @property) needs Python <= 3.12. See out/run_meta.txt.
cpu-bot checked: manifest matches, every rover loaded or blocked. 2026-12-05
