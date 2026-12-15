#!/bin/bash
# step 1 driver: held-out test frames, then separate training frames (CPU only, resumable)
cd "$(dirname "$0")"
export PYTHONPATH=/workspace/range-plans/setup-v2/overlay:/workspace/range-plans/r1/pydeps:/workspace/range-adapters-src/pydeps2
PY=/workspace/range-venv/bin/python
$PY render_frames.py test 200 && $PY render_frames.py train 240
