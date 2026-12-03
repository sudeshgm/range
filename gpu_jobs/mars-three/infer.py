#!/usr/bin/env python3
"""Mars race smoke and lap for GPU Bot. Does not invent commands."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOB = Path(__file__).resolve().parent
ROVERS = ("djepa", "ipad", "sgdrive")


def gpu_text() -> str:
    try:
        return subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = JOB / "out"
    out.mkdir(parents=True, exist_ok=True)
    clip_path = JOB / "inbox" / "clip.json"
    clip = json.loads(clip_path.read_text()) if clip_path.exists() else None
    manifest = {
        "paid": 0,
        "smoke": bool(args.smoke or clip is None),
        "clip": str(clip_path.relative_to(ROOT)) if clip else None,
        "rovers": {
            "djepa": {"state": "blocked", "why": "perception-free ViT-L weights not on this machine"},
            "ipad": {"state": "blocked", "why": "ResNet-34 iPad weights not on this machine"},
            "sgdrive": {"state": "blocked", "why": "SGDrive-2B weights were not public when this job was written"},
        },
    }
    # A later GPU Bot run may set RANGE_WEIGHTS_<ROVER> to a real checkpoint.
    # This file still refuses to emit commands until that rover's runner exists.
    for rover in ROVERS:
        weight = os.environ.get(f"RANGE_WEIGHTS_{rover.upper()}")
        if weight and Path(weight).exists():
            manifest["rovers"][rover] = {
                "state": "blocked",
                "why": f"checkpoint found at {weight}, but this runner does not call the official model yet",
            }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "run_meta.txt").write_text(f"paid=0\nsmoke={manifest['smoke']}\n\n{gpu_text()}\n")
    loaded = [k for k, v in manifest["rovers"].items() if v["state"] == "loaded"]
    if clip and loaded:
        raise SystemExit("refusing to write a trace without a real forward")
    print(json.dumps({"wrote": "manifest", "loaded": loaded}))


if __name__ == "__main__":
    main()
