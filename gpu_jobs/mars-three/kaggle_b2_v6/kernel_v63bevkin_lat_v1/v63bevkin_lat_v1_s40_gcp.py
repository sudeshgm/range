#!/usr/bin/env python3
"""r39 seed-40 replicate entry point.

The GCP runner uploads only one wrapper file and does not forward the launch shell's environment,
so this file fixes SEED=40 and runs the r39 wrapper from the pinned commit.
"""
import os
import runpy
import subprocess
import tempfile
from pathlib import Path

RELATIVE = "gpu_jobs/mars-three/kaggle_b2_v6/kernel_v63bevkin_lat_v1/v63bevkin_lat_v1_gcp.py"


def base_path() -> Path:
    sibling = Path(__file__).resolve().with_name("v63bevkin_lat_v1_gcp.py")
    if sibling.is_file():
        return sibling
    rs = Path(os.environ.get("GB_RS", "/var/tmp/gb_job/range_src"))
    commit = os.environ.get("GB_COMMIT", "").strip()
    subprocess.run(["git", "clone", "--branch", "generic-adapters", "https://github.com/sudeshgm/range.git", str(rs)], check=True)
    if commit:
        subprocess.run(["git", "checkout", commit], cwd=str(rs), check=True)
    fd, name = tempfile.mkstemp(prefix="r39_s40_wrapper_", suffix=".py", dir="/var/tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write((rs / RELATIVE).read_text(encoding="utf-8"))
    os.environ["GB_R39_PRECLONED"] = "1"
    return Path(name)


if __name__ == "__main__":
    os.environ["SEED"] = "40"
    runpy.run_path(str(base_path()), run_name="__main__")
