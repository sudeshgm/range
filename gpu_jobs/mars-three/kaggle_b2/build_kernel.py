#!/usr/bin/env python3
"""Build the single-file Kaggle kernel kaggle_b2/kernel/train_b2_kernel.py = mirror_tied_model.py + heading_mem_model.py +
heading_mem_v3_model.py + visual_b2_model.py + kaggle_b1/train_b1.py + train_b2.py, each embedded verbatim and registered as a module,
plus kernel/kernel-metadata.json.
Deterministic (byte-reproducible): no timestamps. Re-run after any edit of the sources.

  python3 gpu_jobs/mars-three/kaggle_b2/build_kernel.py
Then, by GPU Bot (not by this repo): set "id" to <kaggle user>/b2-visual-first and  kaggle kernels push -p kaggle_b2/kernel --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB = HERE.parent
# visual_b2_model is embedded from the frozen pre-v5 copy (byte-identical to visual_b2_model.py at f19ffcb), so the
# B2 v5 mask_accel gate added to visual_b2_model.py leaves this kernel bit-identical.
OUT = HERE / "kernel"
MODULES = [("mirror_tied_model", JOB / "mirror_tied_model.py"), ("heading_mem_model", JOB / "heading_mem_model.py"),
           ("heading_mem_v3_model", JOB / "heading_mem_v3_model.py"), ("visual_b2_model", HERE / "visual_b2_model_prev5.py"),
           ("train_b1", JOB / "kaggle_b1" / "train_b1.py")]


def build() -> str:
    parts = ["from __future__ import annotations\n\n",
             "# AUTO-BUILT by kaggle_b2/build_kernel.py: do not edit; edit the sources and rebuild.\n",
             "import sys as _sys\nimport types as _types\n\n"]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        label = "visual_b2_model.py" if path.name == "visual_b2_model_prev5.py" else str(path.relative_to(JOB))
        parts.append(f"# {label} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
                     f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n")
    train = (HERE / "train_b2.py").read_text()
    train = train.replace("from __future__ import annotations\n", "", 1)
    return "".join(parts) + train


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "train_b2_kernel.py").write_text(build())
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": "KAGGLE_USER/b2-visual-first", "title": "b2-visual-first", "code_file": "train_b2_kernel.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=2) + "\n")
    print("built", OUT / "train_b2_kernel.py")


if __name__ == "__main__":
    main()
