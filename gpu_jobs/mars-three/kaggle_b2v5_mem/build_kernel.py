#!/usr/bin/env python3
"""Build the single-file Kaggle kernel for Stage 3 (B2 v5 frozen trunk + D1 v4 FiLM memory):
kaggle_b2v5_mem/kernel/train_b2v5_mem_kernel.py (+ kernel-metadata.json). The job modules are embedded verbatim and registered,
then train_b2v5_mem.py is appended. Deterministic. Attach the private dataset hiddenslave/b2v5-head-private (head_B2v5.pt)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOB = HERE.parent
OUT = HERE / "kernel"
MODULES = [("mirror_tied_model", JOB / "mirror_tied_model.py"), ("heading_mem_model", JOB / "heading_mem_model.py"),
           ("heading_mem_v3_model", JOB / "heading_mem_v3_model.py"), ("heading_mem_v31_model", JOB / "heading_mem_v31_model.py"),
           ("visual_b2_model", JOB / "visual_b2_model.py"), ("visual_b2_mem_model", JOB / "visual_b2_mem_model.py"),
           ("closed_loop_d1", JOB / "closed_loop_d1.py"), ("train_b1", JOB / "kaggle_b1" / "train_b1.py"),
           ("train_b2_v5", JOB / "kaggle_b2" / "train_b2_v5.py")]


def build() -> str:
    parts = ["from __future__ import annotations\n\n",
             "# AUTO-BUILT by kaggle_b2v5_mem/build_kernel.py: do not edit; edit the sources and rebuild.\n",
             "import sys as _sys\nimport types as _types\n\n"]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
                     f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n")
    train = (HERE / "train_b2v5_mem.py").read_text()
    train = train.replace("from __future__ import annotations\n", "", 1)
    return "".join(parts) + train


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "train_b2v5_mem_kernel.py").write_text(build())
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": "KAGGLE_USER/b2v5-film-stage3", "title": "b2v5-film-stage3", "code_file": "train_b2v5_mem_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": ["hiddenslave/b2v5-head-private"], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2) + "\n")
    print("built", OUT / "train_b2v5_mem_kernel.py")


if __name__ == "__main__":
    main()
