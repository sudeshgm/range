#!/usr/bin/env python3
"""Build the Visual-Only B2 v6.3 Kaggle kernel (warm start head_B2v6_2.pt, top K = 4 trunk blocks 8-11 + norm unfrozen, B2 v5
appearance randomization, B2 v6.2 loss suite, PERTURB dlat +-2/+-1 m, L_pair row weights 1.0 / 1.0, 6 epochs, Stage 1 skipped).

Embeds the same modules as kaggle_b2_v6/build_kernel.py plus kernel_v63/train_b2_v6_3.py (standalone copy of
kernel_v62/train_b2_v6_2.py with the v6.3 changes).
Outputs: kernel_v63/train_b2_v6_3_kernel.py and kernel_v63/kernel-metadata.json (id KAGGLE_USER/b2-visual-v6-3).
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
JOB = V6.parent
MODULES = [("mirror_tied_model", JOB / "mirror_tied_model.py"), ("heading_mem_model", JOB / "heading_mem_model.py"),
           ("heading_mem_v3_model", JOB / "heading_mem_v3_model.py"), ("visual_b2_model", JOB / "visual_b2_model.py"),
           ("train_b1", JOB / "kaggle_b1" / "train_b1.py"), ("train_b2_v5", JOB / "kaggle_b2" / "train_b2_v5.py")]
SLUG = "b2-visual-v6-3"


def build() -> str:
    parts = ["from __future__ import annotations\n\n",
             "# AUTO-BUILT by kaggle_b2_v6/kernel_v63/build_kernel_v63.py: do not edit; edit the sources and rebuild.\n",
             "import sys as _sys\nimport types as _types\n\n"]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
                     f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n")
    train = (HERE / "train_b2_v6_3.py").read_text()
    assert "'''" not in train
    train = train.replace("from __future__ import annotations\n", "", 1)
    parts.append(f"# kaggle_b2_v6/kernel_v63/train_b2_v6_3.py sha256 {hashlib.sha256(train.encode()).hexdigest()}\n")
    return "".join(parts) + train


def main():
    (HERE / "train_b2_v6_3_kernel.py").write_text(build())
    (HERE / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KAGGLE_USER/{SLUG}", "title": SLUG, "code_file": "train_b2_v6_3_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": ["hiddenslave/b2v62-head-private"], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2) + "\n")
    print("built", HERE / "train_b2_v6_3_kernel.py")


if __name__ == "__main__":
    main()
