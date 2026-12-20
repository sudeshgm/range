#!/usr/bin/env python3
"""Build the Visual-Only B2 v6.1 Kaggle kernel (ablation of B2 v6: B2 v5 perturbed target labels, 10 epochs, Stage 1 skipped).

Embeds the same modules as kaggle_b2_v6/build_kernel.py plus the CURRENT kaggle_b2_v6/train_b2_v6.py (with the opt-in v6.1 knobs),
preceded by a preamble that sets the v6.1 defaults with os.environ.setdefault (an explicit environment value still wins):
  V6_VARIANT=v6.1  V6_TARGET=v5  V6_EPOCHS=10  V6_SKIP_STAGE1=1
Outputs: kernel_v61/train_b2_v6_1_kernel.py and kernel_v61/kernel-metadata.json (id KAGGLE_USER/b2-visual-v6-1).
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
SLUG = "b2-visual-v6-1"
DEFAULTS = {"V6_VARIANT": "v6.1", "V6_TARGET": "v5", "V6_EPOCHS": "10", "V6_SKIP_STAGE1": "1"}


def build() -> str:
    parts = ["from __future__ import annotations\n\n",
             "# AUTO-BUILT by kaggle_b2_v6/kernel_v61/build_kernel_v61.py: do not edit; edit the sources and rebuild.\n",
             "import sys as _sys\nimport types as _types\n\n"]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
                     f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n")
    parts.append("# B2 v6.1 defaults (opt-in knobs of train_b2_v6.py; setdefault keeps any explicit environment value)\n"
                 "import os as _os\n"
                 + "".join(f"_os.environ.setdefault({k!r}, {v!r})\n" for k, v in DEFAULTS.items()) + "\n")
    train = (V6 / "train_b2_v6.py").read_text()
    train = train.replace("from __future__ import annotations\n", "", 1)
    return "".join(parts) + train


def main():
    (HERE / "train_b2_v6_1_kernel.py").write_text(build())
    (HERE / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KAGGLE_USER/{SLUG}", "title": SLUG, "code_file": "train_b2_v6_1_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": ["hiddenslave/b2v5-head-private"], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2) + "\n")
    print("built", HERE / "train_b2_v6_1_kernel.py")


if __name__ == "__main__":
    main()
