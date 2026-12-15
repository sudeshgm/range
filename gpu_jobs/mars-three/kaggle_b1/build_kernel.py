#!/usr/bin/env python3
"""Build the single-file Kaggle kernel: kaggle_b1/kernel/train_b1_kernel.py = mirror_tied_model.py (embedded and registered as the module
mirror_tied_model) + train_b1.py, plus kernel/kernel-metadata.json. Kaggle kernels push one script; this keeps it self-contained (no repo
clone, no token). Re-run after any edit of either source; test_kaggle_b1.py checks the built file is current.

  python3 gpu_jobs/mars-three/kaggle_b1/build_kernel.py
Then, by GPU Bot (not by this repo): edit "id" in kernel-metadata.json to <kaggle user>/b1-mirror-tied-gonogo and  kaggle kernels push -p kaggle_b1/kernel
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "kernel"


def build() -> str:
    model = (HERE.parent / "mirror_tied_model.py").read_text()
    train = (HERE / "train_b1.py").read_text()
    assert "'''" not in model and not model.rstrip().endswith("\\")
    digest = hashlib.sha256(model.encode()).hexdigest()
    train = train.replace("from __future__ import annotations\n", "", 1)
    head = (
        "from __future__ import annotations\n\n"
        "# AUTO-BUILT by kaggle_b1/build_kernel.py: do not edit; edit mirror_tied_model.py / train_b1.py and rebuild.\n"
        f"# mirror_tied_model.py sha256 {digest}\n"
        "import sys as _sys\nimport types as _types\n"
        f"_MT_SRC = r'''{model}'''\n"
        "_mt = _types.ModuleType('mirror_tied_model')\n"
        "exec(compile(_MT_SRC, 'mirror_tied_model.py', 'exec'), _mt.__dict__)\n"
        "_sys.modules['mirror_tied_model'] = _mt\n\n"
    )
    return head + train


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "train_b1_kernel.py").write_text(build())
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": "KAGGLE_USER/b1-mirror-tied-gonogo", "title": "b1-mirror-tied-gonogo", "code_file": "train_b1_kernel.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=2) + "\n")
    print("built", OUT / "train_b1_kernel.py")


if __name__ == "__main__":
    main()
