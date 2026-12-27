#!/usr/bin/env python3
"""Build the Visual-Only B2 v6.10 kernel (warm start head_B2v6_6.pt: trunk_state_dict + head state_dict, trunk frozen 100 % for the
whole run, head only, native zoom 1.00, v6.3 view table with every perturbed row dropped so only clean OpenScene rows remain
(0 dyaw rows, 0 dlat rows), W_PAIR 0, B2 v5 appearance randomization, v6.6 loss suite with L_curv W_CURV 0.5, 4 epochs, seed 68,
Stage 1 skipped, per-epoch checkpoints + per-epoch heads + resume).

Embeds the same modules as kaggle_b2_v6/build_kernel.py plus kernel_v610/train_v610.py (standalone copy of
kernel_v66/train_b2_v6_6.py with the v6.10 changes).
Outputs: kernel_v610/train_v610_kernel.py and kernel_v610/kernel-metadata.json (id KAGGLE_USER/b2-visual-v6-10,
dataset hiddenslave/b2v66-head-private).
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
JOB = V6.parent
MODULES = [("mirror_tied_model", JOB / "mirror_tied_model.py"), ("heading_mem_model", JOB / "heading_mem_model.py"),
           ("heading_mem_v3_model", JOB / "heading_mem_v3_model.py"), ("visual_b2_model", JOB / "visual_b2_model.py"),
           ("visual_b2_speed_model", JOB / "visual_b2_speed_model.py"),
           ("train_b1", JOB / "kaggle_b1" / "train_b1.py"), ("train_b2_v5", JOB / "kaggle_b2" / "train_b2_v5.py")]
SLUG = "b2-visual-v6-10"


def build() -> str:
    parts = ["from __future__ import annotations\n\n",
             "# AUTO-BUILT by kaggle_b2_v6/kernel_v610/build_kernel_v610.py: do not edit; edit the sources and rebuild.\n",
             "import sys as _sys\nimport types as _types\n\n"]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
                     f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n")
    train = (HERE / "train_v610.py").read_text()
    assert "'''" not in train
    train = train.replace("from __future__ import annotations\n", "", 1)
    parts.append(f"# kaggle_b2_v6/kernel_v610/train_v610.py sha256 {hashlib.sha256(train.encode()).hexdigest()}\n")
    return "".join(parts) + train


def main():
    (HERE / "train_v610_kernel.py").write_text(build())
    (HERE / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KAGGLE_USER/{SLUG}", "title": SLUG, "code_file": "train_v610_kernel.py",
        "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "dataset_sources": ["hiddenslave/b2v66-head-private"], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2) + "\n")
    print("built", HERE / "train_v610_kernel.py")


if __name__ == "__main__":
    main()
