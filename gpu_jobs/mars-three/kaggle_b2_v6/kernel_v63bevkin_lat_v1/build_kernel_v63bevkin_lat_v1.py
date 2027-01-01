#!/usr/bin/env python3
"""Build the V63-BEV-KIN v1.1 standalone training kernel (r33b_v63_bev_kin_v1_1_20270101.md).

Embeds mirror_tied_model, heading_mem_model, heading_mem_v3_model, visual_b2_model, visual_scr_model,
visual_scr_cncb_model, visual_elr_model, visual_v63bevkin11_model, train_b1, train_b2_v5, and
kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1.py.
Outputs: kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1_kernel.py and kernel_v63bevkin_lat_v1/kernel-metadata.json.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
JOB = V6.parent
MODULES = [
    ("mirror_tied_model", JOB / "mirror_tied_model.py"),
    ("heading_mem_model", JOB / "heading_mem_model.py"),
    ("heading_mem_v3_model", JOB / "heading_mem_v3_model.py"),
    ("visual_b2_model", JOB / "visual_b2_model.py"),
    ("visual_scr_model", JOB / "visual_scr_model.py"),
    ("visual_scr_cncb_model", JOB / "visual_scr_cncb_model.py"),
    ("visual_elr_model", JOB / "visual_elr_model.py"),
    ("visual_v63bevkin11_model", JOB / "visual_v63bevkin11_model.py"),
    ("train_b1", JOB / "kaggle_b1" / "train_b1.py"),
    ("train_b2_v5", JOB / "kaggle_b2" / "train_b2_v5.py"),
]
SLUG = "v63bevkin-lat-v1"


def build() -> str:
    parts = [
        "from __future__ import annotations\n\n",
        "# AUTO-BUILT by kaggle_b2_v6/kernel_v63bevkin_lat_v1/build_kernel_v63bevkin_lat_v1.py: do not edit; edit the sources and rebuild.\n",
        "import sys as _sys\nimport types as _types\n\n",
    ]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(
            f"_SRC = r'''{src}'''\n_m = _types.ModuleType({name!r})\n_m.__file__ = {name + '.py'!r}\n"
            f"exec(compile(_SRC, {name + '.py'!r}, 'exec'), _m.__dict__)\n_sys.modules[{name!r}] = _m\n\n"
        )
    train = (HERE / "train_v63bevkin_lat_v1.py").read_text()
    assert "'''" not in train
    train = train.replace("from __future__ import annotations\n", "", 1)
    parts.append(f"# kaggle_b2_v6/kernel_v63bevkin_lat_v1/train_v63bevkin_lat_v1.py sha256 {hashlib.sha256(train.encode()).hexdigest()}\n")
    return "".join(parts) + train


def main():
    (HERE / "train_v63bevkin_lat_v1_kernel.py").write_text(build())
    (HERE / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KAGGLE_USER/{SLUG}",
        "title": SLUG,
        "code_file": "train_v63bevkin_lat_v1_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": ["hiddenslave/b2v63-head-private"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }, indent=2) + "\n")
    print("built", HERE / "train_v63bevkin_lat_v1_kernel.py")


if __name__ == "__main__":
    main()
