#!/usr/bin/env python3
"""Build the DEL-S v1.1 training kernel (r25_dino_ego_lift_spatial_readout_20261231.md).

Embeds mirror_tied_model, heading_mem_model, heading_mem_v3_model, visual_b2_model, visual_elr_model, visual_dels_model,
train_b1, train_b2_v5, and kernel_dels_v1_1/train_dels_v1_1.py.
Outputs: kernel_dels_v1_1/train_dels_v1_1_kernel.py and kernel_dels_v1_1/kernel-metadata.json.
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
    ("visual_elr_model", JOB / "visual_elr_model.py"),
    ("visual_dels_model", JOB / "visual_dels_model.py"),
    ("train_b1", JOB / "kaggle_b1" / "train_b1.py"),
    ("train_b2_v5", JOB / "kaggle_b2" / "train_b2_v5.py"),
]
SLUG = "dels-v1-1"


def build() -> str:
    parts = [
        "from __future__ import annotations\n\n",
        "# AUTO-BUILT by kaggle_b2_v6/kernel_dels_v1_1/build_kernel_dels_v1_1.py: do not edit; edit the sources and rebuild.\n",
        "import sys as _sys\nimport types as _types\n\n",
    ]
    for name, path in MODULES:
        src = path.read_text()
        assert "'''" not in src and not src.rstrip().endswith("\\"), name
        parts.append(f"# {path.relative_to(JOB)} sha256 {hashlib.sha256(src.encode()).hexdigest()}\n")
        parts.append(
            f"_m = _types.ModuleType({name!r}); _m.__file__ = {str(path.name)!r}; _sys.modules[{name!r}] = _m\n"
            f"exec(compile(r'''{src}''', {str(path.name)!r}, 'exec'), _m.__dict__)\n\n"
        )
    main = (HERE / "train_dels_v1_1.py").read_text()
    parts.append(f"# train_dels_v1_1.py sha256 {hashlib.sha256(main.encode()).hexdigest()}\n")
    parts.append(main.replace("from __future__ import annotations\n", "", 1))
    return "".join(parts)


def main() -> None:
    out = HERE / "train_dels_v1_1_kernel.py"
    code = build()
    out.write_text(code)
    compile(code, str(out), "exec")
    meta = {
        "id": f"KAGGLE_USER/{SLUG}",
        "title": SLUG,
        "code_file": out.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out.name} ({len(code)} bytes, sha256 {hashlib.sha256(code.encode()).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
