#!/bin/bash
# Direct weight download. No inference. No metric caches. Do not commit the files.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
W="$ROOT/cache/weights"
mkdir -p "$W/djepa" "$W/sgdrive" "$W/ipad"
python3 -m pip install --quiet huggingface_hub gdown

huggingface-cli download LinhanWang/Drive-JEPA \
  drive_jepa_perception_free_agent_vitl.ckpt \
  vitl_merge_3dataset_e50.pt \
  --repo-type dataset \
  --local-dir "$W/djepa"

huggingface-cli download SII-Whaleice/SGDrive \
  stage2_h20_171.ckpt \
  stage3_rl.ckpt \
  stage1/model.safetensors \
  stage1/config.json \
  stage1/tokenizer_config.json \
  stage1/vocab.json \
  stage1/merges.txt \
  --local-dir "$W/sgdrive"

gdown --folder --remaining-ok \
  "https://drive.google.com/drive/folders/1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu" \
  -O "$W/ipad"

python3 - << PY
import hashlib, json
from pathlib import Path
root = Path("$W")
rows = []
for path in sorted(root.rglob("*")):
    if not path.is_file():
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    rows.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
out = Path("$ROOT") / "out"
out.mkdir(parents=True, exist_ok=True)
(out / "weights.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps([{"path": r["path"], "bytes": r["bytes"]} for r in rows], indent=2))
PY
