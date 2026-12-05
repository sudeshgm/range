#!/bin/bash
# Direct weight download. No inference. No metric caches. Do not commit the files.
# ROVER=djepa|ipad|sgdrive|all (default all). Exits nonzero if any expected file is missing.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
W="$ROOT/cache/weights"
ROVER="${ROVER:-all}"
case "$ROVER" in djepa|ipad|sgdrive|all) ;; *) echo "unknown ROVER=$ROVER (djepa|ipad|sgdrive|all)" >&2; exit 2 ;; esac
want() { [ "$ROVER" = all ] || [ "$ROVER" = "$1" ]; }

python3 -m pip install --quiet huggingface_hub gdown
fail=0
EXPECT=()

if want djepa; then
  mkdir -p "$W/djepa"
  EXPECT+=(djepa/drive_jepa_perception_free_agent_vitl.ckpt djepa/vitl_merge_3dataset_e50.pt)
  hf download LinhanWang/Drive-JEPA \
    drive_jepa_perception_free_agent_vitl.ckpt \
    vitl_merge_3dataset_e50.pt \
    --repo-type dataset \
    --local-dir "$W/djepa" || { echo "FAILED: djepa download" >&2; fail=1; }
fi

if want sgdrive; then
  mkdir -p "$W/sgdrive"
  EXPECT+=(sgdrive/stage2_h20_171.ckpt sgdrive/stage3_rl.ckpt sgdrive/stage1/model.safetensors
           sgdrive/stage1/config.json sgdrive/stage1/tokenizer_config.json sgdrive/stage1/vocab.json sgdrive/stage1/merges.txt)
  hf download SII-Whaleice/SGDrive \
    stage2_h20_171.ckpt \
    stage3_rl.ckpt \
    stage1/model.safetensors \
    stage1/config.json \
    stage1/tokenizer_config.json \
    stage1/vocab.json \
    stage1/merges.txt \
    --local-dir "$W/sgdrive" || { echo "FAILED: sgdrive download" >&2; fail=1; }
fi

if want ipad; then
  mkdir -p "$W/ipad"
  EXPECT+=(ipad/navsim.ckpt)
  if [ ! -s "$W/ipad/navsim.ckpt" ]; then
    gdown --folder --remaining-ok \
      "https://drive.google.com/drive/folders/1b8HwN4v4mpM-3T7bUYPwvA9jaMTHCEAu" \
      -O "$W/ipad" || { echo "FAILED: ipad download" >&2; fail=1; }
  fi
fi

check=0
ROVER="$ROVER" python3 - "$W" "$ROOT" "${EXPECT[@]}" << 'PY' || check=$?
import hashlib, json, os, sys
from pathlib import Path
root, job, expect = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
# Known digests (from Kaggle weights.json, 74b6c90). A gdown quota page would not match.
known = {"ipad/navsim.ckpt": "aa0c6eb493c9641070829732df51da0ecfc7ace0b0dc974682f241d2594db82d"}
rows = []
for path in sorted(root.rglob("*")):
    if not path.is_file() or ".cache" in path.parts:
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    rows.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
out = job / "out"
out.mkdir(parents=True, exist_ok=True)
(out / "weights.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps([{"path": r["path"], "bytes": r["bytes"]} for r in rows], indent=2))
have = {r["path"]: r for r in rows}
bad = []
for rel in expect:
    row = have.get(rel)
    if row is None or row["bytes"] == 0:
        bad.append(f"missing {rel}")
    elif rel in known and row["sha256"] != known[rel]:
        bad.append(f"sha256 mismatch {rel}: {row['sha256']}")
for line in bad:
    print("MISSING:", line, file=sys.stderr)
print(f"ROVER={os.environ.get('ROVER')} expected={len(expect)} ok={len(expect) - len(bad)}")
sys.exit(1 if bad else 0)
PY
if [ "$fail" -ne 0 ] || [ "$check" -ne 0 ]; then
  echo "download_weights.sh: FAILED (ROVER=$ROVER)" >&2
  exit 1
fi
echo "download_weights.sh: OK (ROVER=$ROVER)"
