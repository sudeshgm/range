#!/bin/bash
# Direct weight download. No inference. No metric caches. Do not commit the files.
# ROVER=<name>|all (default all; names come from registry.py). Exits nonzero if any expected file is missing.
# What to fetch, where, and the known digests all come from registry.py; this script only runs hf / gdown.
# (e.g. ROVER=recogdrive: owl10/ReCogDrive-VLM-2B -> weights/recogdrive/vlm, owl10/ReCogDrive-2B-RL -> weights/recogdrive;
#  ROVER=hydra_mdp: Zzxxxxxxxx/gtrs hydra_mdp_vov.ckpt -> weights/hydra_mdp;
#  ROVER=diffusiondrive: hustvl/DiffusionDrive diffusiondrive_navsim_88p1_PDMS -> weights/diffusiondrive;
#  ROVER=tcp: rethinklab/Bench2DriveZoo tcp_b2d.ckpt -> weights/tcp;
#  ROVER=vad: hustvl/VAD README Google Drive VAD_base.pth -> weights/vad;
#  ROVER=uniad: OpenDriveLab/UniAD release assets uniad_base_e2e.pth (v1.0.1, 996 MB) + motion_anchor_infos_mode6.pkl
#  (v1.0) -> weights/uniad)
# DRY_RUN=1 prints the download commands and exits (no pip, no network).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
W="$ROOT/cache/weights"
ROVER="${ROVER:-all}"
NAMES="$(python3 "$ROOT/registry.py" names) $(python3 "$ROOT/registry.py" addons)"  # addons: ROVER=toad (R1.2)
if [ "$ROVER" != all ] && ! [[ " $NAMES " == *" $ROVER "* ]]; then
  echo "unknown ROVER=$ROVER (${NAMES// /|}|all)" >&2; exit 2
fi
DRY="${DRY_RUN:-0}"
run() { if [ "$DRY" = 1 ]; then printf 'DRY:'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }

if [ "$DRY" != 1 ]; then
  # hf download (huggingface_hub >= 1.0) needs brotli >= 1.2 for compressed Hub responses; older brotli fails on Kaggle.
  python3 -m pip install --quiet "huggingface_hub>=1.0" "brotli>=1.2" gdown
  python3 -c "import brotli, sys; v = tuple(int(x) for x in brotli.__version__.split('.')[:2]); sys.exit(v < (1, 2))" \
    || { echo "brotli>=1.2 is required for hf download" >&2; exit 1; }
  command -v hf >/dev/null || { echo "hf CLI not on PATH after installing huggingface_hub" >&2; exit 1; }
fi
fail=0
mapfile -t EXPECT < <(python3 "$ROOT/registry.py" expect "$ROVER")

while IFS=$'\t' read -r kind name subdir a b rest; do
  [ -n "$kind" ] || continue
  run mkdir -p "$W/$subdir"
  case "$kind" in
    hf)  # a=repo b=repo_type rest=files
      read -r -a files <<< "${rest//$'\t'/ }"
      type_args=(); [ "$b" = model ] || type_args=(--repo-type "$b")
      run hf download "$a" "${files[@]}" "${type_args[@]}" --local-dir "$W/$subdir" ${HF_TOKEN:+--token "$HF_TOKEN"} \
        || { echo "FAILED: $name download" >&2; fail=1; } ;;
    gdrive_folder)  # a=folder url b=sentinel file
      if [ ! -s "$W/$subdir/$b" ]; then
        run gdown --folder --remaining-ok "$a" -O "$W/$subdir" || { echo "FAILED: $name download" >&2; fail=1; }
      fi ;;
    gdrive_file)  # a=file url b=file name
      if [ ! -s "$W/$subdir/$b" ]; then
        run gdown "$a" -O "$W/$subdir/$b" || { echo "FAILED: $name download" >&2; fail=1; }
      fi ;;
    url_file)  # a=file url b=file name
      if [ ! -s "$W/$subdir/$b" ]; then
        run curl -fL --retry 3 --retry-delay 5 "$a" -o "$W/$subdir/$b" || { echo "FAILED: $name download" >&2; fail=1; }
      fi ;;
    *) echo "unknown weight source $kind for $name" >&2; fail=1 ;;
  esac
done < <(python3 "$ROOT/registry.py" fetch "$ROVER")
[ "$DRY" = 1 ] && { printf 'DRY: expect %s\n' "${EXPECT[@]}"; exit 0; }

check=0
ROVER="$ROVER" python3 - "$W" "$ROOT" "${EXPECT[@]}" << 'PY' || check=$?
import hashlib, json, os, sys
from pathlib import Path
root, job, expect = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, str(job))
import registry
known = registry.known_digests()  # a gdown quota page would not match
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
