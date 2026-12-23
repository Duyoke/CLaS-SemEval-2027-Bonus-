#!/usr/bin/env bash
set -euo pipefail

# Official CLaS SemEval-2027 submission entrypoint.
# Required CLI:
#   bash run.sh \
#     --model <MODEL> \
#     --track <TRACK> \
#     --questions-dir <QUESTIONS_DIR> \
#     --out <OUTPUT_DIR> \
#     [--t3-target <ja|ru|de>]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL=""
TRACK=""
QUESTIONS_DIR=""
OUT_DIR=""
T3_TARGET="ja"
BATCH_SIZE="${CLAS_BATCH_SIZE:-16}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --track)
      TRACK="$2"
      shift 2
      ;;
    --questions-dir)
      QUESTIONS_DIR="$2"
      shift 2
      ;;
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --t3-target)
      T3_TARGET="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$MODEL" || -z "$TRACK" || -z "$QUESTIONS_DIR" || -z "$OUT_DIR" ]]; then
  echo "Usage: bash run.sh --model <MODEL> --track <t1|t2|t3|bonus> --questions-dir <DIR> --out <DIR> [--t3-target <ja|ru|de>]" >&2
  exit 2
fi

MODEL_SLUG="${MODEL##*/}"
ARTIFACT_DIR="$SCRIPT_DIR/artifacts/$MODEL_SLUG"

# Optional remote download hook if large artifacts are hosted on Hugging Face Hub
if [[ ! -d "$ARTIFACT_DIR" && -n "${CLAS_ARTIFACTS_HF_REPO:-}" ]]; then
  echo "[run.sh] Downloading precomputed artifacts from HF repo: $CLAS_ARTIFACTS_HF_REPO"
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${CLAS_ARTIFACTS_HF_REPO}', local_dir='artifacts')"
fi

CMD=(
  python3 -m steering.generate
  --model "$MODEL"
  --track "$TRACK"
  --t3-target "$T3_TARGET"
  --questions-dir "$QUESTIONS_DIR"
  --out "$OUT_DIR"
  --artifacts-dir "$SCRIPT_DIR/artifacts"
  --batch-size "$BATCH_SIZE"
  --max-new-tokens 1024
)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[run.sh] Executing: ${CMD[*]}"
exec "${CMD[@]}"
