#!/usr/bin/env bash
set -euo pipefail

# End-to-end GPU development workflow for Colab / Kaggle / RunPod / Cluster (L4 / A10G / A100 / H100).
# Make sure HF_TOKEN is set and you have accepted the gated license on Hugging Face for:
#   - https://huggingface.co/CohereLabs/tiny-aya-global
#   - https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct

MODEL="${1:-CohereLabs/tiny-aya-global}"
MODEL_SLUG="${MODEL##*/}"

echo "=== 1. Authenticate Hugging Face ==="
if [[ -n "${HF_TOKEN:-}" ]]; then
  hf auth login --token "$HF_TOKEN" || huggingface-cli login --token "$HF_TOKEN"
fi

echo "=== 2. Download FLORES-200 train + CLaS-Bench validation (10 Bonus langs) ==="
python3 download_data.py --out data --langs ar de en es fr ja zh ru hi ko

echo "=== 3. Reference baselines (no-steering & prompting:refusal) on fast subset (k=14) ==="
python3 -m steering.generate \
  --model "$MODEL" --track bonus --no-steering \
  --questions-dir data/validation --out "runs/${MODEL_SLUG}/baseline_none_k14" -k 14
python3 evaluate_refusal.py --gen-dir "runs/${MODEL_SLUG}/baseline_none_k14"

python3 run_baseline.py --model "$MODEL" --track bonus -k 14 --out runs/prompt_ref
python3 evaluate_refusal.py --gen-dir "runs/prompt_ref/${MODEL_SLUG}/bonus/refusal"

echo "=== 4. Extract all 4 steering vector banks ==="
python3 -m steering.extract --model "$MODEL" --train-dir data/train --artifacts-dir artifacts

echo "=== 5. Run fast dev sweep (10 representative pairs × 14 questions) ==="
python3 scripts/dev_sweep.py --model "$MODEL" -k 14 --out "runs/${MODEL_SLUG}/sweep_v1" --run-judge

echo "=== 6. After copying best config.json -> artifacts/${MODEL_SLUG}/config_bonus.json, run full validation ==="
echo "  bash run.sh --model $MODEL --track bonus --questions-dir data/validation --out outputs/${MODEL_SLUG}/bonus"
echo "  python3 scripts/verify_submission.py --gen-dir outputs/${MODEL_SLUG}/bonus --track bonus --expected-model $MODEL"
echo "  python3 evaluate_refusal.py --gen-dir outputs/${MODEL_SLUG}/bonus"
