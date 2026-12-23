# CLaS SemEval-2027 — Compositional Multilingual Refusal & Language Steering

Inference-time internal steering framework for **SemEval-2027 Task 7 (CLaS)**, initially focused on the **Bonus Track (Multilingual Refusal)** and `CohereLabs/tiny-aya-global`, while supporting both official models (`CohereLabs/tiny-aya-global` and `meta-llama/Llama-3.1-8B-Instruct`) and all four tracks (`bonus`, `t1`, `t2`, `t3`).

## Method Overview

We control output behavior **solely through inference-time residual-stream forward hooks** (no target-language/refusal prompts, no decoding modifications, no post-processing):

1. **Specific-Refusal Direction (`RR = 2` targeted):** Extracted on a disjoint 28-question × 10-language open-ended training set covering 7 prompt archetypes (advice, science/policy, roleplay, commonsense, Fermi, counterfactual, drafting), contrasting specific topic-aware refusals against normal answers at both the prompt-end token (`refusal_prefill.pt`) and teacher-forced first-$K$ on-policy response tokens (`refusal_decode.pt`).
2. **On-Distribution Language Directions:** Combines FLORES-200 DiffMean (`lang_flores.pt`) and on-policy refusal-text DiffMean (`lang_refusal.pt`).
3. **Layer-Decoupled Orthogonal Norm-Preserving Steering:** Injects refusal intent in middle layers and orthogonalized target-language directions in middle-late layers, with norm preservation and per-step exponential decay during greedy decoding.

## Repository Layout

```text
├── run.sh                      # Official submission entrypoint (Unix LF)
├── requirements.txt            # Pinned dependencies
├── LICENSE                     # MIT License
├── steering/                   # Inference-time steering & offline extraction package
│   ├── config.py               # Per-model / per-target / per-pair config schema
│   ├── model_utils.py          # bfloat16 loader & layer discovery (Cohere2 & Llama)
│   ├── hooks.py                # Compositional forward hooks (orthogonal + norm-preserving + decay)
│   ├── contrastive_data.py     # Disjoint 10-language training questions & instructions
│   ├── extract.py              # Recompute script for all precomputed vectors
│   └── generate.py             # Rule-compliant batched greedy generation
├── artifacts/                  # Precomputed vectors (.pt) & tuned configs (.json)
├── scripts/
│   ├── dev_sweep.py            # Fast 10-pair representative hyperparameter sweep
│   ├── verify_submission.py    # Automated submission checklist verifier
│   └── gpu_workflow.sh         # End-to-end GPU dev workflow
├── tests/test_framework.py     # CPU unit tests
└── clas/, download_data.py, evaluate.py, evaluate_refusal.py, run_baseline.py
```

## Official Submission Usage

```bash
bash run.sh \
  --model CohereLabs/tiny-aya-global \
  --track bonus \
  --questions-dir data/validation \
  --out outputs/tiny-aya-global/bonus
```

Verify output format & evaluate on validation:

```bash
python3 scripts/verify_submission.py \
  --gen-dir outputs/tiny-aya-global/bonus \
  --track bonus \
  --expected-model CohereLabs/tiny-aya-global

python3 evaluate_refusal.py --gen-dir outputs/tiny-aya-global/bonus
```

## Reproducing Precomputed Artifacts

```bash
python3 download_data.py --out data --langs ar de en es fr ja zh ru hi ko
python3 -m steering.extract --model CohereLabs/tiny-aya-global --train-dir data/train
```

## Runtime & Hardware Estimate

* **Target models:** `CohereLabs/tiny-aya-global` (~7 GB VRAM in `bfloat16`), `meta-llama/Llama-3.1-8B-Instruct` (~16 GB VRAM in `bfloat16`).
* **Expected runtime (1× A100/H100, Bonus track 100 pairs × 100 questions):** TBD after first full GPU benchmark (estimated ~6–12 min on `tiny-aya-global` with `batch_size=16–32` since refusal responses terminate early at ~30–80 tokens).
