# Precomputed Steering Artifacts

This directory stores precomputed, lightweight steering vectors (`float16`, ~3–5 MB per model)
and per-model/per-track JSON steering configurations produced by `steering/extract.py`:

```text
artifacts/
  tiny-aya-global/
    lang_flores.pt          # FLORES-200 DiffMean language directions [L, D]
    lang_refusal.pt         # On-distribution refusal-text language directions [L, D]
    refusal_prefill.pt      # Prompt-end specific-refusal directions [L, D]
    refusal_decode.pt       # On-policy response-token specific-refusal directions [L, D]
    metadata.json           # Model architecture metadata & layer norms
    config_bonus.json       # Tuned steering hyperparameters for Bonus Track
  Llama-3.1-8B-Instruct/
    ...
```

To regenerate from scratch on a GPU:

```bash
python3 download_data.py --out data --langs ar de en es fr ja zh ru hi ko
python3 -m steering.extract --model CohereLabs/tiny-aya-global --train-dir data/train
```
