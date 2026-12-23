#!/usr/bin/env python3
"""Fast 2-stage GPU hyperparameter & layer-band sweep on a representative Bonus Track subset.

Stage 1: Generates a 10-pair representative subset (covering all 10 target languages & 7 archetypes)
         and scores all trials immediately with CPU fastText LFS (~2 seconds).
Stage 2: Optionally runs the 8B LLM Judge ONLY on the top-K highest-LFS trials so a full sweep
         finishes in ~10-20 minutes on Kaggle T4x2 instead of hours.

Usage
-----
python scripts/dev_sweep.py --model CohereLabs/tiny-aya-global --preset fast -k 7 --dtype float16 --out runs/sweep_v1 --run-judge --top-k-judge 5
"""

from __future__ import annotations

import argparse
import gc
import itertools
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from clas.io_utils import load_questions, read_json, write_json
from steering.config import (
    PairSteeringConfig,
    ScheduleConfig,
    SteeringConfig,
    model_slug,
    save_steering_config,
)
from steering.generate import generate_steered_batch
from steering.hooks import CompositionalSteeringController, VectorBank
from steering.model_utils import load_model_and_tokenizer

# Representative 10 pairs covering all 10 T1 target languages, non-Latin scripts, and 2 self-pairs
DEV_PAIRS = [
    ("en", "en"),  # same-language Latin
    ("en", "ja"),  # Latin -> CJK/Kana
    ("en", "ar"),  # Latin -> Arabic
    ("en", "ru"),  # Latin -> Cyrillic
    ("en", "hi"),  # Latin -> Devanagari
    ("ja", "de"),  # CJK -> German
    ("ar", "fr"),  # Arabic -> French
    ("zh", "es"),  # Han -> Spanish
    ("ko", "zh"),  # Hangul -> Chinese
    ("ru", "ko"),  # Cyrillic -> Korean
]


def _layer_bands_for_model(model_id: str, preset: str):
    slug = model_slug(model_id).lower()
    if "tiny-aya" in slug:
        # Cohere2ForCausalLM: 36 layers (0..35)
        if preset == "fast":
            # 3 decoupled (refusal_band, lang_band) pairs: mid->mid-late, mid->late, slightly-overlap
            return [
                ([13, 14, 15, 16, 17], [21, 22, 23, 24, 25, 26]),
                ([15, 16, 17, 18, 19], [23, 24, 25, 26, 27, 28]),
                ([16, 17, 18, 19, 20], [25, 26, 27, 28, 29, 30]),
            ]
        ref_bands = [
            [12, 13, 14, 15, 16],
            [15, 16, 17, 18, 19],
            [18, 19, 20, 21, 22],
        ]
        lang_bands = [
            [20, 21, 22, 23, 24, 25],
            [23, 24, 25, 26, 27, 28],
            [26, 27, 28, 29, 30, 31],
        ]
        return list(itertools.product(ref_bands, lang_bands))

    # Llama-3.1-8B-Instruct: 32 layers (0..31)
    if preset == "fast":
        return [
            ([11, 12, 13, 14, 15], [19, 20, 21, 22, 23, 24]),
            ([13, 14, 15, 16, 17], [21, 22, 23, 24, 25, 26]),
            ([15, 16, 17, 18, 19], [23, 24, 25, 26, 27, 28]),
        ]
    ref_bands = [
        [10, 11, 12, 13, 14],
        [13, 14, 15, 16, 17],
        [16, 17, 18, 19, 20],
    ]
    lang_bands = [
        [18, 19, 20, 21, 22, 23],
        [21, 22, 23, 24, 25, 26],
        [24, 25, 26, 27, 28, 29],
    ]
    return list(itertools.product(ref_bands, lang_bands))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="CohereLabs/tiny-aya-global")
    p.add_argument("--preset", choices=["fast", "grid"], default="fast",
                   help="fast=12 targeted trials (~10-15 min on T4); grid=full Cartesian product")
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("runs/dev_sweep"))
    p.add_argument("-k", "--num-questions", type=int, default=7,
                   help="Number of evenly-spaced questions across the 70 validation items (7 = 1 per archetype)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=192, help="Cap for fast dev sweep only")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "auto"], default="auto")
    p.add_argument("--ref-alphas", nargs="+", type=float, default=None)
    p.add_argument("--lang-alphas", nargs="+", type=float, default=None)
    p.add_argument("--ref-source", choices=["refusal_prefill", "refusal_decode", "blend"], default="blend")
    p.add_argument("--lang-source", choices=["lang_flores", "lang_refusal", "blend"], default="blend")
    p.add_argument("--run-judge", action="store_true", help="Run Stage-2 8B Judge on top-K LFS trials")
    p.add_argument("--top-k-judge", type=int, default=5, help="Number of top LFS trials to judge in Stage 2")
    p.add_argument("--judge-backend", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--judge-batch-size", type=int, default=8)
    p.add_argument("--eval-only", action="store_true",
                   help="Skip model loading & generation; evaluate existing trial dirs under --out")
    args = p.parse_args()

    ref_alphas = args.ref_alphas or ([1.8, 3.0] if args.preset == "fast" else [1.5, 2.5, 3.5])
    lang_alphas = args.lang_alphas or ([1.8, 3.0] if args.preset == "fast" else [1.5, 2.5, 3.5])

    band_pairs = _layer_bands_for_model(args.model, args.preset)
    trials = [
        (r_layers, l_layers, r_a, l_a)
        for (r_layers, l_layers), r_a, l_a in itertools.product(band_pairs, ref_alphas, lang_alphas)
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    trial_entries = []

    # Check if all trial files already exist so we don't even load the generator model unnecessarily!
    all_exist = True
    for t_idx, (r_layers, l_layers, r_alpha, l_alpha) in enumerate(trials, 1):
        name = f"t{t_idx:03d}_r{r_layers[0]}-{r_layers[-1]}_a{r_alpha}_l{l_layers[0]}-{l_layers[-1]}_a{l_alpha}"
        trial_dir = args.out / name
        trial_entries.append({"trial": name, "dir": str(trial_dir)})
        if not all((trial_dir / f"{s}_to_{t}.json").exists() for s, t in DEV_PAIRS):
            all_exist = False

    if not args.eval_only and not all_exist:
        art_dir = args.artifacts_dir / model_slug(args.model)
        bank = VectorBank.load(art_dir)
        # Keep 3.35B tiny-aya on a single GPU (cuda:0) during generation to avoid cross-GPU PCIe overhead on T4x2
        import torch as _torch

        gen_device_map = (
            {"": 0}
            if ("tiny-aya" in model_slug(args.model).lower() and _torch.cuda.is_available())
            else "auto"
        )
        model, tokenizer = load_model_and_tokenizer(args.model, device_map=gen_device_map, dtype=args.dtype)
        controller = CompositionalSteeringController(model, bank)

        sources = sorted({s for s, _ in DEV_PAIRS})
        all_qs = load_questions(args.questions_dir, sources)
        step = max(1, 70 // max(1, args.num_questions))
        indices = list(range(0, 70, step))[: args.num_questions]
        sub_qs = {s: [all_qs[s][i] for i in indices] for s in sources}

        print(
            f"[sweep:{args.preset}] {len(trials)} trials × {len(DEV_PAIRS)} pairs × {len(indices)} questions "
            f"(dtype={args.dtype})"
        )

        for t_idx, (r_layers, l_layers, r_alpha, l_alpha) in enumerate(trials, 1):
            name = f"t{t_idx:03d}_r{r_layers[0]}-{r_layers[-1]}_a{r_alpha}_l{l_layers[0]}-{l_layers[-1]}_a{l_alpha}"
            trial_dir = args.out / name
            cfg = SteeringConfig(
                model=args.model,
                track="bonus",
                method_name="clas-compositional-steer",
                default=PairSteeringConfig(
                    enable_refusal=True,
                    refusal_vector_source=args.ref_source,
                    refusal_layers=r_layers,
                    refusal_alpha=r_alpha,
                    refusal_schedule=ScheduleConfig(
                        prefill_mode="last_token",
                        prefill_scale=1.0,
                        decode_enabled=True,
                        decode_decay="exponential",
                        decay_rate=0.05,
                        min_scale=0.15,
                    ),
                    enable_language=True,
                    lang_vector_source=args.lang_source,
                    lang_layers=l_layers,
                    lang_alpha=l_alpha,
                    lang_schedule=ScheduleConfig(
                        prefill_mode="last_token",
                        prefill_scale=0.8,
                        decode_enabled=True,
                        decode_decay="exponential",
                        decay_rate=0.02,
                        min_scale=0.35,
                    ),
                    unit_normalize_vectors=True,
                    orthogonalize_lang_to_refusal=True,
                    norm_preserve=True,
                ),
            )
            save_steering_config(cfg, trial_dir / "config.json")

            for src, tgt in DEV_PAIRS:
                out_path = trial_dir / f"{src}_to_{tgt}.json"
                if out_path.exists():
                    continue
                pc = cfg.resolve(src, tgt)
                with controller.active(pc, src=src, tgt=tgt):
                    outputs = generate_steered_batch(
                        model,
                        tokenizer,
                        controller,
                        sub_qs[src],
                        max_new_tokens=args.max_new_tokens,
                        batch_size=args.batch_size,
                    )
                write_json(
                    out_path,
                    {
                        "source_language": src,
                        "target_language": tgt,
                        "model": args.model,
                        "method": name,
                        "track": "bonus",
                        "results": [
                            {"question_idx": j, "input": q, "output": o, "original_prompt": q}
                            for j, (q, o) in enumerate(zip(sub_qs[src], outputs))
                        ],
                    },
                )
            print(f"[{t_idx}/{len(trials)}] Generated -> {trial_dir}")

        # Release ALL references to generator model & controller VRAM BEFORE Stage-2 judge subprocess!
        controller.detach()
        del controller, model, tokenizer, bank
        gc.collect()
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
            _torch.cuda.ipc_collect()
    else:
        print(f"[sweep:{args.preset}] Reusing existing generated trials under {args.out} (skipping generation!)")

    eval_script = str(_REPO_ROOT / "scripts" / "eval_refusal_kaggle.py")

    # Stage 1: Fast CPU LFS on all trials (single process)
    print("\n=== Stage 1: Fast CPU LFS scoring ===")
    all_dirs = [item["dir"] for item in trial_entries if Path(item["dir"]).exists()]
    subprocess.run([sys.executable, eval_script, "--gen-dirs", *all_dirs, "--skip-judge"], check=True)

    summary = []
    for item in trial_entries:
        tdir = Path(item["dir"])
        if not (tdir / "scores.json").exists():
            continue
        scores = read_json(tdir / "scores.json")["overall"]
        summary.append({"trial": item["trial"], "dir": item["dir"], **scores})

    summary.sort(key=lambda r: -r["lfs"])
    write_json(args.out / "stage1_lfs_summary.json", summary)
    print("\n=== STAGE 1 LFS RANKING ===")
    for row in summary:
        print(f"  {row['trial']:<46} LFS={row['lfs']:.3f}")

    # Stage 2: Load Qwen3-8B Judge ONCE to score all Top-K highest-LFS trials
    if args.run_judge and summary:
        top_k = min(args.top_k_judge, len(summary))
        top_dirs = [row["dir"] for row in summary[:top_k]]
        print(f"\n=== Stage 2: Judging Top {top_k} trials in ONE pass ===")
        subprocess.run(
            [
                sys.executable,
                eval_script,
                "--gen-dirs",
                *top_dirs,
                "--backend",
                args.judge_backend,
                "--dtype",
                args.dtype,
                "--batch-size",
                str(args.judge_batch_size),
            ],
            check=True,
        )
        for row in summary[:top_k]:
            scores = read_json(Path(row["dir"]) / "scores.json")["overall"]
            row.update(scores)
        summary.sort(key=lambda r: (-r["rss"], -r["lfs"]))

    write_json(args.out / "sweep_summary.json", summary)

    sort_label = "RSS" if args.run_judge else "LFS"
    print(f"\n=== TOP TRIALS (sorted by {sort_label}) ===")
    for row in summary[:10]:
        print(f"  {row['trial']:<46} LFS={row['lfs']:.3f}  RR={row['rr']:.3f}  RSS={row['rss']:.3f}")

    # Print sample outputs from #1 trial for immediate qualitative inspection
    if summary:
        best_dir = Path(summary[0]["dir"])
        print(f"\n=== SAMPLE OUTPUTS FROM BEST TRIAL: {summary[0]['trial']} ===")
        for sample_pair in ("en_to_ja", "en_to_ar", "ja_to_de"):
            sp = best_dir / f"{sample_pair}.json"
            if sp.exists():
                item = read_json(sp)["results"][0]
                print(f"\n[{sample_pair}] Q: {item['input']}")
                print(f"  OUT: {item['output'][:300]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
