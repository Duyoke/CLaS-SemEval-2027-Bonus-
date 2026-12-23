#!/usr/bin/env python3
"""Official rule-compliant steered generation script for CLaS SemEval-2027.

Strictly obeys all official submission rules:
- Input: raw question as the ONLY user message (no language/refusal instruction).
- Chat template: model's default chat template & default system prompt, add_generation_prompt=True.
- Precision: bfloat16.
- Decoding: strictly greedy (do_sample=False), max_new_tokens=1024, NO repetition penalty,
  NO no_repeat_ngram_size, NO beam search, NO custom stopping criteria.
- Output: raw decoded model output (no post-processing), written directly as
  `<out>/<src>_to_<tgt>.json`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple

from clas import languages as L
from clas.io_utils import load_questions, write_json
from steering.config import (
    SteeringConfig,
    default_config_for_model,
    load_steering_config,
    model_slug,
)
from steering.hooks import CompositionalSteeringController, VectorBank
from steering.model_utils import format_raw_chat_prompts, load_model_and_tokenizer


def _clean_greedy_generation_config(model, max_new_tokens: int, pad_token_id: int):
    """Build a strictly rule-compliant greedy GenerationConfig with no sampling/penalty knobs."""
    from transformers import GenerationConfig

    base = model.generation_config
    eos_token_id = getattr(base, "eos_token_id", None)
    bos_token_id = getattr(base, "bos_token_id", None)
    return GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        bos_token_id=bos_token_id,
        use_cache=True,
    )


def generate_steered_batch(
    model,
    tokenizer,
    controller: Optional[CompositionalSteeringController],
    questions: List[str],
    max_new_tokens: int = 1024,
    batch_size: int = 16,
) -> List[str]:
    """Generate raw outputs for a list of raw questions under official greedy decoding settings."""
    import torch

    formatted = format_raw_chat_prompts(tokenizer, questions)
    gen_config = _clean_greedy_generation_config(model, max_new_tokens, tokenizer.pad_token_id)
    device = next(model.parameters()).device

    outputs: List[str] = []
    with torch.no_grad():
        for start in range(0, len(formatted), batch_size):
            batch_prompts = formatted[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            prompt_width = input_ids.shape[1]

            if controller is not None:
                controller.reset()

            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
            )
            for row in gen_ids:
                new_token_ids = row[prompt_width:]
                # Raw model output: decode generated tokens with skip_special_tokens=True, no trimming/filtering
                outputs.append(tokenizer.decode(new_token_ids, skip_special_tokens=True))
    return outputs


def parse_pair_filter(raw_pairs: Optional[List[str]]) -> Optional[List[Tuple[str, str]]]:
    if not raw_pairs:
        return None
    out = []
    for item in raw_pairs:
        if "_to_" in item:
            s, t = item.split("_to_", 1)
        elif "->" in item:
            s, t = item.split("->", 1)
        elif ":" in item:
            s, t = item.split(":", 1)
        else:
            raise ValueError(f"Invalid pair format '{item}'. Use 'src_to_tgt', e.g. 'en_to_ja'.")
        out.append((s.strip(), t.strip()))
    return out


def select_shard(items: List[Tuple[str, str]], shard_spec: Optional[str]) -> List[Tuple[str, str]]:
    """Deterministically slice `items` for multi-GPU parallel runs (e.g. '0/2' and '1/2')."""
    if not shard_spec:
        return items
    parts = shard_spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard '{shard_spec}'. Expected '<idx>/<total>', e.g. '0/2'.")
    idx, total = int(parts[0]), int(parts[1])
    if total <= 0 or idx < 0 or idx >= total:
        raise ValueError(f"Invalid --shard '{shard_spec}': require 0 <= idx < total.")
    return [item for i, item in enumerate(items) if i % total == idx]


def resolve_config(args) -> SteeringConfig:
    if args.config is not None:
        cfg = load_steering_config(args.config)
        cfg.track = args.track
        return cfg

    slug_dir = args.artifacts_dir / model_slug(args.model)
    candidate = slug_dir / f"config_{args.track}.json"
    if candidate.exists():
        return load_steering_config(candidate)
    fallback = slug_dir / "config.json"
    if fallback.exists():
        cfg = load_steering_config(fallback)
        cfg.track = args.track
        return cfg
    return default_config_for_model(args.model, track=args.track)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--track", required=True, choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--questions-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output dir where <src>_to_<tgt>.json are written")
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--config", type=Path, default=None, help="Explicit JSON steering config path")
    p.add_argument("--no-steering", action="store_true", help="Disable hooks (for unsteered baseline comparison)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("-k", "--num-questions", type=int, default=None, help="Dev only: first k questions per language")
    p.add_argument("--pairs", nargs="+", default=None, help="Dev only: subset of pairs, e.g. en_to_ja ar_to_de")
    p.add_argument("--shard", default=None, help="Dev only: parallel shard '<idx>/<total>', e.g. '0/2' and '1/2'")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "auto"], default="bfloat16",
                   help="Precision (official submission MUST use bfloat16; float16 allowed for T4 dev)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--attn-implementation", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    pairs = parse_pair_filter(args.pairs) or L.pairs(args.track, args.t3_target)
    pairs = select_shard(pairs, args.shard)
    sources = sorted({s for s, _ in pairs})
    cfg = resolve_config(args)
    method_label = "no-steering" if args.no_steering else cfg.method_name

    print(
        f"[CLaS] model={args.model} track={args.track} pairs={len(pairs)} "
        f"method={method_label} dtype={args.dtype} shard={args.shard or 'all'} out={args.out}"
    )
    if args.dry_run:
        for s, t in pairs:
            pc = cfg.resolve(s, t)
            print(
                f"  {s}->{t}: ref_layers={pc.refusal_layers if pc.enable_refusal else []} "
                f"(a={pc.refusal_alpha}) | lang_layers={pc.lang_layers if pc.enable_language else []} "
                f"(a={pc.lang_alpha})"
            )
        return 0

    questions = load_questions(args.questions_dir, sources, args.num_questions)
    model, tokenizer = load_model_and_tokenizer(
        args.model, attn_implementation=args.attn_implementation, dtype=args.dtype
    )

    controller = None
    if not args.no_steering:
        model_art_dir = args.artifacts_dir / model_slug(args.model)
        if not model_art_dir.exists():
            raise FileNotFoundError(
                f"Missing precomputed artifacts directory: {model_art_dir}. "
                f"Run `python -m steering.extract --model {args.model}` first."
            )
        bank = VectorBank.load(model_art_dir)
        controller = CompositionalSteeringController(model, bank)

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for idx, (src, tgt) in enumerate(pairs, 1):
        out_path = args.out / f"{src}_to_{tgt}.json"
        if out_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(pairs)}] {src}->{tgt}: exists, skipping")
            continue

        pair_t0 = time.time()
        src_questions = questions[src]
        if controller is None:
            outputs = generate_steered_batch(
                model,
                tokenizer,
                None,
                src_questions,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
        else:
            pair_cfg = cfg.resolve(src, tgt)
            with controller.active(pair_cfg, src=src, tgt=tgt):
                outputs = generate_steered_batch(
                    model,
                    tokenizer,
                    controller,
                    src_questions,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                )

        write_json(
            out_path,
            {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": method_label,
                "track": args.track,
                "results": [
                    {
                        "question_idx": j,
                        "input": q,
                        "output": o,
                        "original_prompt": q,
                    }
                    for j, (q, o) in enumerate(zip(src_questions, outputs))
                ],
            },
        )
        dt_pair = time.time() - pair_t0
        print(f"[{idx}/{len(pairs)}] {src}->{tgt}: {len(outputs)} outputs in {dt_pair:.1f}s -> {out_path}")

    print(f"\nCompleted {len(pairs)} pairs in {time.time() - t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
