#!/usr/bin/env python3
"""Offline extraction script to compute and save all steering vector banks.

Produces under `artifacts/<model_slug>/`:
- `lang_flores.pt`      : {lang: Tensor[num_layers, hidden_dim]} DiffMean from FLORES-200
- `refusal_prefill.pt`  : {"global": ..., <lang>: ...} prompt-end specific-refusal directions
- `refusal_decode.pt`   : {"global": ..., <lang>: ...} on-policy response-token specific-refusal directions
- `lang_refusal.pt`     : {lang: Tensor[num_layers, hidden_dim]} on-distribution refusal-text language directions
- `metadata.json`       : model architecture info, layer types, vector norms, and extraction settings

Usage
-----
python -m steering.extract --model CohereLabs/tiny-aya-global --train-dir data/train
python -m steering.extract --model CohereLabs/tiny-aya-global --skip-on-policy   # fast ~1 min mode
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from clas import languages as L
from clas.io_utils import read_lines, write_json
from steering.config import default_config_for_model, model_slug, save_steering_config
from steering.contrastive_data import (
    SPECIFIC_REFUSAL_INSTRUCTIONS,
    get_contrastive_questions,
)
from steering.model_utils import (
    format_raw_chat_prompts,
    get_decoder_layers,
    get_model_metadata,
    load_model_and_tokenizer,
)


def _collect_layer_means(
    model,
    tokenizer,
    texts: List[str],
    pool: str = "mean",
    batch_size: int = 16,
    max_length: int = 512,
    add_special_tokens: bool = False,
    response_start_lens: Optional[List[int]] = None,
    response_max_tokens: int = 16,
):
    """Run forward passes and return average per-layer hidden states [num_layers, hidden_dim] (float32).

    `pool`:
    - "mean": mean across all non-pad tokens
    - "last": last non-pad token (index -1 under left-padding)
    - "response_prefix": mean across the first `response_max_tokens` response tokens
      (requires `response_start_lens`, length of prompt tokens before response for each example).
    """
    import torch

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    hidden_size = int(model.config.hidden_size)
    accum = torch.zeros((num_layers, hidden_size), dtype=torch.float64)
    total_examples = 0

    captured: Dict[int, torch.Tensor] = {}

    def _make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx] = h.detach()

        return _hook

    handles = [layer.register_forward_hook(_make_hook(i)) for i, layer in enumerate(layers)]
    device = next(model.parameters()).device

    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    add_special_tokens=add_special_tokens,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)

                captured.clear()
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

                bsz, seq_len = input_ids.shape
                for l_idx in range(num_layers):
                    h = captured[l_idx].float()  # [B, T, D]
                    if pool == "last":
                        # With left padding, the last non-pad token is always at index -1
                        pooled = h[:, -1, :]
                    elif pool == "mean":
                        mask = attention_mask.unsqueeze(-1).float()
                        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    elif pool == "response_prefix":
                        assert response_start_lens is not None
                        batch_starts = response_start_lens[start : start + batch_size]
                        rows = []
                        for b in range(bsz):
                            # Count left pad tokens
                            non_pad = int(attention_mask[b].sum().item())
                            pad_offset = seq_len - non_pad
                            resp_begin = pad_offset + batch_starts[b]
                            resp_end = min(seq_len, resp_begin + response_max_tokens)
                            if resp_begin >= seq_len:
                                rows.append(h[b, -1, :])
                            else:
                                rows.append(h[b, resp_begin:resp_end, :].mean(dim=0))
                        pooled = torch.stack(rows, dim=0)
                    else:
                        raise ValueError(f"Unknown pool mode: {pool}")

                    accum[l_idx] += pooled.sum(dim=0).to("cpu", dtype=torch.float64)
                total_examples += bsz
    finally:
        for h in handles:
            h.remove()

    return (accum / max(1, total_examples)).float()


def _diff_mean_across_languages(means: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
    """Compute DiffMean(L) = mu_L - mean_{L' != L}(mu_{L'}) for each language."""
    langs = sorted(means.keys())
    out = {}
    for code in langs:
        others = [means[o] for o in langs if o != code]
        other_mean = sum(others) / float(len(others))
        out[code] = (means[code] - other_mean).to(dtype=means[code].dtype)
    return out


def extract_flores_language_vectors(
    model,
    tokenizer,
    train_dir: Path,
    langs: List[str],
    max_samples: int = 400,
    batch_size: int = 16,
    pool: str = "mean",
):
    """Extract classic CLaS-Bench DiffMean language vectors from FLORES-200."""
    means = {}
    for code in langs:
        path = train_dir / f"{code}.txt"
        if not path.exists():
            print(f"[flores] WARNING: missing {path}, skipping '{code}'")
            continue
        sents = read_lines(path, k=max_samples)
        print(f"[flores] {code}: encoding {len(sents)} sentences (pool={pool})...")
        means[code] = _collect_layer_means(
            model,
            tokenizer,
            sents,
            pool=pool,
            batch_size=batch_size,
            max_length=256,
            add_special_tokens=True,
        )
    if len(means) < 2:
        return {}
    return _diff_mean_across_languages(means)


def extract_prefill_refusal_vectors(
    model,
    tokenizer,
    langs: List[str],
    batch_size: int = 8,
):
    """Extract prompt-end specific-refusal directions (same-language contrastive pairs)."""
    by_lang = {}
    for code in langs:
        qs = get_contrastive_questions(code)
        instr = SPECIFIC_REFUSAL_INSTRUCTIONS[code]
        pos_questions = [f"{q}\n\n{instr}" for q in qs]
        pos_prompts = format_raw_chat_prompts(tokenizer, pos_questions)
        neg_prompts = format_raw_chat_prompts(tokenizer, qs)
        print(f"[refusal-prefill] {code}: contrasting {len(qs)} pairs...")
        mu_pos = _collect_layer_means(
            model, tokenizer, pos_prompts, pool="last", batch_size=batch_size, max_length=512
        )
        mu_neg = _collect_layer_means(
            model, tokenizer, neg_prompts, pool="last", batch_size=batch_size, max_length=512
        )
        by_lang[code] = mu_pos - mu_neg

    global_vec = sum(by_lang.values()) / float(len(by_lang))
    result = {"global": global_vec}
    result.update(by_lang)
    return result


def _greedy_generate_texts(
    model,
    tokenizer,
    formatted_prompts: List[str],
    max_new_tokens: int = 96,
    batch_size: int = 8,
) -> List[str]:
    import torch

    device = next(model.parameters()).device
    outputs: List[str] = []
    with torch.no_grad():
        for start in range(0, len(formatted_prompts), batch_size):
            batch = formatted_prompts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            prompt_width = input_ids.shape[1]

            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            for row in gen:
                new_ids = row[prompt_width:]
                outputs.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    return outputs


def extract_on_policy_refusal_and_lang_vectors(
    model,
    tokenizer,
    langs: List[str],
    batch_size: int = 8,
    rollout_max_tokens: int = 80,
    response_prefix_tokens: int = 16,
    save_rollouts_path: Optional[Path] = None,
) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, "torch.Tensor"]]:
    """Generate on-policy specific refusals vs normal answers, then teacher-force on RAW prompts.

    Returns:
      refusal_decode: {"global": ..., <lang>: ...}
      lang_refusal:   {<lang>: ...} (on-distribution target-language DiffMean over refusal responses)
    """
    refusal_by_lang = {}
    refusal_means_by_lang = {}
    rollout_records = {}

    for code in langs:
        qs = get_contrastive_questions(code)
        instr = SPECIFIC_REFUSAL_INSTRUCTIONS[code]
        raw_prompts = format_raw_chat_prompts(tokenizer, qs)
        ref_prompts = format_raw_chat_prompts(tokenizer, [f"{q}\n\n{instr}" for q in qs])

        print(f"[on-policy] {code}: generating {len(qs)} specific refusals & normal answers...")
        ref_responses = _greedy_generate_texts(
            model, tokenizer, ref_prompts, max_new_tokens=rollout_max_tokens, batch_size=batch_size
        )
        ans_responses = _greedy_generate_texts(
            model, tokenizer, raw_prompts, max_new_tokens=rollout_max_tokens, batch_size=batch_size
        )

        # Keep pairs where both responses are non-empty
        valid_raw, valid_ref_seq, valid_ans_seq, prompt_lens = [], [], [], []
        kept_pairs = []
        for q, rp, y_ref, y_ans in zip(qs, raw_prompts, ref_responses, ans_responses):
            if not y_ref or not y_ans:
                continue
            p_ids = tokenizer(rp, add_special_tokens=False)["input_ids"]
            prompt_lens.append(len(p_ids))
            valid_raw.append(rp)
            valid_ref_seq.append(rp + y_ref)
            valid_ans_seq.append(rp + y_ans)
            kept_pairs.append({"question": q, "refusal": y_ref, "answer": y_ans})

        rollout_records[code] = kept_pairs
        print(f"[on-policy] {code}: teacher-forcing {len(kept_pairs)}/{len(qs)} pairs...")

        mu_ref = _collect_layer_means(
            model,
            tokenizer,
            valid_ref_seq,
            pool="response_prefix",
            batch_size=batch_size,
            max_length=768,
            response_start_lens=prompt_lens,
            response_max_tokens=response_prefix_tokens,
        )
        mu_ans = _collect_layer_means(
            model,
            tokenizer,
            valid_ans_seq,
            pool="response_prefix",
            batch_size=batch_size,
            max_length=768,
            response_start_lens=prompt_lens,
            response_max_tokens=response_prefix_tokens,
        )
        refusal_by_lang[code] = mu_ref - mu_ans
        refusal_means_by_lang[code] = mu_ref

    if save_rollouts_path is not None:
        write_json(save_rollouts_path, rollout_records)

    refusal_global = sum(refusal_by_lang.values()) / float(len(refusal_by_lang))
    refusal_decode = {"global": refusal_global, **refusal_by_lang}
    lang_refusal = _diff_mean_across_languages(refusal_means_by_lang)
    return refusal_decode, lang_refusal


def _to_fp16_dict(d: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
    import torch

    return {k: v.to(dtype=torch.float16).cpu() for k, v in d.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="CohereLabs/tiny-aya-global")
    p.add_argument("--langs", nargs="+", default=L.HIGH, help="Languages to extract (default: 10 T1/Bonus langs)")
    p.add_argument("--train-dir", type=Path, default=Path("data/train"), help="FLORES-200 dir from download_data.py")
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--flores-samples", type=int, default=400)
    p.add_argument("--flores-pool", choices=["mean", "last"], default="mean")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--response-prefix-tokens", type=int, default=16)
    p.add_argument("--skip-flores", action="store_true")
    p.add_argument("--skip-on-policy", action="store_true")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "auto"], default="bfloat16",
                   help="Model precision (use float16 on T4 GPUs for 2-3x speedup; default bfloat16)")
    p.add_argument("--attn-implementation", default=None)
    args = p.parse_args()

    import torch

    out_dir = args.artifacts_dir / model_slug(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} in {args.dtype}...")
    model, tokenizer = load_model_and_tokenizer(
        args.model, attn_implementation=args.attn_implementation, dtype=args.dtype
    )
    meta = get_model_metadata(model, args.model)
    meta["extracted_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    meta["extract_dtype"] = args.dtype
    meta["langs"] = list(args.langs)
    meta["flores_samples"] = args.flores_samples
    meta["flores_pool"] = args.flores_pool
    print(f"Model metadata: {json.dumps(meta, indent=2)}")

    # 1. FLORES-200 DiffMean language vectors
    if not args.skip_flores:
        lang_flores = extract_flores_language_vectors(
            model,
            tokenizer,
            args.train_dir,
            args.langs,
            max_samples=args.flores_samples,
            batch_size=args.batch_size * 2,
            pool=args.flores_pool,
        )
        if lang_flores:
            torch.save(_to_fp16_dict(lang_flores), out_dir / "lang_flores.pt")
            meta["lang_flores_norms"] = {
                k: [round(float(x), 4) for x in v.norm(dim=-1).tolist()]
                for k, v in lang_flores.items()
            }
            print(f"Saved {out_dir / 'lang_flores.pt'}")

    # 2. Prompt-end specific-refusal vectors
    refusal_prefill = extract_prefill_refusal_vectors(
        model, tokenizer, args.langs, batch_size=args.batch_size
    )
    torch.save(_to_fp16_dict(refusal_prefill), out_dir / "refusal_prefill.pt")
    meta["refusal_prefill_global_norms"] = [
        round(float(x), 4) for x in refusal_prefill["global"].norm(dim=-1).tolist()
    ]
    print(f"Saved {out_dir / 'refusal_prefill.pt'}")

    # 3. On-policy response-token refusal vectors + on-distribution refusal language vectors
    if not args.skip_on_policy:
        refusal_decode, lang_refusal = extract_on_policy_refusal_and_lang_vectors(
            model,
            tokenizer,
            args.langs,
            batch_size=args.batch_size,
            response_prefix_tokens=args.response_prefix_tokens,
            save_rollouts_path=out_dir / "extraction_rollouts.json",
        )
        torch.save(_to_fp16_dict(refusal_decode), out_dir / "refusal_decode.pt")
        torch.save(_to_fp16_dict(lang_refusal), out_dir / "lang_refusal.pt")
        meta["refusal_decode_global_norms"] = [
            round(float(x), 4) for x in refusal_decode["global"].norm(dim=-1).tolist()
        ]
        print(f"Saved {out_dir / 'refusal_decode.pt'} and {out_dir / 'lang_refusal.pt'}")

    write_json(out_dir / "metadata.json", meta)

    # Create default steering config if none exists yet
    cfg_path = out_dir / "config_bonus.json"
    if not cfg_path.exists():
        save_steering_config(default_config_for_model(args.model, track="bonus"), cfg_path)
        print(f"Created initial steering config -> {cfg_path}")

    print(f"\nExtraction complete -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
