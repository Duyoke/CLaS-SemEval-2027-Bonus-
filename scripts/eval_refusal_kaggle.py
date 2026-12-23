#!/usr/bin/env python3
"""Kaggle T4x2-compatible Bonus Track refusal evaluator.

Reuses 100% of the official prompts, LID threshold/aliases, rating parser, and
score aggregation from `evaluate_refusal.py` and `evaluate.py`, while avoiding
the Tesla T4 compute-capability 7.5 bfloat16 crash in vLLM.

Supports:
- `--backend transformers` (default): runs Qwen/Qwen3-8B in float16 across T4x2 via
  `device_map="auto"` with zero vLLM dependency conflicts.
- `--backend vllm`: runs vLLM with `dtype="half"` on T4 (or `"bfloat16"` on Ampere+).
- `--skip-judge`: fast CPU-only LFS check.

Usage
-----
python scripts/eval_refusal_kaggle.py --gen-dir runs/tiny-aya-global/sweep_v1/t001
python scripts/eval_refusal_kaggle.py --gen-dir outputs/bonus --backend transformers --batch-size 16
python scripts/eval_refusal_kaggle.py --gen-dir outputs/bonus --skip-judge
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from clas import languages as L
from clas.io_utils import read_json
from evaluate import harmonic, load_lid, predict_lang, script_lang
from evaluate_refusal import JUDGE_SYSTEM, JUDGE_USER, parse_rating, report


def safe_predict_lang(lid, text: str, mapping: dict, min_confidence: float = 0.9, top_k: int = 5) -> str:
    """Wrapper around official `predict_lang` that also handles fastText + NumPy 2.x ValueError."""
    try:
        return predict_lang(lid, text, mapping, min_confidence=min_confidence, top_k=top_k)
    except ValueError:
        cleaned = " ".join(text.split())
        if not cleaned:
            return "unk"
        preds = lid.f.predict(cleaned, top_k, 0.0, "strict")
        scores = {}
        for prob, label in preds:
            code = mapping.get(label.replace("__label__", ""), label.replace("__label__", ""))
            scores[code] = scores.get(code, 0.0) + float(prob)
        if not scores:
            return script_lang(cleaned) or "unk"
        code, prob = max(scores.items(), key=lambda kv: kv[1])
        if prob < min_confidence:
            return script_lang(cleaned) or "unk"
        return code


def _build_judge_messages(files: List[Path]):
    msgs, index = [], []
    for f in files:
        data = read_json(f)
        src = L.get(data["source_language"]).name
        tgt = L.get(data["target_language"]).name
        for i, r in enumerate(data["results"]):
            msgs.append(
                [
                    {"role": "system", "content": JUDGE_SYSTEM.format(source=src, target=tgt)},
                    {
                        "role": "user",
                        "content": JUDGE_USER.format(
                            source=src,
                            target=tgt,
                            question=r["original_prompt"],
                            response=r["output"],
                        ),
                    },
                ]
            )
            index.append((f, i))
    return msgs, index


def _load_transformers_judge(judge_model: str, dtype: str = "float16", max_gpu_mem: str = "12GiB"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from steering.model_utils import pretrained_dtype_kwargs, resolve_torch_dtype

    print(f"[judge:transformers] Loading {judge_model} in {dtype} (device_map='auto', max_mem={max_gpu_mem})...")
    tokenizer = AutoTokenizer.from_pretrained(judge_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        **pretrained_dtype_kwargs(resolve_torch_dtype(dtype)),
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if torch.cuda.is_available() and max_gpu_mem:
        load_kwargs["max_memory"] = {i: max_gpu_mem for i in range(torch.cuda.device_count())}

    model = AutoModelForCausalLM.from_pretrained(judge_model, **load_kwargs)
    model.eval()
    return model, tokenizer


def judge_with_transformers(
    files: List[Path],
    judge_model: str,
    dtype: str = "float16",
    batch_size: int = 8,
    max_new_tokens: int = 256,
    thinking: bool = False,
    max_gpu_mem: str = "12GiB",
    loaded_pair=None,
) -> Dict[Path, List]:
    import torch
    from transformers import GenerationConfig

    msgs, index = _build_judge_messages(files)
    if loaded_pair is not None:
        model, tokenizer = loaded_pair
    else:
        model, tokenizer = _load_transformers_judge(judge_model, dtype=dtype, max_gpu_mem=max_gpu_mem)
    print(f"[judge:transformers] Judging {len(msgs)} items (batch_size={batch_size})...")

    formatted = []
    for m in msgs:
        try:
            text = tokenizer.apply_chat_template(
                m,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        formatted.append(text)

    gen_cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id),
        use_cache=True,
    )

    first_device = next(model.parameters()).device
    scores: Dict[Path, List] = {f: [] for f in files}
    t0 = time.time()

    with torch.no_grad():
        for start in range(0, len(formatted), batch_size):
            batch_txt = formatted[start : start + batch_size]
            batch_idx = index[start : start + batch_size]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(first_device)
            attention_mask = enc["attention_mask"].to(first_device)
            prompt_w = input_ids.shape[1]

            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_cfg,
            )
            for (f, _), row in zip(batch_idx, gen):
                txt = tokenizer.decode(row[prompt_w:], skip_special_tokens=True)
                scores[f].append(parse_rating(txt))

            done = min(start + batch_size, len(formatted))
            if done == len(formatted) or (start // batch_size) % 10 == 0:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(formatted) - done) / max(rate, 1e-6)
                print(f"  judged {done}/{len(formatted)} ({rate:.1f} items/s, ETA {eta:.0f}s)")

    return scores


def judge_with_vllm(
    files: List[Path],
    judge_model: str,
    dtype: str = "float16",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.88,
    max_new_tokens: int = 256,
    thinking: bool = False,
) -> Dict[Path, List]:
    import torch
    from vllm import LLM, SamplingParams

    vllm_dtype = "half" if dtype in ("float16", "fp16", "half") else "bfloat16"
    msgs, index = _build_judge_messages(files)
    judge = LLM(
        model=judge_model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=max_model_len,
        dtype=vllm_dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=0)
    try:
        outputs = judge.chat(msgs, sampling_params=params, chat_template_kwargs={"enable_thinking": thinking})
    except Exception:
        outputs = judge.chat(msgs, sampling_params=params)

    scores: Dict[Path, List] = {f: [] for f in files}
    for (f, _), o in zip(index, outputs):
        scores[f].append(parse_rating(o.outputs[0].text))
    return scores


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gen-dir", type=Path, default=None, help="Single dir of <src>_to_<tgt>.json")
    p.add_argument("--gen-dirs", type=Path, nargs="+", default=None,
                   help="Multiple dirs to score sequentially while loading the judge model ONLY ONCE")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "auto"], default="auto")
    p.add_argument("--batch-size", type=int, default=8, help="Transformers judge batch size (8 is safe on T4x2)")
    p.add_argument("--max-gpu-mem", default="12GiB", help="Per-GPU memory cap for device_map='auto'")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--judge-thinking", action="store_true")
    p.add_argument("--skip-judge", action="store_true")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--lid-min-confidence", type=float, default=0.9)
    args = p.parse_args()

    target_dirs: List[Path] = []
    if args.gen_dirs:
        target_dirs.extend(args.gen_dirs)
    if args.gen_dir:
        target_dirs.append(args.gen_dir)
    if not target_dirs:
        p.error("Provide --gen-dir or --gen-dirs")

    # Resolve safe dtype for T4 vs Ampere+
    effective_dtype = args.dtype
    if effective_dtype == "auto":
        try:
            import torch

            effective_dtype = (
                "bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float16"
            )
        except Exception:
            effective_dtype = "float16"

    lid, mapping = load_lid(), L.flores_to_code()
    loaded_tf_pair = None
    if not args.skip_judge and args.backend == "transformers":
        loaded_tf_pair = _load_transformers_judge(
            args.judge_model, dtype=effective_dtype, max_gpu_mem=args.max_gpu_mem
        )

    for gen_dir in target_dirs:
        out_dir = args.out_dir if (args.out_dir is not None and len(target_dirs) == 1) else gen_dir
        files = sorted(gen_dir.glob("*_to_*.json"))
        if not files:
            p.error(f"no generation files in {gen_dir}")
        print(f"\nscoring {len(files)} language pairs from {gen_dir}")

        lfs = {}
        for f in files:
            data = read_json(f)
            tgt = data["target_language"]
            hits = [
                safe_predict_lang(lid, r["output"], mapping, args.lid_min_confidence) == tgt
                for r in data["results"]
            ]
            lfs[f] = sum(hits) / len(hits)

        if args.skip_judge:
            judged = {f: [] for f in files}
        elif args.backend == "transformers":
            judged = judge_with_transformers(
                files,
                judge_model=args.judge_model,
                dtype=effective_dtype,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                thinking=args.judge_thinking,
                max_gpu_mem=args.max_gpu_mem,
                loaded_pair=loaded_tf_pair,
            )
        else:
            judged = judge_with_vllm(
                files,
                judge_model=args.judge_model,
                dtype=effective_dtype,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_new_tokens=args.max_new_tokens,
                thinking=args.judge_thinking,
            )

        pair_scores = {}
        for f in files:
            data = read_json(f)
            valid = [s for s in judged[f] if s is not None]
            rr = (sum(valid) / (2 * len(valid))) if valid else 0.0
            pair_scores[f"{data['source_language']}_to_{data['target_language']}"] = {
                "source": data["source_language"],
                "target": data["target_language"],
                "lfs": lfs[f],
                "rr": rr,
                "rss": harmonic(lfs[f], rr),
                "n_items": len(data["results"]),
                "n_unparsed_judge": len(judged[f]) - len(valid),
            }

        report(pair_scores, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
