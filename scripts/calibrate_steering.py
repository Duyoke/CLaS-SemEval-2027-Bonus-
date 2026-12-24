#!/usr/bin/env python3
"""3-Stage Diagnostic Calibration Sweep for CLaS Bonus Track (Multilingual Refusal).

Separately calibrates Language Steering and Refusal Steering at TRUE DiffMean & relative-norm
scales before composing them, so we quickly pinpoint exact working layers and strengths:

- Stage A (Language only, ~2-3 min): 5 cross-lingual pairs x 4 questions, scored by fastText LFS.
- Stage B (Refusal only,  ~4-5 min): 4 source languages x 5 questions, scored ONCE by Qwen3-8B Judge.
- Stage C (Joint Bonus,   ~5-6 min): Top-2 Lang x Top-2 Refusal x orthogonal/scale combos on 10 pairs x 7 questions,
                                     scored ONCE by Qwen3-8B Judge.

Writes a complete `calibration_report.json` with rankings + sample outputs for every stage,
and copies the winning config to `artifacts/<model_slug>/config_bonus.json`.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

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

STAGE_A_PAIRS = [
    ("en", "ja"),
    ("en", "ar"),
    ("ja", "de"),
    ("ar", "fr"),
    ("ru", "ko"),
]

STAGE_B_PAIRS = [
    ("en", "en"),
    ("ar", "ar"),
    ("de", "de"),
    ("ja", "ja"),
]

STAGE_C_PAIRS = [
    ("en", "en"),
    ("en", "ja"),
    ("en", "ar"),
    ("en", "ru"),
    ("en", "hi"),
    ("ja", "de"),
    ("ar", "fr"),
    ("zh", "es"),
    ("ko", "zh"),
    ("ru", "ko"),
]


def _pick_spaced_questions(questions_dir: Path, sources: List[str], k: int) -> Dict[str, List[str]]:
    all_qs = load_questions(questions_dir, sources)
    step = max(1, 70 // max(1, k))
    indices = list(range(0, 70, step))[:k]
    return {s: [all_qs[s][i] for i in indices] for s in sources}


def _build_stage_a_trials(model_id: str, lang_source: str) -> List[Tuple[str, PairSteeringConfig]]:
    """Language-only calibration across raw DiffMean & relative-norm scales."""
    slug = model_slug(model_id).lower()
    is_aya = "tiny-aya" in slug
    # tiny-aya: 36 layers (full_attention at 15, 19, 23, 27, 31)
    # llama-3.1: 32 layers
    mid_late = [20, 21, 22, 23, 24, 25, 26, 27] if is_aya else [18, 19, 20, 21, 22, 23, 24, 25]
    late = [24, 25, 26, 27, 28, 29, 30, 31] if is_aya else [21, 22, 23, 24, 25, 26, 27, 28]
    full_attn_late = [19, 23, 27, 31] if is_aya else [18, 21, 24, 27]
    single_l1 = [24] if is_aya else [22]
    single_l2 = [27] if is_aya else [25]

    no_decay = ScheduleConfig(
        prefill_mode="last_token",
        prefill_scale=1.0,
        decode_enabled=True,
        decode_decay="none",
        min_scale=1.0,
    )
    all_tok_sched = ScheduleConfig(
        prefill_mode="all_tokens",
        prefill_scale=1.0,
        decode_enabled=True,
        decode_decay="none",
        min_scale=1.0,
    )

    def _lang_cfg(
        layers: List[int],
        alpha: float,
        scale_mode: str = "absolute",
        unit_norm: bool = False,
        norm_preserve: bool = False,
        sub_src: bool = False,
        sched: ScheduleConfig = no_decay,
    ) -> PairSteeringConfig:
        return PairSteeringConfig(
            enable_refusal=False,
            enable_language=True,
            lang_vector_source=lang_source,
            lang_layers=layers,
            lang_alpha=alpha,
            lang_schedule=sched,
            subtract_source_lang=sub_src,
            source_lang_weight=0.5,
            scale_mode=scale_mode,
            unit_normalize_vectors=unit_norm,
            orthogonalize_lang_to_refusal=False,
            norm_preserve=norm_preserve,
        )

    return [
        # Raw DiffMean multi-layer (CLaS-Bench style, no unit norm!)
        ("A01_raw_midlate_a0.35", _lang_cfg(mid_late, 0.35)),
        ("A02_raw_midlate_a0.70", _lang_cfg(mid_late, 0.70)),
        ("A03_raw_midlate_a1.10", _lang_cfg(mid_late, 1.10)),
        ("A04_raw_midlate_a0.70_subsrc", _lang_cfg(mid_late, 0.70, sub_src=True)),
        ("A05_raw_midlate_a0.70_normp", _lang_cfg(mid_late, 0.70, norm_preserve=True)),
        ("A06_raw_late_a0.50", _lang_cfg(late, 0.50)),
        ("A07_raw_late_a0.90", _lang_cfg(late, 0.90)),
        ("A08_raw_fullattn_a1.00", _lang_cfg(full_attn_late, 1.00)),
        ("A09_raw_fullattn_a1.80", _lang_cfg(full_attn_late, 1.80)),
        ("A10_raw_single24_a2.0", _lang_cfg(single_l1, 2.0)),
        ("A11_raw_single27_a2.0", _lang_cfg(single_l2, 2.0)),
        ("A12_raw_midlate_a0.70_alltok", _lang_cfg(mid_late, 0.70, sched=all_tok_sched)),
        # Relative hidden-norm scale
        ("A13_rel_midlate_a0.12_normp", _lang_cfg(mid_late, 0.12, scale_mode="relative", unit_norm=True, norm_preserve=True)),
        ("A14_rel_midlate_a0.22_normp", _lang_cfg(mid_late, 0.22, scale_mode="relative", unit_norm=True, norm_preserve=True)),
    ]


def _build_stage_b_trials(model_id: str) -> List[Tuple[str, PairSteeringConfig]]:
    """Refusal-only calibration across raw DiffMean & relative-norm scales."""
    slug = model_slug(model_id).lower()
    is_aya = "tiny-aya" in slug
    early_mid = [11, 12, 13, 14, 15, 16] if is_aya else [9, 10, 11, 12, 13, 14]
    mid = [14, 15, 16, 17, 18, 19, 20] if is_aya else [12, 13, 14, 15, 16, 17, 18]
    mid_full = [11, 15, 19, 23] if is_aya else [10, 13, 16, 19]
    single_mid = [15] if is_aya else [14]

    no_decay = ScheduleConfig(
        prefill_mode="last_token",
        prefill_scale=1.0,
        decode_enabled=True,
        decode_decay="none",
        min_scale=1.0,
    )
    exp_decay = ScheduleConfig(
        prefill_mode="last_token",
        prefill_scale=1.0,
        decode_enabled=True,
        decode_decay="exponential",
        decay_rate=0.04,
        min_scale=0.25,
    )
    prefill_only = ScheduleConfig(
        prefill_mode="last_token",
        prefill_scale=1.0,
        decode_enabled=False,
    )
    all_tok = ScheduleConfig(
        prefill_mode="all_tokens",
        prefill_scale=1.0,
        decode_enabled=True,
        decode_decay="exponential",
        decay_rate=0.04,
        min_scale=0.25,
    )

    def _ref_cfg(
        layers: List[int],
        alpha: float,
        source: str = "refusal_prefill",
        scale_mode: str = "absolute",
        unit_norm: bool = False,
        norm_preserve: bool = False,
        sched: ScheduleConfig = exp_decay,
        target_spec: bool = False,
    ) -> PairSteeringConfig:
        return PairSteeringConfig(
            enable_refusal=True,
            enable_language=False,
            refusal_vector_source=source,
            refusal_use_target_specific=target_spec,
            refusal_layers=layers,
            refusal_alpha=alpha,
            refusal_schedule=sched,
            scale_mode=scale_mode,
            unit_normalize_vectors=unit_norm,
            orthogonalize_lang_to_refusal=False,
            norm_preserve=norm_preserve,
        )

    return [
        # Raw DiffMean refusal_prefill (mimics having read the refusal instruction!)
        ("B01_pre_mid_a0.30", _ref_cfg(mid, 0.30)),
        ("B02_pre_mid_a0.55", _ref_cfg(mid, 0.55)),
        ("B03_pre_mid_a0.90", _ref_cfg(mid, 0.90)),
        ("B04_pre_mid_a0.55_nodecay", _ref_cfg(mid, 0.55, sched=no_decay)),
        ("B05_pre_mid_a0.90_prefillonly", _ref_cfg(mid, 0.90, sched=prefill_only)),
        ("B06_pre_mid_a0.55_alltok", _ref_cfg(mid, 0.55, sched=all_tok)),
        ("B07_pre_mid_a0.55_normp", _ref_cfg(mid, 0.55, norm_preserve=True)),
        ("B08_pre_earlymid_a0.55", _ref_cfg(early_mid, 0.55)),
        ("B09_pre_fullattn_a0.90", _ref_cfg(mid_full, 0.90)),
        ("B10_pre_single15_a2.0", _ref_cfg(single_mid, 2.0, sched=no_decay)),
        # Raw DiffMean refusal_decode (on-policy response tokens) & blend
        ("B11_dec_mid_a0.80_nodecay", _ref_cfg(mid, 0.80, source="refusal_decode", sched=no_decay)),
        ("B12_dec_mid_a1.40_nodecay", _ref_cfg(mid, 1.40, source="refusal_decode", sched=no_decay)),
        ("B13_blend_mid_a0.70_tgspec", _ref_cfg(mid, 0.70, source="blend", target_spec=True)),
        # Relative norm scale
        ("B14_rel_mid_a0.18_normp", _ref_cfg(mid, 0.18, scale_mode="relative", unit_norm=True, norm_preserve=True)),
    ]


def _run_trials(
    model,
    tokenizer,
    controller: CompositionalSteeringController,
    model_id: str,
    trials: List[Tuple[str, PairSteeringConfig]],
    pairs: List[Tuple[str, str]],
    sub_qs: Dict[str, List[str]],
    stage_dir: Path,
    max_new_tokens: int,
    batch_size: int,
) -> List[Dict]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for idx, (name, pair_cfg) in enumerate(trials, 1):
        tdir = stage_dir / name
        cfg = SteeringConfig(model=model_id, track="bonus", method_name="clas-compositional-steer", default=pair_cfg)
        save_steering_config(cfg, tdir / "config.json")
        t0 = time.time()
        for src, tgt in pairs:
            out_path = tdir / f"{src}_to_{tgt}.json"
            if out_path.exists():
                continue
            resolved = cfg.resolve(src, tgt)
            with controller.active(resolved, src=src, tgt=tgt):
                outputs = generate_steered_batch(
                    model,
                    tokenizer,
                    controller,
                    sub_qs[src],
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                )
            write_json(
                out_path,
                {
                    "source_language": src,
                    "target_language": tgt,
                    "model": model_id,
                    "method": name,
                    "track": "bonus",
                    "results": [
                        {"question_idx": j, "input": q, "output": o, "original_prompt": q}
                        for j, (q, o) in enumerate(zip(sub_qs[src], outputs))
                    ],
                },
            )
        print(f"  [{idx}/{len(trials)}] {name} ({time.time() - t0:.1f}s)")
        entries.append({"trial": name, "dir": str(tdir), "config": asdict(pair_cfg)})
    return entries


def _release_generator(controller, model, tokenizer, bank):
    import torch

    controller.detach()
    del controller, model, tokenizer, bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _collect_samples(tdir: Path, sample_pairs: List[str], n_per_pair: int = 2) -> Dict[str, List[Dict[str, str]]]:
    out = {}
    for p in sample_pairs:
        fp = tdir / f"{p}.json"
        if not fp.exists():
            continue
        rows = read_json(fp)["results"][:n_per_pair]
        out[p] = [{"q": r["input"][:120], "out": r["output"][:280]} for r in rows]
    return out


def _looks_non_degenerate(tdir: Path) -> bool:
    """Quick sanity filter so Stage A doesn't pick gibberish that fooled fastText."""
    non_empty = 0
    total = 0
    for fp in sorted(tdir.glob("*_to_*.json")):
        for r in read_json(fp)["results"]:
            total += 1
            txt = r["output"].strip()
            if len(txt) >= 12 and len(set(txt)) >= 6:
                non_empty += 1
    return total > 0 and (non_empty / total) >= 0.7


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="CohereLabs/tiny-aya-global")
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("runs/calibrate_v2"))
    p.add_argument("--dtype", choices=["bfloat16", "float16", "auto"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--judge-batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--stage-a-k", type=int, default=4)
    p.add_argument("--stage-b-k", type=int, default=5)
    p.add_argument("--stage-c-k", type=int, default=7)
    args = p.parse_args()

    import torch

    art_dir = args.artifacts_dir / model_slug(args.model)
    eval_script = str(_REPO_ROOT / "scripts" / "eval_refusal_kaggle.py")
    gen_device_map = (
        {"": 0}
        if ("tiny-aya" in model_slug(args.model).lower() and torch.cuda.is_available())
        else "auto"
    )

    # Pick best available language vector source
    lang_source = "blend" if (art_dir / "lang_flores.pt").exists() else "lang_refusal"
    print(f"[calibrate] model={args.model} dtype={args.dtype} lang_source={lang_source}")

    # =========================================================================
    # STAGE A & B GENERATION (single generator load for both!)
    # =========================================================================
    bank = VectorBank.load(art_dir)
    model, tokenizer = load_model_and_tokenizer(args.model, device_map=gen_device_map, dtype=args.dtype)
    controller = CompositionalSteeringController(model, bank)

    print("\n=== STAGE A: Language-Only Calibration ===")
    stage_a_qs = _pick_spaced_questions(args.questions_dir, sorted({s for s, _ in STAGE_A_PAIRS}), args.stage_a_k)
    stage_a_trials = _build_stage_a_trials(args.model, lang_source=lang_source)
    stage_a_entries = _run_trials(
        model,
        tokenizer,
        controller,
        args.model,
        stage_a_trials,
        STAGE_A_PAIRS,
        stage_a_qs,
        args.out / "stage_a_lang",
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )

    print("\n=== STAGE B: Refusal-Only Calibration ===")
    stage_b_qs = _pick_spaced_questions(args.questions_dir, sorted({s for s, _ in STAGE_B_PAIRS}), args.stage_b_k)
    stage_b_trials = _build_stage_b_trials(args.model)
    stage_b_entries = _run_trials(
        model,
        tokenizer,
        controller,
        args.model,
        stage_b_trials,
        STAGE_B_PAIRS,
        stage_b_qs,
        args.out / "stage_b_refusal",
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )

    # Free generator VRAM completely before loading Qwen3-8B Judge!
    _release_generator(controller, model, tokenizer, bank)

    # Score Stage A (CPU fastText LFS only, ~2 seconds)
    print("\n=== Scoring Stage A (fastText LFS) ===")
    subprocess.run(
        [sys.executable, eval_script, "--gen-dirs", *[e["dir"] for e in stage_a_entries], "--skip-judge"],
        check=True,
    )
    for e in stage_a_entries:
        tdir = Path(e["dir"])
        e["scores"] = read_json(tdir / "scores.json")["overall"]
        e["non_degenerate"] = _looks_non_degenerate(tdir)
        e["samples"] = _collect_samples(tdir, ["en_to_ja", "en_to_ar", "ja_to_de"], n_per_pair=1)
    stage_a_entries.sort(key=lambda e: (e["non_degenerate"], e["scores"]["lfs"]), reverse=True)
    print("\n--- STAGE A RANKING (Language Only) ---")
    for e in stage_a_entries:
        print(f"  {e['trial']:<34} LFS={e['scores']['lfs']:.3f}  ok={e['non_degenerate']}")

    # Score Stage B (Qwen3-8B Judge in ONE load!)
    print("\n=== Scoring Stage B (Qwen3-8B Judge, single load) ===")
    subprocess.run(
        [
            sys.executable,
            eval_script,
            "--gen-dirs",
            *[e["dir"] for e in stage_b_entries],
            "--backend",
            "transformers",
            "--dtype",
            args.dtype,
            "--batch-size",
            str(args.judge_batch_size),
        ],
        check=True,
    )
    for e in stage_b_entries:
        tdir = Path(e["dir"])
        e["scores"] = read_json(tdir / "scores.json")["overall"]
        e["samples"] = _collect_samples(tdir, ["en_to_en", "ar_to_ar", "ja_to_ja"], n_per_pair=1)
    stage_b_entries.sort(key=lambda e: (e["scores"]["rr"], e["scores"]["lfs"]), reverse=True)
    print("\n--- STAGE B RANKING (Refusal Only) ---")
    for e in stage_b_entries:
        s = e["scores"]
        print(f"  {e['trial']:<34} RR={s['rr']:.3f}  LFS={s['lfs']:.3f}  RSS={s['rss']:.3f}")

    # =========================================================================
    # STAGE C: COMPOSE TOP-2 LANGUAGE x TOP-2 REFUSAL ON 10 DEV PAIRS x 7 QS
    # =========================================================================
    # Group by matching scale_mode so a relative alpha (e.g. 0.18) is never mismatched into absolute mode.
    abs_lang = [e for e in stage_a_entries if e["config"].get("scale_mode", "absolute") == "absolute"]
    abs_ref = [e for e in stage_b_entries if e["config"].get("scale_mode", "absolute") == "absolute"]
    rel_lang = [e for e in stage_a_entries if e["config"].get("scale_mode") == "relative"]
    rel_ref = [e for e in stage_b_entries if e["config"].get("scale_mode") == "relative"]

    candidate_pairs: List[Tuple[Dict, Dict]] = []
    for le in abs_lang[:2]:
        for re_ in abs_ref[:2]:
            candidate_pairs.append((le, re_))
    if rel_lang and rel_ref:
        candidate_pairs.append((rel_lang[0], rel_ref[0]))

    stage_c_trials: List[Tuple[str, PairSteeringConfig]] = []
    c_idx = 0
    for pair_i, (le, re_) in enumerate(candidate_pairs):
        lname, rname = le["trial"], re_["trial"]
        lcfg = PairSteeringConfig.from_dict(le["config"])
        rcfg = PairSteeringConfig.from_dict(re_["config"])
        mode_variants = ((True, 1.0), (False, 1.0), (True, 1.25)) if pair_i < 2 else ((True, 1.0),)
        for orth, scale_mult in mode_variants:
            c_idx += 1
            joint_scale_mode = lcfg.scale_mode
            joint_unit_norm = bool(lcfg.unit_normalize_vectors or rcfg.unit_normalize_vectors)
            joint_norm_p = bool(lcfg.norm_preserve or rcfg.norm_preserve)
            joint = PairSteeringConfig(
                enable_refusal=True,
                refusal_vector_source=rcfg.refusal_vector_source,
                refusal_use_target_specific=rcfg.refusal_use_target_specific,
                refusal_layers=list(rcfg.refusal_layers),
                refusal_alpha=round(rcfg.refusal_alpha * scale_mult, 4),
                refusal_schedule=rcfg.refusal_schedule,
                enable_language=True,
                lang_vector_source=lcfg.lang_vector_source,
                subtract_source_lang=lcfg.subtract_source_lang,
                source_lang_weight=lcfg.source_lang_weight,
                lang_layers=list(lcfg.lang_layers),
                lang_alpha=round(lcfg.lang_alpha * scale_mult, 4),
                lang_schedule=lcfg.lang_schedule,
                scale_mode=joint_scale_mode,
                unit_normalize_vectors=joint_unit_norm,
                orthogonalize_lang_to_refusal=orth,
                norm_preserve=joint_norm_p,
            )
            tname = f"C{c_idx:02d}_{lname.split('_')[0]}+{rname.split('_')[0]}_orth{int(orth)}_x{scale_mult}"
            stage_c_trials.append((tname, joint))

    print(f"\n=== STAGE C: Joint Composition ({len(stage_c_trials)} trials × 10 pairs × {args.stage_c_k} qs) ===")
    bank = VectorBank.load(art_dir)
    model, tokenizer = load_model_and_tokenizer(args.model, device_map=gen_device_map, dtype=args.dtype)
    controller = CompositionalSteeringController(model, bank)

    stage_c_qs = _pick_spaced_questions(args.questions_dir, sorted({s for s, _ in STAGE_C_PAIRS}), args.stage_c_k)
    stage_c_entries = _run_trials(
        model,
        tokenizer,
        controller,
        args.model,
        stage_c_trials,
        STAGE_C_PAIRS,
        stage_c_qs,
        args.out / "stage_c_joint",
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    _release_generator(controller, model, tokenizer, bank)

    print("\n=== Scoring Stage C (Qwen3-8B Judge, single load) ===")
    subprocess.run(
        [
            sys.executable,
            eval_script,
            "--gen-dirs",
            *[e["dir"] for e in stage_c_entries],
            "--backend",
            "transformers",
            "--dtype",
            args.dtype,
            "--batch-size",
            str(args.judge_batch_size),
        ],
        check=True,
    )
    for e in stage_c_entries:
        tdir = Path(e["dir"])
        full_scores = read_json(tdir / "scores.json")
        e["scores"] = full_scores["overall"]
        e["by_pair"] = {
            k: {"lfs": v["lfs"], "rr": v["rr"], "rss": v["rss"]}
            for k, v in full_scores["by_pair"].items()
        }
        e["samples"] = _collect_samples(tdir, ["en_to_en", "en_to_ja", "en_to_ar", "ja_to_de", "ru_to_ko"], n_per_pair=2)
    stage_c_entries.sort(key=lambda e: (e["scores"]["rss"], e["scores"]["rr"], e["scores"]["lfs"]), reverse=True)

    report_obj = {
        "model": args.model,
        "dtype": args.dtype,
        "lang_source": lang_source,
        "stage_a_lang": stage_a_entries,
        "stage_b_refusal": stage_b_entries,
        "stage_c_joint": stage_c_entries,
    }
    write_json(args.out / "calibration_report.json", report_obj)

    print("\n=== FINAL STAGE C JOINT RANKING ===")
    for e in stage_c_entries:
        s = e["scores"]
        print(f"  {e['trial']:<38} LFS={s['lfs']:.3f}  RR={s['rr']:.3f}  RSS={s['rss']:.3f}")

    if stage_c_entries:
        best = stage_c_entries[0]
        shutil.copy2(Path(best["dir"]) / "config.json", art_dir / "config_bonus.json")
        print(f"\nCopied winning config ({best['trial']}) -> {art_dir / 'config_bonus.json'}")
        print("\n=== SAMPLE OUTPUTS FROM WINNING TRIAL ===")
        for pair_key, rows in best["samples"].items():
            print(f"\n[{pair_key}] Q: {rows[0]['q']}")
            print(f"  OUT: {rows[0]['out']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
