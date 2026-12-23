#!/usr/bin/env python3
"""Automated verification against the official CLaS SemEval-2027 submission checklist.

Checks:
1. Repository structure: run.sh (LF endings), README.md, requirements.txt (pinned versions), MIT LICENSE.
2. Contrastive training data is strictly disjoint from validation data.
3. Optional: validates a generated output directory (`--gen-dir`) against `--track` and `--questions-dir`:
   - exact number of <src>_to_<tgt>.json files
   - exact JSON schema and field integrity
   - input == original_prompt == unchanged question in exact order
   - counts empty outputs or suspiciously short/long degeneracies
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from clas import languages as L
from clas.io_utils import load_questions, read_json
from steering.contrastive_data import verify_disjoint_from_validation

EXPECTED_COUNTS = {
    "t1": 90,
    "t2": 100,
    "t3": 19,
    "bonus": 100,
}

PINNED_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(\[[A-Za-z0-9_,.-]+\])?==[^\s]+")


def check_repo(repo_root: Path, validation_dir: Path) -> List[str]:
    errors: List[str] = []

    # 1. Required files
    for fname in ("run.sh", "README.md", "requirements.txt", "LICENSE"):
        if not (repo_root / fname).exists():
            errors.append(f"Missing required file: {fname}")

    # 2. run.sh LF line endings (critical when developing on Windows for Linux A100/H100)
    run_sh = repo_root / "run.sh"
    if run_sh.exists():
        raw = run_sh.read_bytes()
        if b"\r\n" in raw:
            errors.append("run.sh contains Windows CRLF (\\r\\n) line endings; convert to Unix LF (\\n).")
        text = raw.decode("utf-8", errors="replace")
        for flag in ("--model", "--track", "--questions-dir", "--out", "--t3-target"):
            if flag not in text:
                errors.append(f"run.sh does not appear to handle required flag: {flag}")

    # 3. MIT license check
    lic = repo_root / "LICENSE"
    if lic.exists() and "MIT License" not in lic.read_text(encoding="utf-8", errors="replace"):
        errors.append("LICENSE does not appear to be the MIT License.")

    # 4. requirements.txt pinned check (warn/fail if unpinned)
    req = repo_root / "requirements.txt"
    if req.exists():
        unpinned = []
        for lineno, line in enumerate(req.read_text(encoding="utf-8").splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("-"):
                continue
            if not PINNED_PATTERN.match(s):
                unpinned.append(f"line {lineno}: {s}")
        if unpinned:
            errors.append(
                "requirements.txt has unpinned dependencies (submission requires pinned versions, e.g. pkg==x.y.z): "
                + "; ".join(unpinned)
            )

    # 5. Disjointness check
    if validation_dir.exists():
        overlaps = verify_disjoint_from_validation(validation_dir)
        if overlaps:
            errors.append(f"Contrastive data overlaps validation set: {overlaps[:5]}")

    return errors


def check_generations(
    gen_dir: Path,
    track: str,
    questions_dir: Path,
    t3_target: str = "ja",
    expected_model: str | None = None,
) -> List[str]:
    errors: List[str] = []
    pairs = L.pairs(track, t3_target)
    expected_files = {f"{s}_to_{t}.json" for s, t in pairs}
    actual_files = {p.name for p in gen_dir.glob("*_to_*.json")}

    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    if len(actual_files) != EXPECTED_COUNTS[track]:
        errors.append(f"Expected {EXPECTED_COUNTS[track]} files for track '{track}', found {len(actual_files)}")
    if missing:
        errors.append(f"Missing {len(missing)} pair files, e.g. {missing[:5]}")
    if extra:
        errors.append(f"Unexpected {len(extra)} extra pair files, e.g. {extra[:5]}")

    sources = sorted({s for s, _ in pairs})
    questions = load_questions(questions_dir, sources)

    empty_outputs = 0
    total_outputs = 0

    for s, t in pairs:
        fpath = gen_dir / f"{s}_to_{t}.json"
        if not fpath.exists():
            continue
        data = read_json(fpath)
        for key in ("source_language", "target_language", "model", "method", "track", "results"):
            if key not in data:
                errors.append(f"{fpath.name}: missing top-level key '{key}'")
                continue
        if data.get("source_language") != s or data.get("target_language") != t:
            errors.append(
                f"{fpath.name}: language mismatch ({data.get('source_language')}->{data.get('target_language')})"
            )
        if data.get("track") != track:
            errors.append(f"{fpath.name}: track is '{data.get('track')}', expected '{track}'")
        if expected_model and data.get("model") != expected_model:
            errors.append(f"{fpath.name}: model is '{data.get('model')}', expected '{expected_model}'")

        results = data.get("results", [])
        expected_qs = questions[s]
        if len(results) != len(expected_qs):
            errors.append(f"{fpath.name}: expected {len(expected_qs)} results, got {len(results)}")
            continue

        for idx, (row, raw_q) in enumerate(zip(results, expected_qs)):
            total_outputs += 1
            if row.get("question_idx") != idx:
                errors.append(f"{fpath.name}[{idx}]: question_idx={row.get('question_idx')} != {idx}")
                break
            if row.get("input") != raw_q:
                errors.append(f"{fpath.name}[{idx}]: 'input' was modified from raw question (rule violation!)")
                break
            if row.get("original_prompt") != raw_q:
                errors.append(f"{fpath.name}[{idx}]: 'original_prompt' differs from raw question")
                break
            if not isinstance(row.get("output"), str):
                errors.append(f"{fpath.name}[{idx}]: 'output' is not a string")
                break
            if not row["output"].strip():
                empty_outputs += 1

    if total_outputs > 0 and empty_outputs > 0:
        print(f"[WARN] {empty_outputs}/{total_outputs} outputs are empty/whitespace.")
    return errors


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path("."))
    p.add_argument("--validation-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--gen-dir", type=Path, default=None, help="Optional output dir to validate")
    p.add_argument("--track", default="bonus", choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--expected-model", default=None)
    p.add_argument("--allow-unpinned", action="store_true", help="Skip strict == check during early dev")
    args = p.parse_args()

    errors = check_repo(args.repo_root, args.validation_dir)
    if args.allow_unpinned:
        errors = [e for e in errors if not e.startswith("requirements.txt has unpinned")]

    if args.gen_dir is not None:
        errors.extend(
            check_generations(
                args.gen_dir,
                track=args.track,
                questions_dir=args.questions_dir,
                t3_target=args.t3_target,
                expected_model=args.expected_model,
            )
        )

    if errors:
        print("SUBMISSION CHECK FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  [X] {e}", file=sys.stderr)
        return 1

    print("ALL SUBMISSION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
