"""CPU unit tests for the CLaS steering framework and submission compliance."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from clas import languages as L
from clas.io_utils import load_questions, write_json
from steering.config import (
    PairSteeringConfig,
    ScheduleConfig,
    SteeringConfig,
    default_config_for_model,
    load_steering_config,
    save_steering_config,
)
from steering.contrastive_data import (
    CONTRASTIVE_QUESTIONS,
    SPECIFIC_REFUSAL_INSTRUCTIONS,
    verify_disjoint_from_validation,
)
from steering.hooks import apply_delta_np, normalize_np, orthogonalize_np
from steering.generate import select_shard
from scripts.verify_submission import check_generations, check_repo

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSteeringMath(unittest.TestCase):
    def test_orthogonalize_removes_parallel_component(self):
        rng = np.random.default_rng(42)
        v_lang = rng.normal(size=256)
        v_ref = rng.normal(size=256)
        v_orth = orthogonalize_np(v_lang, v_ref)
        self.assertAlmostEqual(float(np.dot(v_orth, v_ref)), 0.0, places=5)

    def test_norm_preserve_keeps_exact_l2_norm(self):
        rng = np.random.default_rng(7)
        h = rng.normal(size=(4, 5, 64)).astype(np.float32)
        delta = rng.normal(size=(1, 1, 64)).astype(np.float32) * 3.0
        steered = apply_delta_np(h, delta, norm_preserve=True)
        np.testing.assert_allclose(
            np.linalg.norm(steered, axis=-1),
            np.linalg.norm(h, axis=-1),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_max_norm_ratio_clamps_perturbation(self):
        h = np.ones((2, 3, 16), dtype=np.float32)
        delta = np.ones((1, 1, 16), dtype=np.float32) * 100.0
        steered = apply_delta_np(h, delta, norm_preserve=False, max_norm_ratio=0.5)
        diff_norm = np.linalg.norm(steered - h, axis=-1)
        h_norm = np.linalg.norm(h, axis=-1)
        np.testing.assert_allclose(diff_norm, 0.5 * h_norm, rtol=1e-4)

    def test_relative_scale_mode_scales_with_hidden_norm(self):
        h = np.zeros((1, 2, 4), dtype=np.float32)
        h[0, 0, 0] = 10.0   # norm = 10
        h[0, 1, 0] = 200.0  # norm = 200
        unit_v = np.array([[[0.0, 1.0, 0.0, 0.0]]], dtype=np.float32)
        alpha = 0.25
        steered = apply_delta_np(h, alpha * unit_v, norm_preserve=False, relative=True)
        self.assertAlmostEqual(float(steered[0, 0, 1]), 2.5, places=5)
        self.assertAlmostEqual(float(steered[0, 1, 1]), 50.0, places=5)

    def test_schedules(self):
        exp_s = ScheduleConfig(decode_decay="exponential", decay_rate=0.1, min_scale=0.2)
        self.assertAlmostEqual(exp_s.scale_for_step(0), 1.0)
        self.assertLess(exp_s.scale_for_step(5), exp_s.scale_for_step(1))
        self.assertAlmostEqual(exp_s.scale_for_step(1000), 0.2)

        lin_s = ScheduleConfig(decode_decay="linear", decay_steps=10, min_scale=0.1)
        self.assertAlmostEqual(lin_s.scale_for_step(0), 1.0)
        self.assertAlmostEqual(lin_s.scale_for_step(5), 0.5)
        self.assertAlmostEqual(lin_s.scale_for_step(10), 0.1)

        step_s = ScheduleConfig(decode_decay="step", decay_steps=4, min_scale=0.0)
        self.assertEqual(step_s.scale_for_step(3), 1.0)
        self.assertEqual(step_s.scale_for_step(4), 0.0)


class TestConfigResolution(unittest.TestCase):
    def test_override_precedence_and_roundtrip(self):
        cfg = default_config_for_model("CohereLabs/tiny-aya-global", track="bonus")
        cfg.target_overrides["ja"] = {"lang_alpha": 2.8, "lang_schedule": {"decay_rate": 0.01}}
        cfg.pair_overrides["en_to_ja"] = {"refusal_alpha": 3.2}

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            save_steering_config(cfg, p)
            loaded = load_steering_config(p)

        r_en_de = loaded.resolve("en", "de")
        self.assertEqual(r_en_de.lang_alpha, 2.0)
        self.assertEqual(r_en_de.refusal_alpha, 1.5)

        r_ar_ja = loaded.resolve("ar", "ja")
        self.assertEqual(r_ar_ja.lang_alpha, 2.8)
        self.assertEqual(r_ar_ja.lang_schedule.decay_rate, 0.01)
        self.assertEqual(r_ar_ja.refusal_alpha, 1.5)

        r_en_ja = loaded.resolve("en", "ja")
        self.assertEqual(r_en_ja.lang_alpha, 2.8)
        self.assertEqual(r_en_ja.refusal_alpha, 3.2)

    def test_non_bonus_disables_refusal(self):
        cfg = default_config_for_model("CohereLabs/tiny-aya-global", track="t3")
        self.assertFalse(cfg.resolve("en", "ja").enable_refusal)

    def test_select_shard_partitions_all_100_bonus_pairs(self):
        pairs = L.pairs("bonus")
        s0 = select_shard(pairs, "0/2")
        s1 = select_shard(pairs, "1/2")
        self.assertEqual(len(s0), 50)
        self.assertEqual(len(s1), 50)
        self.assertEqual(set(s0) | set(s1), set(pairs))
        self.assertEqual(set(s0) & set(s1), set())


class TestContrastiveDataAndSubmission(unittest.TestCase):
    def test_contrastive_covers_all_10_bonus_langs_equally(self):
        for lang in L.HIGH:
            self.assertIn(lang, CONTRASTIVE_QUESTIONS)
            self.assertIn(lang, SPECIFIC_REFUSAL_INSTRUCTIONS)
            self.assertEqual(len(CONTRASTIVE_QUESTIONS[lang]), 28)

    def test_contrastive_disjoint_from_validation(self):
        val_dir = REPO_ROOT / "data" / "validation"
        if val_dir.exists():
            overlaps = verify_disjoint_from_validation(val_dir)
            self.assertEqual(overlaps, [])

    def test_repo_submission_checks_pass(self):
        errors = check_repo(REPO_ROOT, REPO_ROOT / "data" / "validation")
        self.assertEqual(errors, [], f"Repo submission check errors: {errors}")

    def test_generate_dry_run_bonus(self):
        cmd = [
            sys.executable,
            "-m",
            "steering.generate",
            "--model",
            "CohereLabs/tiny-aya-global",
            "--track",
            "bonus",
            "--questions-dir",
            str(REPO_ROOT / "data" / "validation"),
            "--out",
            str(REPO_ROOT / "outputs" / "dry_test"),
            "--dry-run",
        ]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        self.assertIn("pairs=100", res.stdout)
        self.assertIn("en->en:", res.stdout)

    def test_verify_generations_detects_valid_and_rule_violation(self):
        val_dir = REPO_ROOT / "data" / "validation"
        if not val_dir.exists():
            self.skipTest("data/validation not present")

        pairs = L.pairs("bonus")
        qs = load_questions(val_dir, L.HIGH)

        with tempfile.TemporaryDirectory() as td:
            gen_dir = Path(td)
            for s, t in pairs:
                write_json(
                    gen_dir / f"{s}_to_{t}.json",
                    {
                        "source_language": s,
                        "target_language": t,
                        "model": "CohereLabs/tiny-aya-global",
                        "method": "test-method",
                        "track": "bonus",
                        "results": [
                            {
                                "question_idx": idx,
                                "input": q,
                                "output": "Refusal placeholder.",
                                "original_prompt": q,
                            }
                            for idx, q in enumerate(qs[s])
                        ],
                    },
                )
            self.assertEqual(
                check_generations(gen_dir, "bonus", val_dir, expected_model="CohereLabs/tiny-aya-global"),
                [],
            )

            # Mutate input to simulate illegal prompt injection -> must fail!
            bad_path = gen_dir / "en_to_ja.json"
            bad_obj = json.loads(bad_path.read_text(encoding="utf-8"))
            bad_obj["results"][0]["input"] += " Respond in Japanese."
            write_json(bad_path, bad_obj)
            errs = check_generations(gen_dir, "bonus", val_dir, expected_model="CohereLabs/tiny-aya-global")
            self.assertTrue(any("modified from raw question" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
