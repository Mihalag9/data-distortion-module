from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from data_distortion import (
    auto_error_model_from_profile,
    error_model_from_dict,
    evaluate_distortion,
    inject_errors,
    load_error_model,
    profile_table,
    read_csv,
    save_error_model,
)
from data_distortion.cli import main

ROOT = Path(__file__).resolve().parents[1]


def sample() -> pd.DataFrame:
    x = np.arange(60, dtype=float) / 3.0 + 1.13
    return pd.DataFrame({
        "id": np.arange(1, 61),
        "x": x,
        "y": 2 * x + np.sin(x),
        "group": ["A", "B", "C"] * 20,
        "text": ["ABCD", "CDEF", "EFGH"] * 20,
    })


class InjectorTests(unittest.TestCase):
    def assert_mask_matches(self, before, after, mask, report):
        self.assertEqual(list(mask.columns), list(after.columns))
        self.assertTrue(mask.index.equals(after.index))
        self.assertEqual(int(mask.to_numpy().sum()), report.corrupted_cells_count)
        self.assertAlmostEqual(report.actual_error_rate,
                               report.corrupted_cells_count / after.size if after.size else 0)
        expected = ~((before == after) | (before.isna() & after.isna()))
        assert_frame_equal(mask, expected.astype(bool))

    def test_all_marginal_types_and_input_immutability(self):
        for kind, col in [
            ("typo", "text"), ("numeric_typo", "x"), ("outlier", "x"),
            ("missing", "x"), ("category_swap", "group"), ("noise_additive", "x"),
            ("noise_multiplicative", "x"), ("precision_loss", "x"),
        ]:
            with self.subTest(kind=kind):
                df = sample()
                original = df.copy(deep=True)
                model = error_model_from_dict({"marginal": {col: {"error_type": kind, "error_rate": 1.0}}})
                result, mask, report = inject_errors(df, model, 42)
                assert_frame_equal(df, original)
                self.assert_mask_matches(df, result, mask, report)
                self.assertGreater(report.corrupted_cells_count, 0)
                self.assertEqual(report.planned_cells_count, len(df))
                self.assertEqual(report.marginal_corrupted_cells_count,
                                 report.corrupted_cells_count)
                self.assertEqual(report.planned_cells_count,
                                 report.marginal_corrupted_cells_count + report.no_op_cells_count)

    def test_enar_depends_on_original_values(self):
        df = sample()
        model = error_model_from_dict({"marginal": {
            "x": {"error_type": "missing", "error_rate": 1},
            "y": {"error_type": "missing", "error_rate": 1, "mechanism": "enar",
                  "condition": "x > 10"},
        }})
        out, mask, report = inject_errors(df, model)
        self.assertTrue(out["x"].isna().all())
        self.assertTrue((mask["y"] == (df["x"] > 10)).all())
        self.assert_mask_matches(df, out, mask, report)

    def test_no_op_values_do_not_appear_in_mask(self):
        df = pd.DataFrame({"text": ["AA", "BB", "CC"]})
        model = error_model_from_dict({"text": {"error_type": "typo", "error_rate": 1}})
        result, mask, report = inject_errors(df, model)
        assert_frame_equal(df, result)
        self.assertEqual(report.no_op_cells_count, 3)
        self.assertEqual(report.corrupted_cells_count, 0)
        self.assertFalse(mask.to_numpy().any())

    def test_selectors_and_override_and_rule_lists(self):
        df = sample()
        model = error_model_from_dict({"marginal": {
            "*": {"error_type": "missing", "error_rate": 0.1},
            "*numeric": {"error_type": "noise_additive", "error_rate": 0.7},
            "x": {"error_type": "outlier", "rate": 0.4},
        }}, df)
        self.assertEqual(set(model.column_configs), set(df.columns))
        self.assertEqual(model.column_configs["x"].error_type, "outlier")
        self.assertEqual(model.column_configs["y"].matched_by, "*numeric")
        explicit = error_model_from_dict({"marginal": [
            {"columns": ["x", "y"], "error_type": "missing", "rate": 0.2},
            {"column": "x", "error_type": "outlier", "rate": 0.3},
        ]}, df)
        self.assertEqual(explicit.column_configs["x"].error_rate, 0.3)
        self.assertEqual(explicit.column_configs["y"].error_rate, 0.2)

    def test_pairwise_actions_and_methods(self):
        df = sample()
        for action in ["break_correlation", "false_link", "invert_correlation", "shift_dependency"]:
            for method in ["rearrangement", "mixture"] if action != "invert_correlation" else ["rearrangement"]:
                with self.subTest(action=action, method=method):
                    cfg = {"col1": "x", "col2": "y", "action": action, "method": method}
                    if action == "shift_dependency":
                        cfg["target_slope"] = 0.6
                    if action == "false_link":
                        cfg["target_correlation"] = -0.5
                    model = error_model_from_dict({"pairwise": [cfg]}, df)
                    out, mask, report = inject_errors(df, model, 42)
                    self.assertEqual(len(report.applied_pairwise_actions), 1)
                    self.assertGreater(report.corrupted_cells_count, 0)
                    self.assert_mask_matches(df, out, mask, report)
                    self.assertTrue(evaluate_distortion(df, out, report).schema_matches_target)
                    if method == "rearrangement" and action != "invert_correlation":
                        np.testing.assert_array_equal(np.sort(out["y"]), np.sort(df["y"]))

    def test_structural_actions_and_alignment(self):
        df = sample()
        model = error_model_from_dict({"structural": [
            {"action": "duplicate_rows", "rate": 0.2},
            {"action": "rename_column", "columns": ["x"], "new_name": "value"},
            {"action": "drop_column", "columns": ["text"]},
            {"action": "distribution_drift", "columns": ["value"], "delta": 3},
            {"action": "change_type", "columns": ["id", "y"], "new_type": "string"},
            {"action": "violate_constraints", "columns": ["group"], "constraint": "not_null", "rate": 0.1},
        ]}, df)
        out, mask, report = inject_errors(df, model, 42)
        self.assertEqual(len(out), 72)
        self.assertEqual(list(out.columns), ["id", "value", "y", "group"])
        self.assertTrue(mask["value"].all())
        self.assertTrue(mask["id"].all())
        self.assertTrue(mask["y"].all())
        self.assertTrue(evaluate_distortion(df, out, report).schema_matches_target)
        self.assertEqual(int(mask.to_numpy().sum()), report.corrupted_cells_count)
        self.assertEqual({a["action"] for a in report.structural_changes["applied"]},
                         {"duplicate_rows", "rename_column", "drop_column", "distribution_drift",
                          "change_type", "violate_constraints"})

    def test_pure_rename_drop_and_duplicate_are_reported_separately(self):
        df = sample()
        model = error_model_from_dict({"structural": [
            {"action": "duplicate_rows", "rate": 0.2},
            {"action": "rename_column", "columns": ["x"], "new_name": "x_new"},
            {"action": "drop_column", "columns": ["text"]},
        ]}, df)
        out, mask, report = inject_errors(df, model)
        self.assertEqual(out.shape, (72, 4))
        self.assertFalse(mask.to_numpy().any())
        self.assertEqual(report.corrupted_cells_count, 0)
        self.assertEqual(len(report.structural_changes["applied"]), 3)

    def test_constraint_range_and_unique(self):
        df = sample()
        model = error_model_from_dict({"structural": [
            {"action": "violate_constraints", "columns": ["id"], "constraint": "unique", "rate": 0.2},
            {"action": "violate_constraints", "columns": ["x"], "constraint": "range", "rate": 0.2,
             "min_value": float(df["x"].min()), "max_value": float(df["x"].max())},
        ]}, df)
        out, mask, report = inject_errors(df, model)
        self.assertLess(out["id"].nunique(), df["id"].nunique())
        self.assertTrue(((out["x"] < df["x"].min()) | (out["x"] > df["x"].max())).any())
        self.assert_mask_matches(df, out, mask, report)

    def test_seed_reproducibility(self):
        df = sample()
        model = error_model_from_dict({"marginal": {"x": {"error_type": "noise_additive", "error_rate": 0.4}},
                                       "structural": [{"action": "duplicate_rows", "rate": 0.2}]})
        first = inject_errors(df, model, 123)
        second = inject_errors(df, model, 123)
        assert_frame_equal(first[0], second[0])
        assert_frame_equal(first[1], second[1])
        self.assertEqual(first[2].to_dict(), second[2].to_dict())

    def test_auto_model_and_roundtrip(self):
        df = sample()
        model = auto_error_model_from_profile(profile_table(df), 0.25, exclude_columns=["id"])
        self.assertNotIn("id", model.column_configs)
        self.assertFalse(any("id" in c.columns for c in model.structural_configs))
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "model.json"
            save_error_model(model, config)
            loaded = load_error_model(config, df)
            self.assertEqual(model.to_dict(), loaded.to_dict())
        result, mask, _ = inject_errors(df, model)
        self.assertFalse(mask["id"].any())
        self.assertTrue(result["id"].equals(df["id"]))

    def test_config_and_index_validation(self):
        with self.assertRaises(ValueError):
            error_model_from_dict({"x": {"error_type": "missing", "error_rate": 2}})
        with self.assertRaises(ValueError):
            error_model_from_dict({"x": {"error_type": "missing", "error_rate": 0.2, "mechanism": "enar"}})
        with self.assertRaises(ValueError):
            error_model_from_dict({"marginal": {"*unknown": {"error_type": "missing", "rate": 0.2}}}, sample())
        df = sample().rename(index={1: 0})
        with self.assertRaises(ValueError):
            inject_errors(df, error_model_from_dict({}))

    def test_original_csv_parsing_preserves_codes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "raw.csv"
            p.write_text("code,x,date\n001,1.3,2025-02-01\n002,2.1,2025-02-02\n", encoding="utf-8")
            df = read_csv(p)
        self.assertEqual(df["code"].tolist(), ["001", "002"])
        self.assertTrue(pd.api.types.is_numeric_dtype(df["x"]))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["date"]))

    def test_cli_writes_outputs_and_does_not_overwrite_source(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = ROOT / "data/raw/constrained.csv"
            config = ROOT / "data/configs/test_enar.json"
            args = [str(source), "--config", str(config), "--seed", "42", "--out-dir", d]
            self.assertEqual(main(args), 0)
            report = json.loads((path / "constrained_report.json").read_text())
            self.assertEqual(report["random_state"], 42)
            mask = pd.read_csv(path / "constrained_error_mask.csv")
            self.assertEqual(int(mask.to_numpy().sum()), report["distortion_report"]["corrupted_cells_count"])
            self.assertEqual(main(args), 2)
            self.assertEqual(main(args + ["--overwrite"]), 0)


if __name__ == "__main__":
    unittest.main()
