from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd
from .error_injector import DistortionReport

def frobenius_corr_metric(real: pd.DataFrame, synth: pd.DataFrame, cols: list[str]) -> float:
    if not cols:
        return 0.0
    r = real[cols].corr().to_numpy()
    s = synth[cols].corr().to_numpy()
    return float(np.linalg.norm(r - s, "fro"))

_INT_CASTING_MARGINAL_TYPES = frozenset(
    {"outlier", "numeric_typo", "missing", "noise_additive", "noise_multiplicative"}
)

_COL2_REWRITING_PAIRWISE_ACTIONS = frozenset(
    {"break_correlation", "false_link", "invert_correlation", "shift_dependency"}
)

def _dtype_class(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "float"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "string"

def _target_dtype_class(dtype_str: str | None) -> str:
    if not dtype_str:
        return "string"
    d = str(dtype_str).lower()
    if d.startswith("int"):
        return "integer"
    if d.startswith("float"):
        return "float"
    if d.startswith("datetime"):
        return "datetime"
    if d.startswith("bool"):
        return "bool"
    return "string"

def _expected_schema(
    original_df: pd.DataFrame,
    distortion_report: DistortionReport,
) -> dict[str, str]:
    expected = {c: _dtype_class(original_df[c]) for c in original_df.columns}

    for m in distortion_report.applied_marginal_models:
        col, etype = m.get("column"), m.get("type")
        if col not in expected:
            continue
        if expected[col] == "integer" and etype in _INT_CASTING_MARGINAL_TYPES:
            expected[col] = "float"
        elif expected[col] == "bool" and etype == "missing":
            expected[col] = "string"

    for a in distortion_report.applied_pairwise_actions:
        col = a.get("col2")
        if col in expected and expected[col] == "integer" and a.get("action") in _COL2_REWRITING_PAIRWISE_ACTIONS:
            expected[col] = "float"

    for s in distortion_report.structural_changes.get("applied", []):
        act = s.get("action")
        if act == "drop_column":
            expected.pop(s.get("column"), None)
        elif act == "rename_column":
            col, new_name = s.get("column"), s.get("new_name")
            if col in expected and new_name:
                expected[new_name] = expected.pop(col)
        elif act == "change_type":
            col = s.get("column")
            if col in expected:
                expected[col] = _target_dtype_class(s.get("to_dtype"))
        elif act == "distribution_drift":
            col = s.get("column")
            if col in expected and expected[col] == "integer":
                expected[col] = "float"
        elif act == "violate_constraints":
            col = s.get("column")
            if col in expected and s.get("constraint") == "not_null":
                if expected[col] == "integer":
                    expected[col] = "float"
                elif expected[col] == "bool":
                    expected[col] = "string"
    return expected

def _schema_match(
    original_df: pd.DataFrame,
    corrupted_df: pd.DataFrame,
    distortion_report: DistortionReport,
) -> tuple[float, bool, list[dict]]:
    expected = _expected_schema(original_df, distortion_report)
    checks: list[dict] = []
    matched = 0
    for col, exp in expected.items():
        if col not in corrupted_df.columns:
            checks.append({
                "column": col, "expected": exp, "actual": "missing",
                "match": False, "note": "колонка отсутствует в результате",
            })
            continue
        actual = _dtype_class(corrupted_df[col])
        ok = actual == exp
        matched += int(ok)
        checks.append({"column": col, "expected": exp, "actual": actual, "match": ok})

    extra_columns = [c for c in corrupted_df.columns if c not in expected]
    for col in extra_columns:
        checks.append({
            "column": col, "expected": None, "actual": _dtype_class(corrupted_df[col]),
            "match": False, "note": "колонки нет в целевой схеме",
        })

    score = matched / len(expected) if expected else 1.0
    matches_all = (matched == len(expected)) and not extra_columns
    return float(score), bool(matches_all), checks

@dataclass
class DistortionEvaluationReport:
    frobenius_corr_shift: float  # Норма Фробениуса разности корреляционных матриц
    variance_growth_avg: float   # Средний относительный прирост дисперсии
    pairwise_targets_met: list[dict] # Выполнение целей по парным искажениям
    schema_match_score: float = 1.0        # Доля колонок, совпавших с целевой схемой
    schema_matches_target: bool = True     # Полное совпадение схемы с целевой
    schema_checks: list[dict] = field(default_factory=list)  # Поэлементная детализация

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def evaluate_distortion(
    original_df: pd.DataFrame,
    corrupted_df: pd.DataFrame,
    distortion_report: DistortionReport,
) -> DistortionEvaluationReport:
    numeric_cols = [c for c in original_df.columns
                    if c in corrupted_df.columns
                    and pd.api.types.is_numeric_dtype(original_df[c])
                    and pd.api.types.is_numeric_dtype(corrupted_df[c])]
    
    # 1. Сдвиг корреляционной матрицы (Норма Фробениуса)
    frob_shift = frobenius_corr_metric(original_df, corrupted_df, numeric_cols)
    
    # 2. Прирост дисперсии
    var_growth_list = []
    for col in numeric_cols:
        var_orig = original_df[col].var()
        var_corr = corrupted_df[col].var()
        if var_orig > 1e-9:
            growth = (var_corr - var_orig) / var_orig
            var_growth_list.append(float(growth))
    
    avg_var_growth = float(np.mean(var_growth_list)) if var_growth_list else 0.0

    # 3. Проверка выполнения целей по парным искажениям
    pairwise_met = []
    for action in distortion_report.applied_pairwise_actions:
        if action["action"] in ("break_correlation", "false_link"):
            target = action.get("target_correlation", 0.0)
            new_corr = action.get("new_correlation")
            if new_corr is not None:
                success = abs(new_corr - target) < 0.15  # Допуск 0.15
                pairwise_met.append({
                    "col1": action["col1"],
                    "col2": action["col2"],
                    "action": action["action"],
                    "target": target,
                    "achieved": new_corr,
                    "success": success
                })

    # 4. Совпадение схемы с целевой
    schema_score, schema_ok, schema_checks = _schema_match(original_df, corrupted_df, distortion_report)

    return DistortionEvaluationReport(
        frobenius_corr_shift=float(frob_shift),
        variance_growth_avg=avg_var_growth,
        pairwise_targets_met=pairwise_met,
        schema_match_score=float(schema_score),
        schema_matches_target=bool(schema_ok),
        schema_checks=schema_checks,
    )
