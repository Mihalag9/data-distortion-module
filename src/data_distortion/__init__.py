"""Контролируемая генерация искажений готовых табличных данных."""

from .error_injector import (
    ColumnErrorConfig,
    DistortionReport,
    ErrorModel,
    PairwiseDistortionConfig,
    StructuralDistortionConfig,
    auto_error_model_from_profile,
    error_model_from_dict,
    inject_errors,
    load_error_model,
    save_error_model,
)
from .metrics import DistortionEvaluationReport, evaluate_distortion
from .profile import ColumnProfile, TableProfile, profile_csv, profile_table, read_csv

__all__ = [
    "ColumnErrorConfig", "PairwiseDistortionConfig", "StructuralDistortionConfig",
    "ErrorModel", "DistortionReport", "DistortionEvaluationReport",
    "error_model_from_dict", "load_error_model", "save_error_model",
    "auto_error_model_from_profile", "inject_errors", "evaluate_distortion",
    "ColumnProfile", "TableProfile", "read_csv", "profile_table", "profile_csv",
]
