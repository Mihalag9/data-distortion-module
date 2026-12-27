"""Запуск искажения существующего CSV без генерации синтетических данных."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .error_injector import auto_error_model_from_profile, inject_errors, load_error_model
from .metrics import evaluate_distortion
from .profile import profile_table, read_csv


def _probability(value: str) -> float:
    x = float(value)
    if not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("Вероятность должна быть в диапазоне [0, 1]")
    return x


def _seed(value: str) -> int:
    x = int(value)
    if x < 0:
        raise argparse.ArgumentTypeError("Seed должен быть неотрицательным")
    return x


def _jsonable(obj: Any) -> Any:
    """JSON по стандарту: отсутствующие/неопределённые метрики -> null."""
    if isinstance(obj, dict):
        return {key: _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_jsonable(value) for value in obj]
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Генерация искажений готового CSV")
    parser.add_argument("source", type=Path, help="Исходный CSV")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", "--error-config", type=Path, help="JSON-модель искажений")
    mode.add_argument("--auto-errors", action="store_true", help="Подбор модели по профилю")
    parser.add_argument("--error-rate", "--auto-error-rate", type=_probability, default=0.1,
                        help="Базовая вероятность для автоматической модели")
    parser.add_argument("--exclude-columns", default="", help="Исключения для автоматической модели (через запятую)")
    parser.add_argument("--seed", "--random-state", type=_seed, default=42,
                        help="Начальное состояние генераторов случайных чисел")
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated"),
                        help="Каталог результатов")
    parser.add_argument("--overwrite", action="store_true", help="Разрешить перезаписать результаты")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.config is not None and args.exclude_columns:
            raise ValueError("--exclude-columns применяется только с --auto-errors")
        source = args.source
        stem = source.stem
        corrupted_path = args.out_dir / f"{stem}_corrupted.csv"
        mask_path = args.out_dir / f"{stem}_error_mask.csv"
        report_path = args.out_dir / f"{stem}_report.json"
        outputs = (corrupted_path, mask_path, report_path)
        input_paths = {source.resolve()}
        if args.config is not None:
            input_paths.add(args.config.resolve())
        for path in outputs:
            if path.resolve() in input_paths:
                raise ValueError(f"Выходной файл совпадает с входным: {path}")
            if path.exists() and not args.overwrite:
                raise FileExistsError(f"Файл уже существует: {path}; укажите --overwrite или другой --out-dir")
        df = read_csv(source)
        if args.config is not None:
            model = load_error_model(args.config, df=df)
        else:
            excluded = [name.strip() for name in args.exclude_columns.split(",") if name.strip()]
            unknown = set(excluded) - set(df.columns)
            if unknown:
                raise ValueError(f"Исключаемые колонки отсутствуют: {sorted(unknown)}")
            model = auto_error_model_from_profile(profile_table(df), args.error_rate, excluded)
        corrupted, mask, report = inject_errors(df, model, random_state=args.seed)
        evaluation = evaluate_distortion(df, corrupted, report)
        payload = {
            "source_csv": str(source),
            "source_hash": _sha256(source),
            "corrupted_csv": str(corrupted_path),
            "error_mask_csv": str(mask_path),
            "source_rows": len(df),
            "source_columns": len(df.columns),
            "corrupted_rows": len(corrupted),
            "corrupted_columns": len(corrupted.columns),
            "random_state": args.seed,
            "config": str(args.config) if args.config else None,
            "config_hash": _sha256(args.config) if args.config else None,
            "applied_model": model.to_dict(),
            "distortion_report": report.to_dict(),
            "distortion_evaluation": evaluation.to_dict(),
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        corrupted.to_csv(corrupted_path, index=False)
        mask.astype(int).to_csv(mask_path, index=False)
        report_path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
        print(f"Данные: {corrupted_path}")
        print(f"Маска: {mask_path}")
        print(f"Отчёт: {report_path}")
        print(f"Изменено ячеек: {report.corrupted_cells_count} ({report.actual_error_rate:.2%})")
        for warning in report.warnings:
            print(f"Предупреждение: {warning}", file=sys.stderr)
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
