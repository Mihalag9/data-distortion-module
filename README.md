# Генерация искажений данных

Самостоятельный Python-модуль для дипломной работы **«Разработка программного модуля генерации искажений данных»**.

Модуль принимает существующие табличные данные (реальные или синтетические), применяет заданную модель искажений и возвращает изменённый набор, маску фактически изменённых ячеек и отчёт с количественными метриками. Генерация исходных синтетических данных и подключение к LLM не требуются.

Базовая реализация выделена из [mcp-synth-data-agent](https://github.com/eklepser/mcp-synth-data-agent) (ветка `main`, коммит `bc30794da46a9575b26d6ba0378672655a18aa09`). См. [происхождение и границы переноса](ORIGIN.md).

## Установка

Требуется Python 3.11 или новее.

```bash
python -m venv .venv
```

Активация окружения:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

```bash
python -m pip install -e .
```

## Быстрый старт

Например, для генерации выбросов с условием `qty > 10`:

```bash
python -m data_distortion data/raw/constrained.csv --config data/configs/test_enar.json --seed 42
```

Команда `distort-data` эквивалентна `python -m data_distortion`.

По умолчанию в `data/generated/` появляются:

- `constrained_corrupted.csv` — искажённая таблица;
- `constrained_error_mask.csv` — маска той же формы (0 — значение не изменилось, 1 — изменилось);
- `constrained_report.json` — применённая модель, параметры запуска, хеш входного CSV и конфигурации, статистика искажений, предупреждения и метрики.

Входной CSV не перезаписывается. Если результаты уже существуют, задайте другой `--out-dir` или явно добавьте `--overwrite`.

### Автоматическое построение модели

```bash
python -m data_distortion data/raw/users_complex.csv --auto-errors --error-rate 0.1 --exclude-columns id --out-dir data/generated/auto
```

Выбор действий зависит от автоматически определённых типов столбцов. При автоматическом подборе могут добавляться как маргинальные искажения, так и нарушения ограничений уникальности и диапазона.

## Программный интерфейс

```python
from data_distortion import read_csv, load_error_model, inject_errors, evaluate_distortion

df = read_csv("data/raw/constrained.csv")
model = load_error_model("data/configs/test_ecar.json", df=df)

corrupted, mask, report = inject_errors(df, model, random_state=42)
evaluation = evaluate_distortion(df, corrupted, report)

print(report.corrupted_cells_count)
print(report.actual_error_rate)
print(evaluation.to_dict())
```

Функция `inject_errors` также принимает готовый `pandas.DataFrame` и не изменяет его на месте. Для формирования модели в коде используйте `error_model_from_dict`, классы `ErrorModel`, `ColumnErrorConfig`, `PairwiseDistortionConfig`, `StructuralDistortionConfig` или `auto_error_model_from_profile(profile_table(df))`.

## Архитектура

```text
CSV / DataFrame
     |
     v
Чтение и распознавание типов (profile.py)
     |
     +---> JSON / автоматическая модель
                |
                v
        ErrorModel (error_injector.py)
                |
                v
        Маргинальные -> Парные -> Структурные
                |
                v
        Искажённые данные + маска + DistortionReport
                |
                v
        Оценка искажений (metrics.py)
                |
                v
        CSV + CSV-маска + JSON-отчёт (cli.py)
```

### Структура репозитория

```text
data-distortion-module/
├── src/
│   └── data_distortion/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── error_injector.py
│       ├── profile.py
│       └── metrics.py
├── data/
│   ├── raw/       # Демонстрационные входные CSV
│   └── configs/   # Примеры моделей
├── tests/
│   └── test_distortion.py
├── pyproject.toml
├── ORIGIN.md
└── README.md
```

## Модель искажений

Поддерживается конфигурация из исходного проекта: три секции `marginal`, `pairwise`, `structural`. Можно задать только нужные секции.

```json
{
  "marginal": {
    "price": {
      "error_type": "noise_additive",
      "error_rate": 0.2,
      "intensity": 0.1
    },
    "total": {
      "error_type": "outlier",
      "error_rate": 0.5,
      "mechanism": "enar",
      "condition": "qty > 10"
    }
  },
  "pairwise": [
    {
      "col1": "price",
      "col2": "total",
      "action": "break_correlation",
      "target_correlation": 0.0,
      "method": "rearrangement"
    }
  ],
  "structural": [
    {
      "action": "duplicate_rows",
      "rate": 0.05
    }
  ]
}
```

### Маргинальные искажения

| Тип | Действие |
| --- | --- |
| `typo` | Перестановка соседних символов |
| `numeric_typo` | Ошибка записи числа |
| `outlier` | Аномальное числовое значение |
| `missing` | Пропуск |
| `category_swap` | Замена категории на другую наблюдаемую |
| `noise_additive` | Аддитивный нормальный шум с масштабом от стандартного отклонения |
| `noise_multiplicative` | Мультипликативный нормальный шум |
| `precision_loss` | Округление (intensity — количество знаков) |

- `ecar`: случайный выбор среди непустых ячеек с заданной вероятностью.
- `enar`: выбор среди непустых ячеек, удовлетворяющих условию; условие вычисляется на исходной таблице.
- `error_rate` — вероятность отбора, а не гарантия доли фактических изменений.
- Групповая адресация: `*` (все столбцы), `*numeric`, `*categorical`, `*boolean`, `*text`, `*datetime`, `*identifier`; также список правил с `columns` или `column`.
- При пересечении правил действует последнее правило.
- Поддерживается прежний плоский JSON вида `{"price": {"error_type": "outlier", "rate": 0.1}}`; `rate` — псевдоним `error_rate`.

### Парные искажения

| Действие | Назначение |
| --- | --- |
| `break_correlation` | Ослабление корреляционной связи, по умолчанию цель 0 |
| `false_link` | Внесение заданной корреляционной связи |
| `invert_correlation` | Инверсия знака корреляции |
| `shift_dependency` | Изменение наклона линейной зависимости (`target_slope`) |

Для `break_correlation`, `false_link` и `shift_dependency` есть методы `rearrangement` (перестановка значений с сохранением маргинального распределения) и `mixture` (перезапись значений). Недостижимая перестановкой цель ограничивается достижимой областью с предупреждением. Точное совпадение целевой корреляции не гарантируется.

### Структурные искажения

| Действие | Основные параметры |
| --- | --- |
| `duplicate_rows` | `rate` |
| `drop_column` | `columns` |
| `rename_column` | `columns` (один элемент), `new_name` |
| `change_type` | `columns`, `new_type`: float / int / string / datetime |
| `distribution_drift` | `columns` (один элемент), `delta`, `scale` |
| `violate_constraints` | `columns`, `constraint`: unique / range / not_null, `rate`; для range — `min_value` и/или `max_value` |

### Готовые примеры

| Конфигурация (data/configs/) | Входной CSV (data/raw/) |
| --- | --- |
| test_ecar.json | constrained.csv |
| test_enar.json | constrained.csv |
| example_noisy.json | example_noisy.csv |
| example_enar.json | users_complex.csv |
| example_full_catalog.json | users_complex.csv |
| example_groups.json | ultimate_complex.csv |

## Интерпретация результатов

- `corrupted_cells_count`: число единиц в итоговой маске. `actual_error_rate`: это число, делённое на размер итоговой таблицы.
- Маска сравнивает значения с соответствующей исходной ячейкой. При переименовании или дублировании сохраняется соответствие исходному столбцу или строке. Само изменение схемы, наличие дубликатов, удаление столбца отражаются в `structural_changes`, а не превращают все ячейки в ошибочные. Чистое изменение dtype также учитывается в отчёте о структуре; маска ориентирована на значения.
- `planned_cells_count`, `no_op_cells_count`, `target_error_rate`, `marginal_corrupted_cells_count` и `marginal_actual_error_rate` относятся к маргинальному этапу. Последняя метрика использует размер исходной таблицы.
- `distortion_evaluation` включает сдвиг корреляционной матрицы (норма Фробениуса), средний относительный прирост дисперсии, проверку целей `break_correlation` / `false_link` (допуск 0.15) и совпадение с ожидаемой схемой.
- `warnings` и `skipped` важно проверять после каждого эксперимента.
- Если метрика математически не определена (например, корреляция константных столбцов), JSON хранит `null`, а Python-метрика может вернуть NaN.

## Проверка

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют каталог маргинальных и парных действий, ECAR/ENAR, селекторы и загрузку модели, структуру и ограничения, итоговую маску, неизменность входной таблицы, повторяемость с одинаковым seed, чтение CSV и запуск CLI. Дополнительные библиотеки для тестов не нужны.

## Ограничения и дальнейшая работа

Это выделенная текущая реализация, а не завершённый исследовательский продукт.

- Автоматическая классификация типов унаследована: например, два уникальных значения трактуются как boolean, а коды из пяти и более цифр одинаковой длины могут остаться строкой. Для точных экспериментов формируйте DataFrame с явно заданными типами.
- Используйте доверенные локальные JSON-конфиги: ENAR-условия передаются в `pandas.DataFrame.eval`, это не песочница для недоверенного ввода.
- CSV не хранит типы столбцов: структурное изменение dtype проверяется на DataFrame, до сериализации. Входное форматирование дат/чисел может измениться при сохранении.
- Для программного интерфейса индекс и названия столбцов должны быть уникальными; после добавления дубликатов индекс обновляется.
- Перестановки, шум, нарушения ограничений и другие вероятностные процедуры не гарантируют точное достижение требуемого уровня; проверяйте фактические показатели.
- В дальнейшем полезно вынести модели искажений по категориям в подмодули, добавить валидацию всех параметров и схемы JSON, расширить проверку ограничений и целей `invert_correlation` / `shift_dependency`, улучшить метрики на пограничных случаях и провести серию воспроизводимых экспериментов.

Протокол MCP можно добавить позднее отдельным адаптером, не связывая исследовательское ядро с LLM.
