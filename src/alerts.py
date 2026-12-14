"""Предупреждения о длительном ожидании и возможные объяснения для Dashboard."""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .outage_prediction import (
    KEYS,
    MODEL_DIR,
    PREDICTION_COLUMNS,
    ROOT,
    SERVICE_COLUMNS,
    OutagePredictor,
    as_polars,
    event_columns,
    restore_frame,
)

DATA_DIR = ROOT / "data" / "processed"
DETAIL_COLUMNS = [
    "first_empty_slot",
    "active_neighbors",
    "nearby_neighbors",
    "previous_users_seen_on_neighbors",
    "previous_users_new_to_neighbors_2h",
]
ALERT_COLUMNS = [
    *SERVICE_COLUMNS,
    "first_empty_slot",
    "silence_minutes",
    *PREDICTION_COLUMNS,
    "active_neighbors",
    "total_neighbors",
    "possible_shift",
    "rare_starts",
    "reason",
]


def prepare_alert_inputs(features, candidates, feature_columns):
    """Связывает сигналы с деталями детектора, сохраняя порядок строк признаков."""
    events = event_columns(as_polars(features), feature_columns)
    details = event_columns(as_polars(candidates), DETAIL_COLUMNS)

    # При разных единицах времени сравниваем метки без округления.
    original_time = events.schema["alert_time"]
    if original_time != details.schema["alert_time"]:
        events = events.cast({"alert_time": pl.Datetime("ns")})
        details = details.cast({"alert_time": pl.Datetime("ns")})
    details = details.cast({"station_id": events.schema["station_id"]})

    # Для нового сигнала разбиение на обучающую и тестовую выборки не требуется.
    if "split" not in features.columns:
        events = events.drop("split")
    elif "split" not in candidates.columns:
        details = details.drop("split")

    result = events.join(details, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if result["first_empty_slot"].null_count():
        raise ValueError("Нет данных детектора с теми же station_id и alert_time")
    if "split_right" in result.columns and not result["split"].equals(result["split_right"]):
        raise ValueError("Для одного сигнала указаны разные значения split")
    return result.select(SERVICE_COLUMNS + feature_columns + DETAIL_COLUMNS).cast(
        {"alert_time": original_time}
    )


def check_observations(events, silence_minutes):
    """Проверяет длительность окна и согласованность счётчиков с долями в признаках."""
    start_type = events.schema["first_empty_slot"]
    if not isinstance(start_type, pl.Datetime) or start_type.time_zone is not None:
        raise ValueError("Для first_empty_slot требуется дата и время без часового пояса")
    elapsed = events["alert_time"].cast(pl.Datetime("ns")) - events["first_empty_slot"].cast(
        pl.Datetime("ns")
    )
    if not (elapsed == timedelta(minutes=silence_minutes)).all():
        raise ValueError("Длина окна без наблюдений не совпадает с настройками детектора")

    counts = DETAIL_COLUMNS[1:] + ["unique_users_previous_2h"]
    if not all(events.schema[name].is_integer() for name in counts):
        raise ValueError("Число станций и пользователей должно быть целым")

    active = events["active_neighbors"]
    nearby = events["nearby_neighbors"]
    previous = events["unique_users_previous_2h"]
    seen = events["previous_users_seen_on_neighbors"]
    new = events["previous_users_new_to_neighbors_2h"]

    # Детектор проверяет до пяти ближайших станций и требует активности минимум у трёх.
    if not ((3 <= active) & (active <= nearby) & (nearby <= 5)).all():
        raise ValueError("Некорректное число соседних станций")
    if not ((previous >= 2) & (0 <= new) & (new <= seen) & (seen <= previous)).all():
        raise ValueError("Некорректное число пользователей у соседей или перед перерывом")
    if not np.allclose(active / nearby, events["active_neighbor_share"]):
        raise ValueError("Доля активных соседей не совпадает с данными детектора")
    if not np.allclose(seen / previous, events["users_seen_on_neighbors_share"]):
        raise ValueError("Доля пользователей у соседей не совпадает с данными детектора")


def check_reasons(events, rules):
    """Добавляет независимые признаки двух гипотез без изменения приоритета."""
    appeared = pl.col("previous_users_new_to_neighbors_2h") >= rules["min_new_users"]
    increased = pl.col("neighbor_load_change") > rules["min_load_change"]
    rare = pl.col("usual_starts_1h") < rules["usual_starts_limit"]
    return events.with_columns(
        (appeared & increased).alias("possible_shift"),
        rare.alias("rare_starts"),
    )


def describe_event(row):
    """Поясняет наблюдения на момент сигнала без утверждения причины аварии."""
    active = row["active_neighbors"]
    nearby = row["nearby_neighbors"]
    coverage = row["history_coverage_pct"]
    parts = [
        f"В те же часы в прошлые дни доля получасов с активностью составляла {coverage:.1f}%.",
        f"Во время перерыва наблюдалась активность у соседей ({active} из {nearby}).",
    ]

    if row["possible_shift"]:
        appeared = row["previous_users_new_to_neighbors_2h"]
        change = row["neighbor_load_change"]
        parts.append(
            f"У соседей появились абоненты станции, которых там не видели "
            f"в предыдущие два часа ({appeared} из {row['unique_users_previous_2h']}). "
            f"Средняя нагрузка у соседей выросла на {change:.3f} пользователя. "
            "Возможно перераспределение нагрузки."
        )

    if row["rare_starts"]:
        starts = row["usual_starts_1h"]
        parts.append(
            f"В этот час обычно мало подключений ({starts:.2f} за час). "
            "Это может увеличить время ожидания."
        )

    if not row["possible_shift"] and not row["rare_starts"]:
        parts.append("Причина неясна. Стоит проверить станцию и регистрацию сессий на ней.")

    return " ".join(parts)


def make_alerts(events, predictor):
    """Дополняет прогнозы пояснениями по наблюдениям к моменту сигнала."""
    settings = predictor.settings
    predictions = predictor.predict(events)
    check_observations(events, settings["silence_minutes"])
    evidence = check_reasons(events, settings["reason_settings"])
    reasons = [describe_event(row) for row in evidence.iter_rows(named=True)]

    return predictions.with_columns(
        evidence["first_empty_slot"],
        pl.lit(settings["silence_minutes"]).alias("silence_minutes"),
        evidence["active_neighbors"],
        evidence["nearby_neighbors"].alias("total_neighbors"),
        evidence["possible_shift"],
        evidence["rare_starts"],
        pl.Series("reason", reasons, dtype=pl.String),
    ).select(ALERT_COLUMNS)


def predict_alerts(features, candidates=None, *, model_dir=MODEL_DIR):
    """Строит предупреждения по одной подготовленной таблице либо по двум таблицам ноутбуков."""
    predictor = OutagePredictor(model_dir)
    if candidates is None:
        columns = predictor.feature_columns + DETAIL_COLUMNS
        events = event_columns(as_polars(features), columns)
    else:
        events = prepare_alert_inputs(features, candidates, predictor.feature_columns)
    return restore_frame(make_alerts(events, predictor), features)


def load_alerts(path=DATA_DIR / "outage_alerts.parquet", *, station_id=None, high_only=False):
    """Читает готовые предупреждения без загрузки моделей и исходных признаков."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Нет файла {path}. Получите готовую таблицу у команды "
            "или выполните python -m src.alerts --input-dir <каталог выгрузки>."
        )
    table = pl.scan_parquet(path).select(ALERT_COLUMNS)
    if station_id is not None:
        table = table.filter(pl.col("station_id") == station_id)
    if high_only:
        table = table.filter(pl.col("is_long_alert"))
    return table.collect()


def find_outage_dir():
    """Ищет одну полную выгрузку в тех же каталогах, что и ноутбуки."""
    for folder in [DATA_DIR / "outages", ROOT / "outages", ROOT.parent / "outages"]:
        if all(
            (folder / name).is_file()
            for name in ["outage_features.parquet", "outage_candidates.parquet"]
        ):
            return folder
    raise FileNotFoundError(
        "Укажите через --input-dir каталог с outage_features.parquet и outage_candidates.parquet."
    )


def export_alerts(input_dir=None, output_dir=DATA_DIR):
    """Готовит для демонстрации те же события сентября — ноября, что и в ноутбуке."""
    source = Path(input_dir) if input_dir is not None else find_outage_dir()
    destination = Path(output_dir)
    if source.resolve() == destination.resolve():
        raise ValueError("Укажите другой каталог для выгрузки, чтобы сохранить эталон ноутбука")
    features = pl.read_parquet(source / "outage_features.parquet").filter(
        pl.col("split").is_in(["val", "test"])
    )
    candidates = pl.read_parquet(source / "outage_candidates.parquet")
    if features.is_empty():
        raise ValueError("Нет сигналов для валидационной и тестовой выборок")

    predictor = OutagePredictor()
    inputs = prepare_alert_inputs(features, candidates, predictor.feature_columns)
    alerts = make_alerts(inputs, predictor)

    destination.mkdir(parents=True, exist_ok=True)
    inputs.write_parquet(destination / "outage_alert_inputs.parquet", compression="zstd")
    alerts.write_parquet(destination / "outage_alerts.parquet", compression="zstd")
    return alerts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка предупреждений для Dashboard")
    parser.add_argument(
        "--input-dir", type=Path, help="Каталог с результатами детектора и признаками"
    )
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    result = export_alerts(args.input_dir, args.output_dir)
    print("Сигналов детектора", result.height)
    print("С повышенным приоритетом", result["is_long_alert"].sum())
    print("Результаты сохранены в", args.output_dir)
