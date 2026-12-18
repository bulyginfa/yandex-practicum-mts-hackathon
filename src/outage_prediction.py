"""Прогноз времени до следующей сессии и риска длительного ожидания."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .outage_paths import MODEL_DIR

KEYS = ["station_id", "alert_time"]
SERVICE_COLUMNS = [*KEYS, "split"]
PREDICTION_COLUMNS = [
    "predicted_remaining_minutes",
    "long_outage_probability",
    "is_long_alert",
    "severity",
]


def corrected(probability, weight: float):
    """Вернуть вероятность после взвешивания классов на исходную шкалу."""
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Вес должен быть положительным")
    if weight == 1:
        return probability
    return probability / (probability + weight * (1 - probability))


def raw_threshold(threshold: float, weight: float) -> float:
    """Обратное преобразование для внутреннего строгого порога CatBoost."""
    return threshold if weight == 1 else weight * threshold / (1 - threshold + weight * threshold)


def as_polars(df):
    """Переводит таблицу в Polars без добавления индекса pandas к признакам."""
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pd.DataFrame):
        if not df.columns.is_unique:
            raise ValueError("Названия столбцов должны быть уникальны")
        return pl.from_pandas(df, include_index=False)
    raise TypeError("Ожидается pandas.DataFrame или polars.DataFrame")


def restore_frame(result, original):
    """Сохраняет тип входной таблицы и индекс после фильтрации в Dashboard."""
    if isinstance(original, pd.DataFrame):
        result = result.to_pandas()
        result.index = original.index
    return result


def event_columns(df, columns):
    """Оставляет нужные поля и проверяет, что на сигнал приходится одна строка."""
    if "split" not in df.columns:
        df = df.with_columns(pl.lit("inference").alias("split"))

    required = SERVICE_COLUMNS + columns
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы {missing}")

    events = df.select(required)
    if sum(events.null_count().row(0)):
        raise ValueError("В данных сигнала есть пропуски")
    if not events.schema["station_id"].is_integer():
        raise ValueError("station_id должен быть целым числом")
    time_type = events.schema["alert_time"]
    if not isinstance(time_type, pl.Datetime) or time_type.time_zone is not None:
        raise ValueError("Нужен alert_time без часового пояса, как в исходной выгрузке")
    if not events["alert_time"].equals(events["alert_time"].dt.truncate("30m")):
        raise ValueError("Время сигнала должно приходиться на границу получаса")
    if events.select(KEYS).is_duplicated().any():
        raise ValueError("Повторяется пара station_id и alert_time")
    return events


class OutagePredictor:
    """По умолчанию использует ансамбль и классификатор с историей станции."""

    def __init__(self, model_dir=MODEL_DIR):
        # Для просмотра готового Parquet загрузка CatBoost не нужна.
        from catboost import CatBoostClassifier, CatBoostRegressor

        folder = Path(model_dir)
        self.settings = json.loads(
            (folder / "outage_alert_config.json").read_text(encoding="utf-8")
        )
        time_settings = json.loads(
            (folder / "outage_model_config.json").read_text(encoding="utf-8")
        )
        self.feature_columns = self.settings["feature_columns"]
        self.threshold = self.settings["probability_threshold"]

        for key in ["feature_columns", "silence_minutes", "long_threshold_minutes"]:
            if time_settings[key] != self.settings[key]:
                raise ValueError(f"Настройки моделей расходятся в поле {key}")
        if (
            time_settings["target"] != self.settings["source_target"]
            or time_settings["target_unit"] != "minutes"
        ):
            raise ValueError("Проверьте цель регрессии и единицу измерения времени")
        if not 0 < self.threshold < 1:
            raise ValueError("Порог вероятности должен быть между 0 и 1")
        # Неполные данные для основной модели не должны приводить к смене порога.
        self.method = time_settings.get("method")
        self.weight = self.settings.get("positive_weight", 1.0)
        if self.method not in {"mae_hazard_median", "hazard_mean_blend"} or len(self.feature_columns) != 41:
            raise ValueError("Для прогноза нужны ансамбль v1 и 41 признак")
        from .outage_hazard import DiscreteHazard

        self.hazard = DiscreteHazard().load_model(
            folder / time_settings["hazard_model"], self.feature_columns
        )

        self.regressor = CatBoostRegressor()
        self.classifier = CatBoostClassifier()
        self.regressor.load_model(str(folder / self.settings["time_model"]))
        self.classifier.load_model(str(folder / "outage_classifier.cbm"))

        for model in [self.regressor, self.classifier]:
            if model.feature_names_ != self.feature_columns:
                raise ValueError("Состав или порядок признаков не соответствует моделям")
        if not np.array_equal(self.classifier.classes_, [0, 1]):
            raise ValueError("Ожидаются классы 0 и 1 для длительного ожидания")
        # В CatBoost используется строгое сравнение, а в ноутбуке граница включена.
        if self.classifier.get_probability_threshold() != np.nextafter(raw_threshold(self.threshold, self.weight), 0.0):
            raise ValueError("Порог классификатора не соответствует настройкам предупреждений")

    def predict(self, df):
        """Возвращает прогнозы по всем входным сигналам в исходном порядке."""
        events = event_columns(as_polars(df), self.feature_columns)
        features = events.select(self.feature_columns)
        if not all(dtype.is_numeric() for dtype in features.dtypes):
            raise ValueError("Признаки модели должны быть числовыми")

        # Фактическое ожидание, исходы и номер станции в модели не передаём.
        values = features.to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("В признаках модели обнаружены NaN или бесконечность")

        if events.is_empty():
            minutes = probabilities = np.empty(0, dtype=float)
        else:
            minutes = np.maximum(0, self.regressor.predict(values))
            # При первом сигнале риск определяет классификатор, затем — условная кривая.
            median, mean, risk = self.hazard.predict(
                features.to_pandas(), self.settings["long_threshold_minutes"]
            )
            minutes = (minutes + median) / 2
            if self.method == "hazard_mean_blend":
                minutes = (1 - risk) * minutes + risk * mean
            probabilities = corrected(self.classifier.predict_proba(values)[:, 1], self.weight)

        # В ноутбуке сигнал на самой границе получает повышенный приоритет.
        priority = probabilities >= self.threshold
        return restore_frame(
            events.select(
                *SERVICE_COLUMNS,
                pl.Series("predicted_remaining_minutes", minutes),
                pl.Series("long_outage_probability", probabilities),
                pl.Series("is_long_alert", priority),
                pl.Series("severity", np.where(priority, "high", "normal"), dtype=pl.String),
            ),
            df,
        )


def predict_outages(df, model_dir=MODEL_DIR):
    """Рассчитывает длительность ожидания и риск без дополнительных сведений о соседях."""
    return OutagePredictor(model_dir).predict(df)
