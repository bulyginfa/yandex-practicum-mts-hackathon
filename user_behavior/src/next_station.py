import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from catboost import CatBoostClassifier


# Определила расположение файлов проекта
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "next_station"
PROCESSED_DIR = ROOT / "data" / "processed"


class NextStationPredictor:
    """Модель прогнозирования следующей станции подключения"""

    def __init__(self, model_dir=None, processed_dir=None):

        self.model_dir = Path(model_dir or MODEL_DIR)
        self.processed_dir = Path(processed_dir or PROCESSED_DIR)

        # Загрузила конфигурацию модели
        with open(
            self.model_dir / "station_model_config.json",
            encoding="utf-8"
        ) as file:
            self.config = json.load(file)

        self.feature_columns = self.config["base_features"]
        self.ranking_features = self.config["feature_columns"]
        self.cat_features = self.config["categorical_features"]

        self.penalty = self.config["current_station_penalty"]
        self.top_k = self.config["prediction_top_k"]
        self.top_k_per_source = self.config["top_k_per_source"]
        self.recent_lags = self.config["recent_station_lags"]
        self.missing_value = self.config["categorical_missing_value"]

        # Загрузила исторические справочники
        self.candidate_tables = {
            name: pl.read_parquet(
                self.model_dir / f"{name}_candidates.parquet"
            )
            for name in ["personal", "general", "favorite"]
        }

        # Загрузила справочник станций
        self.station_mapping = pl.read_parquet(
            self.processed_dir / "station_mapping.parquet"
        )

        self.station_dtype = self.station_mapping.schema["station_id"]

        # Загрузила обученную модель
        self.model = CatBoostClassifier()

        self.model.load_model(
            str(self.model_dir / self.config["model_file"])
        )

        self.change_model = None
        if self.config.get("method") == "change_probability":
            self.change_model = CatBoostClassifier()
            self.change_model.load_model(str(self.model_dir / self.config["change_model"]))
            if self.change_model.feature_names_ != self.feature_columns:
                raise ValueError("Признаки модели смены не совпали")

        # Проверила соответствие конфигурации модели
        if self.model.feature_names_ != self.ranking_features:
            raise ValueError(
                "Конфигурация признаков не соответствует модели"
            )

    @staticmethod
    def validate_user_ids(user_ids: pl.Series) -> None:
        """Проверяем идентификаторы до преобразования числового NaN в строку."""
        if user_ids.dtype.is_float() and not user_ids.is_finite().all():
            raise ValueError("В столбце user_id недопустимы NaN и бесконечные значения")

        # Пробелы убираем только для проверки. Историю ищем по исходному ID.
        if user_ids.null_count() or (user_ids.cast(pl.String).str.strip_chars() == "").any():
            raise ValueError("Укажите непустой user_id для каждой строки")

    def prepare_input(self, data):
        """Подготовка входных пользовательских признаков"""

        if isinstance(data, dict):
            data = pl.DataFrame([data])

        elif isinstance(data, pd.DataFrame):
            data = pl.from_pandas(data)

        elif not isinstance(data, pl.DataFrame):
            raise TypeError(
                "Ожидается dict, pandas.DataFrame или polars.DataFrame"
            )

        # Проверила наличие обязательных признаков
        missing_features = (
            set(self.feature_columns) - set(data.columns)
        )

        if missing_features:
            raise ValueError(
                f"Отсутствуют признаки: {sorted(missing_features)}"
            )

        # Исключила целевые и вспомогательные переменные
        data = data.select(self.feature_columns)
        self.validate_user_ids(data["user_id"])

        # Привела идентификаторы станций к единому типу
        station_columns = [
            "station_id",
            *[
                f"station_lag_{lag}"
                for lag in self.recent_lags
            ]
        ]

        # Приведение к целому отбрасывает дробную часть, поэтому проверяем исходные ID
        known = self.station_mapping["station_id"]
        for column in station_columns:
            values = data[column].drop_nulls()
            if column == "station_id" and len(values) != data.height:
                raise ValueError("Текущая станция должна быть известна")
            if values.is_empty():
                continue
            if not values.dtype.is_numeric() or (values != values.floor()).any():
                raise ValueError(f"{column}: ожидается целочисленный ID станции")
            ids = values.cast(self.station_dtype, strict=False)
            if ids.null_count() or not ids.is_in(known.implode()).all():
                raise ValueError(f"{column}: станция отсутствует в справочнике")

        data = data.with_columns(
            pl.col("user_id").cast(pl.String),
            # Пустые столбцы pandas могут стать строковыми. Для расстояния нужны числа или null
            pl.col("latitude", "longitude").cast(pl.Float64),
            pl.col(station_columns).cast(self.station_dtype)
        )

        # Присвоила идентификаторы в исходном порядке
        return data.with_row_index("event_id")

    def generate_candidates(self, dataset):
        """Генерация возможных следующих станций"""

        tables = self.candidate_tables

        return (
            dataset
            .join(
                tables["personal"].lazy(),
                on=["user_id", "station_id"],
                how="left"
            )
            .join(
                tables["general"].lazy(),
                on="station_id",
                how="left"
            )
            .join(
                tables["favorite"].lazy(),
                on="user_id",
                how="left"
            )
            .with_columns(
                pl.concat_list(
                    pl.concat_list("station_id"),

                    pl.coalesce(
                        pl.col("personal_candidates"),
                        pl.concat_list("station_id")
                    ),

                    pl.coalesce(
                        pl.col("general_candidates"),
                        pl.concat_list("station_id")
                    ),

                    pl.coalesce(
                        pl.col("favorite_candidates"),
                        pl.concat_list("station_id")
                    ),

                    *[
                        pl.col(f"station_lag_{lag}")
                        for lag in self.recent_lags
                    ]
                )
                .list.drop_nulls()
                .list.unique(maintain_order=True)
                .alias("candidates")
            )
            .with_columns(
                pl.col("candidates")
                .list.len()
                .alias("candidate_count")
            )
        )

    def prepare_candidate_pairs(self, dataset):
        """Формирование признаков отдельных кандидатов"""

        # Развернула списки кандидатов в отдельные записи
        pairs = (
            dataset
            .explode("candidates")
            .rename({"candidates": "candidate_id"})
            .with_columns(
                (
                    pl.col("candidate_id") ==
                    pl.col("station_id")
                )
                .cast(pl.UInt8)
                .alias("candidate_is_current"),

                *[
                    (
                        pl.col("candidate_id") ==
                        pl.col(f"station_lag_{lag}")
                    )
                    .fill_null(False)
                    .cast(pl.UInt8)
                    .alias(f"candidate_is_lag_{lag}")

                    for lag in [1, 2, 3, 5]
                ],

                *[
                    pl.col(f"{source}_candidates")
                    .list.contains(pl.col("candidate_id"))
                    .fill_null(False)
                    .cast(pl.UInt8)
                    .alias(f"candidate_in_{source}")

                    for source in [
                        "personal",
                        "general",
                        "favorite"
                    ]
                ]
            )
        )

        # Восстановила исторические вероятности переходов
        for source in ["personal", "general", "favorite"]:

            probability = pl.lit(0.0)

            for position in range(self.top_k_per_source):

                probability = (
                    pl.when(
                        pl.col(f"{source}_candidates")
                        .list.get(
                            position,
                            null_on_oob=True
                        )
                        == pl.col("candidate_id")
                    )
                    .then(
                        pl.col(f"{source}_probabilities")
                        .list.get(
                            position,
                            null_on_oob=True
                        )
                    )
                    .otherwise(probability)
                )

            pairs = pairs.with_columns(
                probability
                .fill_null(0)
                .cast(pl.Float32)
                .alias(f"{source}_probability"),

                pl.col(f"{source}_history_count")
                .fill_null(0)
            )

        # Добавила географические координаты кандидатов
        pairs = (
            pairs
            .join(
                self.station_mapping.select(
                    pl.col("station_id")
                    .alias("candidate_id"),

                    pl.col("latitude")
                    .alias("candidate_latitude"),

                    pl.col("longitude")
                    .alias("candidate_longitude")
                ).lazy(),

                on="candidate_id",
                how="left"
            )
            .with_columns(
                (
                    (
                        pl.col("candidate_latitude") -
                        pl.col("latitude")
                    ) * np.pi / 180
                ).alias("delta_lat"),

                (
                    (
                        pl.col("candidate_longitude") -
                        pl.col("longitude")
                    ) * np.pi / 180
                ).alias("delta_lon")
            )

            # Рассчитала расстояние по формуле гаверсинусов
            .with_columns(
                (
                    (pl.col("delta_lat") / 2)
                    .sin()
                    .pow(2)

                    + (pl.col("latitude") * np.pi / 180)
                    .cos()

                    * (
                        pl.col("candidate_latitude")
                        * np.pi / 180
                    ).cos()

                    * (pl.col("delta_lon") / 2)
                    .sin()
                    .pow(2)
                )
                .clip(0, 1)
                .alias("haversine_a")
            )
            .with_columns(
                (
                    2 * 6371 *
                    pl.col("haversine_a")
                    .sqrt()
                    .arcsin()
                )
                .cast(pl.Float32)
                .alias("candidate_distance_km")
            )
            .with_columns(
                pl.col("candidate_distance_km")
                .log1p()
                .cast(pl.Float32)
                .alias("candidate_distance_log"),

                pl.sum_horizontal([
                    pl.col(f"candidate_in_{source}")
                    for source in [
                        "personal",
                        "general",
                        "favorite"
                    ]
                ]).alias("candidate_source_count")
            )
        )

        return pairs

    def predict(self, data):
        """Пакетное прогнозирование следующей станции"""

        # Подготовила входные данные
        dataset = self.prepare_input(data)

        if dataset.height == 0:
            return pl.DataFrame(
                schema={
                    "event_id": pl.UInt32,
                    "station_id": self.station_dtype,
                    "pred_station": self.station_dtype,
                    "top3_stations": pl.List(self.station_dtype)
                }
            )

        # Сформировала кандидатов
        candidates = self.generate_candidates(
            dataset.lazy()
        )

        # Подготовила признаки для модели ранжирования
        pairs = (
            self.prepare_candidate_pairs(candidates)
            .select(
                "event_id",
                *self.ranking_features
            )
            .collect()
        )

        # Преобразовала признаки аналогично обучению
        features = pairs.select(
            *[
                pl.col(column)
                .cast(pl.String)
                .fill_null(self.missing_value)
                .alias(column)

                if column in self.cat_features

                else pl.col(column)
                .cast(pl.Float32)
                .alias(column)

                for column in self.ranking_features
            ]
        ).to_pandas()

        # Получила оценки кандидатов
        scores = self.model.predict_proba(features)[:, 1]

        if self.change_model is not None:
            from .station_experiment import change_features, rank_with_change

            inputs = change_features(dataset, self.feature_columns, self.cat_features)
            probability = self.change_model.predict_proba(inputs)[:, 1]
            return rank_with_change(
                pairs.with_columns(pl.Series("score", scores)),
                dataset.select("event_id").with_columns(pl.Series("p_change", probability))
            )

        # Скорректировала оценки текущей станции
        predictions = (
            pairs
            .select(
                "event_id",
                "station_id",
                "candidate_id"
            )
            .with_columns(
                pl.Series("score", scores)
            )
            .with_columns(
                pl.when(
                    pl.col("candidate_id") ==
                    pl.col("station_id")
                )
                .then(
                    pl.col("score") * self.penalty
                )
                .otherwise(
                    pl.col("score")
                )
                .alias("adjusted_score")
            )

            # Отсортировала кандидатов по итоговой оценке
            .sort(
                [
                    "event_id",
                    "adjusted_score",
                    "candidate_id"
                ],
                descending=[False, True, False]
            )

            # Выбрала лучший прогноз и топ кандидатов
            .group_by("event_id")
            .agg(
                pl.col("station_id").first(),

                pl.col("candidate_id")
                .first()
                .alias("pred_station"),

                pl.col("candidate_id")
                .head(self.top_k)
                .alias("top3_stations")
            )
            .sort("event_id")
        )

        return predictions

    def predict_one(self, features):
        """Прогнозирование следующей станции для одного события"""

        predictions = self.predict(features)

        if predictions.height != 1:
            raise ValueError(
                "Для одиночного прогноза требуется одна запись"
            )

        result = predictions.row(0, named=True)

        return {
            "current_station": int(result["station_id"]),

            "predicted_station": int(result["pred_station"]),

            "top3_stations": [
                int(station)
                for station in result["top3_stations"]
            ],

            "predicted_station_change": (
                result["station_id"] != result["pred_station"]
            )
        }

    def get_model_info(self):
        """Получение информации о загруженной модели"""

        return {
            "model": self.config["model"],
            "task": "next_station",
            "tree_count": self.model.tree_count_,
            "base_feature_count": len(self.feature_columns),
            "ranking_feature_count": len(self.ranking_features),
            "categorical_feature_count": len(self.cat_features),
            "station_count": self.station_mapping.height,
            "current_station_penalty": self.penalty,
            "prediction_top_k": self.top_k
        }
