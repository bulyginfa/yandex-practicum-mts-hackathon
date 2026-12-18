import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from catboost import CatBoostRegressor


# Определила расположение файлов модели
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "duration"
PROCESSED_DIR = ROOT / "data" / "processed"


class SessionDurationPredictor:
    """Модель прогнозирования длительности пользовательской сессии"""

    def __init__(self, model_dir=None, processed_dir=None):

        self.model_dir = Path(model_dir or MODEL_DIR)
        self.processed_dir = Path(processed_dir or PROCESSED_DIR)

        # Загрузила конфигурацию признаков
        with open(
            self.processed_dir / "user_behavior_features.json",
            encoding="utf-8"
        ) as file:
            self.feature_config = json.load(file)

        self.feature_columns = self.feature_config["feature_columns"]
        self.cat_features = self.feature_config["categorical_features"]

        # Загрузила конфигурацию модели
        with open(
            self.model_dir / "duration_model_config.json",
            encoding="utf-8"
        ) as file:
            self.model_config = json.load(file)

        # Загрузила обученную модель
        self.model = CatBoostRegressor()

        self.model.load_model(
            str(self.model_dir / "best_duration_model.cbm")
        )

        self.rmse_weight = self.model_config.get("rmse_weight", 0.0)
        if self.rmse_weight:
            path = self.model_dir / "duration_rmse.cbm"
            if not path.is_file():
                raise FileNotFoundError(path)
            self.rmse = CatBoostRegressor()
            self.rmse.load_model(str(path))
            if self.rmse.feature_names_ != self.feature_columns:
                raise ValueError("Признаки второй модели не совпали")

        # Проверила соответствие входных признаков
        if self.model.feature_names_ != self.feature_columns:
            raise ValueError(
                "Конфигурация признаков не соответствует модели"
            )

    def prepare_features(self, data):
        """Подготовка входных признаков для CatBoost"""

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        elif isinstance(data, pl.DataFrame):
            data = data.to_pandas()

        elif not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Ожидается dict, pandas.DataFrame или polars.DataFrame"
            )

        # Проверила наличие обязательных признаков
        missing_features = set(self.feature_columns) - set(data.columns)

        if missing_features:
            raise ValueError(
                f"Отсутствуют признаки: {sorted(missing_features)}"
            )

        features = data[self.feature_columns].copy()

        # Подготовила категориальные и числовые признаки
        for column in self.feature_columns:

            if column in self.cat_features:

                if column == "user_id":
                    features[column] = (
                        features[column]
                        .astype("string")
                        .fillna("unknown")
                        .astype(str)
                    )

                else:
                    features[column] = (
                        pd.to_numeric(features[column], errors="coerce")
                        .astype("Int64")
                        .astype("string")
                        .fillna("unknown")
                        .astype(str)
                    )

            else:
                features[column] = (
                    pd.to_numeric(features[column], errors="raise")
                    .astype(np.float32)
                )

        return features

    def predict(self, data):
        """Прогнозирование длительности сессии в секундах"""

        features = self.prepare_features(data)

        if features.empty:
            return np.array([], dtype=np.float64)

        predictions = self.model.predict(features)

        if self.rmse_weight:
            from .duration_experiment import blend_seconds

            return blend_seconds(predictions, self.rmse.predict(features), self.rmse_weight)

        # Исключила отрицательные значения длительности
        predictions = np.maximum(predictions, 0)

        return predictions

    def predict_minutes(self, data):
        """Прогнозирование длительности сессии в минутах"""

        return self.predict(data) / 60

    def predict_one(self, features):
        """Прогнозирование длительности одной сессии"""

        predictions = self.predict(features)

        if len(predictions) != 1:
            raise ValueError(
                "Для одиночного прогноза требуется одна запись"
            )

        duration_sec = float(predictions[0])

        return {
            "predicted_duration_sec": round(duration_sec, 2),
            "predicted_duration_min": round(duration_sec / 60, 2)
        }

    def get_model_info(self):
        """Получение информации о загруженной модели"""

        return {
            "model": "CatBoost v2",
            "task": "session_duration",
            "tree_count": self.model.tree_count_,
            "feature_count": len(self.feature_columns),
            "categorical_feature_count": len(self.cat_features),
            "prediction_unit": "seconds"
        }