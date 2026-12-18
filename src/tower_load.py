import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    if exc.name != "pandas":
        raise
    pd = None


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "tower_load"


class TowerLoadPredictor:
    """Модель прогнозирования пользовательской нагрузки."""

    def __init__(self, model_dir=None):

        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else MODEL_DIR
        )

        # Загрузила метаданные модели
        with open(
            self.model_dir / "model_metadata.json",
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

        # Загрузила конфигурацию признаков
        with open(
            self.model_dir / "feature_config.json",
            encoding="utf-8"
        ) as file:
            self.feature_config = json.load(file)

        self.feature_columns = self.metadata["features"]["names"]

        # Загрузила обученную модель
        self.model = lgb.Booster(
            model_file=str(
                self.model_dir / self.metadata["model_file"]
            )
        )

        # Проверила согласованность признаков
        if self.model.feature_name() != self.feature_columns:
            raise ValueError(
                "Метаданные признаков не соответствуют модели"
            )

        if self.feature_config["features"] != self.feature_columns:
            raise ValueError(
                "Конфигурация признаков не соответствует модели"
            )

    def prepare_features(self, data):
        """Проверка и подготовка входных признаков."""

        if isinstance(data, dict):
            data = pl.DataFrame([data])

        is_pandas = (
            pd is not None
            and isinstance(data, pd.DataFrame)
        )

        if not isinstance(data, pl.DataFrame) and not is_pandas:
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

        # Восстановила порядок и тип признаков
        if is_pandas:

            if not data.columns.is_unique:
                raise ValueError(
                    "Обнаружены повторяющиеся названия столбцов"
                )

            features = data[self.feature_columns].to_numpy(
                dtype=np.float32,
                na_value=np.nan
            )

        else:

            features = data.select(
                [
                    pl.col(column).cast(pl.Float32)
                    for column in self.feature_columns
                ]
            ).to_numpy()

        # Проверила корректность значений
        if not np.isfinite(features).all():
            raise ValueError(
                "Признаки содержат пропуски или неконечные значения"
            )

        return features

    def predict(self, data):
        """Прогнозирование нагрузки на 30 минут вперед."""

        features = self.prepare_features(data)

        if len(features) == 0:
            return np.array([], dtype=np.float64)

        predictions = self.model.predict(features)

        if not np.isfinite(predictions).all():
            raise RuntimeError(
                "Модель вернула неконечные прогнозы"
            )

        # Исключила отрицательные значения нагрузки
        return np.maximum(predictions, 0.0)

    def predict_one(self, features):
        """Прогноз нагрузки для одной станции на один интервал."""

        predictions = self.predict(features)

        if len(predictions) != 1:
            raise ValueError(
                "Для одиночного прогноза требуется одна запись"
            )

        return {
            "predicted_avg_concurrent_users": float(predictions[0])
        }

    def get_model_info(self):
        """Получение информации о загруженной модели."""

        return {
            "model": "LightGBM",
            "task": "tower_load",
            "target": self.feature_config["target"],
            "tree_count": self.model.num_trees(),
            "feature_count": len(self.feature_columns),
            "interval_minutes": self.feature_config["interval_minutes"],
            "forecast_horizon_minutes": self.feature_config[
                "forecast_horizon_minutes"
            ],
            "forecast_strategy": self.feature_config["forecast_strategy"],
            "prediction_unit": "average_concurrent_unique_users"
        }
