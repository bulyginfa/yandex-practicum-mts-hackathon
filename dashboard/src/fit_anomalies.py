"""Обучение только на доступных к 10 июня данных."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .transitions import CUTOFF


def training_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Проверить и старт, и известное к границе окончание сессии."""
    return pairs.loc[
        (pairs.start_time < CUTOFF) & (pairs.end_time < CUTOFF)
        & pairs.apparent_kmh.notna() & pairs.distance_km.gt(0)
    ]


def fit_model(pairs: pd.DataFrame) -> IsolationForest:
    """Обучить модель на тех же двух признаках, что и в исходной поставке."""
    train = training_pairs(pairs)
    model = IsolationForest(n_estimators=100, contamination=0.015, random_state=42, n_jobs=2)
    return model.fit(np.log1p(train[["distance_km", "gap_seconds"]]))
