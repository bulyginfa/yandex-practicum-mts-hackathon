"""Прогноз времени до следующего подключения по условным вероятностям."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


STEP = 30
SLOTS = 48


def _expand(x: pd.DataFrame, counts: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    # Для каждого получаса известны только признаки на момент сигнала,
    # число прошедших интервалов и календарное время к концу этого получаса.
    rows = np.repeat(np.arange(len(x)), counts)
    starts = np.cumsum(counts) - counts
    slots = np.arange(len(rows)) - starts[rows]
    data = x.iloc[rows].reset_index(drop=True)
    angle = 2 * np.pi * (slots + 1) / SLOTS
    sin, cos = data["time_sin"].to_numpy(), data["time_cos"].to_numpy()
    data["elapsed_slots"] = slots
    data["end_time_sin"] = np.round(sin * np.cos(angle) + cos * np.sin(angle), 10)
    data["end_time_cos"] = np.round(cos * np.cos(angle) - sin * np.sin(angle), 10)
    return data, slots


def _summaries(hazards: np.ndarray, long_minutes: float) -> tuple[np.ndarray, ...]:
    # S[k] — вероятность не дождаться подключения к началу получаса k.
    # Внутри получаса считаем время подключения равномерным, S убывает линейно.
    h = np.clip(hazards, 1e-8, 1 - 1e-8)
    n, width = h.shape
    survival = np.column_stack([np.ones(n), np.cumprod(1 - h, axis=1)])
    last = h[:, -1]

    # После суток используем последнюю условную вероятность. Это позволяет
    # учесть хвост в среднем, не подменяя все долгие ожидания ровно сутками.
    mean_slots = np.sum((survival[:, :-1] + survival[:, 1:]) / 2, axis=1)
    mean_slots += survival[:, -1] * (1 / last - 0.5)

    # Ищем пересечение с 0,5. Если оно в хвосте, находим нужный получас
    # по геометрическому убыванию вероятности выживания после суток.
    k = (survival[:, 1:] > 0.5).sum(axis=1)
    tail = k == width
    extra = np.floor(np.log(0.5 / survival[tail, -1]) / np.log1p(-last[tail]))
    start = survival[np.arange(n), k]
    start[tail] *= (1 - last[tail]) ** extra
    hazard = h[np.arange(n), np.minimum(k, width - 1)]
    median_slots = k + (1 - 0.5 / start) / hazard
    median_slots[tail] += extra

    full, minutes = divmod(long_minutes, STEP)
    index = min(int(full), width - 1)
    probability = survival[:, index] * (1 - last) ** (full - index)
    probability *= 1 - h[:, index] * (minutes / STEP)
    return STEP * median_slots, STEP * mean_slots, probability


class DiscreteHazard:
    """Модель условной вероятности подключения в очередном получасе."""

    def save_model(self, path: str | Path) -> None:
        """Сохраняет классификатор с именами всех признаков в формате CatBoost."""
        self.model.save_model(str(path), format="cbm")

    def load_model(self, path: str | Path, columns: Sequence[str]) -> "DiscreteHazard":
        """Проверяет входную схему и три признака, вычисляемые для каждого получаса."""
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(str(path), format="cbm")
        base = list(columns)
        expected = [*base, "elapsed_slots", "end_time_sin", "end_time_cos"]
        if model.feature_names_ != expected or not {"time_sin", "time_cos"}.issubset(base):
            raise ValueError("Состав или порядок признаков не соответствует модели ожидания")
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError("Ожидаются классы 0 и 1 для подключения в течение получаса")
        self.model = model
        self.columns = base
        return self

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "DiscreteHazard":
        from catboost import CatBoostClassifier

        minutes = np.asarray(y, dtype=float)
        if minutes.shape != (len(x),) or not np.isfinite(minutes).all() or (minutes < 0).any():
            raise ValueError("Для каждой строки нужна конечная неотрицательная длительность.")
        self.columns = list(x.columns)
        # Событие на границе принадлежит следующему полуоткрытому интервалу.
        # До него метки равны нулю, после него строки не создаются.
        # Для ожидания от суток известны 48 отрицательных ответов за первые сутки.
        event_slot = np.minimum(minutes // STEP, SLOTS).astype(int)
        counts = np.minimum(event_slot + 1, SLOTS)
        data, slots = _expand(x, counts)
        labels = (slots == np.repeat(event_slot, counts)).astype(int)
        self.model = CatBoostClassifier(
            loss_function="Logloss",
            depth=3,
            iterations=120,
            learning_rate=0.05,
            l2_leaf_reg=5,
            random_seed=42,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        self.model.fit(data, labels)
        return self

    def _hazards(self, x: pd.DataFrame) -> np.ndarray:
        data, _ = _expand(x[self.columns], np.full(len(x), SLOTS))
        hazards = self.model.predict_proba(data, thread_count=2)[:, 1]
        return hazards.reshape(len(x), SLOTS)

    def predict_survival(self, x: pd.DataFrame) -> np.ndarray:
        """Вероятность оставаться без подключения на каждой границе получаса."""
        h = self._hazards(x).clip(1e-8, 1 - 1e-8)
        return np.column_stack([np.ones(len(x)), np.cumprod(1 - h, axis=1)])

    def predict(
        self, x: pd.DataFrame, long_minutes: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Вернуть медиану, среднее в минутах и вероятность ожидания от порога."""
        if not np.isfinite(long_minutes) or long_minutes < 0:
            raise ValueError("Порог в минутах должен быть конечным и неотрицательным.")
        if x.empty:
            return np.empty(0), np.empty(0), np.empty(0)
        return _summaries(self._hazards(x), long_minutes)


def survival_at(s, minutes):
    """S(t) внутри получаса линейна. После суток повторяем последний условный риск."""
    t = np.broadcast_to(np.asarray(minutes, float), (len(s),)) / STEP
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("Время должно быть конечным и неотрицательным")
    slot = t.astype(int)
    index = slot.clip(max=SLOTS - 1)
    rows = np.arange(len(s))
    fraction = t - slot
    result = s[rows, index] * (1 - fraction) + s[rows, index + 1] * fraction
    tail = slot >= SLOTS
    ratio = s[tail, -1] / s[tail, -2]
    result[tail] *= ratio ** (slot[tail] - index[tail])
    return result


def survival_quantile(s, q):
    """Момент пересечения S с уровнем 1 − q, включая геометрический хвост."""
    level = np.broadcast_to(1 - np.asarray(q, float), (len(s),)).copy()
    if ((level <= 0) | (level > 1)).any():
        raise ValueError("Квантиль должен лежать в [0, 1)")
    rows = np.arange(len(s))
    slot = (s[:, 1:] > level[:, None]).sum(axis=1)
    tail = slot == SLOTS
    ratio = (s[tail, -1] / s[tail, -2]).clip(1e-300, 1 - 1e-12)
    extra = np.floor(np.log(level[tail] / s[tail, -1]) / np.log(ratio))
    index = slot.clip(max=SLOTS - 1)
    left, right = s[rows, index], s[rows, index + 1]
    left[tail], right[tail] = 1.0, ratio
    level[tail] /= s[tail, -1] * ratio**extra
    width = left - right
    fraction = np.divide(left - level, width, out=np.zeros(len(s)), where=width > 0)
    minutes = STEP * (slot + fraction.clip(0, 1))
    minutes[tail] += STEP * extra
    return minutes
