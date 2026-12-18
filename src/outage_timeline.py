"""Хронология одного перерыва по получасовым срезам, без доступа к исходам."""

import numpy as np
import pandas as pd

from .outage_hazard import STEP, survival_at, survival_quantile
from .alerts import DETAIL_COLUMNS, make_alerts
from .outage_paths import MODEL_DIR
from .outage_prediction import KEYS, OutagePredictor, as_polars, event_columns

VERSION = "v1+v2"
SILENCE_MINUTES = 120
UPDATE_KEYS = [*KEYS, "as_of_time"]
ELAPSED = "elapsed_since_alert_minutes"
MINUTES = "predicted_remaining_minutes"
RISK = "long_outage_probability"
EVIDENCE = [
    "active_neighbors_1h",
    "neighbor_starts_1h",
    "neighbor_mean_load_1h",
    "neighbor_normal_load_1h",
    "comparable_neighbors",
    "below_30",
    "below_50",
    "below_70",
]


def observation_rows(events, observations):
    """Отобрать полные префиксы срезов. После первого завершения наблюдение прекращается."""
    if events[KEYS].isna().any().any() or events.duplicated(KEYS).any():
        raise ValueError("Ожидался один первичный сигнал на событие")
    # Равный шаг между срезами сам по себе допускает сдвиг всей сетки.
    if not events.alert_time.eq(events.alert_time.dt.floor(f"{STEP}min")).all():
        raise ValueError("Время сигнала должно приходиться на границу получаса")
    fields = [*UPDATE_KEYS, "status", *[c for c in EVIDENCE if c in observations]]
    rows = events[KEYS].merge(
        observations[fields].drop_duplicates(),
        on=KEYS,
        how="left",
        validate="one_to_many",
    )
    if (
        rows.duplicated(UPDATE_KEYS).any()
        or rows.as_of_time.isna().any()
        or not rows.status.isin(["open", "closed", "censored", "data_gap"]).all()
    ):
        raise ValueError("Пропуск, конфликт или неизвестный статус среза")
    rows = rows.sort_values(UPDATE_KEYS, ignore_index=True)
    terminal = rows.status != "open"
    groups = [rows[k] for k in KEYS]
    # У первого завершения ещё нет предыдущих терминальных строк.
    prior_count = terminal.groupby(groups).cumsum() - terminal.astype(int)
    rows = rows[prior_count.eq(0)].reset_index(drop=True)
    d = STEP * rows.groupby(KEYS).cumcount()
    if not rows.as_of_time.eq(rows.alert_time + pd.to_timedelta(d, unit="min")).all():
        raise ValueError("Нарушена получасовая сетка от момента сигнала")
    if (rows.status.ne("open") & d.eq(0)).any():
        raise ValueError("На момент первого сигнала событие должно быть открыто")
    rows[ELAPSED] = d
    return rows


def conditional_estimates(s, d, long_minutes, control_minutes, control_risk):
    """Распределение исходного ожидания при условии, что оно уже достигло d."""
    denominator = survival_at(s, d)
    valid = denominator > 1e-12
    remaining = np.array(control_minutes, dtype=float, copy=True)
    risk = np.array(control_risk, dtype=float, copy=True)
    median = survival_quantile(s[valid], 1 - denominator[valid] / 2)
    remaining[valid] = np.maximum(0, median - d[valid])
    risk[d >= long_minutes] = np.nan
    unknown = valid & (d < long_minutes)
    risk[unknown] = survival_at(s[unknown], long_minutes) / denominator[unknown]
    return remaining, risk, ~valid


def replay(events, observations, curve, long_minutes):
    """Связать первый прогноз с наблюдениями и уточнять остаток только на открытых срезах."""
    events = events.reset_index(drop=True)
    if "exact_age_minutes" in events:
        age = events.exact_age_minutes
        # Значение -1 оставляем для случаев без точного окончания последней сессии.
        if (
            not (pd.api.types.is_integer_dtype(age) or pd.api.types.is_float_dtype(age))
            or age.isna().any()
            or not np.isfinite(age).all()
            or not (age.eq(-1) | age.ge(SILENCE_MINUTES)).all()
        ):
            raise ValueError(f"Для exact_age_minutes нужны -1 или конечное число от {SILENCE_MINUTES}")
    rows = observation_rows(events, observations)
    indices = pd.MultiIndex.from_frame(events[KEYS]).get_indexer(
        pd.MultiIndex.from_frame(rows[KEYS])
    )
    fields = [MINUTES, RISK, "is_high_priority", "alert_time"]
    fields += [name for name in ("first_empty_slot", "exact_age_minutes") if name in events]
    initial = events[fields].iloc[indices].reset_index(drop=True)
    d = rows[ELAPSED]
    known = d.ge(long_minutes)
    active = rows.status.eq("open")
    rows.loc[active & known, "status"] = "long_observed"
    rows["model_version"] = VERSION

    # Повторный прогноз не создаёт предупреждение и не отменяет исходное решение.
    rows["is_high_priority"] = initial.is_high_priority
    rows["is_new_escalation"] = d.eq(0) & rows.is_high_priority
    rows["first_high_at"] = rows.alert_time.where(rows.is_high_priority)
    rows["conditional_fallback"] = False
    slot = initial.get("first_empty_slot", initial.alert_time - pd.Timedelta(minutes=SILENCE_MINUTES))
    age = initial.get("exact_age_minutes", pd.Series(-1.0, index=rows.index))
    exact = age.ge(0)
    rows["gap_origin"] = np.where(exact, "session_end", "slot")
    elapsed = age.where(exact, (initial.alert_time - slot) / pd.Timedelta("1min")) + d
    rows["elapsed_gap_minutes"] = elapsed.where(active)
    rows[MINUTES] = (initial[MINUTES] - d).clip(lower=0).where(active).astype(float)
    rows[RISK] = initial[RISK].where(active & ~known).astype(float)

    # В нулевом срезе всегда остаются полученные извне первичные прогнозы.
    update = active & d.gt(0)
    if update.any():
        survival = curve.predict_survival(events)[indices[update]]
        remaining, risk, fallback = conditional_estimates(
            survival,
            d[update].to_numpy(),
            long_minutes,
            rows.loc[update, MINUTES],
            rows.loc[update, RISK],
        )
        rows.loc[update, "conditional_fallback"] = fallback
        rows.loc[update, MINUTES] = remaining
        rows.loc[update, RISK] = risk
    rows["predicted_total_gap_minutes"] = rows.elapsed_gap_minutes + rows[MINUTES]
    rows["expected_next_session_at"] = rows.as_of_time + pd.to_timedelta(rows[MINUTES], unit="min")
    return rows


def forecast(features, observations, *, model_dir=MODEL_DIR):
    """Рассчитать первичные предупреждения и историю с одним решением v1 на событие."""
    from .outage_explanations import explain_history

    predictor = OutagePredictor(model_dir)
    columns = predictor.feature_columns + DETAIL_COLUMNS
    if "exact_age_minutes" in features.columns:
        columns.append("exact_age_minutes")
    inputs = event_columns(as_polars(features), columns)
    alerts = make_alerts(inputs, predictor)
    events = inputs.with_columns(
        alerts[MINUTES], alerts[RISK], alerts["is_long_alert"].alias("is_high_priority")
    ).to_pandas()
    rows = replay(
        events,
        as_polars(observations).to_pandas(),
        predictor.hazard,
        predictor.settings["long_threshold_minutes"],
    )
    return alerts, explain_history(rows, events)


def predict_history(features, observations, *, model_dir=MODEL_DIR):
    """Вернуть историю от первого сигнала по всем доступным наблюдениям."""
    _, history = forecast(features, observations, model_dir=model_dir)
    return history


def update_event(event, observations, as_of_time, *, model_dir=MODEL_DIR):
    """Обновить один сигнал по доступной части истории, включая первое закрытие."""
    if not isinstance(observations, pd.DataFrame):
        observations = as_polars(observations).to_pandas()
    prefix = observations.loc[observations.as_of_time <= as_of_time]
    rows = predict_history(pd.DataFrame([event]), prefix, model_dir=model_dir)
    last = rows.iloc[-1]
    if last.as_of_time != as_of_time and last.status in ("open", "long_observed"):
        raise ValueError("Нет среза на заданный момент")
    return last.to_dict()
