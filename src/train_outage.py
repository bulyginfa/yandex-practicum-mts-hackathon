"""Обучение моделей первого сигнала и получасового пересчёта и сборка воспроизводимой выгрузки Dashboard."""

import argparse
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor

from .alerts import prepare_alert_inputs
from .outage_bundle import (
    ALERTS,
    BUNDLE_FILES,
    INPUTS,
    MANIFEST,
    MODELS,
    OBSERVATIONS,
    refresh,
    verify_predictions,
)
from .outage_hazard import DiscreteHazard
from .outage_history import GAPS_FILE, build_history
from .outage_observations import prepare_observations
from .outage_paths import OUTAGES_DIR, RAW_DIR, ROOT, TOWER_DIR
from .outage_prediction import KEYS, SERVICE_COLUMNS, OutagePredictor
from .outage_timeline import ELAPSED, MINUTES

TARGET = "remaining_minutes"
FOLDS = pd.to_datetime(["2014-07-16", "2014-08-01", "2014-08-16", "2014-09-01", "2014-10-01"])
PARAMS = dict(
    learning_rate=0.05, random_seed=42, thread_count=2, verbose=False, allow_writing_files=False
)
EXTRA_NAMES = {
    "hist_mean_starts_1h": "Среднее число стартов за час",
    "hist_mean_starts_4h": "Среднее число стартов за четыре часа",
    "hist_no_start_share_1h": "Доля дней без стартов за час",
    "hist_no_start_share_4h": "Доля дней без стартов за четыре часа",
    "hist_same_type_no_start_share_4h": "Доля сопоставимых дней без стартов за четыре часа",
    "hist_recent_no_start_share_4h": "Доля дней последней недели без стартов за четыре часа",
    "hist_mean_wait_min": "Среднее ожидание подключения, мин",
    "hist_median_wait_min": "Медиана ожидания подключения, мин",
    "hist_p90_wait_min": "90-й процентиль ожидания подключения, мин",
    "hist_same_type_mean_wait_min": "Среднее ожидание в сопоставимые дни, мин",
    "hist_recent_mean_wait_min": "Среднее ожидание за последнюю неделю, мин",
    "hist_recent_start_ratio": "Частота стартов за неделю относительно четырёх недель",
    "hist_starts_per_hour_before_gap": "Число стартов в час перед перерывом",
    "hist_last_start_age_min": "Давность последнего старта по сетке, мин",
    "hist_before_load_ratio": "Нагрузка перед перерывом относительно обычной",
    "hist_usual_load_4h": "Обычная нагрузка за четыре часа",
    "neighbor_starts_per_station_2h": "Среднее число стартов у соседа за два часа",
    "neighbor_start_ratio": "Частота стартов у соседей относительно обычной",
    "neighbor_load_ratio": "Нагрузка соседей относительно обычной",
    "neighbor_peak_load_ratio": "Максимальное отношение нагрузок у соседей",
    "neighbor_usual_load_vs_station": "Обычная нагрузка соседей относительно станции",
}


def save_config(path, config):
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_data(source, tower_dir, *, test):
    config = json.loads((source / "outage_feature_config.json").read_text(encoding="utf-8"))
    base = config["feature_columns"]
    # Октябрь и ноябрь открываем только после фиксации моделей и порога по сентябрю.
    comparison = ">=" if test else "<"
    data = pd.read_parquet(
        source / "outage_features.parquet", filters=[("alert_time", comparison, FOLDS[-1])]
    )
    if len(base) != 20 or list(data) != SERVICE_COLUMNS + base + [TARGET]:
        raise ValueError("Нужна исходная таблица из outage_features с 20 признаками")
    if data.isna().any().any() or data.duplicated(KEYS).any() or (data[TARGET] < 0).any():
        raise ValueError("Проверьте пропуски, дубли и целевое время")
    data = data.sort_values(["alert_time", "station_id"]).reset_index(drop=True)
    time = data.alert_time
    end = time + pd.to_timedelta((data[TARGET] * 60).round(), unit="s")
    split = np.select([time < FOLDS[-2], time < FOLDS[-1]], ["train", "val"], default="test")
    if (
        set(split) != ({"test"} if test else {"train", "val"})
        or (split != data.split).any()
        or ((split == "train") & (end >= FOLDS[-2])).any()
        or ((split == "val") & (end >= FOLDS[-1])).any()
    ):
        raise ValueError("Разбиение по времени нарушено или исход пересекает границу выборки")

    # В расчёт истории передаются только ключи. Для прогноза нужны лишь
    # прошедшие получасы, в том числе в сопоставимые часы прошлых дней.
    splits = ("train", "val", "test") if test else ("train", "val")
    extra = build_history(data[KEYS], tower_dir, splits=splits, gaps_path=source / GAPS_FILE)
    if list(extra) != list(EXTRA_NAMES) or not extra.index.equals(data.index):
        raise ValueError("Изменились состав или порядок исторических признаков")
    columns = base + list(extra)
    data = pd.concat([data, extra], axis=1)[SERVICE_COLUMNS + columns + [TARGET]]
    if not np.isfinite(data[columns + [TARGET]].to_numpy()).all():
        raise ValueError("В данных есть недопустимые числовые значения")

    return data, columns


def fit_classifier(features, minutes, long_minutes):
    classifier = CatBoostClassifier(loss_function="Logloss", depth=4, iterations=91, **PARAMS)
    return classifier.fit(features, (minutes >= long_minutes).astype(int))


def best_threshold(actual, scores):
    """Проверяем каждый различный порог. При одинаковом F1 оставляем больший."""
    if len(np.unique(actual)) != 2:
        raise ValueError("Для выбора порога требуются долгие и обычные перерывы")
    order = np.argsort(-scores)
    ordered = scores[order]
    hits = np.cumsum(np.asarray(actual)[order])
    # Все равные оценки попадают в одну группу, поскольку сравнение включает равенство.
    last = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    f1 = 2 * hits[last] / (hits[-1] + last + 1)
    return float(ordered[last[f1.argmax()]])


def fallback_threshold(data, columns, end):
    """Риск для старой схемы калибруем на четырёх окнах вне обучения."""
    labels, scores = [], []
    for start, stop in zip(FOLDS, FOLDS[1:]):
        train = data.loc[end < start]
        valid = data.loc[(data.alert_time >= start) & (end < stop)]
        boundary = float(train[TARGET].quantile(0.9))
        model = fit_classifier(train[columns], train[TARGET], boundary)
        labels.append(valid[TARGET].to_numpy() >= boundary)
        scores.append(model.predict_proba(valid[columns])[:, 1])
    return best_threshold(np.concatenate(labels), np.concatenate(scores))


def train_models(data, columns, folder, *, weighted=False, blend=False):
    """Для обучения берём только события с известным к сентябрю исходом."""
    train = data.loc[data.split == "train"]
    from .outage_experiment import split_validation

    val, _ = split_validation(data)
    x, y = train[columns], train[TARGET].to_numpy()
    long_minutes = float(np.quantile(y, 0.9))
    regressor = CatBoostRegressor(loss_function="MAE", depth=2, iterations=90, **PARAMS).fit(x, y)
    weight = 1.0
    if weighted:
        labels = (y >= long_minutes).astype(int)
        weight = float((labels == 0).sum() / labels.sum())
        classifier = CatBoostClassifier(loss_function="Logloss", depth=4, iterations=91,
                                        class_weights=[1., weight], **PARAMS).fit(x, labels)
    else:
        classifier = fit_classifier(x, y, long_minutes)
    shared = {
        "feature_columns": columns,
        "silence_minutes": 120,
        "long_threshold_minutes": long_minutes,
        "versions": {
            "Python": platform.python_version(),
            **{p: version(p) for p in ("catboost", "numpy", "pandas", "polars", "pyarrow")},
        },
    }
    folder.mkdir(parents=True, exist_ok=True)
    hazard = DiscreteHazard().fit(x, y)
    hazard.save_model(folder / "outage_hazard.cbm")
    settings = {
        **shared,
        "target": TARGET,
        "target_unit": "minutes",
        "model_params": regressor.get_params(),
        "method": "hazard_mean_blend" if blend else "mae_hazard_median",
        "hazard_model": "outage_hazard.cbm",
        "hazard_params": hazard.model.get_params(),
    }
    from .outage_prediction import corrected, raw_threshold

    threshold = best_threshold(
        val[TARGET].to_numpy() >= long_minutes, corrected(classifier.predict_proba(val[columns])[:, 1], weight)
    )

    # CatBoost использует строгое сравнение, в интерфейсе порог включён.
    classifier.set_probability_threshold(float(np.nextafter(raw_threshold(threshold, weight), 0.0)))
    regressor.save_model(str(folder / "outage_model.cbm"))
    classifier.save_model(str(folder / "outage_classifier.cbm"))
    save_config(folder / "outage_model_config.json", settings)
    save_config(
        folder / "outage_alert_config.json",
        {
            **shared,
            "target": "is_long_outage",
            "source_target": TARGET,
            "probability_threshold": threshold,
            "positive_weight": weight,
            "selection": {"split": "tune", "threshold_metric": "F1"},
            "time_model": "outage_model.cbm",
            "model_params": classifier.get_params(),
            "reason_settings": {
                "min_new_users": 1,
                "min_load_change": 0.0,
                "usual_starts_limit": 1.0,
            },
        },
    )
    return OutagePredictor(folder)


def evaluate(data, alerts, history, long_minutes):
    """Факт присоединяется по ключу только после построения всех прогнозов."""
    first = alerts.merge(data[KEYS + [TARGET]], on=KEYS, how="left", validate="1:1")
    if len(first) != len(data) or first[TARGET].isna().any():
        raise ValueError("Разные события для прогноза и оценки")
    rows = []
    for split, events in first.groupby("split"):
        actual = events[TARGET] >= long_minutes
        flags = events.is_long_alert
        tp = int((actual & flags).sum())
        error = events[MINUTES] - events[TARGET]
        rows.append(
            dict(
                split=split,
                method="initial",
                events=len(events),
                slices=len(events),
                mae=error.abs().mean(),
                rmse=np.sqrt((error**2).mean()),
                found=tp,
                missed=int(actual.sum()) - tp,
                false_alerts=int(flags.sum()) - tp,
                precision=tp / flags.sum() if flags.any() else 0,
                recall=tp / actual.sum() if actual.any() else 0,
                f1=2 * tp / (flags.sum() + actual.sum()) if flags.any() or actual.any() else 0,
            )
        )
        later = history.loc[
            history.status.isin(["open", "long_observed"]) & (history[ELAPSED] > 0)
        ].merge(
            events[KEYS + [MINUTES, TARGET]].rename(columns={MINUTES: "initial_minutes"}),
            on=KEYS,
            validate="m:1",
        )
        remaining = later[TARGET] - later[ELAPSED]
        if (remaining < 0).any() or later[MINUTES].isna().any():
            raise ValueError("Пропуск прогноза или срез после восстановления")
        countdown = (later.initial_minutes - later[ELAPSED]).clip(lower=0)
        for method, minutes in [("countdown", countdown), ("conditional", later[MINUTES])]:
            # Сначала усредняем ошибки внутри события. Длинные паузы не получают лишнего веса.
            error = minutes - remaining
            means = later.assign(ae=error.abs(), se=error**2).groupby(KEYS)[["ae", "se"]].mean()
            rows.append(
                dict(
                    split=split,
                    method=method,
                    events=len(means),
                    slices=len(later),
                    mae=means.ae.mean(),
                    rmse=np.sqrt(means.se.mean()),
                )
            )
    return pd.DataFrame(rows)


def package_dashboard(stage, archive):
    """Собрать модели, код и прогнозы для команды без исходных сессий и интерфейса."""
    verify_predictions(stage)
    files = [
        "README-outage.md",
        "requirements-outage.txt",
        "src/alerts.py",
        "src/outage_paths.py",
        "src/outage_prediction.py",
        "src/outage_hazard.py",
        "src/outage_history.py",
        "src/outage_sessions.py",
        "src/outage_observations.py",
        "src/outage_timeline.py",
        "src/outage_explanations.py",
        "src/outage_bundle.py",
        "src/train_outage.py",
    ]
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(ROOT / name, name)
        for name in [*BUNDLE_FILES, MANIFEST]:
            bundle.write(stage / name, name)


def train(source=OUTAGES_DIR, tower_dir=TOWER_DIR, raw_dir=RAW_DIR):
    # Действующую выгрузку заменяем после проверки всей истории во временной папке.
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        development, columns = prepare_data(source, tower_dir, test=False)
        predictor = train_models(development, columns, stage / MODELS)
        test, test_columns = prepare_data(source, tower_dir, test=True)
        if test_columns != columns:
            raise ValueError("Разный состав признаков при обучении и проверке")
        evaluation = pd.concat(
            [development.loc[development.split == "val"], test], ignore_index=True
        )
        candidates = pl.read_parquet(source / "outage_candidates.parquet")
        inputs = prepare_alert_inputs(evaluation.drop(columns=TARGET), candidates, columns)
        ages, observations = prepare_observations(
            inputs.select(KEYS).to_pandas(), tower_dir, raw_dir, gaps_path=source / GAPS_FILE
        )
        (stage / INPUTS).parent.mkdir(parents=True)
        inputs.with_columns(pl.Series(ages)).write_parquet(stage / INPUTS)
        observations.to_parquet(stage / OBSERVATIONS, index=False)
        history = refresh(stage)
        alerts = pd.read_parquet(stage / ALERTS)
        metrics = evaluate(
            evaluation, alerts, history.to_pandas(), predictor.settings["long_threshold_minutes"]
        )
        archive = stage / "outage_bundle.zip"
        package_dashboard(stage, archive)
        for file in [*BUNDLE_FILES, MANIFEST]:
            (ROOT / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / file, ROOT / file)
        metrics.to_csv(source / "outage_metrics.csv", index=False)
        shutil.copyfile(archive, source / archive.name)
        print(metrics.loc[metrics.split == "test"].round(5).to_string(index=False))
        print("Сигналов", len(alerts), "повышенного приоритета", alerts.is_long_alert.sum())
        print("Срезов", history.height)
        print("Комплект прогнозов", source / archive.name)


def verify_closures(data, slices):
    """Факт восстановления из целевой таблицы и наблюдения из XLSX считаются отдельно."""
    history = slices.merge(data[KEYS], on=KEYS, validate="m:1")
    evidence = history[["evidence_as_of", "as_of_time"]].explode("evidence_as_of")
    times = pd.to_datetime(evidence.evidence_as_of)
    if (times.isna().any() or (times > evidence.as_of_time).any()
            or not history.groupby(KEYS).is_high_priority.nunique().eq(1).all()):
        raise ValueError("Использованы будущие сведения или изменён приоритет")
    closed = history.loc[history.status == "closed", KEYS + ["as_of_time"]]
    compared = data.merge(closed, on=KEYS, validate="1:1", how="left")
    start = compared.alert_time + pd.to_timedelta((compared[TARGET] * 60).round(), unit="s")
    expected = start.dt.floor("30min") + pd.Timedelta(minutes=30)
    if not expected.eq(compared.as_of_time).all():
        raise ValueError("Срез закрытия не соответствует точному времени старта сессии")


def _evaluation_report(evaluation, stage, predictor):
    history = refresh(stage).to_pandas()
    alerts = pd.read_parquet(stage / ALERTS)
    if len(alerts) != 631 or len(history) != 3106:
        raise ValueError("Нарушена полнота таблиц простоев")
    limit = predictor.settings["long_threshold_minutes"]
    metrics = evaluate(evaluation, alerts, history, limit)
    test = evaluation.loc[evaluation.split == "test", KEYS + [TARGET]]
    verify_closures(test, history)
    events = alerts.merge(test, on=KEYS, validate="1:1")
    errors = events[MINUTES] - events[TARGET]
    long = events[TARGET] >= limit
    results = metrics.loc[metrics.split == "test"].set_index("method")
    if len(test) != 400 or tuple(results.loc["conditional", ["events", "slices"]]) != (268, 1195):
        raise ValueError("Неполная проверка первичных сигналов или обновлений")
    metrics.to_csv(stage / "outage_metrics.csv", index=False)
    test.to_parquet(stage / "outcomes.parquet", index=False)
    summary = json.loads(results.to_json(orient="index", double_precision=14))
    summary["initial"].update(
        long_mae=errors[long].abs().mean(), other_mae=errors[~long].abs().mean(),
        underestimated=float((errors < 0).mean()), tn=int((~long & ~events.is_long_alert).sum()),
        high=int(events.is_long_alert.sum()))
    return summary


def evaluate_selection(selection, output, source, tower_dir, raw_dir):
    """Один набор входов для сравнения без подбора параметров и вызова fit."""
    from scripts.freeze_models import read_selection
    from .outage_experiment import development
    from .outage_paths import NOTEBOOK_DIR

    info, selected = read_selection(selection)
    data, columns = development(source, tower_dir)
    test, test_columns = prepare_data(source, tower_dir, test=True)
    if columns != test_columns:
        raise ValueError("Разные признаки разработки и теста")
    evaluation = pd.concat([data.loc[data.split == "val"], test], ignore_index=True)
    candidates = pl.read_parquet(source / "outage_candidates.parquet")
    inputs = prepare_alert_inputs(evaluation.drop(columns=TARGET), candidates, columns)
    ages, observations = prepare_observations(
        inputs.select(KEYS).to_pandas(), tower_dir, raw_dir, gaps_path=source / GAPS_FILE
    )
    changed = any(info["tasks"][task]["accepted"] for task in ("outage_time", "outage_priority"))
    versions = {"selected": (selected, output)}
    if changed and selection.parent.name != "config":
        versions["saved"] = (output.parent / "reference", output.parent / "outage_saved")
    comparison = {}
    for name, (root, stage) in versions.items():
        (stage / MODELS).mkdir(parents=True, exist_ok=True)
        for file in BUNDLE_FILES:
            if file.parent == MODELS:
                shutil.copyfile(root / file, stage / file)
        predictor = OutagePredictor(stage / MODELS)
        if predictor.feature_columns != columns:
            raise ValueError("Входы не соответствуют выбранной версии")
        (stage / INPUTS).parent.mkdir(parents=True, exist_ok=True)
        inputs.with_columns(pl.Series(ages)).write_parquet(stage / INPUTS)
        observations.to_parquet(stage / OBSERVATIONS, index=False)
        comparison[name] = _evaluation_report(evaluation, stage, predictor)
        verify_predictions(stage)
    if not changed:
        comparison["saved"] = comparison["selected"]
    if "saved" in comparison:
        saved = comparison["saved"]
        row = saved["initial"]
        matrix = [row[k] for k in ("found", "false_alerts", "missed", "tn")]
        errors = [row["mae"], row["long_mae"], saved["conditional"]["rmse"], saved["countdown"]["rmse"]]
        if matrix != [24, 57, 16, 303] or [round(x, 2) for x in errors] != [78.45, 388.06, 94.82, 114.19]:
            raise ValueError(f"Исходные метрики не совпали с поставкой {matrix}, {errors}")
    path = output.parent / "test-comparison.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous["outage"] = comparison
    path.write_text(json.dumps(previous, indent=2, ensure_ascii=False))
    NOTEBOOK_DIR.mkdir(exist_ok=True, parents=True)
    pl.from_pandas(evaluation).drop(TARGET).write_parquet(NOTEBOOK_DIR / "outage_features.parquet")
    shutil.copyfile(output / ALERTS, NOTEBOOK_DIR / ALERTS.name)
    first = pl.read_parquet(output / "data/processed/outage_updates.parquet").filter(
        pl.col("as_of_time") == pl.col("alert_time"))
    first.select(*KEYS, MINUTES).join(inputs.select(*KEYS, "split"), on=KEYS, validate="1:1").write_parquet(
        NOTEBOOK_DIR / "outage_predictions.parquet")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTAGES_DIR, help="Результаты ноутбуков")
    parser.add_argument("--tower-dir", type=Path, default=TOWER_DIR, help="Агрегаты по 30 минутам")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Исходные XLSX сессий")
    parser.add_argument("--selection", type=Path, help="Согласованная версия моделей")
    parser.add_argument("--output-dir", type=Path, help="Отдельный каталог проверки")
    args = parser.parse_args()
    if bool(args.selection) != bool(args.output_dir):
        parser.error("Параметры --selection и --output-dir нужны вместе")
    if args.selection:
        evaluate_selection(args.selection, args.output_dir, args.input_dir, args.tower_dir, args.raw_dir)
    else:
        train(args.input_dir, args.tower_dir, args.raw_dir)
