"""Два независимых эксперимента v1, доступ к октябрю и ноябрю закрыт."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from scripts.compare_candidates import VERSIONS, pair_predictions
from scripts.validation_windows import WINDOWS, load_protocol
from .outage_paths import MODEL_DIR, OUTAGES_DIR, TOWER_DIR
from .outage_prediction import KEYS, OutagePredictor
from .train_outage import TARGET, prepare_data, train_models

# Отсортированные ключи и 41 вход в проверенном комплекте aa8cb72 за сентябрь.
SEPTEMBER_SHA = "a93ddb9ded43f9512f7358526e435c1cc37471ab0ffbff5fc9d7de8eaac8000f"
COMPONENTS = {
    "outage_time": ["outage_model.cbm", "outage_hazard.cbm", "outage_model_config.json"],
    "outage_priority": ["outage_classifier.cbm", "outage_alert_config.json"],
}


def development(source: Path, tower_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Сверить состав и значения входов до обращения к готовым моделям."""
    data, columns = prepare_data(source, tower_dir, test=False)
    inputs = data.loc[data.split == "val", KEYS + columns].sort_values(KEYS)
    raw = inputs.to_csv(index=False, float_format="%.12g", date_format="%Y-%m-%dT%H:%M:%S").encode()
    if (len(inputs) != 231 or len(columns) != 41 or inputs.duplicated(KEYS).any()
            or hashlib.sha256(raw).hexdigest() != SEPTEMBER_SHA):
        raise ValueError("Изменились сентябрьские ключи или признаки поставки")
    return data, columns


def split_validation(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Не допустить исходы за границей настройки или подтверждения."""
    val = data.loc[data.split == "val"]
    end = val.alert_time + pd.to_timedelta((val[TARGET] * 60).round(), unit="s")
    parts = []
    for name in ("tune", "confirm"):
        left, right = WINDOWS[name]
        parts.append(val.loc[(val.alert_time >= left) & (end < right) & (end >= val.alert_time)])
    return parts[0], parts[1]


def fit_versions(data, columns, folder):
    """Порог подбирается без единого наблюдения из подтверждения."""
    tune, _ = split_validation(data)
    train = data.loc[data.split == "train"]
    development_set = pd.concat([train, tune], ignore_index=True)
    refit = train_models(development_set, columns, folder / "refit")
    candidate = train_models(development_set, columns, folder / "candidate",
                             weighted=True, blend=True)
    return refit, candidate


def run_experiments(source: Path, tower_dir: Path, audit: Path) -> None:
    """Сформировать входы для двух сравнений на одних 124 событиях."""
    load_protocol(audit)
    data, columns = development(source, tower_dir)
    tune, confirm = split_validation(data)
    train = data.loc[data.split == "train"]
    limit = float(train[TARGET].quantile(.9))
    if (len(train), len(tune), len(confirm)) != (634, 107, 124) or not np.isclose(limit, 253.623333):
        raise ValueError("Изменился состав выборок или порог долгого ожидания")
    work = audit / "outage_versions"
    saved = OutagePredictor()
    refit, candidate = fit_versions(data, columns, work)
    models = [saved, refit, candidate]
    if any(m.feature_columns != columns or not np.isclose(m.settings["long_threshold_minutes"], limit)
           for m in models):
        raise ValueError("Несопоставимые входы моделей v1")
    inputs = confirm.drop(columns=TARGET)
    outcome = confirm.alert_time + pd.to_timedelta((confirm[TARGET] * 60).round(), unit="s")
    events = pd.DataFrame({
        "event_key": confirm.station_id.astype(str) + "/" + confirm.alert_time.astype(str),
        "group_id": confirm.station_id, "start": confirm.alert_time, "known_at": outcome,
        "slice": confirm[TARGET] >= limit, "actual": confirm[TARGET],
    })
    for task, names in COMPONENTS.items():
        folder = audit / task
        folder.mkdir(exist_ok=True)
        priority = task == "outage_priority"
        base = pl.from_pandas(events)
        if priority:
            base = base.with_columns(pl.col("slice").cast(pl.UInt8).alias("actual"))
        predictions = []
        for name, predictor in zip(VERSIONS, models):
            result = predictor.predict(inputs)
            if not np.array_equal(result[KEYS].to_numpy(), inputs[KEYS].to_numpy()):
                raise ValueError("Порядок сигналов не совпал с входом")
            if priority:
                part = base.with_columns(
                    pl.Series(name, result.long_outage_probability.to_numpy()),
                    pl.lit(predictor.threshold).alias(name + "_threshold"),
                )
            else:
                part = base.with_columns(pl.Series(name, result.predicted_remaining_minutes.to_numpy()))
            predictions.append(part)
        rows = pair_predictions(base, *predictions)
        rows.write_parquet(folder / "confirm.parquet")
        metadata = dict(input_sha256=SEPTEMBER_SHA, sizes=dict(train=634, tune=107, confirm=124),
                        long_minutes=limit, positive_weight=candidate.weight,
                        thresholds={k: m.threshold for k, m in zip(VERSIONS, models)},
                        versions=candidate.settings["versions"])
        for name, path in zip(VERSIONS, [MODEL_DIR, work / "refit", work / "candidate"]):
            metadata[name] = {file: hashlib.sha256((path / file).read_bytes()).hexdigest()
                              for file in names}
        (folder / "experiment.json").write_text(json.dumps(metadata, indent=2))
        print(task, metadata["sizes"], "долгих", rows["slice"].sum(),
              "станций", rows.filter(pl.col("slice"))["group_id"].n_unique())


def read_report(audit: Path, task: str):
    """Без выбора модели доступны только сохранённые результаты сентября."""
    from .outage_bundle import ALERTS, UPDATES, verify_bundle

    selection = os.environ.get("MTS_SELECTION")
    if not selection:
        folder = audit / task
        report = json.loads((folder / "decision.json").read_text())
        report["recipe"] = json.loads((folder / "experiment.json").read_text())
        return report, None

    report = json.loads(Path(selection).read_text())["tasks"][task]
    results = audit / "outage"
    manifest = verify_bundle(results)
    for name, digest in report["files"].items():
        if manifest["sha256"].get(name) != digest:
            raise ValueError(f"В отчёте другая версия {name}")
    initial = pd.read_parquet(results / ALERTS)
    actual = pd.read_parquet(results / "outcomes.parquet")
    events = initial.loc[initial.split == "test"].merge(actual, on=KEYS, validate="1:1")
    history = pd.read_parquet(results / UPDATES).merge(events[KEYS], on=KEYS, validate="m:1")
    scores = pd.read_csv(results / "outage_metrics.csv")
    return report, (events, history.sort_values(KEYS + ["as_of_time"]), scores.loc[scores.split == "test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    run_experiments(OUTAGES_DIR, TOWER_DIR, parser.parse_args().audit)
