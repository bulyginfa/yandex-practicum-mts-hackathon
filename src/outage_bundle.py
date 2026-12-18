"""Подготовка, сверка и чтение истории перерывов для Dashboard."""

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from polars.testing import assert_frame_equal

from .alerts import DETAIL_COLUMNS
from .outage_explanations import FLAGS, SIGNAL_FIELDS, TIMELINE_FIELDS
from .outage_paths import DATA, MODELS, ROOT
from .outage_prediction import KEYS, SERVICE_COLUMNS
from .outage_timeline import EVIDENCE, UPDATE_KEYS, VERSION, forecast

INPUTS = DATA / "outage_alert_inputs.parquet"
OBSERVATIONS = DATA / "outage_observations.parquet"
ALERTS = DATA / "outage_alerts.parquet"
UPDATES = DATA / "outage_updates.parquet"
MANIFEST = DATA / "outage_manifest.json"
MODEL_FILES = [
    MODELS / name
    for name in (
        "outage_alert_config.json",
        "outage_model_config.json",
        "outage_model.cbm",
        "outage_hazard.cbm",
        "outage_classifier.cbm",
    )
]
BUNDLE_FILES = [INPUTS, OBSERVATIONS, ALERTS, UPDATES, *MODEL_FILES]
FIELDS = [*TIMELINE_FIELDS, *SIGNAL_FIELDS, *FLAGS, "reason_codes", "evidence_as_of", "reason"]


def public_table(frame):
    """Исключить поля, по которым можно узнать исход или идентификатор абонента."""
    return frame.select([name for name in FIELDS if name in frame.columns])


def _hash(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_manifest(path, events, updates):
    info = {
        "model_version": VERSION,
        "events": events,
        "updates": updates,
        "sha256": {file.as_posix(): _hash(path / file) for file in BUNDLE_FILES},
    }
    (path / MANIFEST).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def verify_bundle(path, files=BUNDLE_FILES):
    if not (path / MANIFEST).is_file():
        raise FileNotFoundError(
            f"Нет {path / MANIFEST}. Перенесите data/processed и models/outage "
            "из одного outage_bundle.zip или соберите их по инструкции в README-outage.md."
        )
    info = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    if info["model_version"] != VERSION:
        raise ValueError("Нужен комплект с первичным прогнозом v1 и пересчётом v2")
    if set(files) == set(BUNDLE_FILES) and set(info["sha256"]) != {p.as_posix() for p in BUNDLE_FILES}:
        raise ValueError("Для внутреннего комплекта нужны ровно девять относительных путей")
    for name in files:
        file = path / name
        if not file.is_file() or _hash(file) != info["sha256"].get(name.as_posix()):
            raise ValueError(f"Изменён файл комплекта {name}")
    return info


def load_updates(
    path: Path, station_id: int | None, as_of_time: datetime, *, independent: bool = False
) -> pl.DataFrame:
    """Вернуть только срезы, доступные к выбранному времени на станции или во всей сети."""
    path = Path(path)
    # Явный путь к таблице допустим только внутри data/processed комплекта.
    if path.name == UPDATES.name:
        if path.parts[-len(UPDATES.parts) :] != UPDATES.parts:
            raise ValueError(f"Ожидается путь к {UPDATES} внутри комплекта")
        path = path.parents[len(DATA.parts)]
    verify_bundle(path, [UPDATES])
    data = pl.scan_parquet(path / UPDATES)
    if set(data.collect_schema().names()) != set(FIELDS):
        raise ValueError("Неверный состав полей истории")
    data = data.filter(pl.col("as_of_time") <= as_of_time)
    if independent:
        data = data.filter(pl.col("alert_time") >= datetime(2014, 10, 1))
    if station_id is not None:
        data = data.filter(pl.col("station_id") == station_id)
    rows = data.sort(UPDATE_KEYS).collect()
    if rows["model_version"].null_count() or not (rows["model_version"] == VERSION).all():
        raise ValueError("Смешаны версии истории")
    return rows


def recalculate(path):
    """Для автономного пересчёта достаточно входов на момент сигнала и наблюдений."""
    models = path / MODELS
    config = json.loads((models / "outage_alert_config.json").read_text(encoding="utf-8"))
    columns = SERVICE_COLUMNS + config["feature_columns"] + DETAIL_COLUMNS + ["exact_age_minutes"]
    inputs = pl.read_parquet(path / INPUTS)
    observations = pl.read_parquet(path / OBSERVATIONS)
    if inputs.columns != columns or observations.columns != [*UPDATE_KEYS, "status", *EVIDENCE]:
        raise ValueError("Неверная схема подготовленных входов")
    alerts, history = forecast(inputs, observations, model_dir=models)
    updates = public_table(pl.from_pandas(history))
    first = updates.filter(pl.col("alert_time") == pl.col("as_of_time"))
    # Проверяем также привязку к паре станция-время при различном порядке событий.
    fields = [*KEYS, "predicted_remaining_minutes", "long_outage_probability", "is_long_alert"]
    assert_frame_equal(
        first.rename({"is_high_priority": "is_long_alert"}).select(fields).sort(KEYS),
        alerts.select(fields).sort(KEYS),
        check_exact=True,
    )
    return alerts, updates


def refresh(path):
    """Пересчитать обе таблицы одним комплектом моделей и связать их контрольными суммами."""
    alerts, updates = recalculate(path)
    alerts.write_parquet(path / ALERTS)
    updates.write_parquet(path / UPDATES)
    write_manifest(path, alerts.height, updates.height)
    return updates


def verify_predictions(path):
    info = verify_bundle(path)
    alerts, updates = recalculate(path)
    for name, result in [(ALERTS, alerts), (UPDATES, updates)]:
        assert_frame_equal(pl.read_parquet(path / name), result, check_exact=True)
    if (alerts.height, updates.height) != (info["events"], info["updates"]):
        raise ValueError("Число событий или срезов не совпадает с манифестом")
    return updates.height


def deliver_reports(path: Path, destination: Path):
    """Передать таблицы, сверив комплект №5 и зафиксированный манифест приложения."""
    source = verify_bundle(path)
    reports = (ALERTS, UPDATES)
    manifest_path = destination / MANIFEST.name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest["sha256"]
    if set(hashes) != {report.name for report in reports}:
        raise ValueError(f"{manifest_path}: ожидаются имена двух таблиц приложения")
    for field in ("model_version", "events", "updates"):
        if source[field] != manifest.get(field):
            raise ValueError(f"{manifest_path}: не совпало поле {field}")

    # Проверяем весь комплект до установки первой таблицы.
    with TemporaryDirectory(dir=destination) as folder:
        staged = Path(folder)
        for report in reports:
            name = report.name
            if hashes[name] != source["sha256"][report.as_posix()]:
                raise ValueError(f"{name}: различаются SHA-256 в манифестах")
            target = destination / name
            if target.exists():
                if _hash(target) != hashes[name]:
                    raise ValueError(f"{target}: неверная SHA-256")
                continue
            shutil.copyfile(path / report, staged / name)
            if _hash(staged / name) != hashes[name]:
                raise ValueError(f"{name}: неверная SHA-256 скопированной таблицы")
        for file in staged.iterdir():
            try:
                (destination / file.name).hardlink_to(file)
            except FileExistsError:
                # Параллельная передача могла первой установить проверенную копию.
                pass
        for report in reports:
            if _hash(destination / report.name) != hashes[report.name]:
                raise ValueError(f"{destination / report.name}: неверная SHA-256 после передачи")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT, help="Корень комплекта Dashboard")
    parser.add_argument("--refresh", action="store_true", help="Заново выгрузить прогнозы")
    parser.add_argument("--dashboard-dir", type=Path, help="Каталог отчётов с манифестом приложения")
    args = parser.parse_args()
    try:
        if args.refresh:
            refresh(args.bundle)
        print("Сверены первые сигналы и история. Всего срезов", verify_predictions(args.bundle))
        if args.dashboard_dir:
            deliver_reports(args.bundle, args.dashboard_dir)
            print("Сверены SHA-256 двух таблиц в", args.dashboard_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
