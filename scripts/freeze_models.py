"""Зафиксировать четыре решения, сверив прогнозы, рецепт и файлы до публикации."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .compare_candidates import decide
from .validation_windows import PROTOCOL, load_protocol

COMPONENTS = {
    "duration": (Path("user_behavior/models/duration"),
                 ["duration_model_config.json", "best_duration_model.cbm", "duration_rmse.cbm"]),
    "station": (Path("user_behavior/models/next_station"),
                ["station_model_config.json", "station_ranking_model.cbm", "change_model.cbm",
                 "favorite_candidates.parquet", "personal_candidates.parquet", "general_candidates.parquet"]),
    "outage_time": (Path("models/outage"),
                    ["outage_model_config.json", "outage_model.cbm", "outage_hazard.cbm"]),
    "outage_priority": (Path("models/outage"), ["outage_alert_config.json", "outage_classifier.cbm"]),
}
OPTIONAL = {"duration_rmse.cbm", "change_model.cbm"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_selection(path: Path) -> tuple[dict, Path]:
    """Установленная и экспериментальная поставки имеют одинаковые относительные пути."""
    root = path.parent.parent if path.parent.name == "config" else path.parent
    info = json.loads(path.read_text())
    if info["protocol_sha256"] != digest(PROTOCOL) or set(info["tasks"]) != set(COMPONENTS):
        raise ValueError("Несовместимый протокол или неполный выбор")
    for task, (relative, names) in COMPONENTS.items():
        choice = info["tasks"][task]
        expected = {str(relative / n) for n in names
                    if choice["selected"] == "candidate" or n not in OPTIONAL}
        if set(choice["files"]) != expected:
            raise ValueError(f"Неполный комплект {task}")
        for name, sha in choice["files"].items():
            if digest(root / name) != sha:
                raise ValueError(f"Изменён файл {name}")
    return info, root


def freeze(audit: Path, destination: Path) -> Path:
    protocol = load_protocol(audit)
    locked = digest(PROTOCOL)
    index = json.loads((audit / "reference/sha256.json").read_text())
    tasks, copies = {}, {}
    for task, (relative, names) in COMPONENTS.items():
        folder = audit / task
        rows, experiment = folder / "confirm.parquet", folder / "experiment.json"
        decision = json.loads((folder / "decision.json").read_text())
        expected = decide(task, pl.read_parquet(rows), protocol)
        expected.update(protocol_sha256=locked, confirm_sha256=digest(rows),
                        experiment_sha256=digest(experiment))
        if decision != expected:
            raise ValueError(f"Не совпадает решение, протокол или вход {task}")
        recipe = json.loads(experiment.read_text())
        role = decision["selected"]
        files = {}
        for variant in ["saved", "candidate"]:
            source = (audit / "reference" / relative if variant == "saved" else
                      audit / ("outage_versions" if task.startswith("outage") else task) / variant)
            for name in names:
                if variant == "saved" and name in OPTIONAL:
                    continue
                path = source / name
                key = str(relative / name)
                sha = recipe[variant][name]
                if (not path.is_file() or digest(path) != sha
                        or (variant == "saved" and index.get(key) != sha)):
                    raise ValueError(f"Не совпадает версия {variant}/{name}")
                if name == "outage_alert_config.json":
                    config = json.loads(path.read_text())
                    if (config["probability_threshold"] != recipe["thresholds"][variant]
                            or (variant == "candidate" and config["positive_weight"] != recipe["positive_weight"])):
                        raise ValueError("Порог или вес другой версии")
                if name == "duration_model_config.json" and variant == "candidate":
                    if json.loads(path.read_text())["rmse_weight"] != recipe["weight"]:
                        raise ValueError("Изменился вес смеси")
                if variant == role:
                    copies[key], files[key] = path, sha
        method = protocol["tasks"][task]["candidate"] if role == "candidate" else "aa8cb72"
        tasks[task] = decision | dict(files=files, method=method, recipe=recipe)
    selection = dict(protocol_sha256=locked, tasks=tasks)
    if destination.exists():
        info, _ = read_selection(destination / "selection.json")
        if info != selection:
            raise ValueError("Выбор уже зафиксирован для другого комплекта")
    else:
        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "selected"
            for name, file in copies.items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
            path = stage / "selection.json"
            path.write_text(json.dumps(selection, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            read_selection(path)
            stage.rename(destination)
    return destination / "selection.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    audit = parser.parse_args().audit
    print(freeze(audit, audit / "selected"))
