"""Проверка всех источников, подготовка и установка согласованной поставки."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from polars.testing import assert_frame_equal

from . import prepare_integration as integration
from .freeze_models import digest, read_selection
from .prepare_integration import DASH, DATA, PROFILES, ROOT, SAMPLES, SUMMARY, check_original

JUNE = Path("reports/anomalies")
ANOMALIES = ["anomaly_summary.json", "june_period_comparison.csv", "thresholds.json",
             "threshold_sensitivity.csv", "examples.parquet", "changed_flags.parquet",
             "excluded_train.parquet", "june_holdout_scores.parquet"]
MODEL = Path("models/anomaly/isolation_forest_filtered.joblib")
MANIFEST = Path("outage_manifest.json")
ALERTS = ["outage_alerts.parquet", "outage_updates.parquet"]


def inventory(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def install(stage: Path, destination: Path, expected: dict) -> list[str]:
    """Проверить последний файл до записи первого и восстановить старые при ошибке."""
    if not expected or inventory(stage) != expected:
        raise ValueError("Проверяемая сборка изменилась")
    pending = []
    for name in expected:
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()) or path.is_symlink():
            raise ValueError(f"Недопустимый путь {path}")
        if path.exists():
            if digest(path) == expected[name]:
                continue
            check_original(path.relative_to(destination))
        pending.append(name)
    if not pending:
        return []
    with TemporaryDirectory(dir=destination) as folder:
        temporary = Path(folder)
        for name in pending:
            new = temporary / "new" / name
            new.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(stage / name, new)
            if digest(new) != expected[name]:
                raise ValueError(f"Изменилась копия {name}")
            old = destination / name
            if old.exists():
                backup = temporary / "old" / name
                backup.parent.mkdir(exist_ok=True, parents=True)
                os.link(old, backup)
        written = []
        try:
            for name in pending:
                path = destination / name
                path.parent.mkdir(exist_ok=True, parents=True)
                (temporary / "new" / name).replace(path)
                written.append(name)
            for name, sha in expected.items():
                if digest(destination / name) != sha:
                    raise ValueError(f"После установки изменён {name}")
        except BaseException:
            for name in reversed(written):
                backup = temporary / "old" / name
                if backup.exists():
                    os.replace(backup, destination / name)
                else:
                    (destination / name).unlink()
            raise
    return pending


def check_june(folder: Path):
    summary = json.loads((folder / "anomaly_summary.json").read_text())
    rows = pl.read_parquet(folder / "june_holdout_scores.parquet")
    comparison = pl.read_csv(folder / "june_period_comparison.csv")
    flags = ["legacy_rule", "if_flag", "fast_move", "rare_route", "frequent_switch", "unusual_duration"]
    if (len(rows) != 871961 or rows["event_key"].n_unique() != len(rows)
            or len(comparison) != 12 or summary["train"] != 105491):
        raise ValueError("Нарушена полнота отчёта за июнь")
    for start, count in [("2014-06-10", 76191), ("2014-06-16", 188487)]:
        period = rows.filter((pl.col("start_time").dt.day() < 16) == (start == "2014-06-10"))
        unique = period.select(pl.any_horizontal(flags).sum()).item()
        if unique != summary[start]["unique_flags"]:
            raise ValueError("Дублирование сигналов")
        for reason in flags:
            line = comparison.filter((pl.col("reason") == reason) & (pl.col("period") == start))
            key = "duration_known_at" if reason == "unusual_duration" else "movement_known_at"
            total, eligible = period[key].count(), period[reason].count()
            n = int(period[reason].sum())
            expected = dict(total=total, flags=n, eligible=eligible, missing=total - eligible,
                            share=n / total, coverage=eligible / total)
            if (not integration.same_metrics(summary[start][reason], expected)
                    or not integration.same_metrics(line.select(list(expected)).row(0, named=True), expected)
                    or (key == "movement_known_at" and total != count)):
                raise ValueError(f"Не совпали показатели {start}/{reason}")
    if (len(pl.read_parquet(folder / "changed_flags.parquet")) != summary["changed_if"]
            or len(pl.read_parquet(folder / "excluded_train.parquet")) != 237
            or pl.read_parquet(folder / "examples.parquet").is_empty()
            or pl.read_csv(folder / "threshold_sensitivity.csv").is_empty()):
        raise ValueError("Неполная проверка порогов")


def same_table(path: Path, reference: Path, keys: list[str]):
    try:
        assert_frame_equal(pl.read_parquet(path).sort(keys), pl.read_parquet(reference).sort(keys),
                           check_exact=True)
    except AssertionError as error:
        raise ValueError(f"Не совпадают значения {path}") from error


def verify_forest(source, target):
    check_original(target)
    if digest(source) != digest(target):
        raise ValueError("Вес Isolation Forest отличается от принятого")


def is_replay():
    """Первое обновление завершается коммитом. До него проверяем исходную опись."""
    return subprocess.run(["git", "cat-file", "-e", "HEAD:config/selection.json"],
                          cwd=ROOT, capture_output=True).returncode == 0


def stage_dashboard(audit: Path, destination: Path, *, behavior_python=None, outage_python=None) -> Path:
    """Сборка не меняет дашборд. Каталог для проверки содержит и внутренние файлы №5."""
    replay = is_replay()
    selection = ROOT / "config/selection.json" if replay else audit / "selected/selection.json"
    info, selected = read_selection(selection)
    if replay:
        check_original(Path("config/selection.json"))
    sources = {Path("config/selection.json"): selection}
    for choice in info["tasks"].values():
        for key in choice["files"]:
            sources[Path(key)] = selected / key

    integration.check_behavior(behavior_python or os.environ["P1"])
    export = Path("user_behavior/reports/predictions/dashboard")
    for name in [Path(SUMMARY), *SAMPLES]:
        target = DASH / "reports" / name
        if replay:
            check_original(target)
            if name in SAMPLES:
                same_table(export / name, target, ["user_id", "start_time"])
            elif digest(export / name) != digest(target):
                raise ValueError("Сводка №1 не воспроизведена")
        sources[target] = target if replay else export / name

    integration.load_pairs(True, upgrade=not replay)
    # Справочник нужен и при запуске из одного каталога dashboard.
    station_file = DASH / "examples" / integration.MAPPING
    integration.mapping(station_file)
    sources[station_file] = station_file
    for name in integration.LOAD_FILES:
        sources[DASH / name] = name
    profiles, metrics = integration.check_cluster_reports()
    assignments = DATA / "user_clusters.parquet"
    integration.check_assignments(assignments, profiles, metrics)
    sources[DASH / assignments] = assignments
    for name in integration.CLUSTERS:
        sources[DASH / PROFILES / name] = PROFILES / name

    june = audit / "june"
    check_june(june)
    sources[DASH / MODEL] = june / "isolation_forest.joblib"
    if replay:
        verify_forest(sources[DASH / MODEL], DASH / MODEL)
    for name in ANOMALIES:
        target = DASH / JUNE / name
        if replay:
            check_original(target)
            if name.endswith(".parquet"):
                keys = ["period", "reason", "marked", "value"] if name == "examples.parquet" else ["event_key"]
                same_table(june / name, target, keys)
            elif digest(june / name) != digest(target):
                raise ValueError(f"Изменён июньский отчёт {name}")
        sources[target] = target if replay else june / name

    outage = audit / "outage"
    subprocess.run([outage_python or os.environ["P5"], "-c",
                    "from src.outage_bundle import verify_predictions; from pathlib import Path; "
                    "import sys; verify_predictions(Path(sys.argv[1]))", str(outage)], cwd=ROOT, check=True)
    manifest = json.loads((outage / DATA / MANIFEST).read_text())
    if (manifest["events"], manifest["updates"]) != (631, 3106):
        raise ValueError("Неполная выгрузка №5")
    for name, sha in manifest["sha256"].items():
        if Path(name).parent == DATA:
            sources[Path(name)] = outage / name
        elif digest(sources[Path(name)]) != sha:
            raise ValueError(f"Версия модели №5 не совпала {name}")
    sources[DATA / MANIFEST] = outage / DATA / MANIFEST
    public = {**manifest, "sha256": {}}
    for name in ALERTS:
        target = integration.OUTAGES / name
        source = outage / DATA / name
        if replay:
            check_original(target)
            same_table(source, target, ["station_id", "alert_time"] + (["as_of_time"] if "updates" in name else []))
            source = target
        sources[target] = source
        public["sha256"][name] = digest(source)

    with TemporaryDirectory(dir=audit) as tmp:
        stage = Path(tmp)
        for name, source in sources.items():
            target = stage / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, target)
            if digest(target) != digest(source):
                raise ValueError(f"Повреждена копия {name}")
        public_file = stage / integration.OUTAGES / MANIFEST
        public_file.write_text(json.dumps(public, indent=2) + "\n")
        if replay:
            check_original(integration.OUTAGES / MANIFEST)
            if json.loads((integration.OUTAGES / MANIFEST).read_text()) != public:
                raise ValueError("Не совпал манифест приложения")
        expected = inventory(stage)
        if destination.exists():
            if inventory(destination) != expected:
                raise ValueError("Входы или проверенная сборка изменились")
        else:
            stage.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--behavior-python", required=True)
    parser.add_argument("--outage-python", required=True)
    parser.add_argument("--reviewed-sha", help="SHA-256 проверенной описи для первого обновления")
    args = parser.parse_args()
    audit = args.audit.resolve()
    os.chdir(ROOT)
    stage = stage_dashboard(audit, audit / "staged", behavior_python=args.behavior_python,
                            outage_python=args.outage_python)
    expected = inventory(stage)
    manifest = audit / "staged.json"
    if manifest.exists() and json.loads(manifest.read_text()) != expected:
        raise ValueError("Изменена опись сборки")
    if not manifest.exists():
        manifest.write_text(json.dumps(expected, indent=2) + "\n")
    print("Сверено файлов", len(expected), "SHA-256 описи", digest(manifest))
    if args.reviewed_sha:
        branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        if branch != "release/mts-final" or args.reviewed_sha != digest(manifest):
            raise ValueError("Другая ветка или версия описи")
    elif not is_replay():
        return
    print("Записано файлов", len(install(stage, ROOT, expected)))


if __name__ == "__main__":
    main()
