"""Проверка и передача данных в чистом клоне интеграционной ветки."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import polars as pl
from PIL import Image
from polars.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/processed")
BEHAVIOR = Path("user_behavior")
DASH = Path("dashboard")
HISTORY = Path("tower_load")
MAPPING = "station_mapping.parquet"
GAPS = "network_event_gaps.parquet"
ARCHIVE = "Shanghai-Telcome-Six-Months-DataSet"
ZIP_SHA = "2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb"
LOAD_FILES = [
    Path("src/tower_load.py"),
    Path("requirements-tower-load.txt"),
    *(Path("models/tower_load") / name for name in (
        "lightgbm_tower_load.txt", "feature_config.json", "model_metadata.json", "metrics.json"
    )),
]
SUMMARY = "user_behavior_final_summary.json"
SAMPLES = [Path(f"predictions/{name}_test_predictions.parquet") for name in ("duration", "station")]
PROFILES = Path("reports/user_clustering")
CLUSTERS = ["cluster_profiles_median.csv", "clustering_final_metrics.json", "figures/clusters_pca.png"]
OUTAGES = DASH / "reports/outages"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original(path):
    """Эталон из коммита, независимо от изменений в рабочей копии и индексе."""
    return subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"], cwd=ROOT)


def check_original(path):
    if digest(path) != hashlib.sha256(original(path)).hexdigest():
        raise ValueError(f"{path}: SHA-256 отличается от поставки из Git")


def deliver(pairs, *, update=False, before_copy=None):
    """Сначала проверить весь набор и копии, только затем заменять файлы."""
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        pending = []
        for source, target in pairs:
            checksum = digest(source)
            if target.exists():
                if digest(target) == checksum:
                    continue
                if not update:
                    raise ValueError(f"{target}: SHA-256 не совпадает с {source}")
                check_original(target)
            staged = Path(tmp) / str(len(pending))
            shutil.copyfile(source, staged)
            if digest(staged) != checksum:
                raise ValueError(f"{source}: изменилась SHA-256 при копировании")
            pending.append((staged, target))
        if before_copy:
            before_copy()
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
    for source, target in pairs:
        if digest(source) != digest(target):
            raise ValueError(f"{target}: ошибка передачи из {source}")
    print(f"Сверено пар файлов {len(pairs)}, записано {len(pending)}")


def raw():
    archive = BEHAVIOR / "data/raw" / f"{ARCHIVE}.zip"
    if digest(archive) != ZIP_SHA:
        raise ValueError(f"{archive}: неверная SHA-256 архива")
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as tmp:
        source.extractall(tmp)
        files = sorted(Path(tmp).glob("*.xlsx"))
        if len(files) != 12:
            raise ValueError(f"{archive}: ожидаются 12 XLSX")
        deliver([(p, Path("data/raw") / ARCHIVE / p.name) for p in files])


def mapping(path):
    actual = pl.read_parquet(path).sort("station_id")
    expected = pl.read_parquet(original(HISTORY / MAPPING)).sort("station_id")
    if actual.height != 3042 or not actual.equals(expected):
        raise ValueError(f"{path}: не совпали station_id или координаты с эталоном Git")
    return expected["station_id"]


def session_counts(sessions: pl.LazyFrame) -> tuple[int, int, int]:
    """Проверить пропуски по самим координатам до копирования данных."""
    missing = pl.col("latitude").is_null() | pl.col("longitude").is_null()
    return sessions.select(
        pl.len(), pl.col("user_id").n_unique(), missing.sum()
    ).collect().row(0)


def shared():
    source = BEHAVIOR / DATA
    mapping(source / MAPPING)
    sessions = source / "sessions_clean.parquet"
    counts = session_counts(pl.scan_parquet(sessions))
    if counts != (6950877, 9739, 715984):
        raise ValueError(f"{sessions}: сессии, пользователи, без координат — {counts}")
    print(f"Сессий {counts[0]}, пользователей {counts[1]}, без координат {counts[2]}")
    deliver([(p, DATA / p.name) for p in (sessions, source / MAPPING)])


def compare_history(path, stations):
    """Проверяем значения всех столбцов, порядок записи Parquet может меняться."""
    reference = pl.scan_parquet(original(HISTORY / path.name))
    source = pl.scan_parquet(path)
    try:
        if path.name == GAPS:
            keys = ["period", "interval_start"]
            assert_frame_equal(source.sort(keys).collect(), reference.sort(keys).collect(), check_exact=True)
            return
        if source.select(pl.len()).collect().item() != reference.select(pl.len()).collect().item():
            raise ValueError(f"{path}: неверное число получасов")
        # Пакеты по станциям ограничивают память при сортировке 26,7 млн наблюдений.
        for group in stations.to_frame().iter_slices(300):
            subset = pl.col("station_id").is_between(group.min().item(), group.max().item())
            frames = [t.filter(subset).sort("station_id", "interval_start").collect()
                      for t in (source, reference)]
            assert_frame_equal(*frames, check_exact=True)
    except AssertionError as error:
        raise ValueError(f"{path}: история нагрузки отличается от эталона Git") from error


def history():
    stations = mapping(BEHAVIOR / DATA / MAPPING)
    mapping(DATA / MAPPING)
    pairs = [(BEHAVIOR / DATA / MAPPING, HISTORY / MAPPING)]
    for name in ("train_load_30m.parquet", "val_load_30m.parquet", "test_load_30m.parquet", GAPS):
        path = DATA / HISTORY / name
        compare_history(path, stations)
        pairs.append((path, HISTORY / name))
    deliver(pairs, update=True)


def same_metrics(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_metrics(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_metrics(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def _without_seasonal(obj):
    """Только при первом переносе сравниваем все исходные строки с прежним эталоном."""
    if isinstance(obj, dict):
        return {key: _without_seasonal(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_without_seasonal(row) for row in obj
                if not isinstance(row, dict) or row.get("model") != "seasonal_48"]
    return obj


def load_pairs(retrained=False, *, upgrade=False):
    for path in LOAD_FILES:
        if retrained and path.name in ("metrics.json", "model_metadata.json"):
            expected = json.loads(original(path))
            actual = json.loads(path.read_bytes())
            if path.name == "model_metadata.json":
                elapsed = actual["training"]["training_time_sec"]
                if not math.isfinite(elapsed) or elapsed <= 0 or not actual["environment"]["python"].startswith("3.12."):
                    raise ValueError(f"{path}: неверное время обучения или версия Python")
                for obj in (expected, actual):
                    del obj["training"]["training_time_sec"], obj["environment"]["python"]
            if path.name == "metrics.json" and upgrade:
                if any(r["model"] == "seasonal_48" for r in expected["test"]):
                    raise ValueError("Эталон с суточным ориентиром уже установлен")
                rows = actual["test"]
                scores = {r["model"]: round(r["mae"], 6) for r in rows}
                if len(rows) != 4 or scores != dict(zero=.244868, persistence=.100598,
                                                     seasonal_48=.255938, lightgbm_tuned_50=.089773):
                    raise ValueError("Изменился состав или результат сравнения нагрузки")
                actual = _without_seasonal(actual)
            if not same_metrics(expected, actual):
                raise ValueError(f"{path}: изменены метрики или параметры модели")
        else:
            check_original(path)
        if not retrained and digest(path) != digest(DASH / path):
            raise ValueError(f"{DASH / path}: SHA-256 копии не совпадает с {path}")
    return [(path, DASH / path) for path in LOAD_FILES]


def check_outages():
    manifest = OUTAGES / "outage_manifest.json"
    check_original(manifest)
    checksums = json.loads(manifest.read_bytes())["sha256"]
    if set(checksums) != {"outage_alerts.parquet", "outage_updates.parquet"}:
        raise ValueError("Манифест приложения должен содержать два имени файлов")
    for name, checksum in checksums.items():
        if digest(OUTAGES / name) != checksum:
            raise ValueError(f"{OUTAGES / name}: неверная SHA-256 по манифесту")


def demo():
    load_pairs()
    mapping(DASH / "examples" / MAPPING)
    check_outages()
    from scripts.stage_dashboard import ANOMALIES, JUNE, MODEL, check_june
    for name in ANOMALIES:
        check_original(DASH / JUNE / name)
    check_original(DASH / MODEL)
    check_june(DASH / JUNE)
    for path in [DASH / "reports" / SUMMARY, DASH / "examples/tower_load_demo.parquet",
                 *(DASH / PROFILES / name for name in CLUSTERS)]:
        check_original(path)
    for name in SAMPLES:
        path = DASH / "reports" / name
        check_original(path)
        if pl.read_parquet(path).height != 100:
            raise ValueError(f"{path}: ожидаются 100 примеров")
    print("Сверены 6 пар №2, примеры №1 и №2, сводка №3 и обе таблицы №5")


def check_cluster_reports():
    profile_path, metrics_path, image_path = (PROFILES / name for name in CLUSTERS)
    profiles = pl.read_csv(profile_path)
    try:
        assert_frame_equal(
            profiles.sort("cluster"), pl.read_csv(original(profile_path)).sort("cluster"),
            rel_tol=1e-12, abs_tol=1e-12,
        )
    except (AssertionError, pl.exceptions.PolarsError) as error:
        raise ValueError(f"{profile_path}: профили отличаются от эталона Git") from error
    metrics = json.loads(metrics_path.read_bytes())
    if not same_metrics(json.loads(original(metrics_path)), metrics):
        raise ValueError(f"{metrics_path}: метрики кластеризации отличаются от эталона Git")
    # Рисунок после нового расчёта может отличаться побайтно. Проверяем формат и чтение пикселей.
    try:
        with Image.open(image_path, formats=["PNG"]) as image:
            image.verify()
        with Image.open(image_path, formats=["PNG"]) as image:
            image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError(f"{image_path}: повреждён или неверный PNG") from error
    return profiles, metrics


def check_behavior(behavior_python):
    # Изолируем пакет src участника №1 от одноимённых каталогов в корне и дашборде.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    verify = ("from src.evaluation import verify_examples; "
              "from pathlib import Path; verify_examples(Path('reports'), Path('reports/predictions/dashboard'))")
    if os.path.dirname(behavior_python):
        behavior_python = os.path.abspath(behavior_python)
    result = subprocess.run(
        [behavior_python, "-c", verify], cwd=BEHAVIOR, env=env, capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"{BEHAVIOR / 'reports' / SUMMARY}: сверка прогнозов №1 не прошла\n{result.stderr}")


def check_assignments(assignments, profiles, metrics):
    users = pl.read_parquet(assignments).sort("user_id")
    reference = Path("tests/fixtures/assignments-7f1992e.sha256")
    if hashlib.sha256(users.write_csv().encode()).hexdigest() != reference.read_text().strip():
        raise ValueError(f"{assignments}: не совпали назначения с эталоном №3")
    for row in profiles.iter_rows(named=True):
        group = users.filter(pl.col("cluster") == row["cluster"])
        if (group.height != row["users"] or group["cluster_name"][0] != row["cluster_name"]
                or metrics["cluster_names"][str(row["cluster"])] != row["cluster_name"]):
            raise ValueError(f"{PROFILES / CLUSTERS[0]}: расхождение с назначениями или метриками")
    # Назначения локальные. Их нельзя незаметно заменить при повторной передаче.
    if (DASH / assignments).exists() and digest(assignments) != digest(DASH / assignments):
        raise ValueError(f"{DASH / assignments}: назначения отличаются от {assignments}")


def dashboard(outage_python, retrained, behavior_python=sys.executable):
    profiles, metrics = check_cluster_reports()
    check_behavior(behavior_python)
    pairs = load_pairs(retrained)
    reports = BEHAVIOR / "reports"
    export = reports / "predictions/dashboard"
    if digest(reports / SUMMARY) != digest(export / SUMMARY):
        raise ValueError(f"{export / SUMMARY}: расхождение со сводкой №1")
    pairs.extend((export / name, DASH / "reports" / name) for name in [SUMMARY, *SAMPLES])
    pairs.extend((PROFILES / name, DASH / PROFILES / name) for name in CLUSTERS)
    assignments = DATA / "user_clusters.parquet"
    check_assignments(assignments, profiles, metrics)
    pairs.append((assignments, DASH / assignments))

    def verify_outages():
        check_original(OUTAGES / "outage_manifest.json")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        subprocess.run([outage_python, "-m", "src.outage_bundle", "--dashboard-dir", str(OUTAGES)],
                       cwd=ROOT, env=env, check=True)

    deliver(pairs, update=retrained, before_copy=verify_outages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("demo", "raw", "shared", "history", "dashboard"))
    parser.add_argument("--behavior-python", help="Интерпретатор отдельной среды №1")
    parser.add_argument("--outage-python", help="Интерпретатор отдельной среды №5")
    parser.add_argument("--retrained", action="store_true", help="Передать новый расчёт в дашборд")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or pl.__version__ != "2.2.0":
        parser.error("Нужны Python 3.12 и Polars 2.2.0")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    try:
        if args.stage == "dashboard":
            if not args.outage_python:
                parser.error("Для dashboard укажите --outage-python")
            dashboard(args.outage_python, args.retrained, args.behavior_python or sys.executable)
        else:
            if args.retrained or args.outage_python or args.behavior_python:
                parser.error("Параметры передачи приложения допустимы только для dashboard")
            {"demo": demo, "raw": raw, "shared": shared, "history": history}[args.stage]()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"{args.stage}: {error}\n")


if __name__ == "__main__":
    main()
