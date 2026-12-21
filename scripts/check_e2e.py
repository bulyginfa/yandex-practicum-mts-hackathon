"""Машинные критерии приёмки. Независимые проверки учитываем по одному разу."""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from .freeze_models import digest, read_selection
from .prepare_integration import LOAD_FILES, session_counts


def changed_files(before, after):
    return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


def inventory(root):
    return {str(p.relative_to(root)): [digest(p), p.stat().st_mtime_ns]
            for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def notebook(book):
    count = 0
    for cell in book["cells"]:
        if cell["cell_type"] != "code" or not "".join(cell["source"]).strip():
            continue
        if cell.get("execution_count") is None or any(
                out.get("output_type") == "error" for out in cell["outputs"]):
            raise ValueError(f"Ошибка или пропуск ячейки {cell.get('id')}")
        count += 1
    if not count:
        raise ValueError("Нет выполненных ячеек")
    return count


def test_count(log):
    # После итога unittest может печататься буфер stdout. Имена тестов не являются статусами.
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    runs = [i for i, line in enumerate(lines) if re.match(r"Ran \d+ tests?\b", line)]
    if runs:
        i = runs[0]
        match = re.fullmatch(r"Ran ([1-9]\d*) tests? in \d+(?:\.\d+)?s", lines[i])
        ok = [j for j, line in enumerate(lines) if line == "OK"]
        issue = re.compile(r"(?:^|\.\.\. )(?:FAIL(?:ED)?|ERROR|skipped|expected failure|unexpected success)\b")
        if (len(runs) == 1 and match and ok == [i + 1]
                and not any(issue.search(line) or line.startswith(("OK (", "Всего проверок:")) for line in lines)):
            return int(match[1])
    else:
        expected = re.search(r"Всего проверок: (\d+)", log)
        actual = re.search(r"Успешных проверок: (\d+)", log)
        if (expected and actual and int(expected[1]) > 0 and expected[1] == actual[1]
                and "Все проверки пройдены: True" in log):
            return int(actual[1])
    raise ValueError("Пустой набор, сбой или пропуск проверки")


def check_refit(task, expected, repeat):
    # Число деревьев само по себе не гарантирует одинаковое кодирование категорий.
    for field in ("sizes", "trees", "metrics"):
        if expected[field] != repeat[field]:
            raise ValueError(f"Не воспроизведены {task}/{field}")
    for field in ("weight", "sample_sha256", "coverage"):
        if field in expected and expected[field] != repeat[field]:
            raise ValueError(f"Изменён параметр {field}")


def check_baselines(task, train, events, reports):
    """Проверить ключевые ориентиры из исторических CSV на тех же событиях, что и модель."""
    def compare(file, name, field, value, transition=None):
        rows = pl.read_csv(reports / file).filter(pl.col("model") == name)
        if transition:
            rows = rows.filter(pl.col("transition_type") == transition)
        if (len(rows) != 1 or rows[field][0] is None or value is None
                or not math.isclose(rows[field][0], value, rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f"{file}: не воспроизведён ориентир {name}, {field}")

    if task == "duration":
        history = train.select("user_id", "duration_sec", (pl.col("hour") // 6).alias("period")).collect()
        median = pl.col("duration_sec").median()
        groups = history.group_by("user_id", "period").agg(pl.len().alias("n"), median.alias("context"))
        personal = history.group_by("user_id").agg(median.alias("personal"))
        rows = (events.select("user_id", "duration_sec", (pl.col("start_time").dt.hour() // 6).alias("period"))
                .join(groups, on=["user_id", "period"], how="left", validate="m:1")
                .join(personal, on="user_id", how="left", validate="m:1"))
        # При короткой истории в эти часы берём медиану пользователя, для новых — общую.
        prediction = (pl.when(pl.col("n") >= 10).then(pl.col("context")).otherwise(pl.col("personal"))
                      .fill_null(history["duration_sec"].median()))
        mae = rows.select((prediction - pl.col("duration_sec")).abs().mean() / 60).item()
        compare("duration_final_metrics.csv", "User Time Median", "MAE_min_test", mae)
    else:
        target = pl.col("next_station_id")
        same = pl.col("station_id") == target
        compare("station_final_metrics.csv", "Current Station", "Accuracy_test", events.select(same.mean()).item())
        favorite = (train.group_by("user_id", "next_station_id").len()
                    .sort(["user_id", "len", "next_station_id"], descending=[False, True, False])
                    .group_by("user_id").agg(target.first().alias("favorite")).collect())
        rows = events.select("user_id", "station_id", "next_station_id").join(
            favorite, on="user_id", how="left", validate="m:1")
        hit = pl.col("favorite").fill_null(pl.col("station_id")) == target
        compare("station_final_transition_metrics.csv", "User Favorite Stations", "Accuracy_test",
                rows.select(hit.filter(~same).mean()).item(), "Station Change")


def compare_behavior(audit):
    folder = Path("user_behavior/reports")
    for task, count in (("duration", 2147268), ("station", 1782411)):
        path = Path("predictions") / f"{task}_test_predictions.parquet"
        frame = pl.read_parquet(folder / path).sort("event_key")
        if len(frame) != count or frame["event_key"].n_unique() != count:
            raise ValueError(f"Повтор или пропуск строки {task}")
        assert_frame_equal(frame, pl.read_parquet(audit / "first" / path).sort("event_key"), check_exact=True)
        dataset = "session_duration" if task == "duration" else "next_station"
        data = pl.scan_parquet(folder.parent / "data/processed" / f"{dataset}_dataset.parquet")
        target = "duration_sec" if task == "duration" else "next_station_id"
        keys = ["event_key", "user_id", "start_time", "station_id", target]
        test = data.filter(pl.col("split") == "test").select(keys).sort("event_key").collect()
        assert_frame_equal(frame.select(keys), test, check_exact=True)
        check_baselines(task, data.filter(pl.col("split") == "train"), test, folder)
    name = "user_behavior_final_summary.json"
    if digest(folder / name) != digest(audit / "first" / name):
        raise ValueError("Изменились итоговые метрики")
    info, _ = read_selection(Path("config/selection.json"))
    for task in ("duration", "station"):
        expected = info["tasks"][task]["recipe"]
        repeat = json.loads((audit / "replay" / task / "experiment.json").read_text())
        check_refit(task, expected, repeat)
    print("Сверены все события, прогнозы, число деревьев, метрики повторного обучения и сводки двух оценок")


def check_data():
    rows = session_counts(pl.scan_parquet("data/processed/sessions_clean.parquet"))
    if rows != (6950877, 9739, 715984):
        raise ValueError(f"Изменились данные {rows}")
    size = 0
    for file in Path("tower_load").glob("*.parquet"):
        source = Path("data/processed")
        if file.name != "station_mapping.parquet":
            source /= "tower_load"
        if digest(file) != digest(source / file.name):
            raise ValueError(f"Другая история {file}")
        n = pl.scan_parquet(file).select(pl.len()).collect().item()
        if file.name.endswith("_load_30m.parquet"):
            size += n
        elif n != {"network_event_gaps.parquet": 23, "station_mapping.parquet": 3042}[file.name]:
            raise ValueError(f"Неполная история {file}")
    if size != 26720928 or any(digest(p) != digest("dashboard" / p) for p in LOAD_FILES):
        raise ValueError("Не совпадают данные или модель нагрузки")
    for name in ["user_clusters.parquet", "outage_alerts.parquet", "outage_updates.parquet"]:
        source = Path("data/processed") / name
        target = Path("dashboard") / (source if name.startswith("user") else Path("reports/outages") / name)
        if name.startswith("user"):
            if digest(source) != digest(target):
                raise ValueError("Назначения пользователей изменились")
        else:
            keys = ["station_id", "alert_time"] + (["as_of_time"] if "updates" in name else [])
            assert_frame_equal(pl.read_parquet(source).sort(keys), pl.read_parquet(target).sort(keys),
                               check_exact=True)


def archive_result(audit):
    """При неудачном повторе прошлый успех не должен выглядеть результатом нового запуска."""
    report = audit / "result.json"
    if report.is_file():
        report.rename(audit / f"result-{report.stat().st_mtime_ns}.json")


def run_status(audit, revision):
    if (audit / "revision.txt").read_text().strip() != revision:
        raise ValueError("Коммит изменился во время проверки")
    http = int((audit / "http").read_text())
    if http != 200 or (audit / "health").read_text().strip() != "ok":
        raise ValueError("Нет подтверждения запуска Streamlit")
    return http


def finish(audit, full):
    archive_result(audit)
    baseline = {"integration": 9, "tower": 15, "dashboard": 9}
    groups = list(baseline)
    cells = {}
    if full:
        baseline.update(session_prediction=10, next_station=42, user_behavior_predictor=21,
                        clustering=15, outage=63)
        groups = [*baseline, "event_keys", "duration_experiment", "station_experiment", "dashboard_sample",
                  "validation_windows", "candidate_selection", "load_evaluation", "freeze_models",
                  "june", "anomaly_rules", "e2e"]
        for directory in (Path("executed"), Path("user_behavior/executed")):
            for path in directory.glob("*.ipynb"):
                cells[path.name] = notebook(json.loads(path.read_text()))
        if len(cells) != 17 or "first_08_model_evaluation.ipynb" not in cells:
            raise ValueError(f"Ожидалось 16 книг и повтор №08, получено {list(cells)}")
        for group in ("session_prediction", "next_station", "user_behavior_predictor", "tower", "clustering"):
            if test_count((audit / f"before-{group}.log").read_text()) < baseline[group]:
                raise ValueError(f"Не прошёл первый запуск {group}")
        check_data()
        from .stage_dashboard import inventory as hashes
        if hashes(audit / "staged") != json.loads((audit / "staged.json").read_text()):
            raise ValueError("Изменилась сборка приложения")
    groups.append("behavior_inference")
    counts = {name: test_count((audit / f"{name}.log").read_text()) for name in groups}
    if counts["behavior_inference"] < 13:
        raise ValueError("Не все проверки прогнозирования поведения выполнены")
    if any(counts[name] < n for name, n in baseline.items()):
        raise ValueError(f"Не все исходные проверки выполнены {counts}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    outcome = dict(commit=revision,
                   tests=counts, original=baseline, total=sum(counts.values()), new=sum(counts.values())-sum(baseline.values()),
                   executed=cells, code_cells=sum(cells.values()), failures=0, skipped=0, http=run_status(audit, revision),
                   dashboard=inventory(Path("dashboard")))
    if os.environ.get("MTS_INPUT_TREE"):
        tree = subprocess.check_output(["git", "write-tree"], text=True).strip()
        if tree != os.environ["MTS_INPUT_TREE"]:
            raise ValueError("Снимок исходных файлов изменился во время проверки")
        outcome["input_tree"] = tree
    (audit / "result.json").write_text(json.dumps(outcome, indent=2))
    print("Проверки", counts, "всего", outcome["total"], "ячейки", outcome["code_cells"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["begin", "demo", "full", "before", "after", "compare", "log"])
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    if args.action == "begin":
        archive_result(args.audit)
    elif args.action == "compare":
        compare_behavior(args.audit)
    elif args.action == "log":
        print("Успешных проверок", test_count(args.audit.read_text()))
    elif args.action in ("before", "after"):
        state = inventory(Path("dashboard"))
        for path in [Path("data/processed/outage_manifest.json"), args.audit / "staged.json"]:
            state[path.name] = [digest(path), path.stat().st_mtime_ns]
        if args.action == "after":
            diff = changed_files(json.loads((args.audit / "before.json").read_text()), state)
            print("Изменённые файлы", diff)
            if diff:
                raise ValueError("Повторная передача изменила приложение")
        (args.audit / f"{args.action}.json").write_text(json.dumps(state, indent=2))
    else:
        finish(args.audit, args.action == "full")
