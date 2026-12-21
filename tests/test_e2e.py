"""Проверка критериев завершения независимо от кода возврата оболочки."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl

from scripts.check_e2e import changed_files, inventory, notebook, test_count


class AcceptanceTest(unittest.TestCase):
    def test_failed_repeat_archives_previous_success(self):
        from scripts.check_e2e import finish

        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder)
            report = audit / "result.json"
            previous = '{"failures": 0}'
            report.write_text(previous)
            (audit / "integration.log").write_text("Ran 1 test in 0s\nFAILED")
            with self.assertRaises(ValueError):
                finish(audit, full=False)
            self.assertFalse(report.exists())
            self.assertEqual([p.read_text() for p in audit.glob("result-*.json")], [previous])

    def test_run_identity_and_health(self):
        from scripts.check_e2e import run_status

        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder)
            for name, value in (("revision.txt", "abc"), ("health", "ok"), ("http", "200")):
                (audit / name).write_text(value + "\n")
            self.assertEqual(run_status(audit, "abc"), 200)
            with self.assertRaises(ValueError):
                run_status(audit, "def")
            for name, value in (("health", "failed"), ("http", "503")):
                path = audit / name
                previous = path.read_text()
                path.write_text(value)
                with self.assertRaises(ValueError):
                    run_status(audit, "abc")
                path.write_text(previous)

    def test_behavior_baseline_drift(self):
        from scripts.check_e2e import check_baselines

        with tempfile.TemporaryDirectory() as folder:
            reports = Path(folder)
            train = pl.DataFrame({"user_id": [1] * 10, "hour": [7] * 10, "duration_sec": [120] * 10})
            events = pl.DataFrame({"user_id": [1, 2], "start_time": [datetime(2014, 10, 1, 7)] * 2,
                                   "duration_sec": [180, 300]})
            # У второго пользователя нет истории, для него доступна общая медиана.
            path = reports / "duration_final_metrics.csv"
            path.write_text("model,MAE_min_test\nUser Time Median,2.0\n")
            check_baselines("duration", train.lazy(), events, reports)
            path.write_text("model,MAE_min_test\nUser Time Median,1.9\n")
            with self.assertRaisesRegex(ValueError, "User Time Median"):
                check_baselines("duration", train.lazy(), events, reports)

            train = pl.DataFrame({"user_id": [1, 1], "next_station_id": [3, 2]})
            events = pl.DataFrame({"user_id": [1, 1], "station_id": [1, 2], "next_station_id": [2, 2]})
            (reports / "station_final_metrics.csv").write_text("model,Accuracy_test\nCurrent Station,0.5\n")
            path = reports / "station_final_transition_metrics.csv"
            header = "model,transition_type,Accuracy_test\nUser Favorite Stations,Station Change,"
            path.write_text(header + "1.0\n")
            check_baselines("station", train.lazy(), events, reports)
            path.write_text(header + "0.5\n")
            with self.assertRaisesRegex(ValueError, "User Favorite Stations"):
                check_baselines("station", train.lazy(), events, reports)

    def test_verbose_unittest_summary(self):
        log = ("test_failed_repeat_archives_previous_success (test_e2e.AcceptanceTest) ... ok\n"
               "Ran 1 test in 0.066s\n\nOK\nСверено пар файлов 1, записано 0\n")
        self.assertEqual(test_count(log), 1)

    def test_ambiguous_unittest_summary(self):
        success = "Ran 1 test in 0.1s\n\nOK\n"
        for log in ["OK\nRan 1 test in 1s", success * 2, success + "OK\n",
                    success + "FAILED (errors=1)", success + "OK (skipped=1)",
                    "test_case ... skipped 'нет данных'\n" + success,
                    "Ran 1 test in 1s\nOK (expected failures=1)",
                    "Ran 1 test in 1s\nFAILED (unexpected successes=1)",
                    success + "Всего проверок: 2\nУспешных проверок: 2\nВсе проверки пройдены: True"]:
            with self.subTest(log=log), self.assertRaises(ValueError):
                test_count(log)

    def test_incomplete_run(self):
        for log in ["Ran 0 tests in 0s\nOK", "Ran 10 tests in 1s\nOK (skipped=1)",
                    "Ran 1 test in 1s\nFAILED (errors=1)", "Всего проверок: 3\nУспешных проверок: 2"]:
            with self.assertRaises(ValueError):
                test_count(log)
        self.assertEqual(test_count("Ran 2 tests in 1s\nOK"), 2)
        cell = dict(cell_type="code", source=["2+2"], execution_count=1, outputs=[])
        for broken in [dict(cell, execution_count=None), dict(cell, outputs=[{"output_type": "error"}])]:
            with self.assertRaises(ValueError):
                notebook({"cells": [broken]})
        self.assertEqual(notebook({"cells": [cell]}), 1)

    def test_second_delivery(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "manifest.json"
            file.write_text("before")
            first = inventory(root)
            self.assertEqual(changed_files(first, inventory(root)), [])
            file.write_text("after")
            self.assertEqual(changed_files(first, inventory(root)), [file.name])
            changed = inventory(root)
            import os
            os.utime(file, ns=(1, 1))
            self.assertEqual(changed_files(changed, inventory(root)), [file.name])

    def test_refit_metric_drift(self):
        from scripts.check_e2e import check_refit

        recipe = dict(sizes={"confirm": 485960}, trees={"ranking": 167, "change": 519},
                      metrics={"refit": {"change_top1": 0.11664317328831886}})
        check_refit("station", recipe, recipe)
        changed = dict(recipe, metrics={"refit": {"change_top1": 0.10665413686488116}})
        with self.assertRaisesRegex(ValueError, "station/metrics"):
            check_refit("station", recipe, changed)

    def test_outage_delivery_instructions(self):
        import shlex

        doc = (Path(__file__).resolve().parents[1] / "README-outage.md").read_text()
        args = shlex.split(next(line for line in doc.splitlines() if "--dashboard-dir" in line))
        self.assertIn("--bundle", args)
        self.assertEqual(args[args.index("--bundle") + 1], "$AUDIT/outage")
        self.assertEqual(args[:3], ["python", "-m", "src.outage_bundle"])
        self.assertIn("### Подготовка данных и обучение из репозитория", doc)
