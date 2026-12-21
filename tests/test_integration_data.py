"""Отказы при передаче проверяем на копиях, оставляя рабочие данные нетронутыми."""

import json
import os
import shutil
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import prepare_integration as integration


class IntegrationDataTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_model_copy_mismatch(self):
        path = Path("models/tower_load/lightgbm_tower_load.txt")
        target = self.root / path
        target.parent.mkdir(parents=True)
        shutil.copyfile(path, target)
        with target.open("ab") as stream:
            stream.write(b"!")
        with patch.object(integration, "DASH", self.root), patch.object(integration, "LOAD_FILES", [path]):
            with self.assertRaisesRegex(ValueError, "lightgbm_tower_load.txt: SHA-256 копии"):
                integration.load_pairs()

    def test_missing_coordinates_counted_from_values(self):
        frame = pl.DataFrame({
            "user_id": ["a", "a", "b"], "latitude": [1., None, 2.],
            "longitude": [1., 2., None], "has_coordinates": [True] * 3,
        })
        self.assertEqual(integration.session_counts(frame.lazy()), (3, 2, 2))

    def test_same_id_other_coordinates(self):
        target = self.root / integration.MAPPING
        frame = pl.read_parquet(integration.HISTORY / integration.MAPPING)
        frame[0, "latitude"] += 0.01
        frame.write_parquet(target)
        with self.assertRaisesRegex(ValueError, "station_mapping.parquet: не совпали station_id или координаты"):
            integration.mapping(target)

    def test_demo_rejects_incomplete_station_directory(self):
        examples = self.root / "examples"
        examples.mkdir()
        stations = pl.read_parquet(integration.HISTORY / integration.MAPPING)
        stations.slice(1).write_parquet(examples / integration.MAPPING)
        with patch.object(integration, "DASH", self.root), patch.object(integration, "load_pairs"):
            with self.assertRaisesRegex(ValueError, "station_mapping.parquet: не совпали"):
                integration.demo()

    def test_corrupt_table(self):
        source = integration.OUTAGES
        manifest = source / "outage_manifest.json"
        shutil.copytree(source, self.root, dirs_exist_ok=True)
        target = self.root / "outage_updates.parquet"
        target.write_bytes(target.read_bytes()[:-1])
        with patch.object(integration, "OUTAGES", self.root), patch.object(
            integration, "original", return_value=manifest.read_bytes()
        ):
            with self.assertRaisesRegex(ValueError, "outage_updates.parquet: неверная SHA-256"):
                integration.check_outages()

    def test_missing_input_aborts_before_first_write(self):
        first = self.root / "first"
        missing = self.root / "train_load_30m.parquet"
        with self.assertRaisesRegex(FileNotFoundError, "No such file.*train_load_30m.parquet"):
            integration.deliver([(Path("README.md"), first), (missing, self.root / "second")])
        self.assertFalse(first.exists())

    def test_bad_cluster_plot_preserves_dashboard_copy(self):
        plot = integration.PROFILES / "figures/clusters_pca.png"
        source = self.root / plot
        target = self.root / integration.DASH / plot
        shutil.copytree(integration.PROFILES, self.root / integration.PROFILES)
        target.parent.mkdir(parents=True)
        original = (integration.DASH / plot).read_bytes()
        target.write_bytes(original)
        before = target.stat()
        for invalid in (b"wrong image", original[:len(original) // 2]):
            with self.subTest(size=len(invalid)), chdir(self.root), patch.object(integration, "deliver") as send:
                source.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "clusters_pca.png: повреждён или неверный PNG"):
                    integration.dashboard(retrained=True)
                send.assert_not_called()
                self.assertEqual(target.read_bytes(), original)
                self.assertEqual(target.stat().st_ino, before.st_ino)

    def test_cluster_scores_and_profiles(self):
        folder = self.root / integration.PROFILES
        shutil.copytree(integration.PROFILES, folder)
        profile = folder / "cluster_profiles_median.csv"
        metrics = folder / "clustering_final_metrics.json"
        frame = pl.read_csv(profile).reverse()
        frame.write_csv(profile)
        with chdir(self.root):
            integration.check_cluster_reports()
            data = json.loads(metrics.read_bytes())
            metrics.write_text(json.dumps({**data, "silhouette": 7.0}))
            with self.assertRaisesRegex(ValueError, "clustering_final_metrics.json: метрики"):
                integration.check_cluster_reports()
            metrics.write_text(json.dumps(data))
            frame[0, "active_days"] += 1
            frame.write_csv(profile)
            with self.assertRaisesRegex(ValueError, "cluster_profiles_median.csv: профили"):
                integration.check_cluster_reports()

    def test_both_behavior_summaries_disagree_with_predictions(self):
        source = integration.BEHAVIOR
        reports = self.root / "reports"
        export = reports / "predictions/dashboard"
        export.mkdir(parents=True)
        shutil.copytree(source / "src", self.root / "src")
        for name in ("duration_final_metrics", "station_final_metrics", "station_final_transition_metrics"):
            shutil.copyfile(source / "reports" / f"{name}.csv", reports / f"{name}.csv")
        for name in integration.SAMPLES:
            shutil.copyfile(integration.DASH / "reports" / name, reports / name)
        # У обоих JSON одинаковое ошибочное число строк. В проверочной выборке их 100.
        summary = json.loads((integration.DASH / "reports" / integration.SUMMARY).read_bytes())
        summary["duration"]["test_samples"] = 101
        for folder in (reports, export):
            (folder / integration.SUMMARY).write_text(json.dumps(summary))
        with patch.object(integration, "BEHAVIOR", self.root), patch.object(integration, "deliver") as send:
            with self.assertRaisesRegex(ValueError, "duration.test_samples"):
                integration.dashboard(retrained=True)
            send.assert_not_called()

    def test_behavior_uses_current_python_and_own_src(self):
        with patch.dict(os.environ, PYTHONPATH=str(self.root)), patch.object(
            integration.subprocess, "run"
        ) as run:
            run.return_value.returncode = 0
            integration.check_behavior()
        self.assertEqual(run.call_args.args[0][0], sys.executable)
        self.assertEqual(run.call_args.kwargs["cwd"], integration.BEHAVIOR)
        self.assertNotIn("PYTHONPATH", run.call_args.kwargs["env"])

    def test_retrained_metrics_reject_changed_score(self):
        path = Path("models/tower_load/metrics.json")
        data = json.loads(path.read_bytes())
        data["test"][0]["mae"] += 0.1
        with patch.object(integration, "LOAD_FILES", [path]), patch.object(
            integration, "original", return_value=json.dumps(data).encode()
        ):
            with self.assertRaisesRegex(ValueError, "metrics.json: изменены метрики"):
                integration.load_pairs(retrained=True)

    def test_unchanged_files_are_not_rewritten(self):
        source = Path("README.md")
        target = self.root / "README.md"
        integration.deliver([(source, target)])
        before = target.stat()
        integration.deliver([(source, target)])
        self.assertEqual(before.st_ino, target.stat().st_ino)
        self.assertEqual(before.st_mtime_ns, target.stat().st_mtime_ns)


class StagedTransferTest(unittest.TestCase):
    def setUp(self):
        from scripts.stage_dashboard import inventory, install
        self.inventory, self.install = inventory, install
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.stage = Path(folder.name) / "stage"
        self.root = Path(folder.name) / "dest"
        self.root.mkdir()
        for path in ["reports/predictions/sample.parquet", "models/tower_load/metrics.json",
                     "reports/anomalies/threshold_sensitivity.csv", "reports/outages/outage_manifest.json"]:
            file = self.stage / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("test")
        self.expected = inventory(self.stage)

    def test_bad_last_file(self):
        for name in self.expected:
            file = self.stage / name
            before = self.inventory(self.root)
            file.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                self.install(self.stage, self.root, self.expected)
            self.assertEqual(self.inventory(self.root), before)
            file.write_text("test")

    def test_rollback(self):
        original = Path.replace
        replaced = []

        def fail_second(file, path):
            replaced.append(path)
            if len(replaced) == 2:
                raise OSError("Имитируем отказ записи")
            return original(file, path)

        with patch.object(Path, "replace", fail_second), self.assertRaises(OSError):
            self.install(self.stage, self.root, self.expected)
        self.assertEqual(self.inventory(self.root), {})

    def test_repeat_install(self):
        self.install(self.stage, self.root, self.expected)
        before = {p: (self.root / p).stat().st_mtime_ns for p in self.expected}
        self.assertEqual(self.install(self.stage, self.root, self.expected), [])
        self.assertEqual(before, {p: (self.root / p).stat().st_mtime_ns for p in self.expected})

    def test_uncommitted_selection_is_not_replay(self):
        from scripts.stage_dashboard import is_replay
        with patch("scripts.stage_dashboard.subprocess.run") as run:
            run.return_value.returncode = 1
            self.assertFalse(is_replay())
            run.return_value.returncode = 0
            self.assertTrue(is_replay())

    def test_reject_other_forest(self):
        from scripts.stage_dashboard import verify_forest
        source = self.root / "replacement.joblib"
        source.write_bytes(b"other model")
        with patch("scripts.stage_dashboard.check_original"), self.assertRaises(ValueError):
            verify_forest(source, self.stage / "reports/predictions/sample.parquet")


if __name__ == "__main__":
    unittest.main()
