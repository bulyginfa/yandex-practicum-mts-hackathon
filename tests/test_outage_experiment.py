"""Проверка разработки на сентябре без обращения к тестовым событиям."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.outage_experiment import development, fit_versions, split_validation
from src.outage_paths import OUTAGES_DIR, TOWER_DIR
from src.outage_prediction import corrected, raw_threshold
from src.train_outage import TARGET


class OutageExperimentTest(unittest.TestCase):
    def test_weighted_probability(self):
        self.assertEqual(corrected(.75, 3), .5)
        self.assertEqual(raw_threshold(.5, 3), .75)
        with self.assertRaises(ValueError):
            corrected(.5, 0)

    def test_september_split(self):
        data, _ = development(OUTAGES_DIR, TOWER_DIR)
        tune, confirm = split_validation(data)
        self.assertEqual((len(tune), len(confirm)), (107, 124))
        self.assertEqual(set(data.split), {"train", "val"})
        train = data.loc[data.split == "train"]
        threshold = train[TARGET].quantile(.9)
        self.assertAlmostEqual(threshold, 253.623333, places=5)
        long = confirm.loc[confirm[TARGET] >= threshold]
        self.assertEqual((len(train), len(long), long.station_id.nunique()), (634, 10, 7))

    def test_future_answers_not_used(self):
        data, columns = development(OUTAGES_DIR, TOWER_DIR)
        changed = data.copy()
        changed.loc[changed.alert_time >= pd.Timestamp("2014-09-16"), TARGET] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            first = fit_versions(data, columns, Path(tmp) / "first")
            second = fit_versions(changed, columns, Path(tmp) / "second")
            for left, right in zip(first, second, strict=True):
                self.assertEqual(left.threshold, right.threshold)
                for a, b in [(left.regressor, right.regressor), (left.classifier, right.classifier),
                             (left.hazard.model, right.hazard.model)]:
                    self.assertEqual(a.get_borders(), b.get_borders())
                    np.testing.assert_array_equal(a.get_tree_leaf_counts(), b.get_tree_leaf_counts())
                    np.testing.assert_array_equal(a.get_leaf_values(), b.get_leaf_values())
        with patch("src.outage_experiment.prepare_data", side_effect=RuntimeError) as prepare:
            with self.assertRaises(RuntimeError):
                development(OUTAGES_DIR, TOWER_DIR)
            prepare.assert_called_once_with(OUTAGES_DIR, TOWER_DIR, test=False)

    def test_report_before_selection(self):
        import json
        from src.outage_experiment import read_report

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {}, clear=True):
            folder = Path(tmp) / "outage_time"
            folder.mkdir()
            (folder / "decision.json").write_text(json.dumps({"selected": "saved"}))
            (folder / "experiment.json").write_text("{}")
            with patch("pandas.read_parquet", side_effect=AssertionError):
                report, final = read_report(Path(tmp), folder.name)
            self.assertEqual(report["selected"], "saved")
            self.assertIsNone(final)
