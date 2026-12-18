"""Длительность в секундах, смесь двух моделей и строгие окна."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from src.duration_experiment import blend_seconds, training_sample
from src.session_prediction import MODEL_DIR, SessionDurationPredictor


class DurationTest(unittest.TestCase):
    def test_blend_seconds(self):
        self.assertEqual(blend_seconds(np.array([60.]), np.array([120.]), 0.25).item(), 75.)
        self.assertEqual(blend_seconds(np.array([-80.]), np.array([10.]), 0.1).item(), 0.)
        with self.assertRaises(ValueError):
            blend_seconds(np.ones(1), np.ones(2), 0.5)

    def test_missing_second_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "duration_model_config.json"
            config = json.loads((MODEL_DIR / name).read_text())
            config["rmse_weight"] = 0.25
            (root / name).write_text(json.dumps(config))
            (root / "best_duration_model.cbm").symlink_to(MODEL_DIR / "best_duration_model.cbm")
            with self.assertRaisesRegex(FileNotFoundError, "duration_rmse"):
                SessionDurationPredictor(root)
            (root / "duration_rmse.cbm").symlink_to(MODEL_DIR / "best_duration_model.cbm")
            model = SessionDurationPredictor(root)
            data = pl.scan_parquet(model.processed_dir / "session_duration_dataset.parquet").filter(
                pl.col("split") == "train"
            ).head(3).collect()
            seconds = model.predict(data)
            self.assertEqual(model.predict_one(data.head(1))["predicted_duration_sec"],
                             round(seconds[0], 2))
            np.testing.assert_allclose(model.predict_minutes(data), seconds / 60)

    def test_reject_wrong_sample(self):
        with self.assertRaises(ValueError):
            training_sample(pl.DataFrame({"event_key": ["a"]}), 1, 42, "wrong")

    def test_confirm_clips_saved_like_predict(self):
        from src.duration_experiment import confirm_seconds
        from unittest.mock import Mock

        model = Mock()
        model.predict.return_value = np.array([0., 10.])
        model.model.predict.return_value = np.array([-7., 10.])
        result = confirm_seconds(model, None, np.array([-1., 9.]), np.array([9., 7.]), .1)
        np.testing.assert_array_equal(result[0], [0., 10.])
        np.testing.assert_array_equal(result[1], [0., 9.])
        np.testing.assert_allclose(result[2], [0., 8.8], atol=1e-12)

    def test_candidate_config_excludes_old_results(self):
        from src.duration_experiment import candidate_config
        source = {"training_time_sec": 650., "validation_mae": 10., "validation_samples": 1000,
                  "best_iteration": 532, "parameters": {}}
        config = candidate_config(source, .1, {"MAE": 439, "RMSE": 798}, 565703)
        self.assertNotIn("training_time_sec", config)
        self.assertNotIn("validation_mae", config)
        self.assertEqual(config["validation_samples"], 565703)
        self.assertEqual(config["best_iteration"], 438)
        self.assertEqual(config["rmse_tree_count"], 798)

    def test_frozen_recipe(self):
        from unittest.mock import patch
        from src.duration_experiment import replay_recipe
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"MTS_MODE": "replay"}):
            path = Path(tmp) / "selection.json"
            path.write_text(json.dumps({"tasks": {"station": {"recipe": {"trees": {"ranking": 167}}}}}))
            self.assertEqual(replay_recipe("station", path)["trees"]["ranking"], 167)
