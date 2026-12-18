"""Двухэтапный прогноз не получает будущую станцию."""

import unittest

import polars as pl

from src.station_experiment import rank_with_change


class RankingTest(unittest.TestCase):
    def test_ranking(self):
        pairs = pl.DataFrame({
            "event_id": [1, 1, 1, 2, 1],
            "station_id": ["A"] * 5,
            "candidate_id": ["A", "B", "C", "A", "C"],
            "score": [0., 3., 1., 0., 1.],
            "next_station_id": ["A", "B", "B", "A", "B"],
        })
        prob = pl.DataFrame({"event_id": [2, 1], "p_change": [1., 0.8]})
        result = rank_with_change(pairs, prob)
        self.assertEqual(result["top3_stations"].to_list(), [["B", "A", "C"], ["A"]])
        self.assertEqual(result["pred_station"].to_list(), ["B", "A"])
        shuffled = pairs.with_columns(pl.col("next_station_id").reverse())
        self.assertTrue(result.equals(rank_with_change(shuffled.reverse(), prob)))
        zero = pairs.with_columns(pl.lit(0.).alias("score"))
        self.assertEqual(rank_with_change(zero, prob)["top3_stations"][0].to_list(),
                         ["B", "C", "A"])
        with self.assertRaises(ValueError):
            rank_with_change(pairs, prob.head(1))

    def test_frozen_ranker(self):
        # При меньшем числе деревьев CatBoost менял способ кодирования категорий.
        import os
        from pathlib import Path
        from unittest.mock import patch

        import nbformat
        from catboost import CatBoostClassifier

        path = Path(__file__).resolve().parents[1] / "notebooks/07_next_station_prediction.ipynb"
        book = nbformat.read(path, as_version=4)
        cell = next(cell for cell in book.cells if cell.id == "6a85e69f")
        setup = cell.source.split("start = time.perf_counter()")[0]
        for mode, trees in [("experiment", 600), ("replay", 167)]:
            scope = dict(RANDOM_STATE=42, RANKING_CAT_FEATURES=[], CatBoostClassifier=CatBoostClassifier)
            with patch.dict(os.environ, MTS_MODE=mode):
                exec(compile(setup, cell.id, "exec"), scope)
            params = scope["station_model"].get_params()
            self.assertEqual(params["iterations"], trees)
            self.assertEqual(params.get("max_ctr_complexity"), 4)
