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
