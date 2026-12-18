"""Иллюстративная выборка по ключу, а не порядку выгрузки."""

import unittest
import polars as pl
from src.evaluation import select_examples


class SampleTest(unittest.TestCase):
    def setUp(self):
        self.rows = pl.DataFrame({
            "event_key": list(map(str, range(400))), "user_id": [str(i % 200) for i in range(400)],
            "station_id": [1] * 400, "next_station_id": [1, 2] * 200,
        })

    def test_stable_examples(self):
        for task in ("station", "duration"):
            data = self.rows
            if task == "duration":
                data = data.with_columns(pl.Series("station_id", [None] * 30 + [1] * 370))
            sample = select_examples(data, task)
            self.assertEqual(len(sample), 100)
            self.assertNotIn("event_key", sample.columns)
            self.assertEqual(sample["user_id"].n_unique(), 100)
            self.assertTrue(sample.equals(select_examples(data.reverse(), task)))
            if task == "duration":
                self.assertEqual(sample["station_id"].null_count(), 10)
            else:
                self.assertEqual((sample["next_station_id"] != sample["station_id"]).sum(), 50)

    def test_shortage(self):
        with self.assertRaises(ValueError):
            select_examples(self.rows.head(99), "station")
        data = self.rows.with_columns(pl.lit("same").alias("user_id"))
        self.assertEqual(len(select_examples(data, "station")), 100)
        self.assertEqual(len(select_examples(data.with_columns(pl.lit(1).alias("next_station_id")), "station")), 100)

    def test_rare_group_first(self):
        users = [str(i) for i in range(10)] + [str(i) for i in range(100)]
        data = self.rows.head(110).with_columns(pl.Series("user_id", users),
                                               pl.Series("station_id", [None] * 10 + [1] * 100))
        self.assertEqual(select_examples(data, "duration")["user_id"].n_unique(), 100)
