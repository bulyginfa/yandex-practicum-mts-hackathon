"""Доступность истории и разные основания сигнала."""

import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.anomaly_rules import fast, fit_rules, legacy, score_events
from src.check_june import score
from src.transitions import build_pairs


def sessions(route):
    times = pd.date_range("2014-06-03", periods=len(route), freq="2min")
    return pd.DataFrame({
        "user_id": "u", "start_time": times,
        "end_time": times + pd.Timedelta(seconds=60),
        "latitude": [{"A": 31., "B": 31.2, "C": 31.5}[s] for s in route],
        "longitude": 121.,
    })


def evaluate(frame, as_of=None):
    return score_events(frame, build_pairs(frame), fit_rules(frame), as_of=as_of)


class RulesTest(unittest.TestCase):
    def test_speed(self):
        self.assertTrue(fast(50, 60))
        self.assertFalse(any(fast(50, gap) for gap in (0, -1)))
        self.assertTrue(legacy(10, 30))
        self.assertFalse(legacy(10, 31))
        model = joblib.load(Path("models/anomaly/isolation_forest.joblib"))
        row = pd.DataFrame(dict(distance_km=[50.], gap_seconds=[60.], apparent_kmh=[3000.]))
        self.assertFalse(score(row, model).if_flag.item())
        frame = sessions("AC")
        self.assertTrue(evaluate(frame).fast_move.iloc[-1])
        frame.loc[1, "latitude"] = 91
        self.assertFalse(evaluate(frame).fast_move.fillna(False).any())
        frame = sessions("ACA")
        frame.loc[1, "start_time"] = frame.start_time.iloc[0]
        self.assertFalse(evaluate(frame).fast_move.fillna(False).any())

    def test_history_only(self):
        before = evaluate(sessions("AB" * 11 + "AC"))
        after = evaluate(sessions("AB" * 11 + "ACACAC"))
        self.assertTrue(pd.isna(before.rare_route.iloc[1]))
        self.assertTrue(before.rare_route.iloc[-1])
        self.assertFalse(before.rare_route.iloc[-2])
        pd.testing.assert_frame_equal(before, after.head(len(before)))

    def test_switches(self):
        moves = evaluate(sessions("ABAB"))
        self.assertEqual(list(moves.frequent_switch.fillna(False)), [False, False, False, True])
        self.assertTrue(moves.return_trip.iloc[2])
        self.assertFalse(evaluate(sessions("AAAA")).frequent_switch.fillna(False).any())

    def test_completion(self):
        history = sessions("A" * 102)
        history.loc[101, "end_time"] += pd.Timedelta(hours=2)
        before = evaluate(history, history.start_time.iloc[-1])
        self.assertTrue(pd.isna(before.unusual_duration.iloc[-1]))
        after = evaluate(history, history.end_time.iloc[-1])
        self.assertEqual(after.unusual_duration.sum(), 1)
        self.assertFalse(after.unusual_duration.iloc[-2])
        self.assertEqual(after.duration_known_at.iloc[-1], history.end_time.iloc[-1])
        history.loc[99, "end_time"] = history.end_time.iloc[-1]
        self.assertTrue(pd.isna(evaluate(history).unusual_duration.iloc[-2]))

    def test_denominators(self):
        from src.check_thresholds import summarize

        rows = evaluate(sessions("ACAC"))
        summary = summarize(rows)
        self.assertEqual(summary["unique_flags"], 3)
        self.assertEqual(summary["rare_route"]["eligible"], 0)
        self.assertEqual(summary["unusual_duration"]["total"], 4)
        self.assertEqual(summary["fast_move"]["total"], 3)

    def test_open_session_has_known_movement(self):
        frame = sessions("AC")
        instant = frame.start_time.iloc[-1]
        closed = evaluate(frame, instant)
        frame.loc[1, "end_time"] = pd.NaT
        active = evaluate(frame, instant)
        self.assertTrue(active.fast_move.iloc[-1])
        self.assertEqual(active.fast_move.iloc[-1], closed.fast_move.iloc[-1])
        self.assertTrue(pd.isna(active.unusual_duration.iloc[-1]))

    def test_nearest_examples(self):
        from src.check_thresholds import boundary_examples

        rows = pd.DataFrame({
            "apparent_kmh": [9000., 1., 2999., 3000.],
            "distance_km": [50., 10., 50., 50.],
            "fast_move": [True, False, False, True],
        })
        result = boundary_examples(rows, "fast_move", fit_rules(sessions("AC")))
        self.assertEqual(sorted(result.value), [2999., 3000.])
