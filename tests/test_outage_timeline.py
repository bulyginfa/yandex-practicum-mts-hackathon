import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.outage_observations import observation_grid
from src.outage_timeline import conditional_estimates, replay


class TimelineTest(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2014-08-03 10:00")
        self.event = dict(
            station_id=12,
            alert_time=self.t,
            exact_age_minutes=144.5,
            first_empty_slot=self.t - pd.Timedelta("120min"),
            predicted_remaining_minutes=65.0,
            long_outage_probability=0.25,
            is_high_priority=False,
        )
        self.curve = Mock()
        self.curve.predict_survival.return_value = 0.5 ** np.arange(49)[None, :]
        self.times = pd.date_range(self.t, periods=6, freq="30min")
        self.obs = pd.DataFrame(
            dict(
                station_id=12,
                alert_time=self.t,
                as_of_time=self.times,
                status=["open"] * 5 + ["closed"],
            )
        )

    def history(self, obs=None, **changes):
        return replay(
            pd.DataFrame([{**self.event, **changes}]),
            self.obs if obs is None else obs,
            self.curve,
            90.0,
        )

    def test_original_key(self):
        rows = self.history(remaining_minutes=121.0, next_session_start=self.times[-1])
        self.assertEqual(rows.alert_time.nunique(), 1)
        self.assertEqual(rows.alert_time.iloc[0], self.t)
        np.testing.assert_allclose(
            rows.predicted_remaining_minutes[:5].to_numpy(), [65, 30, 30, 30, 30]
        )
        self.assertEqual(rows.predicted_total_gap_minutes[1], 204.5)
        self.assertEqual(rows.expected_next_session_at[1], self.t + pd.Timedelta("60min"))
        self.assertFalse({"remaining_minutes", "next_session_start"}.intersection(rows))

    def test_boundary_start(self):
        times, states = observation_grid(self.t, self.times[-1], self.times[2:3], self.times[:0])
        obs = self.obs.iloc[: len(times)].assign(status=states)
        self.assertEqual(self.history(obs).status.tolist(), ["open"] * 3 + ["closed"])

    def test_repeated_batch(self):
        rows = self.history(is_high_priority=True)
        other = self.history(pd.concat([self.obs] * 2), is_high_priority=True)
        pd.testing.assert_frame_equal(rows, other)
        self.assertEqual(rows.is_new_escalation.sum(), 1)
        self.assertTrue(rows.first_high_at.eq(self.t).all())
        truncated = self.history(self.obs[:3], is_high_priority=True)
        pd.testing.assert_frame_equal(rows[:3], truncated)
        with self.assertRaises(ValueError):
            self.history(self.obs.drop(2))

    def test_shifted_grid_is_rejected(self):
        # Шаг по-прежнему 30 минут, но первый сигнал пришёл в 10:01.
        shift = pd.Timedelta("1min")
        obs = self.obs.assign(alert_time=self.t + shift, as_of_time=self.times + shift)
        with self.assertRaisesRegex(ValueError, "получас"):
            self.history(
                obs,
                alert_time=self.t + shift,
                first_empty_slot=self.event["first_empty_slot"] + shift,
            )

    def test_slice_must_be_on_the_grid(self):
        self.obs.loc[2, "as_of_time"] += pd.Timedelta("1s")
        with self.assertRaisesRegex(ValueError, "получас"):
            self.history()
        # После закрытия следующие срезы не участвуют в проверке шага.
        self.obs.loc[1, "status"] = "closed"
        self.assertEqual(self.history().status.tolist(), ["open", "closed"])

    def test_no_prediction_after_close(self):
        self.obs.loc[1, "status"] = "closed"
        rows = self.history()
        self.assertEqual(len(rows), 2)
        closed = rows.iloc[-1]
        for field in (
            "predicted_remaining_minutes",
            "long_outage_probability",
            "expected_next_session_at",
            "predicted_total_gap_minutes",
        ):
            self.assertTrue(pd.isna(closed[field]))
        self.obs.loc[1, "status"] = "censored"
        self.assertEqual(self.history().status.tolist(), ["open", "censored"])

    def test_unknown_start(self):
        rows = self.history(exact_age_minutes=-1)
        self.assertEqual(rows.gap_origin[1], "slot")
        self.assertEqual(rows.elapsed_gap_minutes[1], 150)
        self.assertEqual(rows.predicted_total_gap_minutes[1], 180)
        del self.event["exact_age_minutes"]
        pd.testing.assert_frame_equal(rows, self.history())

    def test_exact_age_at_silence_boundary(self):
        rows = self.history(exact_age_minutes=120)
        self.assertEqual(rows.gap_origin[0], "session_end")
        self.assertEqual(rows.elapsed_gap_minutes[0], 120)

    def test_invalid_exact_age(self):
        for age in [-2, -0.5, 0, 1, 119.999, np.nan, np.inf, -np.inf, None, "120"]:
            with self.subTest(age=age), self.assertRaisesRegex(ValueError, "exact_age_minutes"):
                self.history(exact_age_minutes=age)
        self.curve.predict_survival.assert_not_called()

    def test_data_gap(self):
        self.obs.loc[1, "status"] = "data_gap"
        rows = self.history()
        self.assertEqual(rows.status.tolist(), ["open", "data_gap"])
        self.assertFalse(rows.is_new_escalation.any())
        self.assertTrue(pd.isna(rows.long_outage_probability[1]))

    def test_known_long(self):
        rows = self.history(predicted_remaining_minutes=240.0)
        self.assertEqual(rows.status[3], "long_observed")
        self.assertTrue(pd.isna(rows.long_outage_probability[3]))
        self.assertEqual(rows.predicted_remaining_minutes[3], 30)

    def test_conditional_and_fallback(self):
        curves = np.array([0.5, 1e-13, 0.5])[:, None] ** np.arange(49)
        remaining, risk, fallback = conditional_estimates(
            curves,
            np.array([30.0, 30.0, 60.0]),
            60.0,
            np.array([7.0, 8.0, 9.0]),
            np.array([0.1, 0.2, 0.3]),
        )
        np.testing.assert_allclose(remaining, [30.0, 8.0, 30.0])
        np.testing.assert_allclose(risk, [0.5, 0.2, np.nan])
        np.testing.assert_equal(fallback, [False, True, False])

    def test_no_escalation(self):
        original = self.history(long_outage_probability=0.01)
        def shifted(minutes):
            starts = pd.DatetimeIndex([self.t + pd.Timedelta(minutes=minutes)])
            times, states = observation_grid(self.t, self.times[-1], starts, self.times[:0])
            return self.history(self.obs.iloc[:len(times)].assign(status=states), long_outage_probability=.01)

        early, late = shifted(61), shifted(121)
        pd.testing.assert_frame_equal(early.iloc[:3], late.iloc[:3])
        self.assertNotEqual(early.iloc[-1].as_of_time, late.iloc[-1].as_of_time)
        future = self.history(self.obs.iloc[:4].copy(), long_outage_probability=0.01)
        self.assertEqual(original.is_high_priority.nunique(), 1)
        pd.testing.assert_frame_equal(original.iloc[:4], future)

    def test_priority_locked_when_risk_increases(self):
        rows = self.history(long_outage_probability=0.01)
        self.assertAlmostEqual(rows.long_outage_probability[0], 0.01)
        self.assertAlmostEqual(rows.long_outage_probability[2], 0.5)
        self.assertFalse(rows.is_high_priority.any())
        self.assertTrue(rows.first_high_at.isna().all())
        self.assertFalse(rows.is_new_escalation.any())

    def test_tail_continues_after_one_day(self):
        remaining, risk, fallback = conditional_estimates(
            0.9 ** np.arange(49)[None, :],
            np.array([1500.0]),
            253.62,
            np.array([0.0]),
            np.array([0.01]),
        )
        self.assertAlmostEqual(remaining[0], 30 * (6 + (1 - 0.5 / 0.9**6) / 0.1))
        self.assertTrue(np.isnan(risk[0]))
        self.assertFalse(fallback[0])

    def test_initial_status_must_be_open(self):
        self.obs.loc[0, "status"] = "closed"
        with self.assertRaisesRegex(ValueError, "первого сигнала"):
            self.history()
