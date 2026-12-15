import unittest
from unittest.mock import Mock

import numpy as np

import pandas as pd

from src.outage_explanations import explain_history, explain_update
from src.outage_timeline import replay


class ExplanationTest(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2014-09-08 11:30")
        self.event = dict(
            station_id=550,
            alert_time=self.t,
            exact_age_minutes=142 + 14 / 60,
            first_empty_slot=self.t - pd.Timedelta("120min"),
            predicted_remaining_minutes=60.0,
            long_outage_probability=0.25,
            is_high_priority=False,
            previous_users_new_to_neighbors_2h=1,
            unique_users_previous_2h=3,
            neighbor_load_change=0.2,
            usual_starts_1h=0.75,
            nearby_neighbors=5,
            active_neighbors=4,
        )
        self.obs = pd.DataFrame(
            dict(
                station_id=550,
                alert_time=self.t,
                as_of_time=pd.date_range(self.t, periods=3, freq="30min"),
                status=["open", "open", "closed"],
                active_neighbors_1h=[4, 2, 4],
                comparable_neighbors=5,
                below_30=[1, 2, 3],
                below_50=[1, 3, 4],
                below_70=[3, 4, 5],
            )
        )
        self.curve = Mock()
        self.curve.predict_survival.return_value = 0.5 ** np.arange(49)[None, :]
        self.limit = 253.62333333333333

    def history(self, **changes):
        events = pd.DataFrame([{**self.event, **changes}])
        updates = replay(events, self.obs, self.curve, self.limit)
        return explain_history(updates, events)

    def test_full_gap(self):
        first, later, closed = self.history().to_dict("records")
        self.assertEqual(first["gap_origin"], "session_end")
        self.assertAlmostEqual(first["elapsed_gap_minutes"], 142 + 14 / 60)
        self.assertAlmostEqual(first["predicted_total_gap_minutes"], 202 + 14 / 60)
        self.assertAlmostEqual(later["predicted_total_gap_minutes"], 202 + 14 / 60)
        self.assertEqual(later["expected_next_session_at"], pd.Timestamp("2014-09-08 12:30"))
        self.assertTrue(pd.isna(closed["expected_next_session_at"]))
        self.assertEqual(closed["reason_codes"], ["closed"])

    def test_grid_fallback(self):
        first = self.history(exact_age_minutes=-1).iloc[0]
        self.assertEqual(first.gap_origin, "slot")
        self.assertEqual(first.predicted_total_gap_minutes, 180)

    def test_independent_reasons(self):
        for new, change, starts, shift, rare in [
            (1, 0.2, 0.75, True, True),
            (0, 0.2, 0.75, False, True),
            (1, 0.2, 1, True, False),
            (2, 0, 1, False, False),
        ]:
            with self.subTest(new=new, change=change, starts=starts):
                rows = self.history(
                    previous_users_new_to_neighbors_2h=new,
                    neighbor_load_change=change,
                    usual_starts_1h=starts,
                )
                self.assertEqual(rows.possible_shift.tolist(), [shift, shift, False])
                self.assertEqual(rows.rare_starts.tolist(), [rare, rare, False])
        first, later, _ = self.history().to_dict("records")
        self.assertIn("local_silence", first["reason_codes"])
        self.assertNotIn("area_decline", first["reason_codes"])
        self.assertEqual(later["reason_codes"], ["possible_shift", "rare_starts", "area_decline"])
        self.assertEqual(later["evidence_as_of"], [self.t, self.t, later["as_of_time"]])
        self.assertIn("11:30", later["reason"])
        self.assertIn("12:00", later["reason"])

    def test_reason_does_not_change_risk(self):
        events = pd.DataFrame([self.event])
        updates = replay(events, self.obs, self.curve, self.limit)
        before = updates.copy()
        explained = explain_history(updates, events)
        pd.testing.assert_frame_equal(updates, before)
        pd.testing.assert_frame_equal(explained[updates.columns], before)

    def test_no_future_fields(self):
        events = pd.DataFrame([self.event]).assign(user_id="secret", remaining_minutes=66)
        updates = replay(events, self.obs, self.curve, self.limit).assign(
            known_at=self.t + pd.Timedelta("66min"), next_session_start="future"
        )
        result = explain_history(updates, events)
        private = {"user_id", "remaining_minutes", "known_at", "next_session_start"}
        self.assertFalse(private.intersection(result))
        self.assertNotIn("secret", result.reason.str.cat())
        pd.testing.assert_frame_equal(explain_history(updates.iloc[:1], events), result.iloc[:1])
        direct = explain_update({**events.iloc[0], **updates.iloc[0]}, {})
        self.assertFalse(private.intersection(direct))

    def test_missing_data_and_terminal_states(self):
        row = dict(alert_time=self.t, as_of_time=self.t, status="open")
        unknown = explain_update(row, {})
        self.assertIn("Причина неясна", unknown["reason"])
        self.assertEqual(unknown["reason_codes"], ["unknown"])
        for status in ("data_gap", "censored", "closed"):
            row = {**self.event, **self.obs.iloc[1], "status": status}
            result = explain_update(row, {})
            self.assertEqual(result["reason_codes"], [status])
            self.assertFalse(result["possible_shift"] or result["rare_starts"])
            self.assertFalse(result["area_decline"] or result["local_silence"])

    def test_area_decline_thresholds(self):
        row = {**self.event, **self.obs.iloc[1], "status": "long_observed"}
        for limit, expected in [(30, False), (50, True), (70, True)]:
            result = explain_update(row, {"area_percent": limit})
            self.assertEqual(result["area_decline"], expected)
        row["comparable_neighbors"] = 2
        self.assertFalse(explain_update(row, {})["area_decline"])

    def test_event_keys(self):
        events = pd.DataFrame([self.event])
        updates = replay(events, self.obs, self.curve, self.limit)
        with self.assertRaises(ValueError):
            explain_history(updates, events.assign(station_id=551))
        with self.assertRaises(ValueError):
            explain_history(updates, pd.concat([events, events]))
        with self.assertRaises(ValueError):
            explain_history(pd.concat([updates, updates]), events)
