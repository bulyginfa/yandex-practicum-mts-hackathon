import json
import shutil
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.check_june import score
from src.tower_load import TowerLoadPredictor

ROOT = Path(__file__).resolve().parents[1]
OUTAGES = "pages/4_outages.py"
CLUSTERS = "pages/2_clusters.py"


class DashboardTests(unittest.TestCase):
    def page(self, name, **params):
        app = AppTest.from_file(str(ROOT / name), default_timeout=60)
        app.query_params.update(params)
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def copy_page(self, name, report=None):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "pages").mkdir()
        shutil.copy(ROOT / name, root / name)
        if report:
            shutil.copytree(ROOT / "reports" / report, root / "reports" / report)
        return root

    def assert_no_results(self, app, hint):
        self.assertFalse(app.exception)
        self.assertTrue(any(hint in msg.value for msg in [*app.error, *app.warning]))
        self.assertFalse(app.metric)
        self.assertFalse(app.dataframe)
        self.assertFalse(app.get("plotly_chart"))

    def test_anomalies(self):
        app = self.page("anomaly_dashboard.py")
        saved = pd.read_parquet(ROOT / "reports/anomalies/june_holdout_scores.parquet")
        model = joblib.load(ROOT / "models/anomaly/isolation_forest_filtered.joblib")
        pairs = saved.loc[saved.movement_known_at.notna()]
        flags = ["if_flag", "rule_flag"]
        pd.testing.assert_frame_equal(score(pairs, model)[flags], pairs[flags].astype(bool), check_dtype=False)
        self.assertIn("разметки", app.info[0].value)
        keys = ["legacy_rule", "if_flag", "fast_move", "rare_route", "frequent_switch", "unusual_duration"]
        for i, count in enumerate([76191, 188487]):
            app.radio[0].set_value(app.radio[0].options[i]).run()
            app.multiselect[0].set_value(app.multiselect[0].options).run()
            app.radio[1].set_value(app.radio[1].options[0]).run()
            self.assertIn(["14 526", "43 842"][i], app.caption[0].value)
            part = saved.loc[(saved.start_time.dt.day < 16) == (i == 0)]
            self.assertEqual(part.movement_known_at.count(), count)
            for reason, title in zip(keys, app.multiselect[0].options, strict=True):
                app.multiselect[0].set_value([title]).run()
                hits = int(part[reason].sum())
                self.assertEqual(int(app.metric[0].value.replace(" ", "")), hits)
                total = part.duration_known_at.count() if reason == "unusual_duration" else count
                row = app.dataframe[0].value.iloc[0]
                self.assertEqual((row["Всего"], row["Доля, %"]), (total, round(100 * hits / total, 2)))
                self.assertEqual(row["Нет данных"], total - part[reason].count())
                sample = app.dataframe[1].value
                expected = part.loc[part[reason].fillna(False), "start_time"].nsmallest(100)
                self.assertEqual(sample["Начало"].tolist(), expected.tolist())
                self.assertEqual(sample["Причины"].tolist(), [title] * len(expected))
            app.multiselect[0].set_value(app.multiselect[0].options[:2]).run()
            app.radio[1].set_value(app.radio[1].options[1]).run()
            self.assertEqual(int(app.metric[0].value.replace(" ", "")), (part.if_flag & part.legacy_rule).sum())
        self.assertFalse(app.exception)
        cases = pd.DataFrame({"distance_km": [10, 10, 10, 10, 50],
                              "gap_seconds": [0, 1, 30, 31, 60], "apparent_kmh": 1})
        result = score(cases, model)
        self.assertEqual(result.rule_flag.tolist(), [False, True, True, False, False])
        self.assertFalse(result.iloc[-1].if_flag)

    def test_behavior(self):
        app = self.page("pages/1_behavior.py")
        summary = json.loads((ROOT / "reports/user_behavior_final_summary.json").read_text())
        self.assertEqual(app.metric[0].value, f'{summary["duration"]["MAE_min"]:.2f} мин')
        self.assertEqual(app.metric[1].value, f'{summary["next_station"]["Accuracy"]:.2%}')
        self.assertIn(f'{summary["next_station"]["Change_Accuracy"]:.2%}', app.caption[1].value)
        for i, name in enumerate(["duration", "station"]):
            app.radio[0].set_value(app.radio[0].options[i]).run()
            sample = app.dataframe[0].value
            self.assertEqual(len(sample), 100)
            source = pd.read_parquet(ROOT / f"reports/predictions/{name}_test_predictions.parquet")
            pd.testing.assert_frame_equal(sample.reset_index(drop=True), source.drop(columns=["user_id"]).reset_index(drop=True),
                                          check_exact=True)
            if i == 0 and sample.station_id.isna().any():
                self.assertIn(str(sample.station_id.isna().sum()), app.info[0].value)
            if i == 1:
                self.assertFalse(sample.station_id.isna().any())

    def test_cluster_search(self):
        root = self.copy_page(CLUSTERS, "user_clustering")
        page = root / CLUSTERS
        self.assertIn("только сводка", self.page(page).info[0].value)
        report = root / "reports/user_clustering"
        metrics = json.loads((report / "clustering_final_metrics.json").read_text())
        names = metrics["cluster_names"]
        profiles = pd.read_csv(report / "cluster_profiles_median.csv")
        profiles.iloc[::-1].to_csv(report / "cluster_profiles_median.csv", index=False)
        source = Path("data/processed/user_clusters.parquet")
        (root / source).parent.mkdir(parents=True)
        if (ROOT / source).exists():
            users = pd.read_parquet(ROOT / source, columns=["user_id", "cluster", "cluster_name"])
        else:
            users = pd.DataFrame([(i, int(key), value) for i, (key, value) in enumerate(names.items())],
                                 columns=["user_id", "cluster", "cluster_name"])
        users.to_parquet(root / source)
        app = self.page(page)
        self.assertEqual([m.label for m in app.metric], profiles.sort_values("cluster").cluster_name.tolist())
        for key in ["0", "1", "-1"]:
            user = users.loc[users.cluster == int(key), "user_id"].iloc[0]
            app.text_input[0].set_value(str(user)).run()
            if key == "-1":
                self.assertIn("Недостаточно", app.info[0].value)
            else:
                self.assertEqual(app.dataframe[1].value.cluster_name.tolist(), [names[key]])
                self.assertNotIn("user_id", app.dataframe[1].value)
        app.text_input[0].set_value("unknown-id").run()
        self.assertIn("отсутствует", app.info[0].value)

    def test_tower(self):
        app = self.page("pages/3_tower_load.py")
        path = ROOT / "examples/tower_load_demo.parquet"
        app.file_uploader[0].upload(path.name, path.read_bytes()).run()
        predictions = app.dataframe[1].value["Прогноз нагрузки"]
        self.assertEqual(len(predictions), 48)
        frame = pd.read_parquet(path)
        np.testing.assert_allclose(predictions, TowerLoadPredictor().predict(frame))
        row = (frame.station_id == 1500) & (frame.interval_start == "2014-10-01 10:00")
        self.assertAlmostEqual(predictions.loc[row].item(), 1.0273, places=4)

        points, actual = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        self.assertEqual(actual["name"], "Факт")
        self.assertEqual(actual["x"], points["x"])
        np.testing.assert_array_equal(actual["y"], frame.avg_concurrent_users)
        self.assertEqual(len(points["x"]), 48)
        np.testing.assert_allclose(points["y"], predictions)
        self.assertEqual(list(map(datetime.fromisoformat, points["x"])), frame.interval_start.tolist())
        stations = pd.read_parquet(ROOT / "examples/station_mapping.parquet")
        other = stations.loc[stations.station_id == 1501].iloc[0].to_dict()
        multi = pd.concat([frame.assign(**other).astype(frame.dtypes), frame.iloc[::-1]])
        app.file_uploader[0].upload("two.parquet", multi.to_parquet(index=False)).run()
        app.selectbox[0].set_value(1500).run()
        self.assertEqual(len(app.dataframe[1].value), 48)
        self.assertTrue(app.dataframe[1].value.interval_start.is_monotonic_increasing)

    def test_switch_pages(self):
        app = self.page("anomaly_dashboard.py")
        for page in ["pages/1_behavior.py", CLUSTERS, "pages/3_tower_load.py", OUTAGES]:
            app.switch_page(page).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

    def test_damaged_anomalies(self):
        page = "anomaly_dashboard.py"
        root = self.copy_page(page, "anomalies")
        path = root / "reports/anomalies/june_holdout_scores.parquet"
        for state in ("missing", "corrupt"):
            if state == "missing":
                path.unlink()
            else:
                path.write_bytes(b"bad")
            app = AppTest.from_file(str(root / page), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertIn("июнь", app.error[0].value)

    def test_partial_june(self):
        page = "anomaly_dashboard.py"
        report = "reports/anomalies/june_holdout_scores.parquet"
        saved = pd.read_parquet(ROOT / report)
        for missing in [0, 1]:
            with self.subTest(missing=missing):
                root = self.copy_page(page)
                path = root / report
                path.parent.mkdir(parents=True)
                part = saved.loc[(saved.start_time.dt.day < 16) == (missing == 1)]
                part.to_parquet(path, index=False)
                app = AppTest.from_file(str(root / page), default_timeout=30).run()
                app.radio[0].set_value(app.radio[0].options[1 - missing]).run()
                self.assertFalse(app.exception)
                self.assertTrue(app.metric)
                app.radio[0].set_value(app.radio[0].options[missing]).run()
                self.assert_no_results(app, app.radio[0].options[missing])

    def test_incomplete_behavior_summary(self):
        page = "pages/1_behavior.py"
        root = self.copy_page(page)
        path = root / "reports/user_behavior_final_summary.json"
        path.parent.mkdir()
        for group, key, value in [("duration", "MAE_min", None), ("duration", "test_samples", "10"),
                                  ("next_station", "Accuracy", 1.5), ("next_station", "Top3_Accuracy", False)]:
            with self.subTest(key=key):
                summary = json.loads((ROOT / "reports" / path.name).read_text())
                if value is None:
                    del summary[group][key]
                else:
                    summary[group][key] = value
                path.write_text(json.dumps(summary))
                app = AppTest.from_file(str(root / page), default_timeout=30).run()
                self.assert_no_results(app, path.name)

    def test_incomplete_cluster_reports(self):
        root = self.copy_page(CLUSTERS, "user_clustering")
        report = root / "reports/user_clustering"
        metrics = report / "clustering_final_metrics.json"
        profiles = report / "cluster_profiles_median.csv"
        incomplete = pd.read_csv(profiles).drop(columns="active_days")
        incomplete.to_csv(profiles, index=False)
        app = AppTest.from_file(str(root / CLUSTERS), default_timeout=30).run()
        self.assert_no_results(app, profiles.name)
        shutil.copy(ROOT / "reports/user_clustering" / profiles.name, profiles)
        metrics.unlink()
        self.assert_no_results(app.run(), metrics.name)

    def test_invalid_load_metrics(self):
        page = "pages/3_tower_load.py"
        root = self.copy_page(page)
        path = root / "models/tower_load/metrics.json"
        path.parent.mkdir(parents=True)
        shutil.copy(ROOT / "models/tower_load/model_metadata.json", path.parent)
        metrics = json.loads((ROOT / "models/tower_load/metrics.json").read_text())
        mismatched = json.dumps(dict(metrics, model_name=metrics["reference_baseline"]))
        baseline = next(row for row in metrics["test"] if row["model"] == metrics["reference_baseline"])
        baseline["mae"] = 0
        for payload in ['{"test": [', '{"test": []}', json.dumps(metrics), mismatched]:
            with self.subTest(payload=payload[:20]):
                path.write_text(payload)
                app = AppTest.from_file(str(root / page), default_timeout=30).run()
                self.assert_no_results(app, path.name)

    def test_invalid_load_intervals(self):
        source = pd.read_parquet(ROOT / "examples/tower_load_demo.parquet")
        incomplete = source.copy()
        incomplete["station_id"] = incomplete.station_id.astype("Int64")
        incomplete.loc[0, "station_id"] = pd.NA
        cases = {
            "station": incomplete,
            "time": source.assign(interval_start=source.interval_start + pd.Timedelta(minutes=15)),
            "text": source.assign(avg_concurrent_users="oops"),
            "negative": source.assign(avg_concurrent_users=-1),
            "duplicate": pd.concat([source, source.iloc[:1]]),
        }
        app = self.page("pages/3_tower_load.py")
        for name, frame in cases.items():
            with self.subTest(name=name):
                app.file_uploader[0].upload(name + ".parquet", frame.to_parquet(index=False)).run()
                self.assertFalse(app.exception)
                self.assertIn("Parquet", app.error[0].value)
                self.assertFalse(app.get("plotly_chart"))
                self.assertEqual(len(app.dataframe), 1)
        # При прогнозе будущего получаса фактическая нагрузка ещё неизвестна.
        future = source.drop(columns="avg_concurrent_users")
        app.file_uploader[0].upload("future.parquet", future.to_parquet(index=False)).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("plotly_chart")), 1)

    def test_damaged_behavior_examples(self):
        page = "pages/1_behavior.py"
        root = self.copy_page(page, "predictions")
        summary = ROOT / "reports/user_behavior_final_summary.json"
        shutil.copy(summary, root / "reports")
        path = root / "reports/predictions/duration_test_predictions.parquet"
        pd.read_parquet(path).drop(columns="predicted_duration_sec").to_parquet(path, index=False)
        app = AppTest.from_file(str(root / page), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn(path.name, app.error[0].value)
        self.assertFalse(app.dataframe)
        app.radio[0].set_value(app.radio[0].options[1]).run()
        self.assertFalse(app.error)
        self.assertEqual(len(app.dataframe[0].value), 100)

    def test_invalid_outage_manifest(self):
        root = self.copy_page(OUTAGES, "outages")
        manifest = root / "reports/outages/outage_manifest.json"
        valid = json.loads(manifest.read_text())
        for data in [None, [], {"sha256": []}, dict(valid, sha256=[]), dict(valid, events=631.0)]:
            with self.subTest(data=data):
                manifest.write_text(json.dumps(data))
                app = AppTest.from_file(str(root / OUTAGES), default_timeout=30).run()
                self.assert_no_results(app, "README_outages.md")

    def test_bundle(self):
        root = self.copy_page(OUTAGES, "outages")
        for name in ["outage_updates", "outage_alerts"]:
            path = root / f"reports/outages/{name}.parquet"
            original = path.read_bytes()
            path.unlink()
            for data in [None, b"broken"]:
                if data:
                    path.write_bytes(data)
                app = AppTest.from_file(str(root / OUTAGES), default_timeout=60).run()
                self.assertFalse(app.exception)
                self.assertIn("README_outages.md", app.error[0].value)
                self.assertFalse(app.get("plotly_chart"))
            path.write_bytes(original)
            app = self.page(root / OUTAGES)
            self.assertEqual(len(app.get("plotly_chart")), 2)
            self.assertIn("Станция №753", app.markdown[-1].value)

    def test_boundary(self):
        history = pd.read_parquet(ROOT / "reports/outages/outage_updates.parquet")
        for at in ["2014-10-01T00:00", "2014-11-30T23:30"]:
            app = self.page(OUTAGES, at=at)
            self.assertEqual(app.button(key="previous").disabled, at == "2014-10-01T00:00")
            visible = history[(history.alert_time >= "2014-10-01") & (history.as_of_time <= at)]
            self.assertEqual(app.selectbox(key="station").options,
                             list(map(str, sorted(set(visible.station_id)))))

    def test_observation_window(self):
        app = self.page(OUTAGES, at="2014-11-30T23:00")
        self.assertEqual(app.date_input[0].proto.min, "2014-10-01")
        self.assertEqual(app.date_input[0].proto.max, "2014-11-30")
        self.assertFalse(app.button(key="next").disabled)
        app.button(key="next").click().run()
        self.assertEqual(app.query_params["at"], "2014-11-30T23:30")
        self.assertTrue(app.button(key="next").disabled)
        self.assertFalse(app.warning)
        app.button(key="previous").click().run()
        self.assertEqual(app.query_params["at"], "2014-11-30T23:00")
        for at in ["2014-09-30T23:30", "2014-12-01T00:00"]:
            with self.subTest(at=at):
                app = self.page(OUTAGES, at=at)
                self.assertIn("30.11.2014", app.warning[0].value)
                self.assertEqual(app.query_params["at"], "2014-10-24T01:00")
        app = self.page(OUTAGES, at="2014-10-01T00:00")
        self.assertFalse(app.selectbox(key="signal").options)
        self.assertFalse(app.get("plotly_chart"))

    def test_station_753(self):
        app = self.page(OUTAGES)
        for expected in ["Высокий приоритет", "80,8", "21,8 %"]:
            self.assertIn(expected, app.markdown[-1].value)
        for _ in range(11):
            app.button(key="next").click().run()
        self.assertIn("Закрыт", app.markdown[-1].value)
        self.assertIn("06:30", app.markdown[-1].value)
        app.button(key="previous").click().run()
        self.assertIn("06:00", app.markdown[-1].value)
        self.assertNotIn("Закрыт", app.markdown[-1].value)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        for chart in app.get("plotly_chart"):
            points = json.loads(chart.proto.spec)["data"][0]["x"]
            self.assertLessEqual(max(map(datetime.fromisoformat, points)), datetime(2014, 10, 24, 6))

    def test_station_979(self):
        app = self.page(OUTAGES, station="979", at="2014-11-27T10:30")
        self.assertIn("3,4 %", app.markdown[-1].value)
        self.assertIn("Обычный приоритет", app.markdown[-1].value)
        for _ in range(8):
            app.button(key="next").click().run()
        self.assertIn("14:30", app.markdown[-1].value)
        self.assertIn("82,4 %", app.markdown[-1].value)
        self.assertIn("Обычный приоритет", app.markdown[-1].value)
