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

    def copy_page(self, name, report):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "pages").mkdir()
        shutil.copy(ROOT / name, root / name)
        shutil.copytree(ROOT / "reports" / report, root / "reports" / report)
        return root

    def test_anomalies(self):
        app = self.page("anomaly_dashboard.py")
        self.assertEqual([int(m.value.replace(",", "")) for m in app.metric], [235, 1102, 912])
        self.assertIn("не полностью", app.info[0].value)
        model = joblib.load(ROOT / "models/anomaly/isolation_forest.joblib")
        saved = pd.read_parquet(ROOT / "reports/anomalies/june_holdout_scores.parquet")
        flags = ["if_flag", "rule_flag"]
        pd.testing.assert_frame_equal(score(saved, model)[flags], saved[flags])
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
            pd.testing.assert_frame_equal(sample.reset_index(drop=True), source.head(100).reset_index(drop=True),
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
        self.assertEqual([m.label for m in app.metric], profiles.cluster_name.tolist()[::-1])
        for key in ["0", "1", "-1"]:
            user = users.loc[users.cluster == int(key), "user_id"].iloc[0]
            app.text_input[0].set_value(str(user)).run()
            self.assertEqual(app.dataframe[1].value.cluster_name.tolist(), [names[key]])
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
