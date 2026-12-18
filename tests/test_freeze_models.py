"""Выбор независимых компонентов и отказ при подмене файла."""

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import polars as pl

from scripts.freeze_models import COMPONENTS, freeze, digest
from scripts.validation_windows import lock_protocol


class FreezeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.audit = audit = Path(tmp.name)
        lock_protocol(audit)
        self.dest = audit / "selected"
        index = {}
        self.decisions = {}
        for task, (relative, names) in COMPONENTS.items():
            folder = audit / task
            folder.mkdir()
            accepted = task in ("duration", "outage_priority")
            recipe = {"thresholds": {"saved": .4, "candidate": .5}, "weight": .1, "positive_weight": 3}
            for role in ["saved", "candidate"]:
                path = (audit / "reference" / relative if role == "saved" else
                        audit / ("outage_versions" if task.startswith("outage") else task) / role)
                path.mkdir(exist_ok=True, parents=True)
                recipe[role] = {}
                for name in names:
                    if role == "saved" and name in ("change_model.cbm", "duration_rmse.cbm"):
                        continue
                    file = path / name
                    file.write_text(json.dumps(dict(role=role, rmse_weight=.1, positive_weight=3,
                                                   probability_threshold=recipe["thresholds"][role])))
                    recipe[role][name] = digest(file)
                    if role == "saved":
                        index[str(relative / name)] = digest(file)
            (folder / "experiment.json").write_text(json.dumps(recipe))
            pl.DataFrame({"x": [1]}).write_parquet(folder / "confirm.parquet")
            self.decisions[task] = dict(task=task, accepted=accepted,
                                        selected="candidate" if accepted else "saved",
                                        decision="accept" if accepted else "keep")
            decision = self.decisions[task] | dict(
                protocol_sha256=digest(audit / "protocol.json"),
                experiment_sha256=digest(folder / "experiment.json"),
                confirm_sha256=digest(folder / "confirm.parquet"))
            (folder / "decision.json").write_text(json.dumps(decision))
        (audit / "reference/sha256.json").write_text(json.dumps(index))
        mock = patch("scripts.freeze_models.decide", side_effect=lambda t, *_: self.decisions[t])
        mock.start()
        self.addCleanup(mock.stop)

    def test_mixed_selection(self):
        result = json.loads(freeze(self.audit, self.dest).read_text())
        for task, choice in result["tasks"].items():
            self.assertTrue(choice["files"])
            for name in choice["files"]:
                self.assertEqual(json.loads((self.dest / name).read_text())["role"],
                                 self.decisions[task]["selected"])

    def test_tampered_weights(self):
        file = self.audit / "duration/candidate/duration_rmse.cbm"
        file.write_bytes(file.read_bytes()[:-1] + b"!")
        with self.assertRaises(ValueError):
            freeze(self.audit, self.dest)
        self.assertFalse(self.dest.exists())

    def test_no_refit(self):
        module = Mock()
        for name in ("CatBoost", "CatBoostRegressor", "CatBoostClassifier"):
            getattr(module, name).return_value.fit.side_effect = AssertionError
        with patch.dict(sys.modules, {"catboost": module}):
            freeze(self.audit, self.dest)

    def test_tampered_decision(self):
        file = self.audit / "station/decision.json"
        file.write_text(file.read_text().replace("keep", "accept"))
        with self.assertRaises(ValueError):
            freeze(self.audit, self.dest)
        self.assertFalse(self.dest.exists())
