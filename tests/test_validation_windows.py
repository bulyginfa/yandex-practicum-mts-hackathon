"""Доступность ответа на момент закрытия выборки."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from scripts.validation_windows import load_protocol, lock_protocol, window


class ValidationWindowsTest(unittest.TestCase):
    def test_right_boundary(self):
        for month, day, expected in ((6, 1, "train"), (9, 1, "tune"),
                                     (9, 16, "confirm"), (10, 1, "test"),
                                     (12, 1, "excluded")):
            boundary = datetime(2014, month, day)
            previous = boundary - timedelta(microseconds=1)
            with self.subTest(boundary=boundary):
                self.assertEqual(window(previous, boundary), "excluded")
                self.assertEqual(window(boundary, boundary), expected)

    def test_answer_before_start(self):
        with self.assertRaises(ValueError):
            window(datetime(2014, 9, 16), datetime(2014, 9, 15))

    def test_changed_protocol_blocks_comparison_and_relock(self):
        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder)
            lock_protocol(audit)
            self.assertEqual(load_protocol(audit)["seed"], 42)
            snapshot = audit / "protocol.json"
            snapshot.write_bytes(snapshot.read_bytes() + b" ")
            for operation in (load_protocol, lock_protocol):
                with self.assertRaises(ValueError):
                    operation(audit)
