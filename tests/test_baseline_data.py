"""Offline tests: no GPU, network, or external dependencies required."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "project_a" / "baseline_examples.jsonl"
EXPECTED_FIELDS = {"event_type", "date", "time", "person"}


class BaselineDataTests(unittest.TestCase):
    def test_dataset_is_valid_jsonl(self):
        records = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(records), 8)
        self.assertEqual(len({record["id"] for record in records}), len(records))

    def test_examples_have_expected_schema(self):
        for line in DATA.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            self.assertTrue(record["instruction"])
            self.assertTrue(record["input"])
            self.assertEqual(set(record["expected"]), EXPECTED_FIELDS)
            self.assertRegex(record["expected"]["date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertRegex(record["expected"]["time"], r"^\d{2}:\d{2}$")


if __name__ == "__main__":
    unittest.main()
