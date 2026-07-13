import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from matplotlib.figure import Figure

from utils import ExperimentRun


class ExperimentRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temporary_directory.name)
        self.now = datetime(2026, 7, 13, 9, 30, 15, 123456, tzinfo=timezone.utc)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_writes_structured_artifacts_and_completion_manifest(self):
        run = ExperimentRun.create(
            self.output_dir,
            "MASAC experiment",
            {"device": "cpu", "frequencies": [9, 10]},
            run_name="smoke test",
            now=self.now,
        )

        self.assertEqual(run.run_dir.parent.name, "2026-07-13")
        self.assertTrue(run.run_dir.name.endswith("_smoke-test"))
        config = json.loads((run.run_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["device"], "cpu")

        metrics_path = run.save_metrics({"episode": [1, 2], "return": [0.5, 0.75]})
        with metrics_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[-1]["return"], "0.75")

        figure = Figure()
        figure.subplots().plot([0, 1], [1, 0])
        self.assertTrue(run.save_figure(figure, "reward").is_file())

        run.finish({"episodes": 2})
        manifest = json.loads((run.run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["summary"]["episodes"], 2)
        self.assertFalse(list(run.run_dir.rglob("*.tmp")))

    def test_same_timestamp_allocates_distinct_directories(self):
        first = ExperimentRun.create(self.output_dir, "masac", {}, now=self.now)
        second = ExperimentRun.create(self.output_dir, "masac", {}, now=self.now)
        self.assertNotEqual(first.run_dir, second.run_dir)

    def test_rejects_paths_outside_run_directory(self):
        run = ExperimentRun.create(self.output_dir, "masac", {}, now=self.now)
        with self.assertRaises(ValueError):
            run.save_json("../outside.json", {})


if __name__ == "__main__":
    unittest.main()
