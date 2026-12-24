import hashlib
import json
import unittest
from pathlib import Path

from minillm.data.incremental import file_digest
from minillm.evaluation.suite import load_suite, score_answers
from scripts.experiment_flink import plan


class FlinkPilotTests(unittest.TestCase):
    def test_report_inputs_and_scores(self):
        report = json.loads(Path("reports/flink-pilot-v1.json").read_text())
        suite = Path("configs/evaluation/flink_holdout_v1.yaml")
        self.assertEqual(file_digest(suite), report["suite_sha256"])
        cases = load_suite(suite)["cases"]
        inputs, _ = plan(Path("data/bigdata"), report["seed"])
        self.assertEqual(set(report["results"]), {"base", *inputs})
        for stage, result in report["results"].items():
            if stage in inputs:
                content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in inputs[stage])
                self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), result["sha256"])
            replay = score_answers(cases, [row["answer"] for row in result["examples"]])
            self.assertEqual(replay["examples"], result["examples"])
            self.assertEqual(replay["scores"], result["scores"])
