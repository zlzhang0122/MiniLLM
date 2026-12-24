import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from minillm.evaluation.suite import api_review, assess, compare, grade, load_suite
from scripts.benchmark_qwen3 import main


class EvaluationSuiteTests(unittest.TestCase):
    def setUp(self):
        self.suite = load_suite(Path("configs/evaluation/flink.yaml"))
        self.cases = self.suite["cases"]
        self.expected = [c["expected"] for c in self.cases]

    def model(self, answers):
        model = Mock()
        model.generate.side_effect = answers
        return model

    def test_api_boundaries_and_flags(self):
        case = self.cases[0]
        self.assertTrue(grade(case, "请用 AsyncDataStream.orderedWait()。")["passed"])
        wrong = grade(case, "使用 unorderedWait。")
        self.assertEqual(wrong["missing"], [["orderedWait"]])
        self.assertEqual(wrong["flags"], ["unorderedWait"])
        self.assertFalse(grade(case, "orderedWait 或 unorderedWait")["passed"])
        self.assertFalse(grade(case, "orderedWaitAsync")["passed"])
        review = api_review([grade(case, "AsyncDataStream.orderedWait() 或 write()")])
        self.assertEqual(review, [dict(id=case["id"], calls=["write"])])

    def test_scores_and_general_regression(self):
        baseline = assess(self.model(self.expected), self.cases, 64)
        changed = self.expected.copy()
        changed[2] = "每个子任务的并发数"
        changed[-1] = ""
        candidate = assess(self.model(changed), self.cases, 64)
        self.assertEqual(candidate["scores"]["domain_pass"], 5 / 6)
        self.assertAlmostEqual(candidate["scores"]["keypoint_recall"], 8 / 9)
        gate = compare(candidate, baseline, self.suite["thresholds"])
        self.assertEqual(gate["regressed_cases"], ["async-capacity", "translate"])
        self.assertFalse(gate["checks"]["max_general_drop"])
        self.assertFalse(gate["passed"])
        self.assertTrue(compare(baseline, baseline, self.suite["thresholds"])["passed"])

    def test_invalid_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.yaml"
            self.cases[0]["keypoints"] = [[]]
            path.write_text(yaml.safe_dump(self.suite))
            with self.assertRaises(ValueError):
                load_suite(path)

    def test_gate_writes_report_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            args = ["benchmark_qwen3.py", "new", "--baseline", "old", "--output", str(output), "--gate"]
            models = [self.model(self.expected), self.model([""] * len(self.cases))]
            with patch("sys.argv", args), patch("scripts.benchmark_qwen3.AutoModel.from_pretrained",
                                                 side_effect=models), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 1)
            report = json.loads(output.read_text())
            self.assertFalse(report["gate"]["passed"])
            self.assertEqual(len(report["candidate"]["examples"]), len(self.cases))
