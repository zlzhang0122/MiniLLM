import json
import tempfile
import unittest
from pathlib import Path

import yaml

from minillm.data.incremental import file_digest
from scripts.calibrate_flink_judge import calibrate, load_pairs, summarize
from scripts.judge_flink_qa import CHECKS

SUITE = Path("configs/evaluation/judge_flink_v1.yaml")


class JudgeCalibrationTests(unittest.TestCase):
    def test_blind_scoring_and_cutoff(self):
        pair = load_pairs(SUITE)[0]
        calls = []

        def vote(prompt):
            row = json.loads(prompt.splitlines()[1])
            self.assertEqual(set(row), {"prompt", "response", "evidence"})
            calls.append(row)
            yes = row["response"] == pair["good"] or CHECKS["answerable"] in prompt
            return "A" if yes == ("A 表示是" in prompt) else "B"

        report = calibrate([pair], vote)
        self.assertEqual(len(calls), 12)
        self.assertEqual(report["overall"]["wins"], 1)
        self.assertEqual(report["zero_false_accept_cutoff"], 2)
        self.assertEqual(report["overall"]["thresholds"][0]["false_accept_rate"], 1)
        self.assertEqual(report["overall"]["thresholds"][1]["accuracy"], 1)

    def test_ties_and_reversals(self):
        rows = [dict(good=dict(score=g), bad=dict(score=b)) for g, b in [(2, 2), (0, 2)]]
        scores = summarize(rows)
        self.assertEqual((scores["wins"], scores["ties"], scores["losses"]), (0, 1, 1))
        self.assertIsNone(scores["thresholds"][-1]["precision"])
        self.assertEqual(scores["thresholds"][1]["precision"], 1/3)
        self.assertEqual(scores["thresholds"][1]["recall"], 0.5)
        report = calibrate(load_pairs(SUITE)[:1], lambda _: "A")
        self.assertIsNone(report["zero_false_accept_cutoff"])

    def test_invalid_controls(self):
        first = load_pairs(SUITE)[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.yaml"
            for rows in ([], [first, first], [dict(first, evidence="absent")],
                         [dict(first, bad=first["good"])]):
                path.write_text(yaml.safe_dump(rows))
                with self.assertRaises(ValueError):
                    load_pairs(path)

    def test_published_metrics(self):
        pairs = load_pairs(SUITE)
        for name in ("base", "lora"):
            report = json.loads(Path(f"reports/flink-judge-calibration-{name}.json").read_text())
            self.assertEqual(report["suite_sha256"], file_digest(SUITE))
            self.assertEqual(report["checks"], CHECKS)
            rows = report["results"]
            for pair, row in zip(pairs, rows, strict=True):
                self.assertEqual((row["id"], row["category"]), (pair["id"], pair["category"]))
                for label in ("good", "bad"):
                    votes = row[label]["votes"]
                    self.assertEqual(set(votes), set(CHECKS))
                    self.assertEqual(row[label]["score"], list(votes.values()).count("yes"))
            self.assertEqual(report["overall"], summarize(rows))
            for category in {pair["category"] for pair in pairs}:
                self.assertEqual(report["by_category"][category],
                                 summarize([r for r in rows if r["category"] == category]))
