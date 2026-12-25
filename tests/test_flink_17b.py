import json
import math
import tempfile
import unittest
from pathlib import Path

from minillm.data.incremental import file_digest
from minillm.evaluation.suite import compare, load_suite, score_answers
from scripts.compare_flink_sft import read
from scripts.finetune_flink_17b import REPORTS, TOPICS, inputs, verify_comparison


class Flink17BTests(unittest.TestCase):
    def setUp(self):
        self.prior = {k: json.loads(p.read_text()) for k, p in REPORTS.items()}
        self.files = self.prior["sizes"]["candidate"]["files"]

    def test_mismatched_references(self):
        verify_comparison(self.prior, self.files)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            verify_comparison(self.prior, self.prior["sizes"]["baseline"]["files"])
        self.prior["applied"]["suite_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "suite"):
            verify_comparison(self.prior, self.files)

    def test_data_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stages = inputs(root, self.prior)
            self.assertEqual([s["rows"] for s in stages.values()], [25, 458])
            initial = read(root / "initial.jsonl")
            update = read(root / "incremental.jsonl")
            self.assertEqual(sum(row.get("status") == "pending" for row in update), 420)
            self.assertTrue(all(row in update for row in initial))
            self.assertEqual(stages["initial"]["sha256"],
                             self.prior["sft-comparison"]["results"]["base_sft"]["sha256"])
            self.assertEqual(stages["incremental"]["sha256"], self.prior["420-pilot"]["train_sha256"])

    def test_report(self):
        report = json.loads(Path("reports/flink-17b-v1.json").read_text())
        self.assertTrue(report["experimental"])
        self.assertEqual(report["pending"], 420)
        self.assertEqual(report["files"], self.files)
        self.assertEqual(report["references"], {k: file_digest(p) for k, p in REPORTS.items()})
        with tempfile.TemporaryDirectory() as tmp:
            stages = inputs(Path(tmp), self.prior)
        for name, expected in stages.items():
            stage = report["stages"][name]
            for key, value in expected.items():
                self.assertEqual(stage[key], value)
            result = stage["evaluation"]
            self.assertTrue(math.isfinite(stage["train_loss"]))
            self.assertTrue(all(math.isfinite(x) for x in result["answer_loss"].values()))
            for suite in TOPICS:
                config = load_suite(Path(f"configs/evaluation/{suite}.yaml"))
                run = result[suite]
                replay = score_answers(config["cases"], [r["answer"] for r in run["examples"]])
                large = self.prior["sizes"]["candidate"][suite]
                if suite == "flink_applied_v1":
                    small = self.prior["applied"]["baseline" if name == "initial" else "candidate"]
                else:
                    small = self.prior["420-pilot"]["before" if name == "initial" else "after"][suite]
                replay["vs_original_17b"] = compare(replay, large, config["thresholds"])
                replay["vs_tuned_06b"] = compare(replay, small, config["thresholds"])
                self.assertEqual(run, replay)
