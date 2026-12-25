import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from minillm.data.builder import key
from minillm.data.incremental import file_digest
from minillm.data.review import FIELDS, read_table
from minillm.evaluation.suite import compare, grade, load_suite, score_answers
from scripts.experiment_flink_420 import plan
from scripts.flink_overlap import references
from scripts.prepare_flink_review import BATCHES, prepare

SUITE = Path("configs/evaluation/flink_applied_v1.yaml")


class AppliedTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_suite(SUITE)
        self.cases = self.settings["cases"]

    def test_new_prompts_and_training_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "review"
            prepare(root)
            prompts = {key(row["prompt"]) for row in plan(root)}
            prompts.update(key(q) for _, q, _ in references())
            refs = {f"{name}:{i}" for name in BATCHES
                    for i, row in enumerate(read_table(root / f"{name}.tsv", FIELDS), 1)
                    if row["evidence"]}
        counts = Counter()
        for case in self.cases:
            prompt = key(case["prompt"])
            self.assertNotIn(prompt, prompts)
            prompts.add(prompt)
            if case["group"] == "domain":
                self.assertTrue(case["refs"])
                self.assertTrue(set(case["refs"]) <= refs)
            counts[case["id"].split("-")[0]] += 1
        self.assertEqual(counts, dict(rocks=4, checkpoint=4, kafka=4, cdc=4, sql=4, control=5))

    def test_strict_answers(self):
        strict = [c for c in self.cases if c.get("match") == "exact"]
        self.assertEqual(len(strict), 10)
        for case in strict:
            self.assertTrue(grade(case, " " + case["expected"] + "\n")["passed"])
            self.assertFalse(grade(case, case["expected"] + " 或其他值")["passed"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.yaml"
            path.write_text(SUITE.read_text().replace("match: exact", "match: typo"))
            with self.assertRaisesRegex(ValueError, "匹配方式"):
                load_suite(path)

    def test_published_scores(self):
        report = json.loads(Path("reports/flink-applied-v1.json").read_text())
        self.assertEqual(report["suite_sha256"], file_digest(SUITE))
        self.assertEqual(report["thresholds"], self.settings["thresholds"])
        self.assertTrue(report["batch_suite"])
        self.assertEqual(report["max_new_tokens"], 64)
        for role in ("baseline", "candidate"):
            run = report[role]
            replay = score_answers(self.cases, [r["answer"] for r in run["examples"]])
            self.assertEqual(replay["examples"], run["examples"])
            self.assertEqual(replay["scores"], run["scores"])
        self.assertEqual(report["gate"], compare(report["candidate"], report["baseline"],
                                                 self.settings["thresholds"]))
