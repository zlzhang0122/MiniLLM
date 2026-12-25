import csv
import hashlib
import json
import unittest
from pathlib import Path

from minillm.data.builder import key
from minillm.data.incremental import file_digest
from minillm.data.qa_rules import findings
from minillm.evaluation.suite import load_suite, score_answers
from scripts.continual_flink import schedule
from scripts.generate_flink_qa import draft_question


class ContinualTests(unittest.TestCase):
    def test_cloze(self):
        seen = set()
        text = "用户可以通过实现 CheckpointedFunction 接口来使用 operator state。"
        prompt, answer, reason = draft_question(text, text, seen, True)
        self.assertEqual((answer, reason), ("CheckpointedFunction", "cloze"))
        self.assertIn("____", prompt)
        self.assertEqual(draft_question(text, text, seen, True)[2], "duplicate")
        text = "这种策略在 RocksDBStateBackend 的增量 checkpoint 模式下无效。"
        self.assertEqual(draft_question(text, text, seen, True)[2], "context")

    def test_pending(self):
        path = Path("reports/flink-cloze-review.tsv")
        summary = json.loads(Path("reports/flink-cloze-summary.json").read_text())
        self.assertEqual(file_digest(path), summary["review_sha256"])
        seen = set()
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                self.assertEqual(row["status"], "pending")
                self.assertFalse(findings(row["prompt"], row["response"], row["evidence"]))
                seen.add(key(row["prompt"]))
        self.assertEqual(len(seen), summary["pending"])

    def test_rounds(self):
        report = json.loads(Path("reports/flink-five-v1.json").read_text())
        suite = Path("configs/evaluation/flink_holdout_v1.yaml")
        self.assertEqual(file_digest(suite), report["suite_sha256"])
        cases = load_suite(suite)["cases"]
        rows = [json.loads(line) for line in Path("data/bigdata/sft/train.jsonl").read_text().splitlines()]
        rounds = list(schedule(rows, report["seed"]))
        self.assertCountEqual([r for _, new, _ in rounds for r in new], rows)
        self.assertEqual(len(report["results"]), 6)
        for i, result in enumerate(report["results"]):
            self.assertEqual(result["round"], i)
            scores = score_answers(cases, [r["answer"] for r in result["examples"]])
            self.assertEqual(scores["scores"], result["scores"])
            self.assertEqual(scores["examples"], result["examples"])
            if i:
                old, new, replay = rounds[i - 1]
                self.assertEqual(len(replay), int(i > 1))
                self.assertTrue(all(row in old for row in replay))
                content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new + replay)
                self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), result["sha256"])
