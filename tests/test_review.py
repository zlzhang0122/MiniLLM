import csv
import json
import tempfile
import unittest
from pathlib import Path

from minillm.data.corpus import build_corpus
from minillm.data.incremental import prepare
from minillm.data.review import FIELDS, draft, export, read_table


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.corpus = root / "corpus"
        self.review = root / "review.tsv"
        self.out = root / "delta"
        self.base = Path("data/bigdata")
        build_corpus("configs/data/flink.yaml", self.corpus)
        draft(self.corpus, self.base / "candidates.tsv", self.review)
        self.rows = list(read_table(self.review, FIELDS))

    def publish(self):
        with self.review.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(self.rows)
        return export(self.corpus, self.review, self.base, self.out)

    def test_only_approved_enters_update(self):
        self.rows[0].update(status="approved", reviewer="test")
        self.rows[1]["status"] = "rejected"
        self.assertEqual(self.publish(), 1)
        self.assertEqual(json.loads((self.out / "sft/train.jsonl").read_text()), self.rows[0])
        parent = self.out.parent
        (parent / "adapter_config.json").write_text("{}")
        (parent / "metrics.json").write_text(json.dumps(dict(after_test={}, config=dict(dataset=str(self.base)))))
        info = prepare(parent, self.out, parent, ["sft"], 0, 42)
        self.assertEqual(info["counts"]["sft"]["added"], 1)

    def test_invalid_review(self):
        original = self.rows[0].copy()
        for change in (dict(status="pending"), dict(status="typo"), dict(reviewer=" "),
                       dict(response=""), dict(evidence="changed"), dict(sha256="bad")):
            self.rows[0] = {**original, "status": "approved", "reviewer": "test", **change}
            with self.assertRaises(ValueError):
                self.publish()
            self.assertFalse(self.out.exists())

    def test_prompt_overlap(self):
        self.rows[0].update(status="approved", reviewer="test")
        for split in ("train", "validation", "test"):
            path = self.base / "sft" / f"{split}.jsonl"
            self.rows[0]["prompt"] = json.loads(path.read_text().splitlines()[0])["prompt"].upper() + "！"
            with self.assertRaisesRegex(ValueError, "重复"):
                self.publish()

    def test_all_candidates_distinct(self):
        for row in self.rows:
            row.update(status="approved", reviewer="test")
        self.assertEqual(self.publish(), len(self.rows))

    def test_generated_questions(self):
        from argparse import Namespace
        from unittest.mock import patch
        from scripts.generate_flink_qa import generate

        args = Namespace(corpus=self.corpus, existing=self.base, output=self.out, model="demo",
                         source="", limit=6, offset=0, device="cpu", exclude=[], batch_size=3)
        answers = ["问题：Flink 如何处理这个场景中的故障？", "Flink 如何处理这个场景中的故障?",
                   "Flink 中 FakeMethod 是什么？", "根据上述材料应该如何配置？",
                   self.rows[0]["prompt"], "没有完整问号"]
        with patch("scripts.generate_flink_qa.AutoModel.from_pretrained"), patch(
                "scripts.generate_flink_qa.questions", side_effect=[answers[:3], answers[3:]]):
            report = generate(args)
        self.assertEqual(report["counts"], dict(pending=1, duplicate=2, unknown_term=1, context=1, format=1))
        self.assertEqual(len((self.out / "audit.jsonl").read_text().splitlines()), 6)
        table = self.out / "review.tsv"
        row, = read_table(table, FIELDS)
        self.assertEqual(row["response"], row["evidence"])
        self.assertEqual(row["status"], "pending")
        with self.assertRaisesRegex(ValueError, "没有已批准"):
            export(self.corpus, table, self.base, self.out / "export")
        args.exclude = [table]
        args.limit = 1
        args.output = self.out / "next"
        with patch("scripts.generate_flink_qa.AutoModel.from_pretrained"), patch(
                "scripts.generate_flink_qa.questions", return_value=answers[:1]):
            self.assertEqual(generate(args)["counts"], {"duplicate": 1})

    def test_extractive_cloze(self):
        from scripts.generate_flink_qa import cloze

        text = "_JobMaster_ 负责管理单个JobGraph的执行。"
        question, answer = cloze("Flink 中，JobMaster 管理作业。", text)
        self.assertEqual(answer, "JobMaster")
        self.assertIn("____", question)
        self.assertNotIn(answer, question)
        self.assertEqual(cloze("Flink 中，FakeMethod 管理作业。", text), (None, None))
        self.assertEqual(cloze("Flink 中，JobMaster 管理作业。", text.replace("JobMaster", "JobMasters")),
                         (None, None))
