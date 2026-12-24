import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from minillm.data.corpus import build_corpus
from minillm.data.qa_api import chat
from minillm.data.review import FIELDS, export, read_table
from scripts.generate_flink_qa import generate
from scripts.judge_flink_qa import evaluate_row, inputs, run


class JudgeTests(unittest.TestCase):
    def test_decisions(self):
        row = dict(prompt="Q", response="A", evidence="E")
        answers = iter("ABBAAA")
        votes = evaluate_row(row, lambda _: next(answers))
        self.assertEqual(votes, dict(answerable="yes", grounded="no", relevant="uncertain"))
        with self.assertRaises(ValueError):
            evaluate_row(row, lambda _: "unknown")

    def test_external_transport(self):
        with patch("minillm.data.qa_api.HTTPSConnection") as conn, patch.dict(
                "os.environ", MINILLM_QA_API_KEY="test-token"):
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"message":{"content":"A"}}]}'
            self.assertEqual(chat("https://example.org/chat", "teacher", "Q", 8), "A")
            method, target, body, headers = conn.return_value.request.call_args.args
            self.assertEqual((method, target), ("POST", "/chat"))
            self.assertEqual(json.loads(body)["model"], "teacher")
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            response.status = 302
            with self.assertRaises(ValueError):
                chat("https://example.org/chat", "teacher", "Q", 8)
            with self.assertRaises(ValueError):
                chat("http://example.org/chat", "teacher", "Q", 8)

    def test_teacher_to_review(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        corpus, drafts = root / "corpus", root / "drafts"
        build_corpus("configs/data/flink.yaml", corpus)
        args = Namespace(corpus=corpus, existing=Path("data/bigdata"), source="", limit=2,
                         offset=0, batch_size=2, exclude=[], output=drafts,
                         model="teacher", endpoint="https://example.org/chat")
        with patch("scripts.generate_flink_qa.chat", side_effect=["Flink 如何进行首次配置？", "Flink 如何执行定期维护？"]):
            generate(args)
        args = Namespace(corpus=corpus, drafts=drafts, judge="teacher",
                         output=root / "scores", endpoint="https://example.org/chat")
        with self.assertRaisesRegex(ValueError, "不同"):
            inputs(args)
        args.judge = "reviewer"
        with patch("scripts.judge_flink_qa.chat", side_effect=list("BA" * 3 + "AB" * 3)):
            report = run(args)
        self.assertEqual([r["score"] for r in report["results"]], [3, 0])
        table = args.output / "review.tsv"
        rows = list(read_table(table, FIELDS))
        self.assertEqual(rows[0]["prompt"], "Flink 如何执行定期维护？")
        self.assertTrue(all(row["status"] == "pending" for row in rows))
        with self.assertRaisesRegex(ValueError, "没有已批准"):
            export(corpus, table, Path("data/bigdata"), root / "export")
        (drafts / "review.tsv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "生成时不同"):
            inputs(args)
