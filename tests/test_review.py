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
