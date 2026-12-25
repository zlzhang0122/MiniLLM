import json
import tempfile
import unittest
from pathlib import Path

import yaml

from minillm.data.builder import key
from minillm.data.corpus import build_corpus, paragraphs
from minillm.data.shards import Shards, build_index


class CorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "docs.yaml"
        self.output = self.root / "out"

    def test_markdown(self):
        text = """---
title: hidden
---
# Heading
<!-- comment -->
参见[上文]({{<
ref "target">}})说明
DataStream<String>
~~~java
hidden
~~~
正文"""
        self.assertEqual(list(paragraphs(text, True)), ["参见上文说明 DataStream<String>", "正文"])

    def test_inline_triple_backticks_at_line_start(self):
        text = "```KafkaSink``` 写入。\n```java\nhidden\n```\n后续正文"
        self.assertEqual(list(paragraphs(text, True)), ["KafkaSink 写入。", "后续正文"])

    def test_holdout_priority_and_shards(self):
        common = "A shared paragraph about Flink checkpoints."
        unique = ["Flink keeps operator state in snapshots.", "Watermarks indicate event time progress."]
        (self.root / "train.txt").write_text("\n\n".join([common.upper(), *unique, "short"]))
        (self.root / "test.md").write_text(common)
        docs = [dict(path="train.txt", split="train"), dict(path="test.md", split="test")]
        self.config.write_text(yaml.safe_dump(dict(documents=docs, shard_size=1)))
        report = build_corpus(self.config, self.output)
        self.assertEqual(report["documents"][1]["duplicates"], 1)
        self.assertEqual(report["documents"][1]["filtered"], 1)
        folder = self.output / "cpt"
        index = self.root / "index"
        shards = build_index(folder, index)
        self.assertEqual(len(shards), 2)
        self.assertEqual(list(Shards(folder, index, shards).rows("cpt")), [(s,) for s in unique])
        with self.assertRaises(FileExistsError):
            build_corpus(self.config, self.output)

    def test_failed_build_leaves_no_dataset(self):
        (self.root / "doc.md").write_text("short")
        for extra in (dict(sha256="bad"), {}):
            doc = dict(path="doc.md", split="train", **extra)
            self.config.write_text(yaml.safe_dump(dict(documents=[doc])))
            with self.assertRaises(ValueError):
                build_corpus(self.config, self.output)
            self.assertFalse(self.output.exists())

    def test_flink_inventory(self):
        report = build_corpus("configs/data/flink.yaml", self.output)
        self.assertEqual(len(report["documents"]), 11)
        seen = set()
        for path in (self.output / "cpt").rglob("*.jsonl"):
            for line in path.read_text().splitlines():
                text = json.loads(line)["text"]
                self.assertTrue(25 <= len(text) <= 400)
                self.assertNotIn("{{", text)
                self.assertNotIn(key(text), seen)
                seen.add(key(text))
        self.assertEqual(len(seen), sum(report["counts"].values()))

    def test_sql_markup(self):
        text = "使用 `SELECT *` 读取所有列。\n<table>\n<tr><td>无关</td></tr>\n</table>\n下一段"
        self.assertEqual(list(paragraphs(text, True)), ["使用 SELECT * 读取所有列。", "下一段"])

    def test_expanded_inventory_and_review(self):
        from minillm.data.review import FIELDS, draft, read_table

        base = Path("data/bigdata")
        original = self.root / "original"
        old = build_corpus("configs/data/flink.yaml", original)
        expanded = build_corpus("configs/data/flink-expanded.yaml", self.output)
        self.assertEqual(len(expanded["documents"]), 46)
        self.assertEqual(expanded["documents"][:11], old["documents"])
        self.assertTrue(all(d["split"] == "train" and d["accepted"] for d in expanded["documents"][11:]))
        seen = set()
        for name in ("validation.jsonl", "test.jsonl"):
            self.assertEqual((self.output / "cpt" / name).read_bytes(), (original / "cpt" / name).read_bytes())
            for line in (base / "cpt" / name).read_text().splitlines():
                seen.add(key(json.loads(line)["text"]))
        for path in (self.output / "cpt").rglob("*.jsonl"):
            if path.parent.name == "train":
                for line in path.read_text().splitlines():
                    text = key(json.loads(line)["text"])
                    self.assertNotIn(text, seen)
                    seen.add(text)
        table = self.root / "review.tsv"
        first = base / "candidates.tsv"
        self.assertEqual(draft(self.output, first, table, also=[base / "expanded.tsv", base / "engineering.tsv"]), 106)
        known = {key(json.loads(line)["prompt"]) for p in (base / "sft").glob("*.jsonl")
                 for line in p.read_text().splitlines()}
        for row in read_table(table, FIELDS):
            self.assertEqual(row["status"], "pending")
            self.assertNotIn(key(row["prompt"]), known)
        with self.assertRaisesRegex(ValueError, "重复"):
            draft(self.output, first, self.root / "bad.tsv", also=[first])
