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
