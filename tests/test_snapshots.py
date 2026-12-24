import tempfile
import unittest
from pathlib import Path

from minillm.data.snapshots import create, diff, verify


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / "input"
        self.first = root / "v1"
        self.second = root / "v2"
        self.shard = self.data / "cpt/train/01.jsonl"
        self.shard.parent.mkdir(parents=True)
        self.shard.write_text('{"source":"docs","text":"first"}\n')
        self.info = create(self.data, self.first)

    def test_history(self):
        self.shard.write_text('{"source":"docs","text":"updated"}\n')
        self.shard.with_name("02.jsonl").write_text('{"text":"added"}')
        second = create(self.data, self.second, self.first)
        self.assertEqual(second["parent"], self.info["version"])
        self.assertEqual(verify(self.first), self.info)
        changes = diff(self.first, self.second)
        self.assertEqual(changes["cpt/train/01.jsonl"]["before"]["sources"], {"docs": 1})
        self.assertIsNone(changes["cpt/train/02.jsonl"]["before"])
        with self.assertRaises(FileExistsError):
            create(self.data, self.first)

    def test_tampering_and_invalid_input(self):
        (self.first / "cpt/train/01.jsonl").write_text('{"text":"other"}')
        with self.assertRaises(ValueError):
            verify(self.first)
        with self.assertRaises(ValueError):
            create(self.data, self.second, self.first)
        self.shard.write_text("{}")
        with self.assertRaises(ValueError):
            create(self.data, self.second)
        self.assertFalse(self.second.exists())
