import json
import tempfile
import unittest
from pathlib import Path

from minillm.data.shards import Shards, build_index


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "train.idx"
        folder = self.root / "train"
        folder.mkdir()
        for name, start, end in (("a", 0, 7), ("b", 7, 7), ("c", 7, 23)):
            lines = [json.dumps(dict(text=str(i), prompt=str(i), chosen="好", rejected="差"),
                                ensure_ascii=False) for i in range(start, end)]
            (folder / f"{name}.jsonl").write_text("\n\n".join(lines), encoding="utf-8")
        self.data = Shards(self.root, self.index, build_index(self.root, self.index))

    def test_order_and_strides(self):
        self.assertEqual(self.index.stat().st_size, 23 * 8)
        expected = [(str(i),) for i in range(23)]
        self.assertEqual(list(self.data.rows("cpt")), expected)
        opts = dict(seed=71, shuffle_buffer=5)
        ordered = list(self.data.rows("cpt", **opts))
        self.assertCountEqual(ordered, expected)
        self.assertNotEqual(list(self.data.rows("cpt", epoch=1, **opts)), ordered)
        for start in (0, 6, 12, 18):
            for rank in range(3):
                actual = self.data.rows("cpt", start=start, rank=rank, world=3, **opts)
                self.assertEqual(list(actual), ordered[start + rank::3])

    def test_pair_reference(self):
        data = self.data.rows("dpo", reference=list(range(23)), seed=17, shuffle_buffer=4)
        self.assertEqual(sorted((int(pair[0][0]), score) for pair, score in data),
                         [(i, i) for i in range(23)])

    def test_conflict_and_signature(self):
        (self.root / "train/a.jsonl").write_text('{"text":"new"}')
        updated = Shards(self.root, self.index, build_index(self.root, self.index))
        self.assertNotEqual(updated.signature, self.data.signature)
        (self.root / "train.jsonl").touch()
        with self.assertRaisesRegex(ValueError, "同时存在"):
            build_index(self.root, self.index)
