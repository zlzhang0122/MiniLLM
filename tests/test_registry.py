import json
import tempfile
import unittest
from pathlib import Path

from minillm.registry import register, resolve, select, switch, versions


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "registry.sqlite"

    def add(self, name, loss, question="Q"):
        folder = self.root / name
        folder.mkdir()
        for file in ("adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            (folder / file).write_text(name)
        (folder / "adapter_config.json").write_text('{"base_model_name_or_path":"base"}')
        score = dict(answer_loss=loss, exact_match=0, examples=[dict(question=question, expected="A")])
        report = dict(config=dict(max_new_tokens=32), after_validation=score,
                      after_test=dict(score, answer_loss=10-loss))
        (folder / "metrics.json").write_text(json.dumps(report))
        register(name, folder, self.db)
        return folder

    def test_ranking_and_protocol(self):
        first = self.add("v1", 3)
        self.add("v2", 2)
        self.assertEqual(select([], self.db)[0]["name"], "v2")
        self.assertFalse(any(item["active"] for item in versions(self.db).values()))
        with self.assertRaises(ValueError):
            register("alias", first, self.db)
        self.add("other", 1, "different")
        with self.assertRaisesRegex(ValueError, "评测"):
            select([], self.db)
        self.assertEqual(select(["v1", "v2"], self.db)[0]["name"], "v2")

    def test_failed_rollback_preserves_current(self):
        first = self.add("v1", 3)
        second = self.add("v2", 2)
        with self.assertRaises(ValueError):
            resolve("@active", self.db)
        switch("v1", self.db)
        switch("v2", self.db)
        switch("v2", self.db)
        weights = first / "adapter_model.safetensors"
        weights.write_text("changed")
        with self.assertRaises(ValueError):
            switch(registry=self.db)
        self.assertEqual(resolve("@active", self.db), str(second))
        weights.write_text("v1")
        self.assertEqual(switch(registry=self.db), "v1")
        with self.assertRaises(ValueError):
            switch(registry=self.db)
