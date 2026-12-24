import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from minillm.evaluation.suite import load_suite
from scripts.benchmark_qwen3 import main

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

    def test_activation_requires_unchanged_baseline(self):
        first = self.add("v1", 3)
        self.add("v2", 2)
        third = self.add("v3", 1)
        switch("v1", self.db)
        switch("v3", self.db)
        with self.assertRaisesRegex(ValueError, "基线"):
            switch("v2", self.db, expected_active_path=str(first))
        self.assertEqual(resolve("@active", self.db), str(third))
        self.assertEqual(switch(registry=self.db), "v1")

    def test_benchmark_activation(self):
        first = self.add("v1", 3)
        second = self.add("v2", 2)
        switch("v1", self.db)
        cases = load_suite(Path("configs/evaluation/flink.yaml"))["cases"]
        answers = [case["expected"] for case in cases]
        for passed in (False, True):
            output = self.root / f"{passed}.json"
            args = ["benchmark_qwen3.py", "@v2", "--baseline", "@active", "--registry",
                    str(self.db), "--output", str(output), "--activate-on-pass"]
            model = Mock()
            model.generate.side_effect = answers + (answers if passed else [""] * len(cases))
            with patch("sys.argv", args), patch("scripts.benchmark_qwen3.AutoModel.from_pretrained",
                                                 return_value=model):
                if passed:
                    main()
                else:
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 1)
            self.assertEqual(json.loads(output.read_text())["gate"]["passed"], passed)
            self.assertEqual(resolve("@active", self.db), str(second if passed else first))
        self.assertEqual(switch(registry=self.db), "v1")
