import json
import math
import tempfile
import unittest
from pathlib import Path

from minillm.data.incremental import file_digest
from minillm.evaluation.suite import compare, load_suite, score_answers
from scripts.compare_flink_sizes import PREFIX, TOPICS, fingerprint


class FlinkSizeTests(unittest.TestCase):
    def test_local_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
                (root / name).write_text("{}")
            weights = root / "model.safetensors"
            weights.write_bytes(b"test")
            self.assertEqual(fingerprint(root)[weights.name], file_digest(weights))
            weights.rename(root / "first.safetensors")
            index = {"weight_map": {"a": "first.safetensors", "b": "second.safetensors"}}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaises(FileNotFoundError):
                fingerprint(root)
            (root / "second.safetensors").write_bytes(b"second")
            self.assertTrue(set(index["weight_map"].values()) <= fingerprint(root).keys())
            (root / "adapter_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "LoRA"):
                fingerprint(root)

    def test_published_scores(self):
        original = json.loads(Path("reports/flink-sizes-v1.json").read_text())
        concise = json.loads(Path("reports/flink-sizes-concise-v1.json").read_text())
        self.assertEqual(concise["prompt_prefix"], PREFIX)
        self.assertNotIn("prompt_prefix", original)
        for role in ("baseline", "candidate"):
            self.assertEqual(original[role]["files"], concise[role]["files"])
            self.assertEqual(original[role]["answer_loss"], concise[role]["answer_loss"])
        for report in (original, concise):
            self.check_scores(report)

    def check_scores(self, report):
        for path, digest in report["inputs"].items():
            self.assertEqual(file_digest(Path(path)), digest)
        self.assertTrue(report["batch_suite"])
        self.assertEqual(report["max_new_tokens"], 64)
        small, large = report["baseline"], report["candidate"]
        self.assertLess(small["parameters"], large["parameters"])
        self.assertEqual(small["dtype"], large["dtype"])
        for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            self.assertEqual(small["files"][name], large["files"][name])
        for name in TOPICS:
            suite = load_suite(Path(f"configs/evaluation/{name}.yaml"))
            for case in suite["cases"]:
                case["prompt"] = report.get("prompt_prefix", "") + case["prompt"]
            for model in (small, large):
                self.assertTrue(all(math.isfinite(v) for v in model["answer_loss"].values()))
                answers = [row["answer"] for row in model[name]["examples"]]
                self.assertEqual(model[name], score_answers(suite["cases"], answers))
            self.assertEqual(report["gates"][name], compare(large[name], small[name], suite["thresholds"]))
