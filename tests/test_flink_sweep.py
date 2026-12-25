import json
import math
import unittest
from pathlib import Path

import torch

from minillm.data.incremental import file_digest
from minillm.evaluation.suite import compare, load_suite, score_answers
from scripts.flink_sweep import APPLIED, PILOT, TOPICS, VARIANTS, expand, settings


class SweepTests(unittest.TestCase):
    def test_rank_expansion(self):
        a, b = "q.lora_A.weight", "q.lora_B.weight"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            weights = {a: torch.randn(8, 11), b: torch.randn(12, 8)}
            wider = expand(weights)
        self.assertEqual(wider[a].shape, (16, 11))
        self.assertEqual(wider[b].shape, (12, 16))
        self.assertTrue(wider[a][8:].any())
        self.assertFalse(wider[b][:, 8:].any())
        torch.testing.assert_close(wider[b] @ wider[a], weights[b] @ weights[a])
        with self.assertRaises(ValueError):
            expand(wider)

    def test_changes(self):
        pilot = json.loads(PILOT.read_text())
        opts = pilot["training"].copy()
        self.assertEqual(settings(pilot, "second_pass"), opts)
        self.assertEqual(settings(pilot, "higher_lr"), dict(opts, lr=3e-4))
        self.assertEqual(settings(pilot, "rank16"), dict(opts, rank=16, alpha=32))
        self.assertEqual(pilot["training"], opts)

    def test_sweep_report(self):
        report = json.loads(Path("reports/flink-sweep-v1.json").read_text())
        pilot = json.loads(PILOT.read_text())
        applied = json.loads(APPLIED.read_text())
        self.assertEqual(set(report["results"]), set(VARIANTS))
        self.assertEqual(report["probe_size"], 40)
        self.assertEqual(set(report["probe_loss"]), {"control", *VARIANTS})
        self.assertTrue(all(math.isfinite(x) for x in report["probe_loss"].values()))
        for name, result in report["results"].items():
            self.assertEqual(result["variant"], name)
            self.assertTrue(result["experimental"])
            self.assertEqual(result["pilot_sha256"], file_digest(PILOT))
            self.assertEqual(result["applied_sha256"], file_digest(APPLIED))
            self.assertEqual(result["training"], settings(pilot, name))
            self.assertEqual(result["parent"], applied["candidate"]["model"] if name == "second_pass"
                             else pilot["parent"])
            for field in ("train_sha256", "seed", "max_new_tokens"):
                self.assertEqual(result[field], pilot[field])
            for loss in (result["train_loss"], *result["answer_loss"].values()):
                self.assertTrue(math.isfinite(loss))
            for suite in TOPICS:
                config = load_suite(Path(f"configs/evaluation/{suite}.yaml"))
                control = applied["candidate"] if suite == TOPICS[-1] else pilot["after"][suite]
                answers = [row["answer"] for row in result[suite]["examples"]]
                replay = score_answers(config["cases"], answers)
                gate = compare(replay, control, config["thresholds"])
                self.assertEqual(result[suite], dict(**replay, gate=gate))
