import hashlib
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from minillm.data.incremental import file_digest
from minillm.evaluation.suite import compare, load_suite, score_answers
from scripts.compare_flink_sft import REPLAY, ROOT, SUITES, plan, read


class FlinkComparisonTests(unittest.TestCase):
    def test_matched_updates(self):
        groups = plan(42)
        self.assertEqual(groups, plan(42))
        self.assertCountEqual(groups["base_sft"], read(ROOT / "train.jsonl"))
        self.assertEqual(groups["base_sft"], groups["cpt_sft"])
        for i, extra in enumerate(read(REPLAY)):
            batch = groups["cpt_replay"][3*i:3*i+3]
            self.assertEqual(batch[:-1], groups["base_sft"][2*i:2*i+2])
            self.assertEqual(batch[-1], extra)

    def test_reject_holdout_prompt(self):
        replay = read(REPLAY)
        replay[0]["prompt"] = load_suite(Path("configs/evaluation/flink_extra_v1.yaml"))["cases"][-1]["prompt"]
        with patch("scripts.compare_flink_sft.read", side_effect=lambda path: replay if path == REPLAY else read(path)):
            with self.assertRaisesRegex(ValueError, "保留"):
                plan(42)

    def test_published_results(self):
        report = json.loads(Path("reports/flink-sft-comparison-v1.json").read_text())
        for path, digest in report["inputs"].items():
            self.assertEqual(file_digest(Path(path)), digest)
        groups = plan(report["seed"])
        self.assertEqual(set(groups), set(report["results"]))
        for name, rows in groups.items():
            run = report["results"][name]
            content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), run["sha256"])
            self.assertEqual(len(rows), run["rows"])
            self.assertEqual(math.ceil(len(rows) / run["batch_size"]), 13)
            for suite in SUITES:
                path = Path(f"reports/cpt-{suite}.json")
                self.assertEqual(file_digest(path), report["comparisons"][suite])
                prior = json.loads(path.read_text())
                self.assertEqual(report["max_new_tokens"], prior["max_new_tokens"])
                settings = load_suite(Path(prior["suite"]))
                answers = [r["answer"] for r in run[suite]["examples"]]
                scores = score_answers(settings["cases"], answers)
                gate = compare(scores, prior["baseline"], settings["thresholds"])
                self.assertEqual(run[suite], dict(**scores, gate=gate))
