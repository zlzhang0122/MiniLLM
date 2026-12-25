import csv
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import yaml

from minillm.data.builder import SOURCES, key, split
from minillm.data.incremental import file_digest, training_rows
from minillm.evaluation.suite import assess, compare, grade, load_suite


ROOT = Path("data/bigdata")
SUITE = Path("configs/evaluation/flink_holdout_v1.yaml")


class FlinkHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_suite(SUITE)["cases"]
        self.extra = load_suite(SUITE.with_name("flink_extra_v1.yaml"))["cases"]

    def test_prompt_isolation(self):
        known = {key(c["prompt"]) for c in load_suite(SUITE.with_name("flink.yaml"))["cases"]}
        for name in ("questions.tsv", "candidates.tsv", "expanded.tsv", "engineering.tsv"):
            with (ROOT / name).open(encoding="utf-8") as stream:
                known.update(key(row["prompt"]) for row in csv.DictReader(stream, delimiter="\t"))
        for stage in ("sft", "dpo"):
            known.update(key(row["prompt"]) for row, _ in training_rows(ROOT, stage))
        for part in ("validation", "test"):
            path = ROOT / "sft" / f"{part}.jsonl"
            known.update(key(json.loads(line)["prompt"]) for line in path.read_text().splitlines())
        for case in self.cases + self.extra:
            prompt = key(case["prompt"])
            self.assertNotIn(prompt, known, case["id"])
            known.add(prompt)

    def test_evidence_from_held_out_documents(self):
        docs = yaml.safe_load(Path("configs/data/flink.yaml").read_text())["documents"]
        held = {d["source"]: d["sha256"] for d in docs if d["split"] == "test"}
        trained = {json.loads(line)["source"] for stage in ("cpt", "sft", "dpo")
                   for _, line in training_rows(ROOT, stage)}
        for case in self.cases + self.extra:
            if case["group"] == "domain":
                topic = case["source"]
                source = SOURCES[topic]
                self.assertEqual(split(topic), "test")
                self.assertNotIn(source, trained)
                path = ROOT / "raw" / f"{topic}.md"
                self.assertEqual(file_digest(path), held[source])
                self.assertTrue(case["evidence"].strip())
                self.assertIn(case["evidence"], path.read_text(), case["id"])
            self.assertFalse(grade(case, "")["passed"])
            for term in case.get("forbidden", []):
                self.assertFalse(grade(case, case["expected"] + " " + term)["passed"])

    def test_full_cpt_reports(self):
        training = json.loads(Path("reports/flink-cpt-full.json").read_text())
        self.assertTrue(training["cpt_only"])
        self.assertEqual(training["step"], 363)
        files = training["dataset"]["files"]
        self.assertEqual(sum(v["rows"] for k, v in files.items() if k.startswith("cpt/")), 1451)
        for name in ("flink_holdout_v1", "flink_extra_v1"):
            suite = SUITE.with_name(name + ".yaml")
            settings = load_suite(suite)
            report = json.loads(Path(f"reports/cpt-{name}.json").read_text())
            self.assertEqual(report["suite_sha256"], file_digest(suite))
            self.assertEqual(report["candidate"]["model"], training["config"]["output"])
            for role in ("baseline", "candidate"):
                model = Mock()
                model.generate.side_effect = [r["answer"] for r in report[role]["examples"]]
                result = assess(model, settings["cases"], report["max_new_tokens"])
                self.assertEqual(result["scores"], report[role]["scores"])
                self.assertEqual(result["examples"], report[role]["examples"])
            self.assertEqual(report["gate"], compare(report["candidate"], report["baseline"],
                                                     settings["thresholds"]))

    def test_published_scores(self):
        report = json.loads(Path("reports/flink-holdout-v1.json").read_text())
        self.assertEqual(report["suite_sha256"], file_digest(SUITE))
        self.assertEqual(report["thresholds"], load_suite(SUITE)["thresholds"])
        for role in ("baseline", "candidate"):
            run = report[role]
            model = Mock()
            model.generate.side_effect = [row["answer"] for row in run["examples"]]
            replay = assess(model, self.cases, report["max_new_tokens"])
            self.assertEqual(replay["examples"], run["examples"])
            self.assertEqual(replay["scores"], run["scores"])
        self.assertEqual(report["gate"], compare(report["candidate"], report["baseline"], report["thresholds"]))
