import csv
import hashlib
import json
import tempfile
import unittest
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from minillm.data.incremental import file_digest, prepare as prepare_update
from minillm.data.review import FIELDS, read_table
from minillm.evaluation.suite import compare, load_suite, score_answers
from scripts.compare_flink_sft import REPLAY, ROOT, SUITES, read
from scripts.experiment_flink_420 import plan
from scripts.export_flink_review import export_review
from scripts.prepare_flink_review import prepare


class Flink420Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "drafts"
        self.out = Path(tmp.name) / "delta"
        prepare(self.folder)

    def edit(self, batch, **updates):
        path = self.folder / f"{batch}.tsv"
        rows = list(read_table(path, FIELDS))
        rows[0].update(status="approved", reviewer="fixture")
        rows[0].update(updates)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        return rows[0]

    def test_approved_only(self):
        with self.assertRaisesRegex(ValueError, "没有已批准"):
            export_review(self.folder, self.out)
        self.assertFalse(self.out.exists())
        a = self.edit("expanded")
        b = self.edit("deployment")
        self.edit("diagnosis", status="rejected")
        self.assertEqual(export_review(self.folder, self.out), 2)
        self.assertEqual(read(self.out / "sft/train.jsonl"), [a, b])
        with self.assertRaisesRegex(ValueError, "实验版本"):
            plan(self.folder)

    def test_cross_table_and_evaluation_duplicates(self):
        a = self.edit("expanded")
        held = load_suite(Path("configs/evaluation/flink_extra_v1.yaml"))["cases"][0]
        for prompt in (a["prompt"].upper() + "！", held["prompt"]):
            self.edit("deployment", prompt=prompt)
            with self.assertRaisesRegex(ValueError, "重复"):
                export_review(self.folder, self.out)
            self.assertFalse(self.out.exists())

    def test_repeated_export_checks_full_history(self):
        root = self.out.parent
        first = self.edit("expanded")
        export_review(self.folder, self.out)
        (root / "adapter_config.json").write_text("{}")
        (root / "metrics.json").write_text(json.dumps(dict(after_test={}, config=dict(dataset="data/bigdata"))))
        prepare_update(root, self.out, root, ["sft"], 0, 42)
        existing = root / "update"
        target = root / "next"
        with self.assertRaisesRegex(ValueError, "重复"):
            export_review(self.folder, target, existing)
        with self.assertRaisesRegex(ValueError, "没有已批准"):
            export_review(self.folder, target, existing, skip_trained=True)
        self.assertFalse(target.exists())

        # With replay disabled, this older pair exists only in the ledger.
        old = read(ROOT / "train.jsonl")[0]
        self.edit("deployment", prompt=old["prompt"], response=old["response"])
        new = self.edit("lakehouse")
        self.edit("diagnosis", status="rejected")
        summary = export_review(self.folder, None, existing, skip_trained=True)
        self.assertEqual(summary["deployment.tsv"]["trained"], 1)
        self.assertEqual(summary["expanded.tsv"]["trained"], 1)
        self.assertEqual(summary["diagnosis.tsv"]["rejected"], 1)
        self.assertEqual(summary["lakehouse.tsv"], dict(pending=39, rejected=0, trained=0, new=1))
        self.assertEqual(export_review(self.folder, target, existing, skip_trained=True), 1)
        self.assertEqual(read(target / "sft/train.jsonl"), [new])

        for change in (dict(response="修订答案"), dict(prompt=first["prompt"] + "！")):
            self.edit("expanded", **{**first, **change})
            with self.assertRaisesRegex(ValueError, "冲突"):
                export_review(self.folder, None, existing, skip_trained=True)
        (existing / "history.sqlite").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "摘要"):
            export_review(self.folder, None, existing, skip_trained=True)

    def test_optional_practice_batch(self):
        original = self.folder
        self.folder = original.parent / "extended"
        prepare(self.folder, practice=True)
        for table in original.glob("*.tsv"):
            self.assertEqual(file_digest(table), file_digest(self.folder / table.name))
        report = json.loads((self.folder / "practice.json").read_text())
        self.assertEqual(report, json.loads(Path("reports/flink-practice-v1.json").read_text()))
        self.assertEqual((report["rows"], report["flagged"], report["shared_evidence"]), (40, 0, []))
        overlap = json.loads((self.folder / "overlap.json").read_text())
        self.assertEqual(overlap["candidates"], 460)
        self.assertFalse(any(m["candidate"].startswith("practice:") for m in overlap["matches"]))
        self.assertEqual(export_review(self.folder, None)["practice.tsv"]["pending"], 40)
        row = self.edit("practice")
        self.assertEqual(export_review(self.folder, self.out), 1)
        self.assertEqual(read(self.out / "sft/train.jsonl"), [row])
        self.edit("deployment", prompt=row["prompt"])
        with self.assertRaisesRegex(ValueError, "重复"):
            export_review(self.folder, None)

    def test_all_batches_and_cross_batch_checks(self):
        self.folder = self.folder.parent / "all"
        prepare(self.folder, all_batches=True)
        report = json.loads((self.folder / "reliability.json").read_text())
        self.assertEqual(report, json.loads(Path("reports/flink-reliability-v1.json").read_text()))
        self.assertEqual((report["rows"], report["flagged"], report["shared_evidence"]), (40, 0, []))
        overlap = json.loads((self.folder / "overlap.json").read_text())
        self.assertEqual(overlap["candidates"], 500)
        pairs = [(m["candidate"], m["other"]) for m in overlap["matches"]
                 if m["candidate"].startswith("reliability:")]
        self.assertEqual(pairs, [("reliability:31", "expanded:24")])
        summary = export_review(self.folder, None)
        self.assertEqual(sum(s["pending"] for s in summary.values()), 500)
        self.assertEqual(sum(s["new"] for s in summary.values()), 0)
        previous = {row["evidence"] for name in ("expanded", "practice")
                    for row in read_table(self.folder / f"{name}.tsv", FIELDS)}
        rows = list(read_table(self.folder / "reliability.tsv", FIELDS))
        self.assertTrue(previous.isdisjoint(row["evidence"] for row in rows))
        row = self.edit("reliability")
        self.assertEqual(export_review(self.folder, self.out), 1)
        self.assertEqual(read(self.out / "sft/train.jsonl"), [row])
        self.edit("practice", prompt=row["prompt"])
        with self.assertRaisesRegex(ValueError, "重复"):
            export_review(self.folder, None)

    def test_experiment_inputs(self):
        rows = plan(self.folder)
        self.assertEqual(rows, plan(self.folder))
        self.assertEqual(len(rows), 458)
        self.assertEqual(sum(r.get("status") == "pending" for r in rows), 420)
        replay = read(REPLAY)
        replay[0]["prompt"] = load_suite(Path("configs/evaluation/flink.yaml"))["cases"][0]["prompt"]
        with patch("scripts.experiment_flink_420.read", side_effect=lambda p: replay if p == REPLAY else read(p)):
            with self.assertRaisesRegex(ValueError, "保留"):
                plan(self.folder)

        replay = read(REPLAY)
        replay[0]["source"] = read(ROOT / "test.jsonl")[0]["source"]
        with patch("scripts.experiment_flink_420.read", side_effect=lambda p: replay if p == REPLAY else read(p)):
            with self.assertRaisesRegex(ValueError, "来源"):
                plan(self.folder)

    def test_published_report(self):
        report = json.loads(Path("reports/flink-420-pilot-v1.json").read_text(encoding="utf-8"))
        self.assertTrue(report["experimental"])
        self.assertEqual(report["pending"], 420)
        self.assertTrue(isfinite(report["train_loss"]))
        self.assertNotEqual(report["adapter_sha256"], report["inputs"][report["parent"] + "/adapter_model.safetensors"])
        for label in ("before", "after"):
            self.assertTrue(all(isfinite(x) for x in report[label]["answer_loss"].values()))
        for path, digest in report["inputs"].items():
            if not path.startswith("outputs/"):
                self.assertEqual(file_digest(Path(path)), digest)
        rows = plan(self.folder)
        self.assertEqual(len(rows), report["rows"])
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), report["train_sha256"])
        for suite in SUITES:
            config = load_suite(Path(f"configs/evaluation/{suite}.yaml"))
            for label in ("before", "after"):
                run = report[label][suite]
                scores = score_answers(config["cases"], [row["answer"] for row in run["examples"]])
                if label == "after":
                    scores["gate"] = compare(scores, report["before"][suite], config["thresholds"])
                self.assertEqual(run, scores)
