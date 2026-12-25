import json
import tempfile
import unittest
from pathlib import Path

from minillm.data.corpus import build_corpus
from minillm.data.qa_rules import audit, findings
from scripts.check_flink_qa import benchmark, check
from scripts.flink_overlap import candidates, overlaps, report as overlap_report


class RuleTests(unittest.TestCase):
    def test_overlap_report(self):
        expected = json.loads(Path("reports/flink-overlap-v1.json").read_text(encoding="utf-8"))
        self.assertEqual(overlap_report(), expected)

    def test_revised_review_tables(self):
        from minillm.data.incremental import file_digest
        from minillm.data.review import FIELDS, read_table
        from scripts.prepare_flink_review import BATCHES, prepare

        original = {ident: (q, a) for ident, q, a in candidates()}
        edits = json.loads(Path("reports/flink-revisions-v1.json").read_text(encoding="utf-8"))
        additions = json.loads(Path("reports/flink-revisions-v2.json").read_text(encoding="utf-8"))
        coverage = json.loads(Path("reports/flink-review-coverage.json").read_text(encoding="utf-8"))
        self.assertEqual((len(edits), len(additions)), (8, 20))
        edits.update(additions)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "review"
            prepare(output)
            for name in BATCHES:
                table = output / f"{name}.tsv"
                self.assertEqual(file_digest(table), coverage[name]["table_sha256"])
                for number, row in enumerate(read_table(table, FIELDS), 1):
                    ident = f"{name}:{number}"
                    prompt, answer = original.pop(ident)
                    self.assertEqual(row["prompt"], prompt)
                    self.assertEqual(row["response"], edits.get(ident, {}).get("after", answer))
                    self.assertEqual((row["status"], row["reviewer"]), ("pending", ""))
            self.assertFalse(original)
            report = json.loads((output / "overlap.json").read_text(encoding="utf-8"))
            self.assertEqual((report["candidates"], len(report["matches"])), (420, 30))
            with self.assertRaises(FileExistsError):
                prepare(output)

    def test_review_coverage(self):
        coverage = json.loads(Path("reports/flink-review-coverage.json").read_text(encoding="utf-8"))
        matches = json.loads(Path("reports/flink-overlap-v1.json").read_text(encoding="utf-8"))["matches"]

        def reviewed(stage):
            return {f"{batch}:{number}" for batch, record in coverage.items()
                    for start, end in record[stage] for number in range(start, end + 1)}

        all_ids = {ident for ident, _, _ in candidates()}
        first = reviewed("first_review")
        flagged = reviewed("overlap_review")
        additional = reviewed("additional_review")
        self.assertEqual(first, {f"expanded:{i}" for i in range(1, 107)})
        self.assertEqual(flagged, all_ids & {m[k] for m in matches for k in ("candidate", "other")})
        self.assertEqual(additional, all_ids - first - flagged)
        self.assertEqual(len(additional), 276)
        edits = json.loads(Path("reports/flink-revisions-v2.json").read_text(encoding="utf-8"))
        self.assertTrue(edits.keys() <= additional)

    def test_overlap_pairs(self):
        refs = [("v1", "如何恢复状态？", "甲"), ("v2", "如何恢复状态？", "乙")]
        rows = [("a", "Flink 1.20 中，如何恢复状态？", "丙"), ("b", "不同问题", "丙")]
        matches = overlaps(rows, refs)
        self.assertEqual([(m["candidate"], m["other"]) for m in matches],
                         [("a", "v1"), ("a", "v2"), ("b", "a")])
        self.assertEqual(matches[0]["question"], 1)
        self.assertEqual(matches[-1]["answer"], 1)

    def test_engineering_report(self):
        from minillm.data.review import draft

        base = Path("data/bigdata")
        report = json.loads(Path("reports/flink-engineering-v4.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            review = Path(tmp) / "review.tsv"
            build_corpus("configs/data/flink-expanded.yaml", corpus)
            self.assertEqual(draft(corpus, base / "engineering.tsv", review), 73)
            self.assertEqual(check(corpus, review, base), report)
            self.assertEqual(report["flagged"], 0)

            combined = Path(tmp) / "combined.tsv"
            extra = [base / "expanded.tsv", base / "engineering.tsv"]
            self.assertEqual(draft(corpus, base / "candidates.tsv", combined, also=extra), 106)
            result = check(corpus, combined, base, shared_evidence=True)
            self.assertEqual(result, json.loads(Path("reports/flink-combined-v1.json").read_text()))
            self.assertEqual(result["flagged"], 0)
            self.assertEqual(len(result["shared_evidence"]), 6)

    def test_semantic_review(self):
        from minillm.data.review import FIELDS, draft, read_table

        base = Path("data/bigdata")
        revised = Path("reports/flink-semantic-v1.tsv")
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            original = Path(tmp) / "original.tsv"
            build_corpus("configs/data/flink-expanded.yaml", corpus)
            draft(corpus, base / "candidates.tsv", original,
                  also=[base / "expanded.tsv", base / "engineering.tsv"])
            report = check(corpus, revised, base, shared_evidence=True)
            self.assertEqual((report["rows"], report["flagged"]), (106, 0))
            changed = []
            pairs = zip(read_table(original, FIELDS), read_table(revised, FIELDS), strict=True)
            for number, (before, after) in enumerate(pairs, 1):
                for field in ("source", "sha256", "evidence", "status", "reviewer"):
                    self.assertEqual(before[field], after[field], (number, field))
                if before != after:
                    changed.append(number)
            self.assertEqual(changed, [3, 13, 16, 17, 28, 76, 97])

    def test_combined_candidates(self):
        from minillm.data.builder import key
        from minillm.data.review import FIELDS, draft, known_prompts, read_table
        from minillm.evaluation.suite import load_suite

        base = Path("data/bigdata")
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            build_corpus("configs/data/flink-expanded.yaml", corpus)
            original = Path("reports/flink-semantic-v1.tsv")
            combined = Path(tmp) / "combined.tsv"
            combined.write_text(original.read_text())
            batches = (("streaming", 31), ("operations", 40), ("lifecycle", 44), ("architecture", 39))
            for name, count in batches:
                with self.subTest(batch=name):
                    batch = Path(tmp) / f"{name}.tsv"
                    self.assertEqual(draft(corpus, base / batch.name, batch), count)
                    report = check(corpus, batch, base, shared_evidence=True)
                    expected = Path(f"reports/flink-{name}-v1.json")
                    self.assertEqual(report, json.loads(expected.read_text()))
                    with combined.open("a", encoding="utf-8") as stream:
                        stream.write(batch.read_text().split("\n", 1)[1])
            self.assertEqual(check(corpus, combined, base)["flagged"], 0)
            rows = list(read_table(combined, FIELDS))
            self.assertEqual(len(rows), 260)

            held_out = {key(json.loads(line)["text"]) for split in ("validation", "test")
                        for line in (corpus / "cpt" / f"{split}.jsonl").read_text().splitlines()}
            for name in ("connectors", "lakehouse", "diagnosis", "deployment"):
                with self.subTest(batch=name):
                    extra = Path(tmp) / name
                    table = Path(tmp) / f"{name}.tsv"
                    build_corpus(f"configs/data/flink-{name}.yaml", extra)
                    self.assertEqual(draft(extra, base / table.name, table), 40)
                    report = check(extra, table, base, shared_evidence=True)
                    expected = Path(f"reports/flink-{name}-v1.json")
                    self.assertEqual(report, json.loads(expected.read_text()))
                    self.assertEqual(report["flagged"], 0)
                    rows.extend(read_table(table, FIELDS))
                    for part in (extra / "cpt/train").glob("*.jsonl"):
                        texts = {key(json.loads(line)["text"]) for line in part.read_text().splitlines()}
                        self.assertFalse(held_out & texts, name)
            self.assertEqual(len(rows), 420)
            self.assertEqual([(q, a) for _, q, a in candidates()],
                             [(r["prompt"], r["response"]) for r in rows])
            self.assertTrue(all(r["status"] == "pending" and not r["reviewer"] for r in rows))

            def stem(prompt):
                for prefix in ("Flink 1.20 中，", "Flink CDC 3.3.0 MySQL Source 中，", "Flink CDC 3.3 Paimon Pipeline 中，",
                               "Iceberg 1.7.1 Flink 写入中，", "Flink Kafka 连接器 3.3.0 中，"):
                    prompt = prompt.removeprefix(prefix)
                return key(prompt)

            self.assertEqual(len({stem(r["prompt"]) for r in rows}), len(rows))
            prompts = {key(r["prompt"]) for r in rows}
            self.assertEqual(len(prompts), len(rows))
            self.assertFalse(prompts & known_prompts(base))
            for name in ("flink", "flink_holdout_v1", "flink_extra_v1"):
                cases = load_suite(Path("configs/evaluation") / f"{name}.yaml")["cases"]
                self.assertFalse(prompts & {key(case["prompt"]) for case in cases}, name)

    def test_api_and_intervals(self):
        evidence = "调用 setInterval(n)，单位是毫秒。"
        prompt = "如何设置 1.5 秒的定时器？"
        self.assertEqual(findings(prompt, "env.setInterval(1500)", evidence), [])
        self.assertEqual(findings(prompt, "env.setInterval(15)", evidence), ["interval_mismatch:15"])
        self.assertEqual(findings(prompt, "env.Interval(1500)", evidence), ["unsupported_call:Interval"])
        self.assertEqual(findings("多久？", "60s", "间隔 1 分钟。"), [])
        self.assertEqual(findings("多久？", "60ms", "间隔 1 分钟。"), ["unsupported_duration_ms:60"])
        self.assertEqual(findings("多大？", "32GB", "默认 32MB。"), ["unsupported_quantity:32GB"])
        self.assertEqual(findings("有几个进程？", "1个 JobManager", "一个 _JobManager_"), [])

    def test_shared_duration_unit(self):
        source = "建议尝试 5 或 10 毫秒。"
        self.assertEqual(findings("多久？", "5 毫秒或 10 毫秒", source), [])
        self.assertEqual(findings("多久？", "7 或 10 毫秒", source), ["unsupported_duration_ms:7"])
        self.assertEqual(findings("多久？", "5 秒", source), ["unsupported_duration_ms:5000"])

    def test_cloze_and_steps(self):
        question = "Flink 技术填空：____ 管理资源。填什么？"
        self.assertEqual(findings(question, "Manager", "Manager 管理资源。"), [])
        self.assertEqual(findings(question, "Worker", "Manager 管理资源。"), ["cloze_mismatch"])
        prompt = "如何配置集群？"
        self.assertEqual(findings(prompt, "可以配置。", "支持集群。"), ["procedure_not_shown"])
        self.assertEqual(findings(prompt, "调用 setup()", "调用 setup()。"), [])

    def test_duplicate_and_conflict(self):
        rows = [dict(prompt=q, response=a, evidence="A") for q, a in
                [("Flink?", "A"), ("ＦＬＩＮＫ！", "A"), ("flink", "B")]]
        first, second, third = audit(rows)
        self.assertEqual(first["flags"], ["duplicate", "possible_conflict"])
        self.assertEqual(second["related"], [1, 3])
        self.assertEqual(third["flags"], ["possible_conflict"])
        base = Path("data/bigdata")
        old = json.loads((base / "sft/train.jsonl").read_text().splitlines()[0])
        old.update(response="不一样", evidence="原文")
        self.assertIn("possible_conflict", audit([old], base)[0]["flags"])

    def test_published_reports_and_evidence(self):
        suite = Path("configs/evaluation/judge_flink_v1.yaml")
        self.assertEqual(benchmark(suite), json.loads(Path("reports/flink-rule-calibration-v1.json").read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "data"
            build_corpus("configs/data/flink-expanded.yaml", corpus)
            table = Path("reports/flink-ai-review.tsv")
            report = check(corpus, table, Path("data/bigdata"))
            self.assertEqual(report, json.loads(Path("reports/flink-rule-review-v1.json").read_text()))
            broken = Path(tmp) / "broken.tsv"
            broken.write_text(table.read_text().replace("https://", "other://"))
            with self.assertRaisesRegex(ValueError, "原文"):
                check(corpus, broken, None)
