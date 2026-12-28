import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from minillm import cli, dag, dashboard, jobs


class DagTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = self.root / "jobs"
        self.path = self.root / "dag.yaml"
        model = self.root / "model.yaml"
        model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        dataset = self.root / "data.jsonl"
        dataset.write_text('{"prompt":"q","response":"a"}\n' * 2)
        suite = self.root / "suite.yaml"
        suite.write_text("""
thresholds: {min_domain_pass: 0, min_keypoint_recall: 0, max_risk_rate: 1, max_general_drop: 1}
cases:
  - {id: d, group: domain, prompt: abc, expected: abc, keypoints: [[abc]]}
  - {id: g, group: general, prompt: def, expected: def}
""")
        self.recipe = self.root / "workflow.yaml"
        self.recipe.write_text(yaml.safe_dump(dict(suite=str(suite), max_tokens=1,
            training=dict(name="train_submit", arguments=dict(model=str(model), dataset=str(dataset))))))
        self.node = dict(recipe=str(self.recipe))
        self.tools = {k.replace(" ", "_"): v for k, v in cli.build()[1].items()}

    def call(self, op, **options):
        args = dict(dag_id="test", jobs_dir=str(self.jobs))
        if op == "submit":
            args.update(recipe=str(self.path), registry=str(self.root / "registry.sqlite"))
        if op != "status":
            args["wait"] = True
        return cli.invoke(self.tools, dict(name="dag_" + op, arguments=args | options))

    def graph(self, **nodes):
        self.path.write_text(yaml.safe_dump(dict(nodes=nodes, max_parallel=2)))

    def test_validate(self):
        for spec in [dict(needs=["unknown"]), dict(needs=["a"]), dict(retries=-1), dict(when="bad"), dict(model_from="missing")]:
            self.graph(a=self.node | spec)
            with self.assertRaises(ValueError):
                self.call("submit", dry_run=True)
        self.graph(a=self.node, b=dict(self.node, needs=["a"]))
        preview = self.call("submit", dry_run=True)
        self.graph(a=self.node, b=dict(self.node, needs=["a"], when="always"))
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.call("submit", plan_hash=preview["plan_hash"])
        self.assertFalse(self.jobs.exists())

    def test_schedule_options(self):
        for spec in [dict(priority=True), dict(priority=-1), dict(priority=101),
                     dict(retry_delay_seconds=1), dict(retries=1, retry_delay_seconds=3601),
                     dict(retries=1, retry_delay_seconds=0.5)]:
            self.graph(a=self.node | spec)
            with self.assertRaises(ValueError):
                self.call("submit", dry_run=True)
        self.graph(a=self.node)
        digest = self.call("submit", dry_run=True)["plan_hash"]
        self.graph(a=dict(self.node, priority=0, retry_delay_seconds=0))
        self.assertEqual(self.call("submit", dry_run=True)["plan_hash"], digest)
        self.graph(a=dict(self.node, priority=1))
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.call("submit", plan_hash=digest)

    def test_priority_and_persistent_backoff(self):
        nodes = dict(a=self.node, b=dict(self.node, priority=5, retries=3, retry_delay_seconds=2),
                     c=dict(self.node, needs=["b"], priority=10, when="failure"))
        self.path.write_text(yaml.safe_dump(dict(nodes=nodes, max_parallel=1)))
        original = dag.invoke
        calls = []
        now = 100

        def invoke(plan, node, attempt, preview=False):
            if preview:
                return original(plan, node, attempt, preview)
            name = attempt["job_id"]
            calls.append((name, now))
            if name.startswith("test.b."):
                raise RuntimeError("transient")
            return dict(status="succeeded", workflow=dict(status="succeeded"))

        def tick(seconds):
            nonlocal now
            now += 1
            if now > 120:
                self.fail("scheduler did not terminate")

        with patch.object(dag, "invoke", invoke), patch.object(dag, "time") as clock:
            clock.time.side_effect = lambda: now
            clock.sleep.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                self.call("submit")
            graph = next(dashboard.graphs(self.jobs))
            row = next(n for n in graph["nodes"] if n["name"] == "b")
            self.assertEqual((row["status"], row["priority"], row["retry_at"]), ("pending", 5, 102))
            now = 101
            clock.sleep.side_effect = tick
            state = self.call("resume")
        self.assertEqual(calls, [("test.b.1", 100), ("test.a.1", 100), ("test.b.2", 102),
                                 ("test.b.3", 106), ("test.b.4", 114), ("test.c.1", 115)])
        self.assertEqual(state["status"], "failed")
        self.assertNotIn("retry_at", state["nodes"]["b"])
        self.assertEqual(len(state["nodes"]["b"]["history"]), 4)

    def test_parallel_and_resume(self):
        paused = yaml.safe_load(self.recipe.read_text())
        paused["training"]["arguments"]["pause_after"] = 1
        path = self.root / "pause.yaml"
        path.write_text(yaml.safe_dump(paused))
        self.graph(a=self.node, b=dict(recipe=str(path)), c=dict(self.node, needs=["a", "b"], model_from="b"),
                   fail=dict(self.node, needs=["b"], when="failure"))
        preview = self.call("submit", dry_run=True)
        self.call("submit", wait=False, plan_hash=preview["plan_hash"])
        overlap = False
        for _ in range(600):
            state = self.call("status")
            rows = state["nodes"]
            if rows["a"]["status"] == rows["b"]["status"] == "running":
                overlap = True
                self.assertEqual(rows["c"]["status"], "pending")
            if state["status"] != "running":
                break
            time.sleep(0.1)
        self.assertTrue(overlap)
        self.assertEqual(state["status"], "paused", state)
        self.assertEqual(rows["a"]["status"], "succeeded")
        self.assertFalse((self.jobs / "test.c.1").exists())
        report = Path(rows["a"]["history"][0]["report"])
        stamp = report.stat().st_mtime_ns
        result = self.call("resume")
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(report.stat().st_mtime_ns, stamp)
        self.assertEqual(jobs.read_status(self.jobs / "test.b.1")["resume_count"], 1)
        self.assertEqual(result["nodes"]["fail"]["status"], "skipped")
        self.assertEqual(result["nodes"]["c"]["source"], "test.b.1")
        self.assertEqual((self.jobs / "test.c.1/inputs/student/model.pt").read_bytes(),
                         (self.jobs / "test.b.1/model/model.pt").read_bytes())
        self.assertEqual(self.call("submit"), result)
        with self.assertRaises(ValueError):
            self.call("resume")

    def test_retry_and_conditions(self):
        self.graph(a=dict(self.node, retries=1), b=self.node, c=self.node,
                   recovery=dict(self.node, needs=["b"], when="failure"),
                   alternative=dict(self.node, needs=["c"], when="rejected"),
                   skipped=dict(self.node, needs=["b"]),
                   final=dict(self.node, needs=["skipped", "alternative", "recovery"], when="always"))
        original = dag.invoke
        calls = []

        def invoke(plan, node, attempt, preview=False):
            if preview:
                return original(plan, node, attempt, preview)
            name = attempt["job_id"]
            calls.append(name)
            if name in ("test.a.1", "test.b.1"):
                raise RuntimeError("transient")
            return dict(status="succeeded", workflow=dict(status="rejected" if name == "test.c.1" else "succeeded"))

        with patch.object(dag, "invoke", invoke):
            state = self.call("submit")
        self.assertEqual(state["status"], "failed")
        rows = state["nodes"]
        self.assertEqual([x["status"] for x in rows["a"]["history"]], ["failed", "succeeded"])
        self.assertEqual(rows["skipped"]["status"], "skipped")
        self.assertEqual(rows["alternative"]["status"], "succeeded")
        self.assertEqual(rows["recovery"]["status"], "succeeded")
        for dep in ("alternative", "recovery"):
            self.assertLess(calls.index(f"test.{dep}.1"), calls.index("test.final.1"))

    def test_interrupted_training_checkpoint(self):
        self.graph(a=self.node)
        original = dag.invoke

        def interrupt(plan, node, attempt, preview=False):
            if preview:
                return original(plan, node, attempt, preview)
            folder = jobs.job_dir(plan["jobs_dir"], attempt["job_id"])
            folder.mkdir()
            jobs.write_status(folder, dict(status="running", plan_hash=attempt["plan_hash"],
                                           checkpoint={"global_step": 1}))
            raise KeyboardInterrupt

        def resume(args):
            jobs.write_status(jobs.job_dir(args.jobs_dir, args.job_id),
                              dict(status="succeeded", plan_hash=digest, workflow=dict(status="succeeded")))

        with patch.object(dag, "invoke", interrupt), self.assertRaises(KeyboardInterrupt):
            self.call("submit")
        digest = self.call("status")["plan"]["nodes"]["a"]["attempts"][0]["plan_hash"]
        with patch.object(jobs, "resume", side_effect=resume) as restart:
            result = self.call("resume")
        restart.assert_called_once()
        self.assertEqual(result["status"], "succeeded")

    def test_interrupted_coordinator(self):
        self.graph(a=self.node)
        original = dag.invoke

        def interrupt(plan, node, attempt, preview=False):
            result = original(plan, node, attempt, preview)
            if not preview:
                raise KeyboardInterrupt
            return result

        with patch.object(dag, "invoke", interrupt), self.assertRaises(KeyboardInterrupt):
            self.call("submit")
        self.assertEqual(self.call("status")["status"], "interrupted")
        with patch.object(dag, "invoke", side_effect=AssertionError("duplicate submission")):
            result = self.call("resume")
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(len(result["nodes"]["a"]["history"]), 1)
