import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from minillm import budget, cli, experiments, goals, registry


class GoalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.root = Path(tmp.name)
        self.jobs = self.root / "jobs"
        self.db = str(self.root / "registry.sqlite")
        self.suite = self.root / "suite.yaml"
        self.suite.write_text("""
thresholds: {min_domain_pass: 0, min_keypoint_recall: 0, max_risk_rate: 1, max_general_drop: 1}
cases:
  - {id: d, group: domain, prompt: abc, expected: abc, keypoints: [[abc]]}
  - {id: g, group: general, prompt: def, expected: def}
""")
        data = self.root / "data.jsonl"
        data.write_text('{"prompt":"hi","response":"hello"}\n' * 2)
        model = self.root / "model.yaml"
        model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        self.recipe = self.root / "search.yaml"
        training = dict(name="train_submit", arguments=dict(model=str(model), dataset=str(data)))
        self.spec = dict(training=training, suite=str(self.suite), grid=dict(lr=[0.001, 0.002, 0.003]),
                         max_tokens=1)
        self.commands = {k.replace(" ", "_"): v for k, v in cli.build()[1].items()}

    def call(self, tool="goal_submit", **values):
        args = dict(jobs_dir=str(self.jobs))
        if tool.startswith("goal"):
            args["goal_id"] = "demo"
        if tool == "goal_submit":
            self.recipe.write_text(yaml.safe_dump(self.spec))
            args.update(registry=self.db, recipe=str(self.recipe), target_score=1, wait=True)
        return cli.invoke(self.commands, dict(name=tool, arguments=args | values))

    def test_preview_and_budget(self):
        for kwargs in ({"target_score": 2}, {"max_gpu_hours": -1}, {"max_train_seconds": float("nan")}):
            with self.assertRaises(ValueError):
                self.call(**kwargs)
        preview = self.call(dry_run=True)
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.call(plan_hash=preview["plan_hash"], target_score=0)
        self.assertFalse(self.jobs.exists())
        result = self.call(max_train_seconds=0.000001)
        self.assertEqual(result["stop_reason"], "training_budget")
        self.assertGreater(result["train_seconds"], 0)
        self.assertIsNone(result["best"])
        self.assertFalse(Path(self.db).exists())
        self.assertEqual(budget.duration(dict(train_seconds=30, gpu_hours=20), 2), 10)
        self.assertEqual(budget.duration(dict(train_seconds=30, gpu_hours=20), 0), 30)
        self.assertEqual(result, self.call(max_train_seconds=0.000001))

    def test_cost_and_failure(self):
        with self.assertRaisesRegex(ValueError, "gpu_hour_price"):
            self.call(max_cost=10)
        plan = self.call(dry_run=True, max_cost=6, gpu_hour_price=4, max_gpu_hours=2)["plan"]
        limits = budget.remaining(plan, dict(gpu_hours=1))
        self.assertEqual(budget.duration(limits, 2), 900)
        with patch("minillm.jobs.train_rank", side_effect=ValueError("training failed")):
            result = self.call(gpu_hour_price=4)
        self.assertEqual(result["status"], "failed")
        self.assertIn("training failed", result["error"])
        self.assertGreater(result["train_seconds"], 0)
        self.assertEqual(result["estimated_cost"], 0)

    def test_compare_gate(self):
        self.call(target_score=0)
        registry.switch("demo.goal-001", self.db)
        self.suite.write_text(self.suite.read_text().replace("min_domain_pass: 0", "min_domain_pass: 1"))
        self.spec["mode"] = "compare"
        result = self.call(goal_id="gate", target_score=0, max_experiments=1)
        self.assertEqual(result["results"][0]["status"], "rejected")
        self.assertIsNone(result["best"])
        self.assertTrue(registry.versions(self.db)["demo.goal-001"]["active"])

    def test_search_and_report(self):
        result = self.call(patience=1)
        self.assertEqual(result["stop_reason"], "patience")
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("last_loss", result["results"][0]["analysis"])
        report = self.call("goal_report")
        self.assertEqual(report["recommendation"], "@demo.goal-001")
        self.assertFalse(registry.versions(self.db)[result["best"]]["active"])
        tasks = self.call("task_list", kind="goal")
        self.assertEqual([r["task_id"] for r in tasks], ["demo"])
        events = self.call("task_events", kind="goal", task_id="demo")
        self.assertEqual(events["events"][-1]["status"], "exhausted")
        self.assertFalse(self.call("task_events", kind="goal", task_id="demo",
                                   offset=events["next_offset"])["events"])
        self.spec["grid"]["lr"].reverse()
        new = self.call(goal_id="warm", reuse_goal="demo", max_experiments=1)
        self.assertEqual(new["stop_reason"], "max_experiments")
        self.assertEqual(new["best"], "warm.goal-003")

    def test_holdout(self):
        self.spec.update(mode="promote")
        with self.assertRaisesRegex(ValueError, "发布"):
            self.call()
        holdout = self.root / "holdout.yaml"
        self.spec.update(mode="evaluate", holdout=str(holdout), metric="risk_rate")
        holdout.write_bytes(self.suite.read_bytes())
        with self.assertRaisesRegex(ValueError, "重复"):
            self.call()
        holdout.write_text(self.suite.read_text().replace("abc", "ghi").replace("def", "jkl"))
        result = self.call()
        self.assertEqual(result["stop_reason"], "target_score")
        self.assertEqual(len(result["results"]), 1)
        self.assertTrue(Path(result["holdout"]["report"]).is_file())

    def test_pause_resume(self):
        def one(*args):
            self.call("goal_pause")
            return trial(*args)

        trial = experiments.trial
        with patch.object(experiments, "trial", side_effect=lambda *a: trial(*a) if a[2] else one(*a)):
            result = self.call()
        self.assertEqual(result["status"], "paused")
        result = self.call("goal_resume", wait=True)
        self.assertEqual(result["stop_reason"], "grid_exhausted")
        self.assertEqual(len({r["job_id"] for r in result["results"]}), 3)
        with self.assertRaises(ValueError):
            self.call("goal_resume")

    def test_adaptive(self):
        self.spec["grid"]["lr"] = [0.002, 0.001, 0.003, 0.004]
        plan = self.call(dry_run=True)["plan"]
        a, b, c, d = plan["trials"]
        results = [dict(r, status="succeeded", utility=u) for r, u in ((a, 0.1), (c, 0.9))]
        self.assertEqual(goals.choose(plan, results), d)
        self.assertEqual(goals.choose(dict(plan, strategy="grid"), results), b)
