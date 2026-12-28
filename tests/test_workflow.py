import json
import tempfile
import time
import unittest
from pathlib import Path

import torch
import yaml

from minillm import cli, jobs, registry


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.root = Path(tmp.name)
        self.jobs = self.root / "jobs"
        self.db = str(self.root / "registry.sqlite")
        self.recipe = self.root / "recipe.yaml"
        self.suite = self.root / "suite.yaml"
        self.suite.write_text("""
thresholds: {min_domain_pass: 0, min_keypoint_recall: 0, max_risk_rate: 1, max_general_drop: 1}
cases:
  - {id: d, group: domain, prompt: abc, expected: abc, keypoints: [[abc]]}
  - {id: g, group: general, prompt: def, expected: def}
""")
        data = self.root / "data.jsonl"
        data.write_text('{"prompt":"abc","response":"d"}\n' * 2)
        model = self.root / "model.yaml"
        model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        self.training = dict(name="train_submit", arguments=dict(model=str(model), dataset=str(data)))
        self.commands = {k.replace(" ", "_"): v for k, v in cli.build()[1].items()}

    def submit(self, name, mode="evaluate", **options):
        self.recipe.write_text(yaml.safe_dump(dict(training=self.training, suite=str(self.suite),
                                                   mode=mode, max_tokens=1)))
        args = dict(job_id=name, jobs_dir=str(self.jobs), recipe=str(self.recipe), registry=self.db, wait=True)
        return cli.invoke(self.commands, dict(name="workflow_submit", arguments=args | options))

    def test_gate_and_replay(self):
        with self.assertRaises(ValueError):
            self.submit("missing", "promote")
        self.assertFalse(self.jobs.exists())
        base = self.submit("base")
        self.assertEqual(base["workflow"]["status"], "succeeded")
        self.assertFalse(registry.versions(self.db)["base"]["active"])
        registry.switch("base", self.db)
        self.training["arguments"]["lora"] = True
        preview = self.submit("candidate", "promote", dry_run=True)
        self.assertFalse((self.jobs / "candidate").exists())
        original = self.suite.read_text()
        self.suite.write_text(original.replace("pass: 0", "pass: 1"))
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.submit("candidate", "promote", plan_hash=preview["plan_hash"])
        rejected = self.submit("bad", "promote")
        self.assertEqual(rejected["workflow"]["status"], "rejected")
        self.assertTrue(registry.versions(self.db)["base"]["active"])
        self.suite.write_text(original)
        result = self.submit("candidate", "promote", plan_hash=preview["plan_hash"])
        self.assertEqual(result["workflow"]["activated"], "candidate")
        report = json.loads(Path(result["workflow"]["report"]).read_text())
        self.assertEqual(report["baseline"]["model"], "@base")
        self.assertTrue(report["gate"]["passed"])
        self.assertEqual(self.submit("candidate", "promote"), result)
        self.assertEqual(registry.switch(registry=self.db), "base")

    def test_resume_and_baseline_change(self):
        for version in ("base", "other"):
            self.submit(version)
        registry.switch("base", self.db)
        self.training["arguments"]["pause_after"] = 1
        self.assertEqual(self.submit("new", "promote")["status"], "paused")
        registry.switch("other", self.db)
        self.suite.write_text("invalid")
        state = cli.invoke(self.commands, dict(name="job_resume",
                           arguments=dict(jobs_dir=str(self.jobs), job_id="new", wait=True)))
        self.assertEqual(state["status"], "succeeded")
        self.assertEqual(state["workflow"]["failed_stage"], "activating")
        self.assertTrue(registry.versions(self.db)["other"]["active"])

    def test_background_distill(self):
        base = self.submit("base")
        self.training["name"] = "distill_submit"
        self.training["arguments"]["teacher"] = base["model"]
        self.submit("student", wait=False)
        for _ in range(400):
            state = jobs.read_status(self.jobs / "student")
            if state.get("workflow", {}).get("status") in ("succeeded", "failed", "interrupted"):
                break
            time.sleep(0.1)
        self.assertEqual(state["workflow"]["status"], "succeeded", state)
        self.assertEqual(registry.versions(self.db)["student"]["job"]["stage"], "distill")

    def test_invalid_recipe(self):
        self.training["name"] = "job_cancel"
        with self.assertRaises(ValueError):
            self.submit("test")
        self.training["name"] = "train_submit"
        self.training["arguments"]["wait"] = True
        with self.assertRaises(ValueError):
            self.submit("test")
        self.assertFalse(self.jobs.exists())
