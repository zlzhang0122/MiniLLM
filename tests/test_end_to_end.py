"""Exercise the Agent JSON interface and live CPU inference together."""
import io
import json
import socket
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import torch
import yaml

from minillm import cli


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("需要本地回环通信权限")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        self.root = Path(tmp.name)
        self.datasets = str(self.root / "datasets")
        self.services = str(self.root / "services")
        self.paths = dict(jobs_dir=str(self.root / "jobs"), registry=str(self.root / "registry.sqlite"))
        self.config = self.root / "tiny.yaml"
        self.config.write_text("hidden_size: 16\nnum_heads: 2\nnum_layers: 1\nmax_length: 128\n")

    def call(self, tool, **arguments):
        request = json.dumps(dict(name=tool, arguments=arguments))
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(request)), redirect_stdout(output):
            code = cli.main(["call", "--json"])
        self.assertEqual(code, 0, (tool, output.getvalue()))
        result = json.loads(output.getvalue())
        self.assertTrue(result["success"], result)
        return result["data"]

    def train(self, job, dataset, mode, answer):
        suite = self.root / f"{job}-suite.yaml"
        suite.write_text(yaml.safe_dump(dict(
            thresholds=dict(min_domain_pass=1, min_keypoint_recall=1, max_risk_rate=0, max_general_drop=1),
            cases=[dict(id="domain", group="domain", prompt="q", expected=answer, keypoints=[[answer]]),
                   dict(id="general", group="general", prompt="other", expected="z")])))
        args = dict(model=str(self.config), dataset=dataset, datasets_dir=self.datasets,
                    epochs=40, lr=0.01, device="cpu", seed=42)
        recipe = self.root / f"{job}.yaml"
        recipe.write_text(yaml.safe_dump(dict(training=dict(name="train_submit", arguments=args),
                                              suite=str(suite), mode=mode, max_tokens=1)))
        options = dict(job_id=job, recipe=str(recipe), wait=True, **self.paths)
        plan = self.call("workflow_submit", dry_run=True, **options)
        state = self.call("workflow_submit", plan_hash=plan["plan_hash"], **options)
        self.assertEqual(state["status"], "succeeded", state)
        return state["workflow"]

    def start(self, name, **policy):
        options = dict(name=name, services_dir=self.services)
        state = self.call("service_start", model="@active", follow_active=True, canary_percent=50,
                          device="cpu", **policy, **options, **self.paths)
        self.addCleanup(self.call, "service_stop", **options)
        self.assertEqual(state["status"], "running", state)
        return state

    def wait_for(self, name, phase, version):
        deadline = time.monotonic() + 15
        while True:
            state = self.call("service_status", name=name, services_dir=self.services)
            deployment = state["deployment"]
            if deployment["status"] == phase and deployment["version"] == version:
                return state
            self.assertLess(time.monotonic(), deadline, state)
            time.sleep(.1)

    def query(self, service, prompt="q"):
        conn = HTTPConnection("127.0.0.1", urlsplit(service["base_url"]).port, timeout=5)
        try:
            body = dict(model=service["name"], prompt=prompt, max_tokens=1, temperature=0)
            conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, 200, data)
            return data["system_fingerprint"], data["choices"][0]["text"]
        finally:
            conn.close()

    def test_release_and_rollback(self):
        source = self.root / "qa.jsonl"
        for name, answer, options in [("v1", "A", {}), ("v2", "B", dict(parent="v1"))]:
            source.write_text(json.dumps(dict(prompt="q", response=answer)) + "\n")
            self.call("dataset_register", name=name, dataset=str(source), datasets_dir=self.datasets, **options)
        source.unlink()  # Training must use the registered snapshots.
        self.assertEqual(self.train("base", "@v1", "evaluate", "A")["status"], "succeeded")
        self.call("model_activate", name="base", registry=self.paths["registry"])
        self.assertEqual(self.train("old", "@v1", "promote", "B")["status"], "rejected")
        primary = self.start("primary", canary_samples=2)
        guarded = self.start("guarded", canary_samples=1, canary_max_p95_ms=1, max_num_batched_tokens=1)
        stable, candidate = ("base", "A"), ("new", "B")
        self.assertEqual(self.query(primary), stable)

        workflow = self.train("new", "@v2", "promote", "B")
        self.assertEqual(workflow.get("activated"), "new", workflow)
        report = json.loads(Path(workflow["report"]).read_text())
        self.assertTrue(report["gate"]["passed"])
        self.assertEqual(report["baseline"]["model"], "@base")
        lineage = self.call("dataset_lineage", name="v2", datasets_dir=self.datasets, **self.paths)
        self.assertEqual(lineage["jobs"], ["new"])
        self.assertEqual(lineage["models"], ["new"])

        for name in ("primary", "guarded"):
            self.assertEqual(self.wait_for(name, "canary", "base")["deployment"]["target"], "new")
        self.assertEqual([self.query(primary) for _ in range(4)], [stable, candidate] * 2)
        self.assertEqual(self.wait_for("primary", "ready", "new")["pid"], primary["pid"])
        self.assertEqual(self.query(guarded), stable)
        # Force a slow CPU prefill by allowing only one token per scheduler step.
        self.assertEqual(self.query(guarded, "x" * 80)[0], "new")
        rollback = self.wait_for("guarded", "rolled_back", "base")["deployment"]
        self.assertEqual(rollback["error"], "p95_exceeded")
        self.assertGreater(rollback["canary"]["p95_ms"], 1)
        self.assertTrue(self.call("model_list", **self.paths)["registered"]["new"]["active"])
        self.assertEqual([self.query(guarded) for _ in range(2)], [stable, stable])
        self.assertEqual(self.query(primary), candidate)

        self.assertEqual(self.call("model_rollback", registry=self.paths["registry"])["active"], "base")
        self.wait_for("primary", "canary", "new")
        self.assertEqual([self.query(primary) for _ in range(4)], [candidate, stable] * 2)
        self.wait_for("primary", "ready", "base")
        self.wait_for("guarded", "ready", "base")
        self.assertEqual(self.query(primary), stable)
