import json
import socket
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from minillm import AutoModel, SamplingParams, Trainer, registry
from minillm.cli import build
from minillm.inference.deployment import Deployment


class CanaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = str(self.root / "registry.sqlite")
        config = self.root / "tiny.yaml"
        config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 64\n")
        for name in ("stable", "candidate"):
            Trainer(AutoModel.from_config(config)).save(self.root / name)
            registry.register(name, self.root / name, self.db)
        registry.switch("stable", self.db)
        self.parser = build()[0]

    def deployment(self, samples=2, limit=None):
        policy = dict(percent=50, samples=samples, max_p95_ms=limit)
        spec = dict(model="@active", registry=self.db, max_requests=2, max_num_seqs=2,
                    max_num_batched_tokens=8, canary=policy)
        deployment = Deployment(self.root, dict(config=spec), "cpu")
        self.addCleanup(deployment.close)
        registry.switch("candidate", self.db)
        deployment.refresh()
        return deployment

    def submit(self, deployment, key, prompt="hi"):
        return deployment.submit(key, SamplingParams(max_tokens=1), lambda _: prompt)

    def test_error_and_quarantine(self):
        d = self.deployment()
        self.submit(d, "baseline").receive()
        with self.assertRaises(ValueError):
            self.submit(d, "bad-input", "x" * 150).receive()
        self.assertEqual(d.health()["canary"]["errors"], 0)
        self.submit(d, "baseline2").receive()
        with patch.object(d.trial.batcher.engine.runner, "run", side_effect=RuntimeError("fault")), \
                patch("minillm.inference.batching.traceback.print_exc"), self.assertRaises(RuntimeError):
            self.submit(d, "failure").receive()
        for i in range(3):
            request = self.submit(d, str(i))
            self.assertEqual(request.version, "stable")
            request.receive()
        d.refresh()
        d.refresh()
        with patch("minillm.inference.deployment.target", side_effect=OSError("offline")):
            d.refresh()
        info = d.state["deployment"]
        self.assertEqual(info["status"], "rolled_back")
        self.assertEqual(info["canary"]["errors"], 1)
        self.assertEqual(info["error"], "inference_error")
        self.assertTrue(registry.versions(self.db)["candidate"]["active"])
        registry.switch(registry=self.db)
        d.refresh()
        self.assertEqual(d.state["deployment"]["status"], "ready")

    def test_latency_and_restart(self):
        d = self.deployment(samples=1, limit=100)
        self.submit(d, "stable").receive()
        with patch("minillm.inference.canary.monotonic", side_effect=[1.0, 1.25]):
            self.submit(d, "slow").receive()
        d.refresh()
        self.assertEqual(d.state["deployment"]["error"], "p95_exceeded")
        self.assertEqual(d.state["deployment"]["canary"]["p95_ms"], 250)
        restarted = Deployment(self.root, json.loads((self.root / "status.json").read_text()), "cpu")
        self.addCleanup(restarted.close)
        restarted.refresh()
        self.assertEqual(restarted.health()["version"], "stable")
        self.assertEqual(restarted.health()["rolled_back"], "candidate")

    def test_target_change_drains_and_respects_capacity(self):
        d = self.deployment()
        self.submit(d, "one").receive()
        entered, release = threading.Event(), threading.Event()
        runner = d.trial.batcher.engine.runner
        stable_runner = d.batcher.engine.runner

        def block(original):
            def blocked(*args):
                entered.set()
                release.wait(5)
                return original(*args)
            return blocked

        with (patch.object(runner, "run", block(runner.run)),
              patch.object(stable_runner, "run", block(stable_runner.run))):
            try:
                candidate = self.submit(d, "two")
                self.assertTrue(entered.wait(5))
                stable = self.submit(d, "three")
                self.assertIsNone(self.submit(d, "overload"))
                registry.switch(registry=self.db)
                thread = threading.Thread(target=d.refresh)
                thread.start()
                deadline = time.monotonic() + 5
                while d.trial is not None:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                self.assertTrue(thread.is_alive())
                self.assertIsNone(self.submit(d, "still-full"))
            finally:
                release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(candidate.receive().finished)
        self.assertTrue(stable.receive().finished)
        self.assertEqual(d.health()["version"], "stable")

    def service(self, action, *options):
        args = self.parser.parse_args(["service", action, "--name", "chat", "--services-dir",
                                       str(self.root / "services"), *options])
        return args.handler(args)

    def test_invalid(self):
        for extra in (["--canary-percent", "50"], ["--follow-active", "--canary-percent", "100"],
                      ["--follow-active", "--canary-samples", "1"]):
            with self.assertRaises(ValueError):
                self.service("start", "--model", "@active", "--registry", self.db, *extra)

    def test_http_rollout(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("需要本地回环通信权限")
        state = self.service("start", "--model", "@active", "--registry", self.db,
                             "--follow-active", "--canary-percent", "25", "--canary-samples", "2")
        self.addCleanup(self.service, "stop")
        self.assertEqual(state["status"], "running", state)
        port = urlsplit(state["base_url"]).port

        def wait(phase):
            deadline = time.monotonic() + 10
            while True:
                current = self.service("status")["deployment"]
                if current["status"] == phase:
                    return current
                self.assertLess(time.monotonic(), deadline, current)
                time.sleep(.05)

        def query():
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("POST", "/v1/completions", json.dumps(dict(model="chat", prompt="a", max_tokens=2)),
                             {"Content-Type": "application/json"})
                return json.loads(conn.getresponse().read())["system_fingerprint"]
            finally:
                conn.close()

        registry.switch("candidate", self.db)
        wait("canary")
        self.assertEqual([query() for _ in range(4)], ["stable"] * 3 + ["candidate"])
        result = self.service("benchmark", "--requests", "4", "--warmup", "0", "--prompt", "a", "--max-tokens", "2")
        self.assertEqual(result["results"][0]["versions"], {"stable": 3, "candidate": 1})
        final = wait("ready")
        self.assertEqual(final["canary"]["succeeded"], 2)
        self.assertEqual(query(), "candidate")
        self.assertEqual(self.service("status")["pid"], state["pid"])
        self.service("stop")
        registry.switch(registry=self.db)
        # A pointer change while offline must also go through the observation window.
        restarted = self.service("start", "--model", "@active", "--registry", self.db,
                                 "--follow-active", "--canary-percent", "25", "--canary-samples", "2")
        self.assertEqual(restarted["deployment"]["version"], "candidate")
        self.assertEqual(wait("canary")["target"], "stable")
