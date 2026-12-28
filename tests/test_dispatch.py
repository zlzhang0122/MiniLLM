import fcntl
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from minillm import dispatch, jobs, resources
from minillm.cli import build


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "jobs"
        self.cli, _ = build()

    def call(self, *argv):
        args = self.cli.parse_args([*argv, "--jobs-dir", str(self.root)])
        return args.handler(args)

    def test_priority_and_admission(self):
        self.assertEqual(self.call("queue", "list")["queued"], [])
        with self.assertRaises(ValueError):
            self.call("queue", "configure", "--max-running", "-1")
        self.assertFalse(self.root.exists())
        self.call("queue", "configure", "--max-running", "2")
        with ExitStack() as stack:
            def submit(name, priority, ids, world=1):
                folder = self.root / name
                folder.mkdir()
                lock = stack.enter_context((folder / "worker.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
                gpus = [dict(id=key, device=f"cuda:{i}") for i, key in enumerate(ids)]
                with patch.object(resources, "training_gpus", return_value=gpus):
                    dispatch.enqueue(folder, dict(priority=priority, world_size=world,
                                                  device="cuda" if ids else "cpu"))
                return lock

            def waiting():
                return [(j["job_id"], j["reason"]) for j in self.call("queue", "list")["queued"]]

            submit("cpu", 0, [])
            submit("two", 10, ["a", "b"], 2)
            single = submit("one", 5, ["b", "a"])
            submit("last", 0, [])
            self.assertEqual(waiting(), [("two", "ready"), ("one", "devices_busy"),
                                         ("cpu", "ready"), ("last", "concurrency_limit")])
            path = resources.lock_path(self.root, {"id": "a"})
            path.parent.mkdir()
            with path.open("a") as busy:
                fcntl.flock(busy, fcntl.LOCK_EX)
                self.assertEqual(waiting()[:3], [("two", "devices_busy"), ("one", "ready"), ("cpu", "ready")])
                with dispatch.reserve(self.root / "one", lambda: None) as (allocation, priority):
                    self.assertEqual(priority, 5)
                    self.assertEqual(allocation["id"], "b")
                    self.assertTrue(resources.reserved(self.root, {"id": "b"}))
                    with self.assertRaises(ValueError):
                        self.call("queue", "priority", "--job-id", "one", "--priority", "2")
                single.close()  # Simulate a dead worker without a clean queue removal.
            self.assertEqual(waiting(), [("two", "ready"), ("cpu", "ready"), ("last", "concurrency_limit")])
            self.call("queue", "configure", "--max-running", "0")
            self.assertTrue(all(reason == "ready" for _, reason in waiting()))
        self.assertEqual(self.call("queue", "list")["queued"], [])

    def test_process_queue(self):
        config = self.root.parent / "model.yaml"
        config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        data = self.root.parent / "qa.jsonl"
        data.write_text('{"prompt":"q","response":"a"}')
        args = ["train", "submit", "--model", str(config), "--dataset", str(data),
                "--epochs", "100000", "--save-every", "1000", "--wait"]
        preview = self.call(*args, "--job-id", "first", "--priority", "-1", "--dry-run")
        self.assertEqual(preview["plan"]["priority"], -1)
        default = self.call(*args, "--job-id", "first", "--dry-run")
        self.assertEqual(default["plan"].pop("priority"), 0)
        self.assertEqual(default["plan_hash"], jobs.plan_digest(default["plan"]))
        with self.assertRaises(ValueError):
            self.call(*args, "--job-id", "first", "--plan-hash", preview["plan_hash"])
        self.assertFalse(self.root.exists())
        self.call("queue", "configure", "--max-running", "1")
        procs = {}

        def start(name):
            procs[name] = subprocess.Popen([sys.executable, "-m", "minillm", *args, "--job-id", name,
                                            "--jobs-dir", str(self.root), "--json"], stdout=subprocess.PIPE)

        def wait_for(group, name):
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                state = self.call("queue", "list")
                if name in [j["job_id"] for j in state[group]]:
                    return state
                self.assertIsNone(procs[name].poll(), name)
                time.sleep(0.05)
            self.fail(str(state))

        try:
            start("first")
            wait_for("running", "first")
            start("second")
            wait_for("queued", "second")
            start("third")
            state = wait_for("queued", "third")
            self.assertEqual([j["job_id"] for j in state["queued"]], ["second", "third"])
            changed = self.call("queue", "priority", "--job-id", "third", "--priority", "7")
            self.assertEqual(changed["queued"][0]["job_id"], "third")
            self.assertEqual(changed["queued"][0]["reason"], "concurrency_limit")
            procs["first"].kill()
            procs["first"].wait(timeout=10)
            state = wait_for("running", "third")
            self.assertEqual([j["job_id"] for j in state["queued"]], ["second"])
            for name in ("second", "third"):
                self.call("job", "cancel", "--job-id", name)
                output, _ = procs[name].communicate(timeout=30)
                result = json.loads(output)["data"]
                self.assertEqual(result["status"], "cancelled")
                if name == "second":
                    self.assertNotIn("allocation", result)
                else:
                    self.assertEqual(result["priority"], 7)
            self.assertEqual(self.call("queue", "list"), dict(max_running=1, running=[], queued=[]))
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                proc.communicate(timeout=10)
