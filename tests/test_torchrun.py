import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from minillm import jobs, torchrun
from minillm.cli import build


@unittest.skipUnless(torch.distributed.is_gloo_available(), "需要 Gloo")
class TorchrunTests(unittest.TestCase):
    def test_restarts_after_rank_exit(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("需要本地通信权限")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "tiny.yaml"
            model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
            data = root / "data.jsonl"
            data.write_text('{"prompt":"q","response":"a"}\n' * 8)
            script = root / "fault.py"
            script.write_text("""
import os
from minillm import monitor, torchrun

append = monitor.append
def crash(path, row):
    offset = append(path, row)
    # Leave one uncommitted step in the metrics file on both failures.
    if os.environ["RANK"] == "0" and path.name == "metrics.jsonl":
        count = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
        if (count, row["global_step"]) in ((0, 1), (1, 3)):
            os._exit(42)
    return offset
monitor.append = crash
torchrun.main()
""")

            def launch(name, *entry):
                result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                         "--nproc-per-node=2", "--monitor-interval=0.2", *entry,
                                         "train", "--device", "cpu", "--jobs-dir", tmp, "--job-id", name,
                                         "--model", str(model), "--dataset", str(data), "--save-every", "2"],
                                        capture_output=True, text=True, timeout=120,
                                        env=dict(os.environ, PYTHONPATH=str(Path.cwd())))
                self.assertEqual(result.returncode, 0, result.stderr)
                return torch.load(root / name / "model/model.pt", weights_only=True)["weights"]

            expected = launch("baseline", "-m", "minillm.torchrun")
            actual = launch("recovered", "--max-restarts=2", str(script))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            folder = root / "recovered"
            state = jobs.read_status(folder)
            self.assertEqual(state["status"], "succeeded")
            self.assertEqual(state["elastic"]["restart_count"], 2)
            self.assertEqual(state["elastic"]["restored_step"], 2, (folder / "events.jsonl").read_text())
            self.assertEqual(state["resume_count"], 2)
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["elastic"].get("restored_step") for e in events if e["status"] == "running"],
                             [None, 0, 2])
            metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([m["global_step"] for m in metrics], [1, 2, 3, 4])
            self.assertEqual([m["attempt"] for m in metrics], [2, 2, 3, 3])

    def test_session_guards(self):
        with patch.dict(os.environ, TORCHELASTIC_MAX_RESTARTS="2", TORCHELASTIC_RUN_ID="none",
                        TORCHELASTIC_RESTART_COUNT="1"):
            with self.assertRaises(ValueError):
                torchrun.elastic_session()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "demo"
            folder.mkdir()
            session = dict(run_id="test", max_restarts=2, restart_count=1)
            state = dict(status="paused", elastic=session)
            jobs.write_status(folder, state)
            args = SimpleNamespace(jobs_dir=tmp, job_id="demo", elastic=session)
            for changes in [{}, dict(restart_count=2, run_id="other"), dict(restart_count=2, max_restarts=3)]:
                args.elastic = session | changes
                with self.assertRaisesRegex(ValueError, "接管"):
                    jobs.resume(args, external=True)
            args.elastic = session | dict(restart_count=2)
            for phase in ("paused", "succeeded", "cancelled"):
                jobs.write_status(folder, dict(state, status=phase))
                self.assertEqual(jobs.resume(args, external=True)["status"], phase)

    def test_shared_job(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("需要本地通信权限")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "tiny.yaml"
            model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
            data = root / "data.jsonl"
            data.write_text('{"prompt":"q","response":"a"}\n' * 3)
            args = ["--jobs-dir", tmp, "--job-id", "demo"]

            def launch(action, *extra):
                result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                         "--nproc-per-node=2", "-m", "minillm.torchrun", action,
                                         "--device", "cpu", *args, *extra],
                                        capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr)
                return jobs.read_status(root / "demo")

            state = launch("train", "--model", str(model), "--dataset", str(data), "--pause-after", "1")
            self.assertEqual(state["status"], "paused")
            local = build()[0].parse_args(["job", "resume", *args])
            with self.assertRaisesRegex(ValueError, "启动方式"):
                jobs.resume(local)
            state = launch("resume")
            self.assertEqual(state["status"], "succeeded")
            self.assertTrue((Path(state["model"]) / "model.pt").is_file())
            rows = (root / "demo" / "metrics.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(row)["global_step"] for row in rows], [1, 2])
