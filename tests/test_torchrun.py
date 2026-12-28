import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from minillm import jobs
from minillm.cli import build


@unittest.skipUnless(torch.distributed.is_gloo_available(), "需要 Gloo")
class TorchrunTests(unittest.TestCase):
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
