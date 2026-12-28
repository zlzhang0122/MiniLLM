import contextlib
import io
import json
import os
import socket
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from minillm import jobs, slurm


class SlurmTests(unittest.TestCase):
    def test_preview(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            slurm.main("--nodes 2 --nproc-per-node 4 --max-restarts 2 --partition gpu --dry-run distill "
                       "--device cuda --jobs-dir /shared --job-id demo --model m "
                       "--teacher t --dataset d".split())
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["world_size"], 8)
        self.assertEqual(plan["max_restarts"], 2)
        self.assertIn('--max-restarts="$5"', plan["command"][plan["command"].index("-c") + 1])
        for flag in ["--nodes=2", "--ntasks=2", "--ntasks-per-node=1", "--gpus-per-node=4",
                     "--partition=gpu", "--kill-on-bad-exit=1"]:
            self.assertIn(flag, plan["command"])
        self.assertNotIn("--dry-run", plan["command"])

    def test_invalid(self):
        for extra in ["--max-restarts -1", "--nodes 1", "--master-port 65536", "--jobs-dir relative", "--world-size 8"]:
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                slurm.launch_plan(("--nodes 2 --nproc-per-node 1 train --device cpu --jobs-dir /shared "
                                   "--job-id demo --model m --dataset d " + extra).split())

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "需要 Gloo")
    def test_two_local_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / "scontrol"
            control.write_text('#!/bin/sh\n[ "$*" = "show hostnames nodes" ] || exit 1\necho 127.0.0.1\necho node-b\n')
            control.chmod(0o700)
            model = root / "tiny.yaml"
            model.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
            data = root / "data $HOME.jsonl"
            data.write_text('{"prompt":"q","response":"a"}\n' * 3)

            def run(action, *extra):
                try:
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1", 0))
                        port = str(sock.getsockname()[1])
                except PermissionError:
                    self.skipTest("需要本地通信权限")
                _, plan = slurm.launch_plan(["--nodes", "2", "--nproc-per-node", "1", "--max-restarts", "1",
                                             "--master-port", port, action, "--device", "cpu", "--jobs-dir", tmp,
                                             "--job-id", "demo", *extra])
                command = plan["command"]
                self.assertFalse(any(arg.startswith("--gpus") for arg in command))

                def node(rank):
                    env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                               SLURM_STEP_NODELIST="nodes", SLURM_PROCID=str(rank))
                    return subprocess.run(command[command.index("bash"):], env=env, capture_output=True,
                                          text=True, timeout=90)

                with ThreadPoolExecutor(2) as pool:
                    for result in pool.map(node, [0, 1]):
                        self.assertEqual(result.returncode, 0, result.stderr)
                return jobs.read_status(root / "demo")

            paused = run("train", "--model", str(model), "--dataset", str(data), "--pause-after", "1")
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(run("resume")["status"], "succeeded")
