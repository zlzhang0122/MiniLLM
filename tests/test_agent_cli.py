import io
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from unittest.mock import patch

import torch

from minillm import resources
from minillm.cli import main
from minillm.training.distillation import distillation_loss


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "jobs"
        self.jobs = ["--jobs-dir", str(self.root)]
        self.data = self.root.parent / "data.jsonl"
        self.data.write_text('{"prompt":"abc","response":"d"}\n')
        self.config = self.root.parent / "tiny.yaml"
        self.config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        self.inputs = ["--model", str(self.config), "--dataset", str(self.data), *self.jobs]
        self.train = ["train", "submit", *self.inputs, "--job-id", "demo", "--lora"]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def cli(self, *args, code=0):
        out = io.StringIO()
        with redirect_stdout(out):
            actual = main([*args, "--json"])
        self.assertEqual(actual, code, out.getvalue())
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["success"], code == 0)
        return result["error" if code else "data"]

    def test_discovery_and_invalid_input(self):
        for command in self.cli("commands"):
            self.assertEqual(self.cli(*command.split(), "--schema")["type"], "object")
        self.assertIn("teacher", self.cli("distill", "submit", "--schema")["required"])
        self.assertIn("llama", [p["name"] for p in self.cli("plugin", "list")])
        self.cli("train", "submit", code=2)
        self.cli(*self.train, "--epochs", "0", code=2)
        self.cli(*self.train, "--job-id", "../other", code=2)
        self.cli(*self.train, "--lr", "nan", code=2)
        self.cli(*self.train, "--dry", code=2)
        self.cli("dataset", "validate", "--dataset", str(self.data), "--max-length", "2", code=2)
        self.data.write_text('{"prompt":"abc","response":"d","status":"pending"}')
        self.cli(*self.train, code=2)
        self.assertFalse(self.root.exists())

    def test_dataset_catalog(self):
        datasets = ["--datasets-dir", str(self.root.parent / "datasets")]
        db = ["--registry", str(self.root.parent / "registry.sqlite")]
        register = ["dataset", "register", *datasets, "--dataset", str(self.data)]
        self.assertEqual(self.cli("dataset", "list", *datasets), [])
        first = self.cli(*register, "--name", "v1")
        self.cli(*register, "--name", "v1", code=2)
        self.data.write_text('{"prompt":"xyz","response":"e","source":"docs"}')
        second = self.cli(*register, "--name", "v2", "--parent", "v1")
        self.assertEqual(second["parent_version"], first["version"])
        self.assertEqual(self.cli("dataset", "list", *datasets), [first, second])
        diff = self.cli("dataset", "diff", *datasets, "--left", "v1", "--right", "v2")
        self.assertEqual(diff["train.jsonl"]["after"]["sources"], {"docs": 1})
        self.data.unlink()
        train = ["train", "submit", "--model", str(self.config), "--dataset", "@v1",
                 "--job-id", "first", *self.jobs, *datasets]
        preview = self.cli(*train, "--dry-run")
        self.assertEqual(preview["plan"]["snapshot"]["version"], first["version"])
        done = self.cli(*train, "--plan-hash", preview["plan_hash"], "--wait")
        self.assertEqual(done["status"], "succeeded")
        self.cli("model", "register", *db, *self.jobs, "--job-id", "first", "--name", "model-v1")
        trace = self.cli("dataset", "lineage", *datasets, *db, *self.jobs, "--name", "v1")
        self.assertEqual(trace["jobs"], ["first"])
        self.assertEqual(trace["models"], ["model-v1"])
        self.assertEqual(self.cli("distill", "submit", "--model", str(self.config), "--job-id", "d",
                                  "--dataset", "@v1", *datasets, *self.jobs, "--teacher", done["model"],
                                  "--dry-run")["plan"]["snapshot"]["version"], first["version"])
        path = Path(first["path"])
        (path / "train.jsonl").write_text('{"prompt":"changed","response":"A"}')
        self.cli("dataset", "verify", *datasets, "--name", "v1", code=2)
        self.cli(*train, "--dry-run", code=2)
        self.cli("dataset", "diff", *datasets, "--left", "v1", "--right", "v2", code=2)

    def test_dataset_quality_and_stage(self):
        datasets = ["--datasets-dir", str(self.root.parent / "datasets")]
        cmd = ["dataset", "register", *datasets, "--name", "demo"]
        for bad in ("", "[]", '{"status":"pending","prompt":"Q","response":"A"}', '{"text":"A"}'):
            self.data.write_text(bad)
            self.cli(*cmd, "--dataset", str(self.data), code=2)
        self.assertEqual(self.cli("dataset", "list", *datasets), [])
        txt = self.data.with_suffix(".txt")
        txt.write_text("hello")
        self.cli(*cmd, "--dataset", str(txt))
        validate = ["dataset", "validate", *datasets, "--dataset", "@demo"]
        self.cli(*validate, code=2)
        self.assertEqual(self.cli(*validate, "--stage", "pretrain")["samples"], 1)
        self.cli("dataset", "verify", *datasets, "--name", "../demo", code=2)
        self.cli("dataset", "register", *datasets, "--name", "more", "--dataset", str(self.data),
                 "--stage", "pretrain", "--parent", "demo")
        self.assertEqual(self.cli("dataset", "validate", *datasets, "--dataset", "@more",
                                  "--stage", "pretrain")["samples"], 1)

    def test_tool_round_trip(self):
        tools = {tool["name"]: tool for tool in self.cli("tools")}
        self.assertEqual(tools["train_submit"]["inputSchema"], self.cli("train", "submit", "--schema"))

        def call(arguments, code=0):
            request = {"name": "train_submit", "arguments": arguments}
            with patch("sys.stdin", io.StringIO(json.dumps(request))):
                return self.cli("call", code=code)

        args = dict(job_id="demo", jobs_dir=str(self.root), dataset=str(self.data),
                    model=str(self.config), dry_run=True, lora=True, wait=False)
        self.assertEqual(call(args), self.cli(*self.train, "--dry-run"))
        for bad in [dict(wait="false"), dict(epochs=True), dict(lr="0.1"),
                    dict(epochs=0), dict(stage="other"), dict(extra=True)]:
            call(args | bad, code=2)
        call({}, code=2)
        self.assertFalse(self.root.exists())

    def require_gloo(self):
        if not torch.distributed.is_gloo_available():
            self.skipTest("需要 Gloo")
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("Gloo 需要本地 socket 通信权限")

    def test_checkpoint_equivalence(self):
        self.data.write_text(self.data.read_text() * 3)
        args = [*self.train, "--epochs", "3", "--wait"]
        baseline = self.cli(*args, "--job-id", "baseline")
        self.cli(*args, "--pause-after", "10", code=2)
        paused = self.cli(*args, "--pause-after", "2", "--save-every", "3")
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["checkpoint"]["global_step"], 2)
        self.assertFalse((self.root / "demo/model").exists())
        self.data.unlink()  # Resume must use the immutable snapshot.
        resume = ["job", "resume", *self.jobs, "--job-id", "demo", "--wait"]
        done = self.cli(*resume)
        self.assertEqual(done["loss"], baseline["loss"])
        self.assertEqual(done["resume_count"], 1)
        self.assertEqual(done["checkpoint"]["global_step"], 9)
        self.assertEqual(list((self.root / "demo").glob("checkpoint-*.pt")),
                         [self.root / "demo/checkpoint-9.pt"])
        def weights(state):
            return torch.load(Path(state["model"]) / "model.pt", weights_only=True)["weights"]
        torch.testing.assert_close(weights(done), weights(baseline), rtol=0, atol=0)
        self.cli(*resume, code=2)

    def test_pretrain_and_distill_checkpoint(self):
        text = self.root.parent / "pretrain.txt"
        text.write_text("abcdef" * 10)
        base = self.cli("train", "submit", *self.jobs, "--model", str(self.config), "--dataset",
                        str(text), "--stage", "pretrain", "--job-id", "base", "--pause-after", "2", "--wait")
        self.assertEqual(base["status"], "paused")
        teacher = self.cli("job", "resume", *self.jobs, "--job-id", "base", "--wait")
        args = ["distill", "submit", *self.inputs, "--teacher", teacher["model"], "--epochs", "3", "--wait"]
        baseline = self.cli(*args, "--job-id", "baseline")
        self.cli(*args, "--job-id", "student", "--pause-after", "1")
        resumed = self.cli("job", "resume", *self.jobs, "--job-id", "student", "--wait")
        self.assertEqual(resumed["loss"], baseline["loss"])

    def test_metrics_logs_and_diagnosis(self):
        from xml.etree import ElementTree

        job = [*self.jobs, "--job-id", "demo"]
        paused = self.cli(*self.train, "--epochs", "5", "--pause-after", "2", "--wait")
        self.assertEqual(paused["progress"]["global_step"], 2)
        self.assertEqual(paused["progress"]["total_steps"], 5)
        self.assertGreater(paused["progress"]["eta_seconds"], 0)
        self.assertGreater(paused["progress"]["samples_per_second"], 0)
        log = self.cli("job", "logs", *job, "--offset", "0")
        self.assertEqual([json.loads(s)["status"] for s in log["lines"]], ["queued", "running", "paused"])
        self.assertEqual(self.cli("job", "diagnose", *job)["issues"], [])
        folder = self.root / "demo"
        with (folder / "metrics.jsonl").open("ab") as stream:
            stream.write(b'{"global_step":3}\n{"incomplete":')
        self.cli("job", "resume", *job, "--wait")
        extra = self.cli("job", "logs", *job, "--offset", str(log["next_offset"]))
        self.assertEqual([json.loads(s)["status"] for s in extra["lines"]], ["queued", "running", "succeeded"])
        output = self.root.parent / "plots/loss.svg"
        result = self.cli("job", "metrics", *job, "--output", str(output))
        self.assertEqual([r["global_step"] for r in result["history"]], list(range(1, 6)))
        self.assertEqual([r["attempt"] for r in result["history"]], [1, 1, 2, 2, 2])
        self.assertEqual(result["latest"]["eta_seconds"], 0)
        self.assertIsNone(result["history"][2]["steps_per_second"])
        self.assertEqual(len(ElementTree.parse(output).find(".//{*}polyline").get("points").split()), 5)
        self.cli("job", "metrics", *job, "--output", str(output), code=1)
        self.assertEqual(self.cli("job", "metrics", *job, "--limit", "2")["history"], result["history"][-2:])
        self.cli("job", "logs", *job, "--offset", "-1", code=2)
        self.cli("job", "metrics", *job, "--limit", "10001", code=2)
        worker = folder / "worker.log"
        worker.write_text("开始\n完成\n")
        page = self.cli("job", "logs", *job, "--source", "worker", "--offset", "0", "--limit", "1")
        self.assertEqual(page["lines"], ["开始"])
        self.assertEqual(page["next_offset"], len("开始\n".encode()))
        self.assertEqual(self.cli("job", "logs", *job, "--source", "worker", "--limit", "1")["lines"], ["完成"])

    def test_resume_after_last_update(self):
        job = [*self.jobs, "--job-id", "demo"]
        self.cli(*self.train, "--pause-after", "1", "--wait")
        state = self.cli("job", "resume", *job, "--wait")
        self.assertEqual(state["progress"]["total_steps"], 1)
        self.assertEqual(state["progress"]["eta_seconds"], 0)
        self.assertEqual(len(self.cli("job", "metrics", *job)["history"]), 1)

    def test_checkpoint_validation(self):
        job = [*self.jobs, "--job-id", "demo"]
        state = self.cli(*self.train, "--epochs", "2", "--pause-after", "1", "--wait")
        path = self.root / "demo" / state["checkpoint"]["file"]
        original = path.read_bytes()
        path.write_bytes(b"bad")
        self.assertIn("检查点缺失或摘要不匹配", self.cli("job", "diagnose", *job)["issues"])
        self.cli("job", "resume", *job, "--wait", code=2)
        self.assertEqual(self.cli("job", "status", *job)["status"], "paused")
        path.write_bytes(original)
        data = self.root / "demo/inputs/train.jsonl"
        data.write_bytes(data.read_bytes() + b"\n")
        self.cli("job", "resume", *job, "--wait", code=2)
        self.assertEqual(self.cli("job", "status", *job)["status"], "failed")
        self.assertIn("train.jsonl", self.cli("job", "diagnose", *job)["issues"][0])
        data.write_bytes(self.data.read_bytes())
        self.assertEqual(self.cli("job", "resume", *job, "--wait")["status"], "succeeded")

    def test_interrupted_resume_and_live_pause(self):
        job = [*self.jobs, "--job-id", "demo"]
        args = [sys.executable, "-m", "minillm", *self.train, "--wait",
                "--epochs", "100000", "--save-every", "10", "--json"]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
            try:
                end = time.monotonic() + 60
                while time.monotonic() < end:
                    if (self.root / "demo/status.json").exists():
                        state = self.cli("job", "status", *job)
                        if state.get("checkpoint"):
                            break
                    time.sleep(0.05)
                else:
                    self.fail("no checkpoint")
                self.cli("job", "resume", *job, code=2)
            finally:
                proc.kill()
        self.assertEqual(self.cli("job", "status", *job)["status"], "interrupted")
        result = subprocess.run([sys.executable, "-m", "minillm", "job", "resume", *job,
                                 "--json"], capture_output=True, text=True, check=True, timeout=60)
        self.assertEqual(json.loads(result.stdout)["data"]["status"], "queued")
        request = self.cli("job", "pause", *job)
        self.assertTrue(request["pause_requested"])
        end = time.monotonic() + 60
        while time.monotonic() < end:
            paused = self.cli("job", "status", *job)
            if paused["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        self.assertEqual(paused["status"], "paused", paused)
        self.assertGreater(paused["checkpoint"]["global_step"], state["checkpoint"]["global_step"])
        self.assertEqual(self.cli("job", "cancel", *job)["status"], "cancelled")
        self.cli("job", "resume", *job, code=2)

    def test_distributed_training(self):
        self.require_gloo()
        self.data.write_text('{"prompt":"q","response":"a"}\n'
                             '{"prompt":"long","response":"answer"}\n'
                             '{"prompt":"q","response":"tail"}\n')
        single = self.cli(*self.train, "--batch-size", "2", "--wait")
        args = [*self.train, "--job-id", "parallel", "--pause-after", "1"]
        preview = self.cli(*args, "--world-size", "2", "--dry-run")
        self.cli(*args, "--plan-hash", preview["plan_hash"], code=2)
        paused = self.cli(*args, "--world-size", "2", "--wait", "--plan-hash", preview["plan_hash"])
        self.assertEqual(paused["status"], "paused")
        parallel = self.cli("job", "resume", *self.jobs, "--job-id", "parallel", "--wait")
        self.assertEqual(parallel["allocation"], dict(backend="gloo", devices=["cpu", "cpu"]))
        self.assertEqual(parallel["progress"]["steps_per_epoch"], 2)
        metrics = self.cli("job", "metrics", *self.jobs, "--job-id", "parallel")
        self.assertEqual([r["global_step"] for r in metrics["history"]], [1, 2])
        self.assertAlmostEqual(single["loss"], parallel["loss"], places=5)

        def weights(job):
            return torch.load(Path(job["model"]) / "model.pt", weights_only=True)["weights"]

        torch.testing.assert_close(weights(single), weights(parallel), rtol=1e-4, atol=1e-6)
        student = self.cli("distill", "submit", *self.inputs, "--job-id", "student",
                           "--teacher", parallel["model"], "--world-size", "2", "--wait")
        self.assertEqual(student["status"], "succeeded")
        self.assertEqual(student["progress"]["step"], 2)

    @unittest.skipUnless(torch.cuda.device_count() >= 2 and torch.distributed.is_nccl_available(),
                         "需要两张 CUDA GPU 和 NCCL")
    def test_multi_gpu_training(self):
        self.data.write_text(self.data.read_text() * 3)
        done = self.cli(*self.train, "--device", "cuda", "--world-size", "2", "--wait")
        self.assertEqual(done["allocation"]["backend"], "nccl")
        self.assertEqual(len(set(done["allocation"]["devices"])), 2)
        self.assertEqual(done["progress"]["step"], 2)
        self.assertFalse(any(g["reserved"] for g in self.cli("resource", "list", *self.jobs)["gpus"]))

    def test_distributed_failure(self):
        self.require_gloo()
        bad = self.root.parent / "broken"
        bad.mkdir()
        (bad / "config.yaml").write_text(self.config.read_text())
        (bad / "model.pt").write_bytes(b"broken checkpoint")
        self.cli(*self.train, "--model", str(bad), "--world-size", "2", "--wait", code=1)
        state = self.cli("job", "status", *self.jobs, "--job-id", "demo")
        self.assertEqual(state["status"], "failed")
        self.assertTrue(state["error"])
        self.assertFalse((self.root / "demo/model").exists())

    def test_cancel_distributed_job(self):
        self.require_gloo()
        self.check_cancel_running_job("2")

    def test_cancel_running_job(self):
        self.check_cancel_running_job("1")

    def check_cancel_running_job(self, world_size):
        job = [*self.jobs, "--job-id", "demo"]
        proc = subprocess.run([sys.executable, "-m", "minillm", *self.train, "--epochs", "100000",
                               "--world-size", world_size,
                               "--json"], capture_output=True, text=True, check=True, timeout=60)
        self.assertEqual(json.loads(proc.stdout)["data"]["status"], "queued")
        try:
            end = time.monotonic() + 60
            while time.monotonic() < end:
                state = self.cli("job", "status", *job)
                if "progress" in state or state["status"] == "failed":
                    break
                time.sleep(0.1)
            self.assertEqual(state["progress"]["steps_per_epoch"], 1)
        finally:
            result = self.cli("job", "cancel", *job)
        self.assertTrue(result["cancel_requested"])
        end = time.monotonic() + 10
        while time.monotonic() < end:
            state = self.cli("job", "status", *job)
            if state["status"] == "cancelled":
                break
            time.sleep(0.1)
        self.assertEqual(state["status"], "cancelled")
        self.assertEqual(self.cli("job", "cancel", *job), state)
        self.assertFalse((self.root / "demo/model").exists())

    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu_fallback(self, _):
        inventory = self.cli("resource", "list", *self.jobs)
        self.assertFalse(inventory["cuda_available"])
        self.assertEqual(inventory["gpus"], [])
        for invalid in ("cuda", "cuda:0", "cuda:-1", "cuda:01", "gpu"):
            self.cli(*self.train, "--device", invalid, code=2)
        preview = self.cli(*self.train, "--dry-run")
        self.cli(*self.train, "--device", "auto", "--plan-hash", preview["plan_hash"], code=2)
        self.assertFalse(self.root.exists())
        state = self.cli(*self.train, "--device", "auto", "--wait")
        self.assertEqual(state["plan"]["device"], "auto")
        self.assertEqual(state["allocation"]["device"], "cpu")

    def test_waiting_for_gpu(self):
        def cancel_waiting(_):
            result = self.cli("job", "cancel", *self.jobs, "--job-id", "demo")
            self.assertEqual(result["status"], "queued")
            self.assertTrue(result["cancel_requested"])

        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=1), \
                patch("minillm.resources.gpu_info", return_value=dict(device="cuda:0", id="gpu-a")):
            self.cli(*self.train, "--device", "cuda:1", code=2)
            preview = self.cli(*self.train, "--device", "cuda:0", "--dry-run")
            self.assertFalse(self.root.exists())
            with resources.reserve(self.root, "cuda", lambda: None), \
                    patch("minillm.resources.time.sleep", side_effect=cancel_waiting):
                result = self.cli(*self.train, "--device", "cuda:0", "--wait",
                                  "--plan-hash", preview["plan_hash"])
                self.assertEqual(result["status"], "cancelled")
                self.assertNotIn("allocation", result)
            with patch("torch.nn.Module.to", side_effect=RuntimeError("GPU failure")):
                self.cli(*self.train, "--job-id", "failed", "--device", "cuda", "--wait", code=1)
            self.assertFalse(self.cli("resource", "list", *self.jobs)["gpus"][0]["reserved"])

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 实机")
    def test_cuda_distillation(self):
        teacher = self.cli(*self.train, "--device", "cuda:0", "--wait")
        self.assertEqual(teacher["allocation"]["device"], "cuda:0")
        student = self.cli("distill", "submit", *self.inputs, "--job-id", "student",
                           "--teacher", teacher["model"], "--device", "cuda", "--wait")
        weights = torch.load(Path(student["model"]) / "model.pt", weights_only=True)["weights"]
        self.assertTrue(all(t.device.type == "cpu" for t in weights.values()))

    def test_pretrain_tool(self):
        text = self.root.parent / "pretrain.txt"
        text.write_text("abc" * 25)
        args = dict(job_id="base", jobs_dir=str(self.root), dataset=str(text),
                    model=str(self.config), stage="pretrain", batch_size=2, wait=True)
        request = {"name": "train_submit", "arguments": args}
        with patch("sys.stdin", io.StringIO(json.dumps(request))):
            state = self.cli("call")
        self.assertEqual(state["status"], "succeeded")
        self.assertEqual(state["progress"]["step"], 2)
        self.assertEqual(state["progress"]["mean_loss"], state["loss"])

    def test_evaluation_and_promotion(self):
        db = ["--registry", str(self.root.parent / "versions.sqlite")]
        for name in ("base", "new"):
            self.cli("train", "submit", *self.inputs, "--job-id", name, "--wait")
            self.cli("model", "register", *db, *self.jobs, "--name", name, "--job-id", name)
        self.cli("model", "activate", *db, "--name", "base")
        suite = self.root.parent / "suite.yaml"
        suite.write_text("""
thresholds: {min_domain_pass: 1, min_keypoint_recall: 1, max_risk_rate: 0, max_general_drop: 0}
cases:
  - {id: d, group: domain, prompt: abc, expected: abc, keypoints: [[abc]]}
  - {id: g, group: general, prompt: def, expected: def}
""")
        args = [*db, "--suite", str(suite), "--max-tokens", "1", "--model", "@new"]
        single = self.cli("evaluation", "run", *args)
        self.assertEqual(len(single["candidate"]["examples"]), 2)
        self.assertNotIn("gate", single)
        pair = self.cli("evaluation", "compare", *args)
        self.assertEqual(pair["baseline"]["model"], "@active")
        self.assertFalse(pair["gate"]["passed"])
        output = self.root.parent / "report.json"
        promote = ["evaluation", "promote", *args, "--output", str(output)]
        self.cli(*promote, "--model", "@active", code=2)
        self.cli(*promote, "--baseline", "@new", code=2)
        failed = self.cli(*promote)
        self.assertIsNone(failed["activated"])
        self.assertEqual(json.loads(output.read_text())["gate"], pair["gate"])
        self.assertTrue(self.cli("model", "list", *db, *self.jobs)["registered"]["base"]["active"])
        # Relax only this test suite to exercise the successful deployment path.
        suite.write_text(suite.read_text().replace("pass: 1", "pass: 0").replace("recall: 1", "recall: 0"))
        self.cli(*promote, code=2)
        self.assertFalse(json.loads(output.read_text())["gate"]["passed"])
        passed = self.cli(*promote, "--output", str(self.root.parent / "passed.json"))
        self.assertNotEqual(passed["suite_sha256"], failed["suite_sha256"])
        self.assertEqual(passed["activated"], "new")
        self.assertEqual(self.cli("model", "rollback", *db)["active"], "base")
        suite.write_text("cases: [")
        self.cli("evaluation", "run", *args, code=2)

    def test_registry_lifecycle(self):
        db = ["--registry", str(self.root.parent / "versions.sqlite")]
        register = ["model", "register", *db, "--name", "v1", *self.jobs]
        self.cli(*register, code=2)
        self.cli(*register, "--job-id", "demo", "--model", "other", code=2)
        schema = self.cli("model", "register", "--schema")
        self.assertEqual(schema["oneOf"], [{"required": ["model"]}, {"required": ["job_id"]}])
        first = self.cli(*self.train, "--wait")
        info = self.cli(*register, "--job-id", "demo")
        self.assertEqual(info["kind"], "minillm")
        self.assertEqual(info["job"]["plan_hash"], first["plan_hash"])
        alias = ["model", "alias", *db, "--alias", "stable", "--name"]
        activate = ["model", "activate", *db, "--name"]
        self.cli(*alias, "v1")
        self.assertEqual(self.cli(*activate, "stable")["active"], "v1")
        second = self.cli("distill", "submit", *db, *self.jobs, "--job-id", "student",
                          "--dataset", str(self.data), "--model", "@active",
                          "--teacher", "@stable", "--wait")
        self.cli("model", "register", *db, "--name", "v2", "--model", second["model"])
        self.cli(*alias, "v2")
        entries = self.cli("model", "list", *db, *self.jobs)["registered"]
        self.assertTrue(entries["v1"]["active"])
        self.assertEqual(entries["v2"]["aliases"], ["stable"])
        self.assertEqual(self.cli(*activate, "stable")["active"], "v2")
        self.assertEqual(self.cli("model", "rollback", *db)["active"], "v1")
        infer = ["inference", "run", *db, "--max-tokens", "2", "--prompt", "a", "--model"]
        self.assertEqual(self.cli(*infer, "@active")["model"], first["model"])
        self.assertEqual(self.cli(*infer, "@stable")["model"], second["model"])
        for file in ["config.yaml", "model.pt"]:
            path = Path(second["model"]) / file
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            self.cli(*infer, "@stable", code=2)
            self.cli(*activate, "v2", code=2)
            path.write_bytes(original)
        self.cli("model", "rollback", *db, code=2)

    def test_snapshot_and_idempotency(self):
        preview = self.cli(*self.train, "--dry-run")
        self.assertFalse(self.root.exists())
        pin = ["--plan-hash", preview["plan_hash"]]
        self.cli(*self.train, *pin, "--epochs", "2", code=2)
        original = self.data.read_bytes()
        self.data.write_bytes(original + b"\n")
        self.cli(*self.train, *pin, code=2)
        self.assertFalse(self.root.exists())
        self.data.write_bytes(original)
        done = self.cli(*self.train, *pin, "--wait")
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(self.cli(*self.train), done)
        self.assertEqual(self.cli("job", "cancel", *self.jobs, "--job-id", "demo"), done)
        self.cli(*self.train, "--epochs", "2", code=2)
        self.assertEqual((self.root / "demo/inputs/train.jsonl").read_bytes(), original)
        student = self.cli("distill", "submit", *self.inputs, "--job-id", "student",
                           "--teacher", done["model"], "--wait")
        result = self.cli("inference", "run", "--model", student["model"], "--prompt", "a", "--max-tokens", "2")
        self.assertIsInstance(result["text"], str)
        args = dict(model=student["model"], prompt=["a", "--schema"], max_tokens=2)
        for prompts in [[], [1], "a", [" "], args["prompt"]]:
            request = dict(name="inference_batch", arguments=args | dict(prompt=prompts))
            with patch("sys.stdin", io.StringIO(json.dumps(request))):
                batch = self.cli("call", code=0 if prompts == args["prompt"] else 2)
        self.assertEqual([r["index"] for r in batch["results"]], [0, 1])
        self.assertEqual(batch["results"][0]["text"], result["text"])
        self.assertEqual(len(self.cli("model", "list", *self.jobs)["jobs"]), 2)
        self.assertEqual(len(self.cli("job", "list", *self.jobs)), 2)

    def test_background_job(self):
        proc = subprocess.run([sys.executable, "-m", "minillm", *self.train, "--json"],
                              capture_output=True, text=True, check=True, timeout=60)
        self.assertEqual(json.loads(proc.stdout)["data"]["status"], "queued")
        end = time.monotonic() + 60
        while time.monotonic() < end:
            state = self.cli("job", "status", *self.jobs, "--job-id", "demo")
            if state["status"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        self.assertEqual(state["status"], "succeeded", state)
        abandoned = self.root / "abandoned"
        abandoned.mkdir()
        (abandoned / "worker.lock").touch()
        (abandoned / "status.json").write_text(json.dumps({"status": "running"}))
        self.assertEqual(self.cli("job", "status", *self.jobs, "--job-id", "abandoned")["status"], "interrupted")

    def test_masked_distillation(self):
        student = torch.randn(1, 3, 5, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        loss = distillation_loss(student, teacher, torch.tensor([[-100, 1, -100]]))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(student.grad[0, 1].abs().sum() > 0)
        self.assertTrue(student.grad[0, [0, 2]].eq(0).all())
