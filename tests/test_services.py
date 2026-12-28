import http.client
import json
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from minillm import AutoModel, LLM, Trainer, SamplingParams, registry
from minillm.inference.deployment import Deployment
from minillm.cli import build, tool_catalog
from minillm.inference.server import prompt_for, sampling


class ServiceTests(unittest.TestCase):
    def test_schema_and_validation(self):
        parser, commands = build()
        names = {t["name"] for t in tool_catalog(commands)}
        self.assertTrue({"service_start", "service_stop", "service_list", "service_status"} <= names)
        follow = parser.parse_args(["service", "start", "--name", "demo", "--model", "@fixed", "--follow-active"])
        with self.assertRaisesRegex(ValueError, "@active"):
            follow.handler(follow)
        for bad in [{"stream": 1}, {"temperature": False}, {"max_tokens": 0}, {"seed": 1.5}, {"tools": []}]:
            with self.assertRaises(ValueError):
                sampling(bad, True)
        messages = [{"role": "system", "content": "A"}, {"role": "user", "content": "B"}]
        self.assertEqual(prompt_for({"messages": messages}, True, True), messages)
        self.assertIn("system: A", prompt_for({"messages": messages}, True, False))
        for name in ("../escape", "/absolute"):
            args = parser.parse_args(["service", "status", "--name", name])
            with self.assertRaises(ValueError):
                args.handler(args)

    def test_interrupted_worker(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "demo"
            folder.mkdir()
            (folder / "status.json").write_text('{"status":"running","pid":123}')
            (folder / "worker.lock").touch()
            parser, _ = build()
            for verb in ("status", "stop"):
                args = parser.parse_args(["service", verb, "--name", "demo", "--services-dir", root])
                self.assertEqual(args.handler(args)["status"], "interrupted")
            self.assertFalse((folder / "stop").exists())

    def test_drain_during_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = str(root / "registry.sqlite")
            config = root / "tiny.yaml"
            config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 64\n")
            for name in ("first", "second"):
                Trainer(AutoModel.from_config(config)).save(root / name)
                registry.register(name, root / name, db)
            registry.switch("first", db)
            spec = dict(model="@active", registry=db, max_requests=2, max_num_seqs=2,
                        max_num_batched_tokens=8)
            deployment = Deployment(root, dict(config=spec), "cpu")
            entered, release = threading.Event(), threading.Event()
            runner = deployment.batcher.engine.runner
            original = runner.run

            def pause(*args):
                entered.set()
                if not release.wait(10):
                    raise RuntimeError("timeout")
                return original(*args)

            runner.run = pause
            params = SamplingParams(max_tokens=1)
            try:
                old = deployment.submit("old", params, lambda _: "hi")
                self.assertTrue(entered.wait(5))
                registry.switch("second", db)
                with ThreadPoolExecutor(1) as pool:
                    refresh = pool.submit(deployment.refresh)
                    try:
                        deadline = time.monotonic() + 5
                        while deployment.health()["version"] != "second":
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(0.02)
                        new = deployment.submit("new", params, lambda _: "hi")
                        self.assertEqual(new.receive().text, LLM(root / "second").generate("hi", max_tokens=1))
                        self.assertFalse(refresh.done())
                    finally:
                        release.set()
                    refresh.result()
                self.assertEqual(old.receive().text, LLM(root / "first").generate("hi", max_tokens=1))
                self.assertFalse(deployment.health()["busy"])
                registry.switch(registry=db)
                # A second promotion during warmup must supersede the pending rollout.
                with patch("minillm.inference.deployment.load", side_effect=lambda *_: registry.switch("second", db)):
                    deployment.refresh()
                self.assertEqual(deployment.health()["version"], "second")
                deployment.refresh()
                self.assertEqual(deployment.state["deployment"]["status"], "ready")
                registry.switch(registry=db)
                (root / "first" / "model.pt").write_bytes(b"invalid")
                deployment.refresh()
                info = deployment.state["deployment"]
                self.assertEqual((info["status"], info["version"], info["target"]), ("failed", "second", "first"))
                self.assertTrue(deployment.submit("still-live", params, lambda _: "hi").receive().finished)
            finally:
                release.set()
                deployment.close()

    def test_lifecycle(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
        except PermissionError:
            self.skipTest("需要本地回环通信权限")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        config = root / "tiny.yaml"
        config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 64\n")
        model = root / "model"
        Trainer(AutoModel.from_config(config)).save(model)
        parser, _ = build()

        def service(verb, *args, name="demo"):
            argv = ["service", verb, "--services-dir", str(root / "services"), *args]
            if verb != "list":
                argv.extend(["--name", name])
            parsed = parser.parse_args(argv)
            return parsed.handler(parsed)

        start = ["--model", str(model), "--max-num-seqs", "2", "--max-requests", "12",
                 "--max-num-batched-tokens", "4"]
        state = service("start", *start)
        self.addCleanup(service, "stop")
        self.assertEqual(state["status"], "running", state)
        self.assertEqual(service("start", *start)["pid"], state["pid"])
        self.assertEqual(service("status"), state)
        self.assertEqual(service("list"), [state])
        port = urlsplit(state["base_url"]).port
        conflict = service("start", *start, "--port", str(port), name="other")
        self.addCleanup(service, "stop", name="other")
        self.assertEqual(conflict["status"], "failed")

        def request(path, data=None, status=200):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                if data is None:
                    conn.request("GET", path)
                else:
                    conn.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = resp.read().decode()
                self.assertEqual(resp.status, status, body)
                return body if body.startswith("data: ") else json.loads(body)
            finally:
                conn.close()

        self.assertEqual(request("/health")["status"], "ok")
        self.assertEqual(request("/v1/models")["data"][0]["id"], "demo")
        chat = "/v1/chat/completions"
        args = dict(model="demo", max_tokens=4, messages=[dict(role="user", content="hi")])
        request(chat, dict(args, model="unknown"), 404)
        request(chat, dict(args, messages=[]), 400)
        request("/v1/completions", dict(model="demo", prompt="x" * 100), 400)
        expected = LLM(model).generate("hi", max_tokens=4)
        answer = request(chat, args)
        self.assertEqual(answer["choices"][0]["message"]["content"], expected)
        self.assertEqual(answer["usage"]["prompt_tokens"], 3)
        text = request("/v1/completions", dict(model="demo", prompt="hi", max_tokens=4))
        self.assertEqual(text["choices"][0]["text"], expected)
        events = request(chat, dict(args, stream=True)).strip().split("\n\n")
        self.assertEqual(events[-1], "data: [DONE]")
        chunks = [json.loads(line[6:])["choices"][0] for line in events[:-1]]
        self.assertEqual("".join(c["delta"].get("content", "") for c in chunks), expected)
        self.assertEqual(chunks[-1]["finish_reason"], answer["choices"][0]["finish_reason"])
        output = root / "reports" / "bench.json"
        benchmark = ["--prompt", "hi", "--prompt", "ok", "--max-tokens", "4", "--concurrency", "1",
                     "--concurrency", "3", "--requests", "6", "--warmup", "1", "--output", str(output)]
        report = service("benchmark", *benchmark)
        self.assertEqual(json.loads(output.read_text()), report)
        self.assertEqual([r["concurrency"] for r in report["results"]], [1, 3])
        for row in report["results"]:
            self.assertEqual(row["succeeded"], 6)
            self.assertEqual(row["failed"], 0)
            self.assertEqual(row["latency_ms"]["samples"], 6)
            self.assertGreater(row["latency_ms"]["p99"], 0)
            self.assertEqual(row["completion_tokens"], 3 * sum(
                request("/v1/completions", dict(model="demo", prompt=p, max_tokens=4))["usage"]["completion_tokens"]
                for p in ("hi", "ok")))
        with self.assertRaises(ValueError):
            service("benchmark", *benchmark)
        errors = service("benchmark", "--prompt", "x" * 100, "--requests", "2", "--warmup", "0")
        self.assertEqual(errors["results"][0]["errors"], {"http_400": 2})
        self.assertEqual(request("/health")["capacity"], 12)

        def concurrent_completion(i):
            payload = dict(model="demo", prompt=f"sample {i}", max_tokens=8, stream=bool(i % 2))
            response = request("/v1/completions", payload)
            if payload["stream"]:
                lines = response.strip().split("\n\n")
                self.assertEqual(lines[-1], "data: [DONE]")
                return "".join(json.loads(line[6:])["choices"][0]["text"] for line in lines[:-1])
            return response["choices"][0]["text"]

        with ThreadPoolExecutor(8) as pool:
            outputs = list(pool.map(concurrent_completion, range(8)))
        llm = LLM(model)
        self.assertEqual(outputs, [llm.generate(f"sample {i}", max_tokens=8) for i in range(8)])
        self.assertFalse(request("/health")["busy"])
        self.assertEqual(service("stop")["status"], "stopped")
        self.assertEqual(service("stop")["status"], "stopped")
        self.assertEqual(service("start", *start, "--port", str(port))["status"], "running")
        self.assertEqual(request("/health")["model"], "demo")

        self.assertEqual(service("stop")["status"], "stopped")
        db = str(root / "registry.sqlite")
        registry.register("baseline", model, db)
        candidate = root / "candidate"
        Trainer(AutoModel.from_config(config)).save(candidate)
        registry.register("candidate", candidate, db)
        registry.switch("baseline", db)
        follow = ["--model", "@active", "--registry", db, "--follow-active", "--port", str(port)]
        watched = service("start", *follow)
        self.assertEqual(watched["deployment"]["version"], "baseline")

        def wait_for_version(version):
            deadline = time.monotonic() + 10
            while True:
                info = service("status")["deployment"]
                if info["status"] == "ready" and info["version"] == version:
                    break
                self.assertLess(time.monotonic(), deadline, info)
                time.sleep(0.1)
            self.assertEqual(request("/health")["version"], version)
            self.assertEqual(service("start", *follow)["pid"], watched["pid"])

        registry.switch("candidate", db)
        wait_for_version("candidate")
        self.assertEqual(request(chat, args)["choices"][0]["message"]["content"],
                         LLM(candidate).generate("hi", max_tokens=4))
        registry.switch(registry=db)
        wait_for_version("baseline")
        self.assertEqual(request(chat, args)["choices"][0]["message"]["content"], expected)
