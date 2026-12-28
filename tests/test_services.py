import http.client
import json
import socket
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from minillm import AutoModel, LLM, Trainer
from minillm.cli import build, tool_catalog
from minillm.inference.server import prompt_for, sampling


class ServiceTests(unittest.TestCase):
    def test_schema_and_validation(self):
        parser, commands = build()
        names = {t["name"] for t in tool_catalog(commands)}
        self.assertTrue({"service_start", "service_stop", "service_list", "service_status"} <= names)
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
