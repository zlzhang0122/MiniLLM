import io
import json
import unittest
from unittest.mock import patch

from minillm import cli
from minillm.inference import benchmark
from minillm.inference.server import sampling


class BenchmarkTests(unittest.TestCase):
    def test_schema_and_limits(self):
        tools = {k.replace(" ", "_"): v for k, v in cli.build()[1].items()}
        args = dict(name="test", prompt=["one", "two"], concurrency=[1, 4])
        req = dict(name="service_benchmark", arguments=args)
        self.assertEqual(cli.parse_tool(tools, req).concurrency, [1, 4])
        for invalid in (dict(concurrency=[True]), dict(concurrency=[4, 4]), dict(concurrency=[129]),
                        dict(concurrency=[3], requests=2), dict(warmup=-1), dict(prompt=[""])):
            with self.assertRaises(ValueError):
                cli.invoke(tools, dict(req, arguments=args | invalid))
        for options in (None, {"include_usage": 1}, {"unknown": True}):
            with self.assertRaises(ValueError):
                sampling(dict(stream=True, stream_options=options), False)
        with self.assertRaises(ValueError):
            sampling(dict(stream_options=dict(include_usage=True)), False)

    def test_summary(self):
        rows = [dict(latency_ms=i, ttft_ms=i/2, completion_tokens=3) for i in range(1, 101)]
        rows.extend([dict(error="http_503"), dict(error="timeout")])
        result = benchmark.summarize(rows, 2)
        self.assertEqual(result["requests_per_second"], 50)
        self.assertEqual(result["tokens_per_second"], 150)
        self.assertEqual(result["errors"], dict(http_503=1, timeout=1))
        self.assertEqual(result["latency_ms"], dict(samples=100, mean=50.5, p50=50, p95=95, p99=99))
        self.assertEqual(result["ttft_ms"]["p95"], 47.5)
        failed = benchmark.summarize([dict(error="timeout")], 1)
        self.assertIsNone(failed["latency_ms"]["p50"])
        self.assertEqual(failed["tokens_per_second"], 0)

    def test_protocol(self):
        def event(obj):
            return b"data: " + json.dumps(obj).encode() + b"\n\n"

        end = event(dict(choices=[dict(text="", finish_reason="stop")]))
        usage = event(dict(choices=[], usage=dict(completion_tokens=0)))
        with patch.object(benchmark, "HTTPConnection") as http:
            conn = http.return_value

            def measure(body, status=200):
                response = io.BytesIO(body)
                response.status = status
                conn.getresponse.return_value = response
                return benchmark.measure(8080, b"{}", 2)

            self.assertIsNone(measure(end + usage + b"data: [DONE]\n")["ttft_ms"])
            self.assertEqual(measure(end + usage)["error"], "incomplete_stream")
            self.assertEqual(measure(end + b"data: [DONE]\n")["error"], "incomplete_stream")
            self.assertEqual(measure(b"", 503)["error"], "http_503")
            conn.request.side_effect = TimeoutError()
            self.assertEqual(measure(b"")["error"], "timeout")
            self.assertEqual(conn.close.call_count, 5)
