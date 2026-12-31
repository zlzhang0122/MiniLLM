import importlib.util
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

from minillm.cli import build, tool_catalog


@unittest.skipUnless(importlib.util.find_spec("mcp"), "需要 mcp 可选依赖")
class MCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # asyncio wakes the loop from the SDK's stdio thread via a socket pair.
        try:
            sender, receiver = socket.socketpair()
            with sender, receiver:
                sender.send(b"1")
        except PermissionError:
            self.skipTest("asyncio 需要本地 socketpair 通信权限")

    async def test_stdio(self):
        import anyio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable, args=["-m", "minillm.mcp_server", "--tool", "train_submit",
                                          "--tool", "job_status", "--tool", "model_register",
                                          "--tool", "inference_run", "--tool", "evaluation_run",
                                          "--tool", "resource_list", "--tool", "job_resume",
                                          "--tool", "goal_submit", "--tool", "task_list"],
            env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        )
        with tempfile.TemporaryDirectory() as tmp, anyio.fail_after(90):
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                await client.initialize()
                actual = {t.name: t.inputSchema for t in (await client.list_tools()).tools}
                expected = {t["name"]: t["inputSchema"] for t in tool_catalog(build()[1])
                            if t["name"] in {"train_submit", "job_status", "model_register", "inference_run",
                                             "evaluation_run", "resource_list", "job_resume", "goal_submit", "task_list"}}
                self.assertEqual(actual, expected)
                preview = await client.call_tool("goal_submit", dict(
                    jobs_dir=tmp, goal_id="check", recipe="configs/workflows/search.yaml",
                    registry=str(Path(tmp) / "registry.sqlite"), target_score=0.8, dry_run=True))
                self.assertFalse(preview.isError, preview.content)
                self.assertEqual(len(preview.structuredContent["data"]["plan"]["trials"]), 4)
                inventory = await client.call_tool("resource_list", {"jobs_dir": tmp})
                self.assertFalse(inventory.isError, inventory.content)
                self.assertIn("gpus", inventory.structuredContent["data"])
                denied = await client.call_tool("job_list", {"jobs_dir": tmp})
                self.assertTrue(denied.isError)
                job = dict(jobs_dir=tmp, job_id="example")
                invalid = await client.call_tool("train_submit", job)
                self.assertTrue(invalid.isError)
                self.assertFalse(invalid.structuredContent["success"])
                self.assertFalse((Path(tmp) / "example").exists())
                args = dict(job, model="configs/model/mini.yaml", dataset="data/sft/demo.jsonl",
                            wait=True, world_size=2, epochs=2, pause_after=1)
                paused = await client.call_tool("train_submit", args)
                self.assertFalse(paused.isError, paused.content)
                self.assertEqual(paused.structuredContent["data"]["status"], "paused")
                done = await client.call_tool("job_resume", dict(job, wait=True))
                self.assertFalse(done.isError, done.content)
                state = await client.call_tool("job_status", job)
                self.assertEqual(state.structuredContent, done.structuredContent)
                self.assertEqual(state.structuredContent["data"]["allocation"]["backend"], "gloo")
                model = state.structuredContent["data"]["model"]
                db = str(Path(tmp) / "registry.sqlite")
                version = await client.call_tool("model_register", dict(job, name="demo-v1", registry=db))
                self.assertFalse(version.isError, version.content)
                self.assertEqual(version.structuredContent["data"]["path"], model)
                reply = await client.call_tool("inference_run", dict(model="@demo-v1", registry=db,
                                                                     prompt="你好", max_tokens=2))
                self.assertFalse(reply.isError, reply.content)
                self.assertEqual(json.loads(reply.content[0].text), reply.structuredContent)
                self.assertIsInstance(reply.structuredContent["data"]["text"], str)
                report = await client.call_tool("evaluation_run", dict(model="@demo-v1", registry=db,
                                                                        max_tokens=1))
                self.assertFalse(report.isError, report.content)
                self.assertIn("domain_pass", report.structuredContent["data"]["candidate"]["scores"])
                denied = await client.call_tool("evaluation_promote", dict(model="@demo-v1", registry=db,
                                                                           output=str(Path(tmp) / "out.json")))
                self.assertTrue(denied.isError)
                self.assertFalse((Path(tmp) / "out.json").exists())
