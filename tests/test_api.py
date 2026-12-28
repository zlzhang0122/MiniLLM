import fcntl
import hashlib
import importlib.util
import json
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from minillm import AutoModel, Trainer, api, dashboard, jobs, registry, remote, tenants


class DashboardTests(unittest.TestCase):
    def test_pause_waits_for_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = dict(users={"test": dict(role="trainer", sha256="a"*64)})
            gateway = api.Gateway(policy, tmp, tenant="team")
            tenants.configure(gateway.root / "jobs", "team", Path(tmp) / "shared", dict(max_running=1, max_gpus=0))
            folder = gateway.root / "jobs" / "paused"
            folder.mkdir()
            jobs.write_status(folder, dict(status="paused", checkpoint={"global_step": 1},
                                           plan=dict(job_id="paused", directory=str(folder))))

            def phase():
                data = dashboard.snapshot(gateway, "test", "trainer", api.TRAIN)
                return data["jobs"][0]["status"]

            with (folder / "worker.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertEqual(phase(), "pausing")
            self.assertEqual(phase(), "paused")


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("httpx", "fastapi")), "需要 api 可选依赖")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        if self._testMethodName != "test_placement":
            try:
                a, b = socket.socketpair()
                with a, b:
                    a.send(b"x")
            except PermissionError:
                self.skipTest("asyncio 需要 socketpair 通信权限")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "tiny.yaml"
        self.config.write_text("hidden_size: 8\nnum_heads: 2\nnum_layers: 1\nmax_length: 32\n")
        data = self.root / "data.jsonl"
        data.write_text('{"prompt":"q","response":"a"}')
        self.policy = dict(users={role: dict(role=role, sha256=hashlib.sha256((role*8).encode()).hexdigest())
                                  for role in api.ROLES},
                           recipes={"demo": str(self.root / "workflow.json")},
                           models={"mini": str(self.config)}, datasets={"demo": str(data)})
        self.client = TestClient(api.create_app(self.policy, self.root))
        self.addCleanup(self.client.close)
        self.args = dict(job_id="test", model="mini", dataset="demo", dry_run=True)

    def login(self, role):
        self.client.headers["Authorization"] = "Bearer " + role*8

    def call(self, tool, status=200, **kwargs):
        r = self.client.post("/v1/call", json=dict(name=tool, arguments=kwargs))
        self.assertEqual(r.status_code, status, r.text)
        self.assertEqual(r.json()["success"], status == 200)
        return r.json().get("data")

    def test_dashboard(self):
        from fastapi.testclient import TestClient

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("frame-ancestors 'none'", home.headers["content-security-policy"])
        for asset in ("console.js", "console.css"):
            self.assertEqual(self.client.get("/assets/" + asset).status_code, 200)
        self.assertEqual(self.client.get("/v1/dashboard").status_code, 401)
        self.login("operator")
        self.call("model_activate", 403, name="test")
        for name, user in self.policy["users"].items():
            user["tenant"] = "other" if name == "trainer" else "team"
        self.policy["tenants"] = {name: dict(max_running=1, max_gpus=0, allow_model_switch=True)
                                  for name in ("other", "team")}
        self.client = TestClient(api.create_app(self.policy, self.root))
        self.addCleanup(self.client.close)
        team = self.root / "tenants/team"
        for name in ("base", "candidate"):
            Trainer(AutoModel.from_config(self.config)).save(team / name)
            registry.register(name, team / name, team / "registry.sqlite")
        for folder, record in [
            (".dags/flow", dict(plan=dict(order=["start"], nodes={"start": dict(needs=[], when="success")}),
                                nodes={"start": dict(status="succeeded", history=[])})),
            (".experiments/search", dict(plan=dict(metric="domain_pass", trials=[{}]), ranking=["trial"],
                                         results=[dict(job_id="trial", scores=dict(domain_pass=1))])),
        ]:
            path = team / "jobs" / folder
            path.mkdir(parents=True)
            (path / "status.json").write_text(json.dumps(dict(record, status="succeeded")))
        self.login("viewer")
        response = self.client.get("/v1/dashboard")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn(str(team), response.text)
        data = response.json()["data"]
        self.assertEqual(data["dags"][0]["nodes"][0]["name"], "start")
        self.assertEqual(data["experiments"][0]["ranking"], ["trial"])
        self.assertNotIn("model_activate", data["actions"])
        self.call("model_activate", 403, name="base")
        self.login("operator")
        for name in ("base", "candidate"):
            self.assertEqual(self.call("model_activate", name=name)["active"], name)
        self.assertEqual(self.call("model_rollback")["active"], "base")
        data = self.client.get("/v1/dashboard").json()["data"]
        self.assertEqual([m["name"] for m in data["models"] if m["active"]], ["base"])
        self.login("trainer")
        data = self.client.get("/v1/dashboard").json()["data"]
        for key in ("models", "dags", "experiments", "jobs"):
            self.assertEqual(data[key], [])

    def test_permissions(self):
        self.assertEqual(self.client.get("/v1/tools").status_code, 401)
        self.login("wrong")
        self.call("job_list", 401)
        self.login("viewer")
        self.assertEqual({t["name"] for t in self.client.get("/v1/tools").json()["data"]}, api.READ)
        self.call("train_submit", 403, **self.args)
        self.call("job_metrics", 400, job_id="test", output="/tmp/forbidden")
        self.call("job_list", 400, jobs_dir="..")
        self.login("trainer")
        self.call("queue_configure", 403, max_running=1)
        self.call("train_submit", 400, **dict(self.args, dataset=str(self.config)))
        self.call("train_submit", 400, **self.args, world_size=2)
        self.call("train_submit", 400, **self.args, wait=True)
        self.call("train_submit", 400, **self.args, priority=9)
        self.call("train_submit", 400, **dict(self.args, dry_run=False))
        self.call("train_submit", 400, **dict(self.args, dry_run=False, plan_hash="wrong"))
        self.assertFalse((self.root / "jobs").exists())
        self.assertEqual(self.client.post("/v1/call", content=b"x"*65537).status_code, 413)
        self.login("operator")
        self.call("queue_configure", max_running=1)
        self.assertEqual(self.call("queue_list")["max_running"], 1)
        log = (self.root / "audit.jsonl").read_text()
        self.assertNotIn("viewer"*8, log)
        self.assertNotIn(str(self.config), log)
        self.assertIn(403, [json.loads(line)["status"] for line in log.splitlines()])

    def test_tenant_policy(self):
        from fastapi.testclient import TestClient

        users = self.policy["users"]
        for role, user in users.items():
            user["tenant"] = "red" if role != "viewer" else "blue"
        users["blue-agent"] = dict(tenant="blue", role="trainer",
                                   sha256=hashlib.sha256(("blue-agent"*8).encode()).hexdigest())
        red = dict(max_running=2, max_gpus=0, models=self.policy["models"],
                   datasets=self.policy["datasets"], recipes=self.policy["recipes"])
        blue = dict(max_running=1, max_gpus=1, models={"blue-model": str(self.config)},
                    datasets=self.policy["datasets"])
        self.policy["tenants"] = dict(red=red, blue=blue)
        self.client = TestClient(api.create_app(self.policy, self.root))
        self.addCleanup(self.client.close)
        self.login("operator")
        self.assertEqual(self.call("queue_list")["max_running"], 2)
        for limit in [0, 3]:
            self.call("queue_configure", 400, max_running=limit)
        self.call("queue_configure", max_running=1)
        self.call("train_submit", 400, **dict(self.args, model="blue-model"))
        self.call("train_submit", 400, **self.args, tenant="blue")
        with patch("minillm.resources.candidates", return_value=["cuda:0"]):
            self.call("train_submit", 400, **self.args, device="auto")
            self.call("service_start", 400, name="chat", model="mini", device="cuda")
        preview = self.call("train_submit", **self.args)
        self.assertEqual(Path(preview["plan"]["directory"]), self.root / "tenants/red/jobs/test")
        self.call("train_submit", **dict(self.args, dry_run=False, plan_hash=preview["plan_hash"]))
        self.login("trainer")
        for _ in range(300):
            state = self.call("job_status", job_id="test")
            if state["status"] not in ("running", "queued"):
                break
            time.sleep(0.1)
        usage = self.call("resource_list")["usage"]
        self.assertEqual(usage["jobs"], {"succeeded": 1})
        self.assertEqual(usage["training_steps"], 1)
        self.assertEqual(usage["max_gpus"], 0)
        self.login("viewer")
        self.assertEqual(self.call("job_list"), [])
        self.call("job_status", 400, job_id="test")
        self.assertEqual(self.call("resource_list")["usage"]["tenant"], "blue")
        self.login("blue-agent")
        self.call("job_cancel", 400, job_id="test")
        self.call("train_submit", 400, **self.args)
        other = self.call("train_submit", **dict(self.args, model="blue-model"))
        self.assertNotEqual(preview["plan_hash"], other["plan_hash"])
        self.call("train_submit", 400, **dict(self.args, model="blue-model", dry_run=False,
                                              plan_hash=preview["plan_hash"]))
        events = [json.loads(line) for line in (self.root / "audit.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["tenant"], "blue")
        users["viewer"].pop("tenant")
        with self.assertRaises(ValueError):
            api.create_app(self.policy, self.root)

    def test_workflow_policy(self):
        self.login("trainer")
        args = dict(job_id="flow", recipe="demo", dry_run=True)
        self.call("workflow_submit", 403, **args)
        self.login("operator")
        self.call("workflow_submit", 400, **dict(args, recipe="/tmp/unknown"))
        recipe = self.root / "workflow.json"
        values = dict(model=str(self.config), dataset=self.policy["datasets"]["demo"], world_size=2)
        training = dict(name="train_submit", arguments=values)
        recipe.write_text(json.dumps(dict(training=training, suite="configs/evaluation/flink.yaml")))
        self.call("workflow_submit", 400, **args)
        values.update(world_size=1, pause_after=1)
        recipe.write_text(json.dumps(dict(training=training, suite="configs/evaluation/flink.yaml")))
        preview = self.call("workflow_submit", **args)
        self.assertEqual(preview["plan"]["workflow"]["mode"], "evaluate")
        args.update(dry_run=False)
        self.call("workflow_submit", 400, **args)
        self.call("workflow_submit", **args, plan_hash=preview["plan_hash"])
        for _ in range(300):
            state = self.call("job_status", job_id="flow")
            if state["status"] not in ("running", "queued"):
                break
            time.sleep(0.1)
        self.assertEqual(state["status"], "paused")
        self.login("trainer")
        self.call("job_resume", 403, job_id="flow")

    def test_training(self):
        self.login("trainer")
        preview = self.call("train_submit", **self.args)
        args = dict(self.args, dry_run=False, plan_hash=preview["plan_hash"])
        self.call("train_submit", 400, **args, epochs=2)
        self.assertEqual(self.call("train_submit", **args)["status"], "queued")
        for _ in range(300):
            state = self.call("job_status", job_id="test")
            if state["status"] not in ("running", "queued"):
                break
            time.sleep(0.1)
        self.assertEqual(state["status"], "succeeded", state)
        self.assertTrue(Path(state["model"]).is_dir())
        self.assertEqual(self.call("train_submit", **args)["status"], "succeeded")

    def test_placement(self):
        import httpx
        def handler(req):
            if req.url.port == 8000:
                raise httpx.ConnectError("offline")
            name = json.loads(req.content)["name"]
            data = {"train_submit": dict(plan=dict(device="cuda", world_size=2)),
                    "queue_list": dict(max_running=1, running=[{}] if req.url.port == 7999 else [], queued=[]),
                    "resource_list": dict(gpus=[dict(device="cuda:0", reserved=False),
                                                dict(device="cuda:1", reserved=req.url.port == 8001)])}
            return httpx.Response(200, json=dict(success=True, data=data[name]))
        call = dict(name="train_submit", arguments=self.args)
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            result = remote.choose(client, [7999, 8000, 8001, 8002], call)
            self.assertEqual(result["port"], 8002)
            self.assertIn(8000, result["errors"])
            self.args["dry_run"] = False
            with self.assertRaises(ValueError):
                remote.choose(client, [8002], call)
