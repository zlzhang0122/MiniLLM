"""Serve a role-filtered subset of MiniLLM tools on loopback."""
import argparse
import hashlib
import json
import re
import secrets
import time
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import cli, dashboard, jobs, services, tenants

READ = {"plugin_list", "resource_list", "queue_list", "job_list", "job_status",
        "job_metrics", "job_logs", "job_diagnose", "service_list", "service_status",
        "dag_status", "experiment_status", "goal_status", "goal_report", "task_events", "task_list"}
SWITCH = {"model_activate", "model_rollback"}
TRAINING = {"train_submit", "distill_submit", "qwen3_submit"}
TRAIN = READ | TRAINING | {"job_resume", "job_pause", "job_cancel", "dataset_validate"}
RECIPES = {"workflow_submit": "recipes", "dag_submit": "dags",
           "experiment_submit": "experiments", "goal_submit": "goals"}
SUBMIT = TRAINING | RECIPES.keys()
ROLES = {"viewer": READ, "trainer": TRAIN,
         "operator": TRAIN | SWITCH | set(RECIPES) | {
             "dag_resume", "goal_pause", "goal_resume", "evaluation_run", "evaluation_compare",
             "queue_configure", "queue_priority", "service_start", "service_stop"}}
HIDDEN = {"jobs_dir", "services_dir", "datasets_dir", "registry", "output", "wait", "port", "priority"}
ALIASES = {"model": "models", "teacher": "models", "dataset": "datasets", "config": "configs",
           "baseline": "models", "suite": "suites"}


class Gateway:
    def __init__(self, policy, root, tenant=None):
        self.tenant = tenant
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_world_size = policy.get("max_world_size", 1)
        if type(self.max_world_size) is not int or self.max_world_size < 1:
            raise ValueError("max_world_size 必须为正整数")
        self.users = {}
        for user, entry in policy.get("users", {}).items():
            digest, role = entry["sha256"], entry["role"]
            if (not user or role not in ROLES or not re.fullmatch("[0-9a-f]{64}", digest)
                    or digest in self.users):
                raise ValueError("无效的用户、角色或重复的令牌摘要")
            self.users[digest] = (user, role)
        if not self.users and tenant is None:
            raise ValueError("请配置至少一个用户")
        self.aliases = {}
        self.context = dict(max_world_size=self.max_world_size)
        if tenant:
            self.context["datasets_dir"] = str(self.root / "datasets")
        _, commands = cli.build()
        self.commands = cli.tool_index(commands)
        for name in RECIPES:
            self.commands[name].set_defaults(**self.context)
        self.catalog = {}
        for tool in cli.tool_catalog(commands):
            name = tool["name"]
            if name not in ROLES["operator"]:
                continue
            if name in SWITCH and policy.get("allow_model_switch") is not True:
                continue
            schema = tool["inputSchema"]
            props = schema["properties"]
            for key in HIDDEN:
                if key != "priority" or name != "queue_priority":
                    props.pop(key, None)
            groups = ALIASES.copy()
            if name in RECIPES:
                groups["recipe"] = RECIPES[name]
            aliases = {k: policy.get(groups[k], {}) for k in groups.keys() & props.keys()}
            self.aliases[name] = aliases
            for key, mapping in aliases.items():
                props[key] = dict(type="string", enum=sorted(mapping), description="服务端别名")
                if key not in schema["required"]:
                    schema["required"].append(key)
            if any(not mapping for mapping in aliases.values()):
                continue
            if name in SUBMIT:
                if "world_size" in props:
                    props["world_size"]["maximum"] = self.max_world_size
                schema["anyOf"] = [{"required": ["dry_run"], "properties": {"dry_run": {"const": True}}},
                                   {"required": ["plan_hash"]}]
            self.catalog[name] = tool

    def authenticate(self, header):
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and len(token) >= 32:
            return self.users.get(hashlib.sha256(token.encode()).hexdigest())

    def prepare(self, name, values):
        props = self.catalog[name]["inputSchema"]["properties"]
        if not isinstance(values, dict) or values.keys() - props.keys():
            raise ValueError("参数必须符合远程工具 Schema")
        if name in SUBMIT and values.get("dry_run") is not True and not values.get("plan_hash"):
            raise ValueError("请先 dry_run 预览，再提交 plan_hash")
        if name in SUBMIT:
            world = values.get("world_size", 1)
            if type(world) is not int or not 1 <= world <= self.max_world_size:
                raise ValueError("训练进程数超出限制")
        args = values.copy()
        for key, mapping in self.aliases[name].items():
            alias = args.get(key)
            if not isinstance(alias, str) or alias not in mapping:
                raise ValueError(f"请指定有效的 {key} 别名")
            args[key] = mapping[alias]
        local = cli.schema(self.commands[name])["properties"]
        for key in ("jobs_dir", "services_dir"):
            if key in local:
                args[key] = str(self.root / key.removesuffix("_dir"))
        if self.tenant:
            if "registry" in local:
                args["registry"] = str(self.root / "registry.sqlite")
            if "datasets_dir" in local:
                args["datasets_dir"] = str(self.root / "datasets")
        return {"name": name, "arguments": args}

    def execute(self, request, role):
        args = cli.parse_tool(self.commands, request)
        if request["name"] in ("dag_resume", "goal_resume"):
            from . import dag, goals
            module = dag if request["name"] == "dag_resume" else goals
            plan = module.status(args)["plan"]
            if plan.get("context") != self.context:
                raise ValueError("服务端训练策略已变化，请重新预览并提交新任务")
        if request["name"] == "job_resume":
            folder = jobs.job_dir(args.jobs_dir, args.job_id)
            plan = jobs.read_status(folder)["plan"]
            if plan.get("world_size", 1) > self.max_world_size:
                raise ValueError("恢复训练进程数超出限制")
            if role != "operator" and "workflow" in plan:
                raise PermissionError("仅 operator 可恢复工作流")
        result = args.handler(args)
        if self.tenant and request["name"] == "resource_list":
            limits = tenants.limits(args.jobs_dir)
            tasks = list(jobs.list_jobs(args.jobs_dir))
            servers = services.list_services(SimpleNamespace(services_dir=self.root / "services"))
            result["usage"] = dict(tenant=self.tenant, max_running=limits["max_running"],
                                   max_gpus=limits["max_gpus"], reserved_gpus=tenants.in_use(args.jobs_dir),
                                   jobs=Counter(t["status"] for t in tasks),
                                   services=Counter(s["status"] for s in servers),
                                   training_steps=sum(t.get("progress", {}).get("global_step", 0) for t in tasks))
        return result

    def audit(self, event, status):
        with (self.root / "audit.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(event, time=time.time(), status=status)) + "\n")


def tenant_gateways(policy, main):
    if "tenants" not in policy and not any("tenant" in user for user in policy["users"].values()):
        return {}
    configs = policy.get("tenants")
    if not isinstance(configs, dict) or not configs:
        raise ValueError("请配置 tenants")
    for user in policy["users"].values():
        if not isinstance(user.get("tenant"), str) or user["tenant"] not in configs:
            raise ValueError("每位用户都需要绑定已配置的租户")
    gateways = {}
    for name, config in configs.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", name) or not isinstance(config, dict):
            raise ValueError("无效的租户名或配置")
        if config.keys() - {"max_running", "max_gpus", "allow_model_switch", *ALIASES.values(), *RECIPES.values()}:
            raise ValueError("未知租户配置")
        local = dict(config, max_world_size=main.max_world_size)
        gateway = Gateway(local, main.root / "tenants" / name, name)
        tenants.validate_policy(config)
        gateways[name] = gateway
    for name, gateway in gateways.items():
        tenants.configure(gateway.root / "jobs", name, main.root / "jobs", configs[name])
    return {user: gateways[entry["tenant"]] for user, entry in policy["users"].items()}


def create_app(policy, root):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.concurrency import run_in_threadpool
    from starlette.requests import Request

    main = Gateway(policy, root)
    by_user = tenant_gateways(policy, main)
    app = FastAPI(openapi_url=None)

    web = Path(__file__).parent / "web"
    app.mount("/assets", StaticFiles(directory=web), name="assets")

    @app.get("/")
    def console():
        return FileResponse(web / "index.html", headers={
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            "Cache-Control": "no-store",
        })

    @app.get("/v1/dashboard")
    @app.get("/v1/tools")
    @app.post("/v1/call")
    async def handle(request: Request):
        event = dict(id=uuid.uuid4().hex, path=request.url.path, user=None)

        def respond(status, payload):
            main.audit(event, status)
            return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})

        def error(status, message):
            kind = {400: "ValueError", 401: "AuthenticationError", 403: "PermissionError",
                    413: "RequestTooLarge"}.get(status, "RuntimeError")
            return respond(status, dict(success=False, error=dict(type=kind, message=message)))

        identity = main.authenticate(request.headers.get("authorization", ""))
        if not identity:
            return error(401, "无效令牌")
        event["user"], role = identity
        gateway = by_user[event["user"]] if by_user else main
        if gateway.tenant:
            event["tenant"] = gateway.tenant
        allowed = ROLES[role]
        if request.url.path == "/v1/dashboard":
            try:
                data = await run_in_threadpool(dashboard.snapshot, gateway, event["user"], role, allowed)
            except Exception:
                return error(500, "无法读取看板数据，请检查服务端记录")
            return respond(200, dict(success=True, data=data))
        if request.method == "GET":
            tools = [v for k, v in gateway.catalog.items() if k in allowed]
            return respond(200, dict(success=True, data=tools))
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 65536:
                return error(413, "请求超过 64 KiB")
            body.extend(chunk)
        try:
            call = json.loads(body)
            if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
                raise ValueError("需要 name 和 arguments")
            name = call["name"]
            if not isinstance(name, str) or name not in gateway.catalog:
                return error(403, "未开放的工具")
            event["tool"] = name
            if name not in allowed:
                return error(403, "角色无权调用此工具")
            prepared = gateway.prepare(name, call["arguments"])
            args = prepared["arguments"]
            if name == "model_activate" and isinstance(args.get("name"), str):
                event["version"] = args["name"]
            for key in ("job_id", "goal_id", "dag_id", "experiment_id", "task_id"):
                value = args.get(key)
                if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", value):
                    event[key] = value
            if name in SUBMIT:
                event["preview"] = args.get("dry_run") is True
        except (ValueError, RecursionError):
            return error(400, "无效请求，请检查参数、别名与计划摘要")
        main.audit(event, "accepted")
        try:
            data = await run_in_threadpool(gateway.execute, prepared, role)
        except PermissionError:
            return error(403, "无权执行此操作")
        except (ValueError, FileNotFoundError, OverflowError) as exc:
            return error(400, str(exc))
        except Exception:
            return error(500, "工具执行失败")
        return respond(200, dict(success=True, data=data))

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--root", default="outputs/api")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--new-token", action="store_true")
    args = parser.parse_args()
    if args.new_token:
        token = secrets.token_urlsafe(32)
        print(json.dumps(dict(token=token, sha256=hashlib.sha256(token.encode()).hexdigest())))
        return
    if not args.policy:
        parser.error("请使用 --policy 指定访问策略")
    import uvicorn
    app = create_app(json.loads(args.policy.read_text()), args.root)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
