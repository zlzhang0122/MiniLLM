"""Persistent coordinator for independent queued workflow workers."""
import fcntl
import json
import subprocess
import sys
import threading
import time
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import dispatch, jobs, registry, workflow


TERMINAL = {"succeeded", "rejected", "failed", "skipped", "cancelled"}


def directory(args):
    return jobs.job_dir(Path(args.jobs_dir) / ".dags", args.dag_id)


def status(args):
    folder = directory(args)
    state = jobs.read_status(folder)
    if state["status"] == "paused" and dispatch.alive(folder):
        return dict(state, status="running")
    return state


def read_yaml(path):
    try:
        data = yaml.safe_load(Path(path).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError(f"无法解析 YAML 文件 {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"需要 YAML 对象 {path}")
    return data


def invoke(plan, node, attempt, preview=False):
    args = SimpleNamespace(**plan.get("context", {}), jobs_dir=plan["jobs_dir"], registry=plan["registry"],
                           job_id=attempt["job_id"], dry_run=preview, wait=False,
                           plan_hash=attempt.get("plan_hash"))
    return workflow.run_recipe(args, node["recipe"])


def template_hash(spec):
    # The upstream checkpoint is unknown at preview time. Pin all other inputs.
    hashes = {k: v for k, v in spec["hashes"].items() if not k.startswith("student/")}
    return jobs.plan_digest(dict(spec, hashes=hashes))


def bind_model(plan, node, attempt, source):
    model = "@" + source
    path = registry.resolve(model, plan["registry"])
    if Path(path) != jobs.job_dir(plan["jobs_dir"], source) / "model":
        raise ValueError("上游注册版本与任务产物不一致")
    recipe = node["recipe"]
    training = recipe["training"]
    call = dict(training, arguments=dict(training["arguments"], model=model))
    bound = dict(node, recipe=dict(recipe, training=call))
    preview = invoke(plan, bound, attempt, preview=True)
    if template_hash(preview["plan"]) != attempt["template_hash"]:
        raise ValueError("下游训练输入、架构或评测计划已变化")
    return bound, dict(attempt, plan_hash=preview["plan_hash"])


def build_plan(args):
    config = read_yaml(args.recipe)
    nodes = config.get("nodes")
    parallel = config.get("max_parallel", 2)
    if config.keys() - {"nodes", "max_parallel"} or not isinstance(nodes, dict) or not nodes:
        raise ValueError("DAG 需要非空的 nodes 映射和可选的 max_parallel")
    if type(parallel) is not int or parallel < 1:
        raise ValueError("max_parallel 需要正整数")
    plan = dict(dag_id=args.dag_id, jobs_dir=str(Path(args.jobs_dir).resolve()),
                registry=str(Path(args.registry).resolve()), max_parallel=parallel, nodes={})
    if workflow.context(args):
        plan["context"] = workflow.context(args)
    allowed = {"recipe", "needs", "when", "retries", "model_from", "priority", "retry_delay_seconds"}
    for name, spec in nodes.items():
        if (not isinstance(name, str) or not isinstance(spec, dict)
                or spec.keys() - allowed or not isinstance(spec.get("recipe"), str)):
            raise ValueError("每个节点需要名称和工作流 recipe 路径")
        jobs.job_dir(args.jobs_dir, name)
        needs = spec.get("needs", [])
        when = spec.get("when", "success")
        retries = spec.get("retries", 0)
        if (not isinstance(needs, list) or any(not isinstance(n, str) or n not in nodes for n in needs)
                or len(set(needs)) != len(needs)):
            raise ValueError(f"节点 {name} 的依赖不存在或重复")
        if when not in ("success", "failure", "rejected", "always") or (not needs and when in ("failure", "rejected")):
            raise ValueError(f"节点 {name} 的分支条件无效")
        if type(retries) is not int or not 0 <= retries <= 3:
            raise ValueError("自动重试次数须为 0 到 3")
        priority = spec.get("priority", 0)
        delay = spec.get("retry_delay_seconds", 0)
        if type(priority) is not int or not 0 <= priority <= 100:
            raise ValueError("节点 priority 须为 0 到 100 的整数")
        if type(delay) is not int or not 0 <= delay <= 3600 or (delay and not retries):
            raise ValueError("retry_delay_seconds 须为 0 到 3600 的整数，设置延迟需要启用重试")
        source = spec.get("model_from")
        if source is not None and (source not in needs or when != "success"):
            raise ValueError("model_from 必须指定 success 分支中的直接依赖")
        plan["nodes"][name] = dict(needs=needs, when=when, retries=retries, model_from=source, attempts=[])
        # Keep the digest of existing recipes stable.
        if priority:
            plan["nodes"][name]["priority"] = priority
        if delay:
            plan["nodes"][name]["retry_delay_seconds"] = delay
    try:
        plan["order"] = list(TopologicalSorter({k: n["needs"] for k, n in plan["nodes"].items()}).static_order())
    except CycleError as exc:
        raise ValueError("DAG 存在循环依赖") from exc
    for name in plan["order"]:
        node = plan["nodes"][name]
        node["recipe"] = read_yaml(nodes[name]["recipe"])
        for i in range(node["retries"] + 1):
            attempt = dict(job_id=f"{args.dag_id}.{name}.{i + 1}")
            preview = invoke(plan, node, attempt, preview=True)
            if node["model_from"]:
                parent = plan["nodes"][node["model_from"]]
                if (node["recipe"]["training"]["name"] != "train_submit"
                        or parent["recipe"]["training"]["name"] == "qwen3_submit"):
                    raise ValueError("model_from 仅支持使用 MiniLLM 产物继续训练")
                attempt["template_hash"] = template_hash(preview["plan"])
            else:
                attempt["plan_hash"] = preview["plan_hash"]
            node["attempts"].append(attempt)
    return plan


def matches(when, statuses):
    if when == "always":
        return True
    if when == "failure":
        return bool(statuses & {"failed", "cancelled"})
    if when == "rejected":
        return "rejected" in statuses
    return statuses <= {"succeeded"}


def advance(plan, node, row):
    # Persisted attempt IDs let a replacement coordinator reattach to surviving workers.
    attempt = node["attempts"][len(row["history"])]
    folder = jobs.job_dir(plan["jobs_dir"], attempt["job_id"])
    try:
        if node["model_from"]:
            if "bound_hash" not in row or not (folder / "status.json").exists():
                node, attempt = bind_model(plan, node, attempt, row["source"])
                row["bound_hash"] = attempt["plan_hash"]
            else:
                attempt = dict(attempt, plan_hash=row["bound_hash"])
        if (folder / "status.json").exists():
            child = jobs.read_status(folder)
            if child["plan_hash"] != attempt["plan_hash"]:
                raise ValueError("节点任务已被其他计划占用")
        else:
            child = invoke(plan, node, attempt)
        info = child.get("workflow", {})
        phase = info.get("status") if child["status"] == "succeeded" else child["status"]
        if phase == "paused" and dispatch.alive(folder):
            row.update(status="running", phase="pausing")
            return
        interrupted = child["status"] == "interrupted" and child.get("checkpoint")
        if (phase == "paused" or interrupted) and row["status"] == "resuming":
            jobs.resume(SimpleNamespace(jobs_dir=plan["jobs_dir"], job_id=attempt["job_id"], wait=False))
            phase = "queued"
        if phase in ("queued", "running", "registering", "evaluating", "activating", "paused"):
            row.update(status="paused" if phase == "paused" else "running", phase=phase)
            return
        result = dict(job_id=attempt["job_id"], status=phase, **{
            key: info[key] for key in ("scores", "report", "activated", "gate") if key in info})
        if phase not in ("succeeded", "rejected", "cancelled"):
            result.update(status="failed", error=info.get("error") or child.get("error") or str(phase))
    except Exception as exc:
        result = dict(job_id=attempt["job_id"], status="failed", error=str(exc) or type(exc).__name__)
    if "bound_hash" in row:
        result["plan_hash"] = row.pop("bound_hash")
    row["history"].append(result)
    row.pop("phase", None)
    row["status"] = result["status"]
    if result["status"] == "failed" and len(row["history"]) <= node["retries"]:
        row["status"] = "pending"
        delay = node.get("retry_delay_seconds", 0)
        if delay:
            row["retry_at"] = time.time() + delay * 2 ** (len(row["history"]) - 1)


def run(folder, state):
    plan, rows = state["plan"], state["nodes"]
    if jobs.plan_digest(plan) != state["plan_hash"]:
        raise ValueError("DAG 计划摘要不匹配")
    schedule = sorted(plan["order"], key=lambda name: -plan["nodes"][name].get("priority", 0))
    while True:
        active = 0
        before = json.dumps(rows)
        for name in plan["order"]:
            node, row = plan["nodes"][name], rows[name]
            if row["status"] in ("running", "resuming"):
                advance(plan, node, row)
                active += row["status"] == "running"
        paused = any(r["status"] == "paused" for r in rows.values())
        for name in schedule:
            if paused:
                break
            node, row = plan["nodes"][name], rows[name]
            if row["status"] != "pending" or ("retry_at" in row and time.time() < row["retry_at"]):
                continue
            deps = {rows[n]["status"] for n in node["needs"]}
            if not deps <= TERMINAL:
                continue
            if not matches(node["when"], deps):
                row["status"] = "skipped"
            elif active < plan["max_parallel"]:
                row.pop("retry_at", None)
                row.update(status="running", job_id=node["attempts"][len(row["history"])]["job_id"])
                if node["model_from"]:
                    row["source"] = rows[node["model_from"]]["job_id"]
                jobs.write_status(folder, state)
                advance(plan, node, row)
                active += row["status"] == "running"
                paused = row["status"] == "paused"
        statuses = {row["status"] for row in rows.values()}
        if statuses <= TERMINAL:
            state["status"] = next((s for s in ("failed", "cancelled", "rejected") if s in statuses), "succeeded")
            return jobs.write_status(folder, state)
        if not active and "paused" in statuses:
            state["status"] = "paused"
            return jobs.write_status(folder, state)
        if before != json.dumps(rows):
            jobs.write_status(folder, state)
        time.sleep(0.2)


def launch(folder, state, wait, lock, runner=run):
    state["status"] = "running"
    jobs.write_status(folder, state)
    if wait:
        return runner(folder, state)
    with (folder / "worker.log").open("ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", runner.__module__, str(folder)],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True, pass_fds=(lock.fileno(),))
        threading.Thread(target=proc.wait, daemon=True).start()
    return state


def submit(args):
    folder = directory(args)
    plan = build_plan(args)
    digest = jobs.plan_digest(plan)
    if args.plan_hash is not None and args.plan_hash != digest:
        raise ValueError("DAG 计划摘要不匹配")
    rows = {name: dict(status="pending", history=[]) for name in plan["nodes"]}
    state = dict(plan=plan, plan_hash=digest, nodes=rows, status="preview")
    if args.dry_run:
        return state
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        previous = jobs.read_status(folder)
        if previous["plan_hash"] != digest:
            raise ValueError("DAG 名称已被其他计划使用")
        return previous
    with (folder / "worker.lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return launch(folder, state, args.wait, lock)


def resume(args):
    folder = directory(args)
    with (folder / "worker.lock").open("r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("DAG 仍在运行") from exc
        state = json.loads((folder / "status.json").read_text())
        if state["status"] not in ("paused", "running"):
            raise ValueError("只能恢复暂停或中断的 DAG")
        if jobs.plan_digest(state["plan"]) != state["plan_hash"]:
            raise ValueError("DAG 计划摘要不匹配")
        for row in state["nodes"].values():
            if row["status"] in ("paused", "running"):
                row["status"] = "resuming"
        return launch(folder, state, args.wait, lock)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, json.loads((root / "status.json").read_text()))
