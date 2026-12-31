"""Bounded grid search over queued workflows with one optional promotion."""
import fcntl
import itertools
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import jobs, registry, workflow


def directory(args):
    return jobs.job_dir(Path(args.jobs_dir) / ".experiments", args.experiment_id)


def status(args):
    return jobs.read_status(directory(args))


def trial(plan, row, preview, budget=None):
    recipe = plan["recipe"]
    training = recipe["training"]
    values = dict(training["arguments"], **row["parameters"])
    spec = dict(training=dict(training, arguments=values), suite=recipe["suite"],
                max_tokens=recipe.get("max_tokens", 64),
                mode="evaluate" if recipe.get("mode", "evaluate") == "evaluate" else "compare")
    args = SimpleNamespace(**plan.get("context", {}), job_id=row["job_id"], jobs_dir=plan["jobs_dir"], registry=plan["registry"],
                           wait=True, dry_run=preview, plan_hash=row.get("plan_hash"))
    if training["name"] == "qwen3_submit":
        args.validation_only = True
    if budget is not None:
        args.budget = budget
    return workflow.run_recipe(args, spec)


def preview(args, recipe):
    if not isinstance(recipe, dict) or recipe.keys() - {"training", "suite", "max_tokens", "mode", "grid", "metric"}:
        raise ValueError("实验需要工作流配方、grid 和可选的 metric")
    training = recipe.get("training")
    if (not isinstance(training, dict) or training.get("name") not in ("train_submit", "distill_submit", "qwen3_submit")
            or not isinstance(training.get("arguments"), dict) or "pause_after" in training["arguments"]):
        raise ValueError("实验需要 train_submit、distill_submit 或 qwen3_submit 和 arguments，不能预设暂停")
    if recipe.get("mode", "evaluate") not in ("evaluate", "compare", "promote") or not recipe.get("suite"):
        raise ValueError("请指定 suite，模式须为 evaluate、compare 或 promote")
    metric = recipe.get("metric", "domain_pass")
    if metric not in ("domain_pass", "domain_exact", "keypoint_recall", "general_exact", "risk_rate"):
        raise ValueError("不支持的评测指标")
    grid = recipe.get("grid")
    keys = {"lr", "epochs", "batch_size"}
    keys.update({"rank"} if training["name"] == "qwen3_submit" else {"seed", "lora"})
    if not isinstance(grid, dict) or not grid or grid.keys() - keys:
        raise ValueError(f"grid 仅支持 {sorted(keys)}")
    for values in grid.values():
        if (not isinstance(values, list) or not values or any(type(v) not in (int, float, bool) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("grid 每项需要非空且不重复的数值或布尔值列表")
    if math.prod(map(len, grid.values())) > 32:
        raise ValueError("单次实验最多 32 组参数")
    plan = dict(experiment_id=args.experiment_id, recipe=recipe, metric=metric,
                jobs_dir=str(Path(args.jobs_dir).resolve()), registry=str(Path(args.registry).resolve()), trials=[])
    if workflow.context(args):
        plan["context"] = workflow.context(args)
    keys = sorted(grid)
    for i, values in enumerate(itertools.product(*(grid[k] for k in keys)), 1):
        row = dict(job_id=f"{args.experiment_id}-{i:03}", parameters=dict(zip(keys, values)))
        result = trial(plan, row, True)
        spec = result["plan"]
        folder = Path(spec["directory"])
        if folder.exists() and jobs.read_status(folder)["plan_hash"] != result["plan_hash"]:
            raise ValueError(f"任务名已被其他计划使用：{row['job_id']}")
        inputs = dict(hashes=spec["hashes"], suite=spec["workflow"]["suite_sha256"],
                      baseline=spec["workflow"].get("baseline"))
        if "model_hashes" in spec:
            inputs["model_hashes"] = spec["model_hashes"]
        if plan.setdefault("inputs", inputs) != inputs:
            raise ValueError("各组训练输入、题集或基线不一致")
        row["plan_hash"] = result["plan_hash"]
        plan["trials"].append(row)
    return plan


def run(folder, state):
    plan = state["plan"]
    try:
        if jobs.plan_digest(plan) != state["plan_hash"]:
            raise ValueError("实验计划摘要不匹配")
        for row in plan["trials"]:
            state["current"] = row["job_id"]
            jobs.write_status(folder, state)
            result = trial(plan, row, False)
            info = result.get("workflow", {})
            if result["status"] != "succeeded" or info.get("status") not in ("succeeded", "rejected"):
                reason = info.get("error") or result.get("error") or info.get("status", result["status"])
                raise ValueError(f"任务未完成：{row['job_id']} ({reason})")
            state["results"].append(dict(job_id=row["job_id"], parameters=row["parameters"],
                                         status=info["status"], scores=info["scores"], report=info["report"]))
        state.pop("current")
        metric = plan["metric"]
        eligible = [r for r in state["results"] if r["status"] == "succeeded"]
        eligible.sort(key=lambda r: r["scores"][metric], reverse=metric != "risk_rate")
        state["ranking"] = [r["job_id"] for r in eligible]
        state["best"] = state["ranking"][0] if eligible else None
        if eligible and plan["recipe"].get("mode") == "promote":
            jobs.write_status(folder, state)
            winner = state["best"]
            db = plan["registry"]
            state["activated"] = registry.switch(
                winner, db, expected_active_path=registry.resolve(plan["inputs"]["baseline"], db),
                expected_candidate_path=str(jobs.job_dir(plan["jobs_dir"], winner) / "model"))
        state["status"] = "succeeded" if eligible else "rejected"
    except Exception as exc:
        state.update(status="failed", error=str(exc) or type(exc).__name__)
    return jobs.write_status(folder, state)


def submit(args):
    folder = directory(args)
    try:
        recipe = yaml.safe_load(Path(args.recipe).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError("无法解析实验 YAML") from exc
    plan = preview(args, recipe)
    digest = jobs.plan_digest(plan)
    if args.plan_hash is not None and args.plan_hash != digest:
        raise ValueError("实验计划摘要不匹配，请重新预览")
    state = dict(plan=plan, plan_hash=digest, status="preview", results=[], activated=None)
    if args.dry_run:
        return state
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        previous = jobs.read_status(folder)
        if previous["plan_hash"] != digest:
            raise ValueError("实验名已被其他计划使用")
        return previous
    with (folder / "worker.lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state["status"] = "running"
        jobs.write_status(folder, state)
        if args.wait:
            return run(folder, state)
        try:
            with (folder / "worker.log").open("ab") as log:
                proc = subprocess.Popen([sys.executable, "-m", "minillm.experiments", str(folder)],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        start_new_session=True, pass_fds=(lock.fileno(),))
                threading.Thread(target=proc.wait, daemon=True).start()
        except OSError as exc:
            jobs.write_status(folder, dict(state, status="failed", error=str(exc)))
            raise
        return state


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, json.loads((root / "status.json").read_text()))
