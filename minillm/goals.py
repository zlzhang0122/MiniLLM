"""Adaptive, resumable search over a prevalidated set of workflow plans."""
import fcntl
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from . import budget, dag, experiments, jobs, monitor
from .evaluation.runner import evaluate
from .evaluation.suite import parse_suite


def directory(args):
    return jobs.job_dir(Path(args.jobs_dir) / ".goals", args.goal_id)


def status(args):
    return jobs.read_status(directory(args))


def report(args):
    state = status(args)
    plan = state.pop("plan")
    state.update(goal_id=plan["goal_id"], target_score=plan["target_score"], metric=plan["metric"],
                 recommendation="@" + state["best"] if state["best"] and state["status"] in (
                     "succeeded", "exhausted") else None)
    return state


def pause(args):
    folder = directory(args)
    if status(args)["status"] == "running":
        (folder / "pause").touch()
    return status(args)


def build_plan(args):
    if not 0 <= args.target_score <= 1:
        raise ValueError("target_score 需要在 [0,1] 内")
    for limit in (args.max_gpu_hours, args.max_train_seconds, args.max_cost, args.gpu_hour_price):
        if limit is not None and (not math.isfinite(limit * 3600) or limit <= 0):
            raise ValueError("预算必须是有限正数")
    if args.max_cost is not None and (args.gpu_hour_price is None
                                      or not math.isfinite(args.max_cost / args.gpu_hour_price * 3600)):
        raise ValueError("费用预算需要有效的 gpu_hour_price")
    recipe = dag.read_yaml(args.recipe)
    if recipe.get("mode") == "promote":
        raise ValueError("目标训练只推荐模型，不能自动发布")
    holdout = recipe.pop("holdout", None)
    options = SimpleNamespace(**vars(args), experiment_id=args.goal_id + ".goal")
    plan = experiments.preview(options, recipe)
    plan.update(goal_id=args.goal_id, target_score=args.target_score, strategy=args.strategy,
                max_experiments=args.max_experiments, patience=args.patience,
                max_train_seconds=args.max_train_seconds, max_gpu_hours=args.max_gpu_hours,
                max_cost=args.max_cost, gpu_hour_price=args.gpu_hour_price)
    if holdout is not None:
        source = Path(holdout).read_bytes()
        prompts = {c["prompt"].strip() for c in parse_suite(source)["cases"]}
        if any(c["prompt"].strip() in prompts for c in parse_suite(Path(recipe["suite"]).read_bytes())["cases"]):
            raise ValueError("保留集与调参题集的问题重复")
        plan.update(holdout=str(Path(holdout).resolve()), holdout_hash=hashlib.sha256(source).hexdigest())
    if args.reuse_goal:
        old = status(SimpleNamespace(jobs_dir=args.jobs_dir, goal_id=args.reuse_goal))
        if (not old["best"] or old["status"] not in ("succeeded", "exhausted")
                or old["plan"]["inputs"] != plan["inputs"] or old["plan"]["metric"] != plan["metric"]):
            raise ValueError("历史目标未完成、没有推荐或输入与指标不一致")
        warm = next(r["parameters"] for r in old["results"] if r["job_id"] == old["best"])
        if not any(row["parameters"] == warm for row in plan["trials"]):
            raise ValueError("历史最佳参数不在网格内")
        plan["trials"].sort(key=lambda r: r["parameters"] != warm)
        plan["reuse_goal"] = args.reuse_goal
    return plan


def choose(plan, results):
    done = {r["job_id"] for r in results}
    candidates = [r for r in plan["trials"] if r["job_id"] not in done]
    if not results or plan["strategy"] == "grid":
        return candidates[0]
    # Prefer one-coordinate changes around the strongest eligible result.
    # For ties, prefer parameter values with better observed mean scores.
    anchor = max(results, key=lambda r: (r["status"] == "succeeded", r["utility"]))
    grid = plan["recipe"]["grid"]

    def priority(row):
        distance = 0
        estimates = []
        for key, value in row["parameters"].items():
            values = sorted(grid[key])
            distance += abs(values.index(value) - values.index(anchor["parameters"][key]))
            observed = [r["utility"] for r in results if r["parameters"][key] == value]
            estimates.append(sum(observed) / len(observed) if observed else anchor["utility"])
        return distance, -sum(estimates)

    return min(candidates, key=priority)


def analyze(folder):
    path = folder / "metrics.jsonl"
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        rows = [json.loads(line) for _, line in monitor.tail(stream, 1000)]
    if not rows:
        return {}
    validation = [r["validation_loss"] for r in rows if r.get("validation_loss") is not None]
    result = dict(first_loss=rows[0]["loss"], last_loss=rows[-1]["loss"], steps=len(rows))
    if len(validation) >= 2:
        result["possible_overfit"] = validation[-1] > min(validation[:-1]) and rows[-1]["loss"] < rows[0]["loss"]
    return result


def record(state, row, child):
    plan = state["plan"]
    info = child.get("workflow", {})
    state["train_seconds"] += child.get("train_seconds", 0)
    state["gpu_hours"] += child.get("gpu_hours", 0)
    if plan["gpu_hour_price"] is not None:
        state["estimated_cost"] = state["gpu_hours"] * plan["gpu_hour_price"]
    if child.get("budget_exhausted"):
        state.update(status="exhausted", stop_reason="training_budget", stopped_job=row["job_id"])
        return
    if child["status"] != "succeeded" or info.get("status") not in ("succeeded", "rejected"):
        reason = info.get("error") or child.get("error") or child["status"]
        raise ValueError(f"实验 {row['job_id']} 未完成：{reason}")
    sign = -1 if plan["metric"] == "risk_rate" else 1
    score = info["scores"][plan["metric"]]
    result = dict(job_id=row["job_id"], parameters=row["parameters"], scores=info["scores"],
                  status=info["status"], report=info["report"], utility=sign * score,
                  train_seconds=child["train_seconds"], gpu_hours=child["gpu_hours"],
                  analysis=analyze(jobs.job_dir(plan["jobs_dir"], row["job_id"])))
    state["results"].append(result)
    state["stale"] += 1
    if info["status"] == "succeeded" and (not state["best"] or result["utility"] > state["best_utility"]):
        state.update(best=row["job_id"], best_utility=result["utility"], stale=0)
        if sign * score >= sign * plan["target_score"]:
            state.update(status="succeeded", stop_reason="target_score")


def final_check(folder, state):
    plan = state["plan"]
    if not state["best"] or "holdout" not in plan:
        return
    source = Path(plan["holdout"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != plan["holdout_hash"]:
        raise ValueError("保留集已变化")
    args = SimpleNamespace(model="@" + state["best"], baseline=plan["inputs"]["baseline"],
                           suite=plan["holdout"], registry=plan["registry"], promote=False,
                           max_tokens=plan["recipe"].get("max_tokens", 64), output=folder / "holdout.json")
    result = evaluate(args, source=source)
    state["holdout"] = dict(scores=result["candidate"]["scores"], report=result["output"], gate=result.get("gate"))
    if "gate" in result and not result["gate"]["passed"]:
        state.update(status="rejected", stop_reason="holdout_gate", best=None)


def run(folder, state):
    plan = state["plan"]
    try:
        if jobs.plan_digest(plan) != state["plan_hash"]:
            raise ValueError("训练目标计划摘要不匹配")
        while state["status"] == "running":
            remaining = budget.remaining(plan, state)
            count = len(state["results"])
            reason = None
            if any(v <= 0 for v in remaining.values()):
                reason = "training_budget"
            elif count >= plan["max_experiments"]:
                reason = "max_experiments"
            elif count == len(plan["trials"]):
                reason = "grid_exhausted"
            elif plan["patience"] and state["stale"] >= plan["patience"]:
                reason = "patience"
            if reason:
                state.update(status="exhausted", stop_reason=reason)
                break
            if (folder / "pause").exists() and not state.get("current"):
                return jobs.write_status(folder, dict(state, status="paused"))
            row = choose(plan, state["results"])
            state["current"] = row["job_id"]
            jobs.write_status(folder, state)
            try:
                child = experiments.trial(plan, row, False, remaining)
            except Exception:
                # Training may have persisted a failed attempt before raising.
                path = jobs.job_dir(plan["jobs_dir"], row["job_id"]) / "status.json"
                if not path.exists():
                    raise
                child = json.loads(path.read_text())
                if child["plan_hash"] != row["plan_hash"] or child["status"] != "failed":
                    raise
            if child.get("budget") != remaining:
                raise ValueError("子任务预算不匹配")
            record(state, row, child)
            state.pop("current")
        final_check(folder, state)
    except Exception as exc:
        state.update(status="failed", error=str(exc) or type(exc).__name__)
    return jobs.write_status(folder, state)


def submit(args):
    folder = directory(args)
    plan = build_plan(args)
    digest = jobs.plan_digest(plan)
    if args.plan_hash is not None and args.plan_hash != digest:
        raise ValueError("训练目标计划摘要不匹配")
    state = dict(plan=plan, plan_hash=digest, status="preview", results=[], best=None, stale=0,
                 train_seconds=0, gpu_hours=0)
    if args.dry_run:
        return state
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        previous = status(args)
        if previous["plan_hash"] != digest:
            raise ValueError("目标名已被其他计划使用")
        return previous
    with (folder / "worker.lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return dag.launch(folder, state, args.wait, lock, runner=run)


def resume(args):
    folder = directory(args)
    with (folder / "worker.lock").open("r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("目标仍在运行") from exc
        state = json.loads((folder / "status.json").read_text())
        if state["status"] not in ("paused", "running"):
            raise ValueError("只能恢复暂停或中断的目标")
        (folder / "pause").unlink(missing_ok=True)
        return dag.launch(folder, state, args.wait, lock, runner=run)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, json.loads((root / "status.json").read_text()))
