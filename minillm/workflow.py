"""One queued training job followed by registration and a pinned evaluation."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import jobs, registry
from .evaluation.runner import evaluate
from .evaluation.suite import parse_suite


def submit(args):
    try:
        recipe = yaml.safe_load(Path(args.recipe).read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError("无法解析工作流 YAML") from exc
    return run_recipe(args, recipe)


def context(args):
    """Persist server constraints for child workflows, including retries."""
    return {k: getattr(args, k) for k in ("datasets_dir", "max_world_size") if hasattr(args, k)}


def run_recipe(args, recipe):
    from . import cli

    folder = jobs.job_dir(args.jobs_dir, args.job_id)
    registry.validate_name(args.job_id)
    if not isinstance(recipe, dict) or recipe.keys() - {"training", "suite", "mode", "max_tokens"}:
        raise ValueError("工作流仅接受 training、suite、mode 和 max_tokens")
    call = recipe.get("training")
    if (not isinstance(call, dict) or call.get("name") not in ("train_submit", "distill_submit", "qwen3_submit")
            or not isinstance(call.get("arguments"), dict)):
        raise ValueError("training 需要训练工具名和 arguments")
    call = dict(call, arguments=call["arguments"].copy())
    values = call["arguments"]
    if values.keys() & {"job_id", "jobs_dir", "wait", "registry", "dry_run", "plan_hash"}:
        raise ValueError("任务、注册表和提交选项应由 workflow submit 指定")
    values.update(job_id=args.job_id, jobs_dir=args.jobs_dir, registry=args.registry,
                  dry_run=args.dry_run, wait=args.wait)
    if hasattr(args, "datasets_dir"):
        values["datasets_dir"] = args.datasets_dir
    if args.plan_hash is not None:
        values["plan_hash"] = args.plan_hash
    training = cli.parse_tool(cli.tool_index(cli.build()[1]), call)

    if hasattr(args, "max_world_size") and training.world_size > args.max_world_size:
        raise ValueError("工作流训练进程数超出限制")

    mode = recipe.get("mode", "evaluate")
    limit = recipe.get("max_tokens", 64)
    if mode not in ("evaluate", "compare", "promote") or type(limit) is not int or limit < 1:
        raise ValueError("mode 需要 evaluate、compare 或 promote，max_tokens 需要正整数")
    if not isinstance(recipe.get("suite"), str):
        raise ValueError("请指定评测题集 suite")
    suite = Path(recipe["suite"]).resolve()
    source = suite.read_bytes()
    parse_suite(source)
    spec = dict(mode=mode, suite=str(suite), suite_sha256=hashlib.sha256(source).hexdigest(),
                max_tokens=limit, registry=str(Path(args.registry).resolve()), version=args.job_id)
    if not folder.exists() and Path(args.registry).is_file():
        registry.check_registration(args.job_id, folder / "model", args.registry)
    if mode != "evaluate":
        # A retry after promotion must still identify the original plan.
        if (folder / "status.json").is_file():
            original = jobs.read_status(folder)["plan"].get("workflow", {})
            spec["baseline"] = original.get("baseline")
        else:
            if not Path(args.registry).is_file():
                raise ValueError("对比和发布需要已激活基线")
            with registry.database(args.registry) as db:
                name = registry.active(db)
                registry.checked_path(db, name)
                spec["baseline"] = "@" + name
    if getattr(args, "validation_only", False):
        training.validation_only = True
    if hasattr(args, "budget"):
        training.budget = args.budget
    return jobs.submit(training, workflow=spec)


def finish(folder, state):
    from .cli import register_model

    spec = state["plan"]["workflow"]
    result = state["workflow"]
    db, name = spec["registry"], spec["version"]
    try:
        suite = folder / "inputs/workflow-suite.yaml"
        source = suite.read_bytes()
        if hashlib.sha256(source).hexdigest() != spec["suite_sha256"]:
            raise ValueError("评测题集快照与计划不一致")
        register_model(SimpleNamespace(registry=db, jobs_dir=str(folder.parent), job_id=name, name=name, model=None))
        result.update(status="evaluating", version=name)
        jobs.write_status(folder, state)
        args = SimpleNamespace(model="@" + name, baseline=spec.get("baseline"), registry=db,
                               suite=suite, max_tokens=spec["max_tokens"], promote=False,
                               output=folder / "evaluation.json")
        report = evaluate(args, source=source)
        result.update(report=report["output"], scores=report["candidate"]["scores"], activated=None)
        if "gate" in report:
            result["gate"] = report["gate"]
        if "gate" in report and not report["gate"]["passed"]:
            result["status"] = "rejected"
        else:
            if spec["mode"] == "promote":
                result["status"] = "activating"
                jobs.write_status(folder, state)
                result["activated"] = registry.switch(name, db, expected_active_path=report["baseline"]["path"],
                                                      expected_candidate_path=report["candidate"]["path"])
            result["status"] = "succeeded"
    except Exception as exc:
        result.update(failed_stage=result["status"], status="failed", error=str(exc) or type(exc).__name__)
    jobs.write_status(folder, state)
