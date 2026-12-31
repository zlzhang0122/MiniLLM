"""Agent-facing command discovery, training and inference."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from . import LLM, dispatch, jobs, monitor, qwen_jobs, registry, resources, services
from .data import catalog
from .models.registry import MODELS
from .evaluation.runner import evaluate


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(message)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def plugins(args):
    return [{"name": name, "operations": ["pretrain", "sft", "distill", "inference"]}
            for name in sorted(MODELS)] + [
                {"name": "qwen3", "operations": ["cpt", "sft", "dpo", "evaluation", "inference"], "extra": "qwen3"}]


def models(args):
    local = [{"job_id": state["plan"]["job_id"], "model": state["model"], "loss": state["loss"]}
             for state in jobs.list_jobs(args.jobs_dir) if state["status"] == "succeeded"]
    registered = registry.versions(args.registry) if Path(args.registry).is_file() else {}
    return {"jobs": local, "registered": registered}


def register_model(args):
    job = None
    folder = args.model
    if args.job_id is not None:
        directory = jobs.job_dir(args.jobs_dir, args.job_id)
        state = jobs.read_status(directory)
        if state["status"] != "succeeded":
            raise ValueError("仅能注册成功任务的产物")
        folder = directory / "model"
        if str(folder) != state["model"]:
            raise ValueError("任务产物目录与记录不一致")
        job = dict(job_id=args.job_id, stage=state["plan"]["stage"],
                   plan_hash=state["plan_hash"], loss=state["loss"])
        if "snapshot" in state["plan"]:
            job["snapshot"] = state["plan"]["snapshot"]
    registry.register(args.name, folder, args.registry, job=job)
    return registry.versions(args.registry)[args.name]


def lineage(args):
    info = catalog.verify(args.datasets_dir, args.name)
    version = info["version"]
    tasks = [state["plan"]["job_id"] for state in jobs.list_jobs(args.jobs_dir)
             if state["plan"].get("snapshot", {}).get("version") == version]
    models = []
    if Path(args.registry).is_file():
        for name, row in registry.versions(args.registry).items():
            ref = row.get("job", {}).get("snapshot") or row.get("snapshot")
            if ref and ref["version"] == version:
                models.append(name)
    return dict(name=args.name, version=version, parent=info["parent"], jobs=tasks, models=models)


def validate_dataset(args):
    path, _ = catalog.resolve(args.dataset, args.datasets_dir, args.stage)
    return {"samples": jobs.validate(path, args.stage, args.max_length)}


def infer(args):
    batch = isinstance(args.prompt, list)
    if any(not p.strip() for p in (args.prompt if batch else [args.prompt])):
        raise ValueError("提示词不能为空")
    model = registry.resolve(args.model, args.registry)
    if not Path(model).is_dir():
        raise ValueError("请使用本地模型目录或已注册版本")
    answer = LLM(model).generate(args.prompt, max_tokens=args.max_tokens)
    if batch:
        return {"model": model, "results": [
            {"index": int(row.request_id), "text": row.text, "tokens": len(row.token_ids),
             "finish_reason": row.finish_reason} for row in answer]}
    return {"model": model, "text": answer}


def schema(parser):
    options = {}
    required = []
    for action in parser._actions:
        if action.dest in ("help", "json", "schema"):
            continue
        kind = {int: "integer", positive: "integer", float: "number"}.get(action.type, "string")
        prop = {"type": "boolean" if action.nargs == 0 else kind, "description": action.help}
        prop["x-cli-option"] = action.option_strings[0]
        if isinstance(action, argparse._AppendAction):
            prop.update(type="array", items={"type": kind}, minItems=1)
        if action.type is positive:
            prop.get("items", prop)["minimum"] = 1
        if action.dest == "canary_percent":
            prop["maximum"] = 99
        if action.dest == "canary_samples":
            prop["maximum"] = 10000
        if action.dest == "warmup":
            prop["minimum"] = 0
        if action.dest in ("max_running", "offset"):
            prop["minimum"] = 0
        if action.dest == "device":
            prop["pattern"] = resources.DEVICE_PATTERN
        if action.dest == "target_score":
            prop.update(minimum=0, maximum=1)
        if action.dest == "timeout" and action.type is int:
            prop.update(minimum=0, maximum=30)
        if action.dest in ("lr", "max_gpu_hours", "max_train_seconds", "max_cost", "gpu_hour_price"):
            prop["exclusiveMinimum"] = 0
        if action.choices:
            prop["enum"] = list(action.choices)
        if action.required:
            required.append(action.dest)
        elif action.default is not None:
            prop["default"] = action.default
        options[action.dest] = prop
    result = {"type": "object", "properties": options, "required": required, "additionalProperties": False}
    for group in parser._mutually_exclusive_groups:
        if group.required:
            result["oneOf"] = [{"required": [item.dest]} for item in group._group_actions]
    return result


def call_tool(commands):
    return invoke(commands, json.load(sys.stdin))


def invoke(commands, request):
    args = parse_tool(commands, request)
    return args.handler(args)


def parse_tool(commands, request):
    if not isinstance(request, dict) or set(request) != {"name", "arguments"}:
        raise ValueError("请提供 name 和 arguments 两个字段")
    name, values = request["name"], request["arguments"]
    if not isinstance(name, str) or name not in commands:
        raise ValueError("未知工具，请查看 minillm tools")
    if not isinstance(values, dict):
        raise ValueError("arguments 必须是对象")
    parser = commands[name]
    properties = schema(parser)["properties"]
    argv = []
    for key, value in values.items():
        if key not in properties:
            raise ValueError(f"未知参数 {key}")
        prop = properties[key]
        kind = prop["type"]
        if kind == "array":
            item_type = {"string": str, "integer": int}[prop["items"]["type"]]
            if not isinstance(value, list) or not value or not all(type(v) is item_type for v in value):
                raise ValueError(f"{key} 需要符合 Schema 的非空数组")
            argv.extend(f"{prop['x-cli-option']}={v}" for v in value)
            continue
        types = {"integer": (int,), "number": (int, float), "string": (str,), "boolean": (bool,)}
        if type(value) not in types[kind]:
            raise ValueError(f"{key} 需要 {kind}")
        option = prop["x-cli-option"]
        if kind == "boolean":
            if value:
                argv.append(option)
        else:
            # Bind even strings starting with '--' to their own option.
            argv.append(f"{option}={value}")
    return parser.parse_args(argv)


def tool_index(commands):
    return {name.replace(" ", "_"): cmd for name, cmd in commands.items()}


def tool_catalog(commands):
    return [{"name": name, "description": cmd.description, "inputSchema": schema(cmd)}
            for name, cmd in tool_index(commands).items()]


def build():
    root = Parser(prog="minillm")
    verbs = root.add_subparsers(required=True)
    groups, commands = {}, {}

    def register(name, description, handler):
        group, verb = name.split()
        if group not in groups:
            groups[group] = verbs.add_parser(group).add_subparsers(required=True)
        cmd = groups[group].add_parser(verb, help=description, description=description)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--schema", action="store_true", help="查看参数 JSON Schema")
        cmd.add_argument("--json", action="store_true", help="单行 JSON 输出")
        commands[name] = cmd
        return cmd

    def job_options(cmd):
        cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
        cmd.add_argument("--job-id", required=True, help="任务名，同名同计划不会重复训练")

    def registry_option(cmd):
        cmd.add_argument("--registry", default=registry.DEFAULT_REGISTRY, help="本地模型注册表")

    cmd = register("resource list", "查看 CPU、可见 GPU 和本地训练任务的占用情况",
                   lambda a: resources.inventory(a.jobs_dir))
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="共享 GPU 预约的任务根目录")
    register("plugin list", "查看 CLI 可用的模型后端与操作", plugins)
    cmd = register("model list", "列出成功任务模型和注册版本", models)
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
    registry_option(cmd)
    cmd = register("model register", "注册已完成任务或本地模型目录", register_model)
    registry_option(cmd)
    cmd.add_argument("--name", required=True, help="唯一版本名")
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="MiniLLM 或完整 Qwen3 LoRA 模型目录")
    source.add_argument("--job-id", help="已成功完成的训练或蒸馏任务名")
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
    cmd = register("model alias", "创建或更新指向固定版本的别名",
                   lambda a: registry.set_alias(a.alias, a.name, a.registry))
    registry_option(cmd)
    cmd.add_argument("--alias", required=True, help="别名，不含 @")
    cmd.add_argument("--name", required=True, help="目标版本名，不含 @")
    cmd = register("model activate", "激活版本或别名当前指向的版本",
                   lambda a: {"active": registry.switch(a.name, a.registry)})
    registry_option(cmd)
    cmd.add_argument("--name", required=True, help="版本名或别名，不含 @")
    cmd = register("model rollback", "恢复上一个已激活的版本",
                   lambda a: {"active": registry.switch(registry=a.registry)})
    registry_option(cmd)
    for verb, description in [("run", "评测单个本地模型"),
                              ("compare", "评测候选与基线，返回质量门槛和退化题目"),
                              ("promote", "与 @active 对比并在全部达标后激活注册候选版本")]:
        cmd = register(f"evaluation {verb}", description, evaluate)
        cmd.set_defaults(promote=verb == "promote", baseline="@active" if verb == "promote" else None)
        registry_option(cmd)
        cmd.add_argument("--model", required=True, help="候选模型目录或 @版本名/别名，激活须用注册引用")
        if verb == "compare":
            cmd.add_argument("--baseline", default="@active", help="基线模型目录或 @版本名/别名")
        cmd.add_argument("--suite", default="configs/evaluation/flink.yaml", help="含门槛和题目的 YAML 文件")
        cmd.add_argument("--max-tokens", type=positive, default=64, help="每题生成长度上限")
        cmd.add_argument("--output", required=verb == "promote", help="完整 JSON 评测报告路径，须为新文件")
    def dataset_option(cmd):
        cmd.add_argument("--datasets-dir", default=catalog.DEFAULT_DIR, help="数据集注册和快照根目录")

    cmd = register("dataset register", "校验并复制训练文件或目录，注册不可覆盖的数据版本", catalog.register)
    dataset_option(cmd)
    cmd.add_argument("--name", required=True, help="唯一数据版本名，不含 @")
    cmd.add_argument("--dataset", required=True, help="本地 TXT、JSONL 或 Qwen3 数据根目录")
    cmd.add_argument("--stage", choices=["pretrain", "sft"], help="单文件阶段，TXT 默认 pretrain，JSONL 默认 sft")
    cmd.add_argument("--parent", help="已注册的父版本名，不含 @")
    cmd = register("dataset list", "列出数据版本、来源和父版本", lambda a: catalog.versions(a.datasets_dir))
    dataset_option(cmd)
    cmd = register("dataset verify", "校验注册快照并返回文件摘要、行数和来源统计",
                   lambda a: catalog.verify(a.datasets_dir, a.name))
    dataset_option(cmd)
    cmd.add_argument("--name", required=True, help="已注册的数据版本名")
    cmd = register("dataset diff", "校验并比较两个数据版本的文件变化", catalog.diff)
    dataset_option(cmd)
    cmd.add_argument("--left", required=True, help="原数据版本名")
    cmd.add_argument("--right", required=True, help="新数据版本名")
    cmd = register("dataset lineage", "查询数据版本的父版本、训练任务与已注册模型", lineage)
    dataset_option(cmd)
    registry_option(cmd)
    cmd.add_argument("--name", required=True, help="已注册的数据版本名")
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
    cmd = register("dataset validate", "检查单个训练文件及字节模型上下文", validate_dataset)
    dataset_option(cmd)
    cmd.add_argument("--dataset", required=True, help="训练文件或 @数据版本名")
    cmd.add_argument("--stage", choices=["pretrain", "sft", "distill"], default="sft", help="训练阶段")
    cmd.add_argument("--max-length", type=positive, default=256, help="模型上下文长度")
    cmd = register("qwen3 evaluate", "评测 Qwen3 问答损失、精确匹配率和逐题回答", qwen_jobs.score)
    registry_option(cmd)
    cmd.add_argument("--model", required=True, help="本地 Qwen3 基座、适配器或 @版本名/别名")
    cmd.add_argument("--base-model", help="覆盖适配器的本地基座路径")
    dataset_option(cmd)
    cmd.add_argument("--dataset", required=True, help="保留问答 JSONL 文件或 @目录版本的 SFT 测试集")
    cmd.add_argument("--device", default="cpu", help="cpu、auto、cuda 或 cuda:N")
    cmd.add_argument("--max-tokens", type=positive, default=32, help="每题生成长度上限")

    def execution_options(cmd):
        dataset_option(cmd)
        cmd.add_argument("--priority", type=int, default=0, help="初始优先级，整数越大越优先，同级按入队顺序")
        cmd.add_argument("--world-size", type=positive, default=1, help="单机 DDP 进程数，每个 CUDA 进程独占一张卡")
        cmd.add_argument("--pause-after", type=positive, help="在指定全局步数保存并暂停一次")
        cmd.add_argument("--dry-run", action="store_true", help="仅验证和预览计划")
        cmd.add_argument("--plan-hash", help="校验预览摘要")
        cmd.add_argument("--wait", action="store_true", help="前台执行新任务")

    cmd = register("qwen3 submit", "提交本地 Qwen3 LoRA 训练并评测验证集与测试集", jobs.submit)
    cmd.set_defaults(backend="qwen3")
    job_options(cmd)
    registry_option(cmd)
    execution_options(cmd)
    cmd.add_argument("--config", default="configs/training/qwen3.yaml", help="Qwen3 训练 YAML")
    cmd.add_argument("--model", help="覆盖配置中的本地基座、适配器或 @版本名/别名")
    cmd.add_argument("--dataset", help="覆盖配置中的数据集根目录或 @数据版本名")
    cmd.add_argument("--device", help="覆盖配置中的 cpu、auto、cuda 或 cuda:N")
    cmd.add_argument("--stage", default="sft", choices=["cpt", "sft", "cpt-sft", "sft-dpo", "cpt-sft-dpo"],
                     help="按顺序执行的训练阶段")
    cmd.add_argument("--tensorboard", action="store_true", help="在任务目录记录 TensorBoard 指标")
    for key in ("epochs", "batch-size", "rank", "lr"):
        cmd.add_argument("--" + key, type=float if key == "lr" else positive, help="覆盖 Qwen3 training 参数")
    for name, description in [("train submit", "提交本地 MiniLLM 预训练或微调"),
                              ("distill submit", "提交 MiniLLM 字节模型回答位置蒸馏")]:
        cmd = register(name, description, jobs.submit)
        job_options(cmd)
        registry_option(cmd)
        cmd.add_argument("--model", required=True, help="学生模型 YAML、MiniLLM 权重目录或 @版本名/别名")
        cmd.add_argument("--dataset", required=True, help="单个训练文件或 @数据版本名")
        if name == "train submit":
            cmd.add_argument("--stage", choices=["pretrain", "sft"], default="sft", help="训练阶段")
            cmd.add_argument("--lora", action="store_true", help="训练低秩参数并合并")
        else:
            cmd.set_defaults(stage="distill")
            cmd.add_argument("--teacher", required=True, help="教师 MiniLLM 权重目录或 @版本名/别名")
        cmd.add_argument("--device", default="cpu", help="cpu、auto、cuda 或 cuda:N，GPU 忙时排队")
        execution_options(cmd)
        cmd.add_argument("--epochs", type=positive, default=1, help="训练轮次")
        cmd.add_argument("--batch-size", type=positive, default=1, help="每个进程的批大小")
        cmd.add_argument("--lr", type=float, default=0.003, help="正学习率")
        cmd.add_argument("--seed", type=int, default=42, help="随机种子")
        cmd.add_argument("--save-every", type=positive, default=100, help="每隔指定全局步数保存检查点")
    from . import workflow
    cmd = register("workflow submit", "按配方训练、注册、评测并可选达标激活", workflow.submit)
    job_options(cmd)
    registry_option(cmd)
    cmd.add_argument("--recipe", required=True, help="工作流 YAML 配方文件")
    cmd.add_argument("--dry-run", action="store_true", help="预览训练、评测与发布计划")
    cmd.add_argument("--plan-hash", help="校验预览摘要")
    cmd.add_argument("--wait", action="store_true", help="前台等待工作流完成")
    from . import dag
    for action, description, handler in [
        ("submit", "按依赖和条件并行执行多个工作流", dag.submit),
        ("status", "查看 DAG 节点、尝试记录和评测结果", dag.status),
        ("resume", "恢复暂停或中断的 DAG，保留已完成节点", dag.resume),
    ]:
        cmd = register(f"dag {action}", description, handler)
        cmd.add_argument("--dag-id", required=True, help="编排名称，用作节点任务名前缀")
        cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
        if action == "submit":
            registry_option(cmd)
            cmd.add_argument("--recipe", required=True, help="包含 nodes 的 DAG 配方")
            cmd.add_argument("--dry-run", action="store_true", help="验证依赖图并预览各节点")
            cmd.add_argument("--plan-hash", help="校验编排计划摘要")
        if action != "status":
            cmd.add_argument("--wait", action="store_true", help="前台等待编排结束")
    from . import experiments
    for action, description, handler in [
        ("submit", "按网格搜索训练参数，评测排名并可选激活最佳达标版本", experiments.submit),
        ("status", "查询实验进度、评测排名和发布结果", experiments.status),
    ]:
        cmd = register(f"experiment {action}", description, handler)
        cmd.add_argument("--experiment-id", required=True, help="实验名，用作各组任务名前缀")
        cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
        if action == "submit":
            registry_option(cmd)
            cmd.add_argument("--recipe", required=True, help="含 grid 的实验 YAML 文件")
            cmd.add_argument("--dry-run", action="store_true", help="预览所有参数组合和计划摘要")
            cmd.add_argument("--plan-hash", help="校验实验计划摘要")
            cmd.add_argument("--wait", action="store_true", help="前台执行新实验")
    from . import goals
    for action, description, handler in [
        ("submit", "按目标分数与训练预算自适应搜索，仅推荐模型", goals.submit),
        ("status", "查看训练目标进度及预算", goals.status),
        ("pause", "在当前实验结束后暂停训练目标", goals.pause),
        ("resume", "继续暂停或中断的训练目标", goals.resume),
        ("report", "查看实验分析、停止原因和模型推荐", goals.report),
    ]:
        cmd = register(f"goal {action}", description, handler)
        cmd.add_argument("--goal-id", required=True, help="目标名称")
        cmd.add_argument("--jobs-dir", default="outputs/jobs", help="共享任务根目录")
        if action == "submit":
            registry_option(cmd)
            cmd.add_argument("--recipe", required=True, help="包含候选参数网格与验证题集的 YAML")
            cmd.add_argument("--target-score", required=True, type=float, help="目标指标，risk_rate 越低越好")
            cmd.add_argument("--max-experiments", type=positive, default=10, help="最多执行的实验数")
            cmd.add_argument("--max-gpu-hours", type=float, help="累计训练 GPU 卡时上限")
            cmd.add_argument("--max-train-seconds", type=float, help="累计训练秒数上限，含 CPU")
            cmd.add_argument("--max-cost", type=float, help="训练费用上限，需要 gpu_hour_price")
            cmd.add_argument("--gpu-hour-price", type=float, help="每张 GPU 每小时价格，用于估算费用")
            cmd.add_argument("--patience", type=positive, help="连续未改善次数上限")
            cmd.add_argument("--strategy", choices=["auto", "grid"], default="auto", help="自适应或顺序搜索")
            cmd.add_argument("--reuse-goal", help="优先复用相同输入的历史目标最佳参数")
            cmd.add_argument("--dry-run", action="store_true", help="预览候选和预算")
            cmd.add_argument("--plan-hash", help="校验预览摘要")
        if action in ("submit", "resume"):
            cmd.add_argument("--wait", action="store_true", help="等待目标结束")
    cmd = register("task list", "统一查看训练、DAG、实验及目标任务", monitor.tasks)
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="任务根目录")
    cmd.add_argument("--kind", choices=list(monitor.TASK_DIRS), help="筛选任务类型")
    cmd = register("task events", "按字节游标订阅任务状态变化", monitor.events)
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="任务根目录")
    cmd.add_argument("--kind", required=True, choices=list(monitor.TASK_DIRS), help="任务类型")
    cmd.add_argument("--task-id", required=True, help="任务名称")
    cmd.add_argument("--offset", type=int, default=0, help="上次返回的 next_offset")
    cmd.add_argument("--timeout", type=int, default=0, help="等待新事件的秒数，0 到 30")
    cmd = register("queue list", "查看并发上限、运行中的任务及排队顺序和等待原因", dispatch.show)
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="共享队列的任务根目录")
    cmd = register("queue configure", "设置同一任务目录的并发训练任务上限", dispatch.configure)
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="共享队列的任务根目录")
    cmd.add_argument("--max-running", type=int, required=True, help="并发任务上限，0 表示不限制")
    cmd = register("queue priority", "调整本次排队的优先级，不抢占运行中的任务", dispatch.prioritize)
    job_options(cmd)
    cmd.add_argument("--priority", type=int, required=True, help="新优先级，数值越大越优先")
    cmd = register("job list", "列出本地训练和蒸馏任务", lambda a: list(jobs.list_jobs(a.jobs_dir)))
    cmd.add_argument("--jobs-dir", default="outputs/jobs", help="本地任务根目录")
    cmd = register("job status", "读取任务状态和产物路径",
                   lambda a: jobs.read_status(jobs.job_dir(a.jobs_dir, a.job_id)))
    job_options(cmd)
    def query(handler):
        def run(args):
            folder = jobs.job_dir(args.jobs_dir, args.job_id)
            return handler(args, folder, jobs.read_status(folder))
        return run

    cmd = register("job metrics", "查看最近的训练指标并可导出损失曲线", query(monitor.metrics))
    job_options(cmd)
    cmd.add_argument("--limit", type=positive, default=100, help="最近的指标条数，最多 10000")
    cmd.add_argument("--output", help="将返回窗口的训练损失曲线导出到新的 SVG 文件")
    cmd = register("job logs", "查看任务日志或从字节偏移量继续读取", query(monitor.logs))
    job_options(cmd)
    cmd.add_argument("--source", choices=["events", "worker", "metrics"], default="events",
                     help="状态变更、后台工作进程日志或逐步指标")
    cmd.add_argument("--limit", type=positive, default=50, help="最多返回的行数，上限 1000")
    cmd.add_argument("--offset", type=int, help="起始字节偏移，默认读取末尾，轮询传上次的 next_offset")
    cmd = register("job diagnose", "查询排队原因、失败信息及恢复所需文件的完整性", query(monitor.diagnose))
    job_options(cmd)
    cmd = register("job pause", "请求在下一次更新后保存并暂停任务", jobs.pause)
    job_options(cmd)
    cmd = register("job resume", "从最新检查点恢复暂停、失败或中断的任务", jobs.resume)
    job_options(cmd)
    cmd.add_argument("--wait", action="store_true", help="前台执行恢复的任务")
    cmd = register("job cancel", "请求取消排队或运行中的任务", jobs.cancel)
    job_options(cmd)
    for verb, description in [("run", "本地单条推理"), ("batch", "批量推理，按输入顺序返回结果")]:
        cmd = register(f"inference {verb}", description, infer)
        cmd.add_argument("--model", required=True, help="模型目录或 @版本名/别名")
        registry_option(cmd)
        if verb == "batch":
            cmd.add_argument("--prompt", required=True, action="append", help="每条输入重复一次该选项")
        else:
            cmd.add_argument("--prompt", required=True, help="输入文本")
        cmd.add_argument("--max-tokens", type=positive, default=64, help="每条生成长度上限")
    from .inference import benchmark
    for verb, description, handler in [
        ("benchmark", "对本机常驻服务分档压测，统计吞吐、首 Token 和端到端延迟", benchmark.run),
        ("start", "启动本机常驻推理服务，返回状态和 API 地址", services.start),
        ("list", "列出本机推理服务", services.list_services),
        ("status", "查看服务进程状态和 API 地址", services.status),
        ("stop", "请求停止服务并释放模型", services.stop),
    ]:
        cmd = register(f"service {verb}", description, handler)
        cmd.add_argument("--services-dir", default="outputs/services", help="服务状态和日志根目录")
        if verb != "list":
            cmd.add_argument("--name", required=True, help="服务名，同时作为 API 模型 ID")
        if verb in ("start", "stop"):
            cmd.add_argument("--timeout", type=positive, default=30, help="等待状态变化的秒数，超时后可查询状态")
        if verb == "benchmark":
            cmd.add_argument("--prompt", action="append", required=True, help="压测提示词，可重复传入轮流使用")
            cmd.add_argument("--concurrency", action="append", type=positive, help="并发数，默认 1，可重复指定多档")
            cmd.add_argument("--requests", type=positive, default=20, help="每档正式请求总数")
            cmd.add_argument("--warmup", type=int, default=2, help="每档预热请求数，不计入正式统计")
            cmd.add_argument("--max-tokens", type=positive, default=32, help="每次最多生成的 Token 数")
            cmd.add_argument("--timeout", type=positive, default=30, help="每次网络读写超时秒数")
            cmd.add_argument("--output", help="另存 JSON 基准报告到新文件")
        if verb == "start":
            registry_option(cmd)
            cmd.add_argument("--model", required=True, help="本地模型目录或 @版本名/别名")
            cmd.add_argument("--follow-active", action="store_true", help="跟随 @active，试推理成功后热切换")
            cmd.add_argument("--canary-percent", type=positive, help="跟随激活版本时分配给候选的流量百分比，1 到 99")
            cmd.add_argument("--canary-samples", type=positive, help="全量切换前的候选成功请求数，默认 20")
            cmd.add_argument("--canary-max-p95-ms", type=positive, help="候选推理 P95 延迟上限（毫秒）")
            cmd.add_argument("--max-num-seqs", type=positive, default=16, help="同时运行的序列上限")
            cmd.add_argument("--max-num-batched-tokens", type=positive, default=4096, help="每步 token 预算")
            cmd.add_argument("--max-requests", type=positive, default=64, help="运行和等待的请求总上限")
            cmd.add_argument("--port", type=int, default=0, help="本机端口，0 表示自动分配")
            cmd.add_argument("--device", default="cpu", help="cpu、auto、cuda 或 cuda:N")
            cmd.add_argument("--jobs-dir", default="outputs/jobs", help="与训练任务共享 GPU 预约的目录")
    discover = verbs.add_parser("commands", help="列出所有操作")
    discover.add_argument("--json", action="store_true")
    discover.set_defaults(handler=lambda _: {name: p.description for name, p in commands.items()})
    tools = tool_index(commands)
    tools_parser = verbs.add_parser("tools", help="导出工具列表和输入 Schema")
    tools_parser.add_argument("--json", action="store_true")
    tools_parser.set_defaults(handler=lambda _: tool_catalog(commands))
    call = verbs.add_parser("call", help="从标准输入读取一条 JSON 工具调用")
    call.add_argument("--json", action="store_true")
    call.set_defaults(handler=lambda _: call_tool(tools))
    return root, commands


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root, commands = build()
    try:
        if "--schema" in argv:
            name = " ".join(argv[:2])
            if name not in commands or sorted(argv[2:]) not in (["--schema"], ["--json", "--schema"]):
                raise ValueError("请使用 minillm <组> <操作> --schema")
            data = schema(commands[name])
        else:
            args = root.parse_args(argv)
            with contextlib.redirect_stdout(sys.stderr):
                data = args.handler(args)
        result = {"success": True, "data": data}
        code = 0
    except Exception as exc:
        code = 2 if isinstance(exc, (ValueError, FileNotFoundError)) else 1
        result = {"success": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=None if "--json" in argv else 2))
    return code
