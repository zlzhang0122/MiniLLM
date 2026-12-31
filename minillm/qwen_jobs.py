"""Qwen3 LoRA integration with the local job scheduler."""
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from . import AutoModel, monitor, registry, resources
from .data import catalog
from .data.dataset import parse_pair, parse_record
from .data.incremental import file_digest
from .evaluation.qwen3 import evaluate
from .training.checkpoint import Paused
from .training.qwen_run import run


def local_model(source, registry_path, base=None):
    model = Path(registry.resolve(source, registry_path)).resolve()
    adapter = model / "adapter_config.json"
    if adapter.is_file():
        base = base or json.loads(adapter.read_text()).get("base_model_name_or_path")
        if not base or not (model / "adapter_model.safetensors").is_file():
            raise ValueError("需要完整的 Qwen3 LoRA 适配器和本地基座")
        base = Path(base).resolve()
    elif base:
        raise ValueError("--base-model 仅适用于适配器")
    else:
        base = model
    if not (base / "config.json").is_file() or not (model / "tokenizer_config.json").is_file():
        raise ValueError("请指定带分词器的本地 Qwen3 模型目录")
    if json.loads((base / "config.json").read_text()).get("model_type") != "qwen3":
        raise ValueError("需要 Qwen3 基座")
    if not any(base.glob("*.safetensors")):
        raise ValueError("缺少基座 safetensors 权重")
    return str(model), str(base)


def model_hashes(model, base):
    return {str(p): file_digest(p) for root in sorted({model, base})
            for p in sorted(Path(root).iterdir())
            if p.suffix in (".json", ".safetensors", ".jinja", ".txt", ".model") and p.is_file()}


def verify(spec):
    root = Path(spec["config"]["dataset"])
    if {str(p.relative_to(root)) for p in root.rglob("*.jsonl")} != set(spec["hashes"]):
        raise ValueError("Qwen3 数据快照文件列表与计划不一致")
    if model_hashes(spec["model"], spec["base"]) != spec["model_hashes"]:
        raise ValueError("Qwen3 模型文件与计划不一致")


def score(args):
    model, base = local_model(args.model, args.registry, args.base_model)
    path, snapshot = catalog.resolve(args.dataset, args.datasets_dir)
    if snapshot:
        if "sft/test.jsonl" not in snapshot["files"]:
            raise ValueError("数据版本缺少 sft/test.jsonl")
        path /= "sft/test.jsonl"
    if not path.is_file() or path.suffix != ".jsonl":
        raise ValueError("请指定问答 JSONL 文件")
    device = resources.candidates(args.device)[0]
    net = AutoModel.from_pretrained(model, device=device, base_model=base)
    return evaluate(net, path, args.max_tokens)


def count_rows(path, stage):
    count = 0
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                if json.loads(line).get("status", "approved") != "approved":
                    raise ValueError("样本尚未批准")
                if stage == "dpo":
                    parse_pair(line)
                else:
                    parse_record(line, stage == "sft", path, number)
            except (ValueError, KeyError, AttributeError, TypeError) as error:
                raise ValueError(f"{path}:{number} 无效的 {stage} 样本：{error}") from error
            count += 1
    return count


def plan(args, folder):
    cfg = yaml.safe_load(Path(args.config).read_text())
    if not isinstance(cfg, dict) or not isinstance(cfg.get("training"), dict):
        raise ValueError("请提供含 training 的 Qwen3 YAML 配置")
    opts = cfg["training"]
    for key in ("lr", "epochs", "batch_size", "rank"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
    if opts.get("use_lora") is not True:
        raise ValueError("Qwen3 任务需要 use_lora: true")
    for key in ("epochs", "batch_size", "rank", "alpha"):
        if type(opts.get(key)) is not int or opts[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    for key, default in (("gradient_accumulation_steps", 1), ("save_steps", 100), ("eval_steps", 100)):
        if type(opts.setdefault(key, default)) is not int or opts[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if type(opts.get("lr")) not in (int, float) or not math.isfinite(opts["lr"]) or opts["lr"] <= 0:
        raise ValueError("学习率必须为正有限数")
    for key in ("threads", "max_new_tokens"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if type(cfg.get("seed")) is not int or not -(2**63) <= cfg["seed"] < 2**64:
        raise ValueError("无效随机种子")
    device = args.device or cfg.get("device", "cpu")
    devices = resources.training_devices(device, args.world_size)
    if opts.get("precision", "fp32") != "fp32" and devices == ["cpu"]:
        raise ValueError("混合精度需要 CUDA")
    model, base = local_model(args.model or cfg.get("model", ""), args.registry)
    root, snapshot = catalog.resolve(args.dataset or cfg.get("dataset", ""), args.datasets_dir)
    files, counts = {}, {}
    steps = 0
    for stage in args.stage.split("-"):
        single, parts = root / stage / "train.jsonl", root / stage / "train"
        if parts.exists() and single.exists():
            raise ValueError(f"{stage} 只能使用 train.jsonl 或 train/ 之一")
        paths = sorted(parts.rglob("*.jsonl")) if parts.is_dir() else [single]
        counts[stage] = 0
        for path in paths:
            files[str(path.relative_to(root))] = path
            counts[stage] += count_rows(path, stage)
        if not counts[stage]:
            raise ValueError(f"{stage} 训练集为空")
        batch = 1 if stage == "dpo" else opts["batch_size"]
        epochs = 1 if stage == "dpo" else opts["epochs"]
        steps += epochs * math.ceil(counts[stage] / (batch * opts["gradient_accumulation_steps"] * args.world_size))
    if args.pause_after and args.pause_after > steps:
        raise ValueError("暂停步数超出训练总步数")
    validation_only = getattr(args, "validation_only", False)
    for split in (("validation",) if validation_only else ("validation", "test")):
        name = f"sft/{split}.jsonl"
        files[name] = root / name
        if not count_rows(files[name], "sft"):
            raise ValueError(f"{split} 评测集为空")
    cfg.update(model=model, dataset=str(folder / "inputs"), output=str(folder / "model"), device=device)
    spec = dict(version=1, architecture="qwen3", job_id=args.job_id, directory=str(folder),
                stage=args.stage, config=cfg, model=model, base=base, model_hashes=model_hashes(model, base),
                hashes={name: file_digest(path) for name, path in files.items()}, samples=counts,
                device=device, world_size=args.world_size, pause_after=args.pause_after,
                total_steps=steps, tensorboard=args.tensorboard)
    if validation_only:
        spec["validation_only"] = True
    catalog.pin(spec, snapshot, files)
    json.dumps(spec, allow_nan=False)
    return spec, files


class Job:
    def __init__(self, folder, state, rank, device, write_status, check_cancel):
        self.folder, self.state, self.rank = folder, state, rank
        self.device = torch.device(device)
        self.write_status, self.check_cancel = write_status, check_cancel
        self.spec = state["plan"]
        self.last_update = 0
        self.recorder = monitor.Recorder(folder, state, self.spec["total_steps"])

    def path(self, step):
        return self.folder / f"checkpoint-{step}.pt"

    def restore_path(self):
        entry = self.state["checkpoint"]
        path = self.path(entry["global_step"])
        if self.rank == 0 and file_digest(path) != entry["sha256"]:
            raise ValueError("检查点摘要不匹配")
        return path

    def update(self, log, position, per_epoch, loss, samples):
        step = log["step"]
        if not math.isfinite(loss):
            raise ValueError("训练损失不是有限数值")
        pause = False
        if self.rank == 0:
            if self.spec["world_size"] == 1:
                self.check_cancel(self.folder)
            pause = step == self.spec["pause_after"] or (self.folder / "pause").exists()
            progress = dict(epoch=log["epoch"], step=position, steps_per_epoch=per_epoch, mean_loss=loss)
            self.recorder.record(progress, log["stage"], step, log["loss"], log["lr"], samples,
                                 validation_loss=log.get("validation_loss"), skipped=log["skipped"])
            if time.monotonic() - self.last_update >= 1:
                self.write_status(self.folder, self.state)
                self.last_update = time.monotonic()
        if self.spec["world_size"] > 1:
            flag = torch.tensor(int(pause), device=self.device)
            dist.broadcast(flag, src=0)
            pause = bool(flag.item())
        return pause

    def saved(self, step, pause):
        previous = self.state.get("checkpoint")
        path = self.path(step)
        self.state["checkpoint"] = dict(self.state["progress"], file=path.name, metrics_bytes=self.recorder.offset,
                                        device_type=self.device.type, sha256=file_digest(path))
        if pause:
            self.state["pausing"] = True
        self.write_status(self.folder, self.state)
        if previous:
            (self.folder / previous["file"]).unlink(missing_ok=True)


def train(folder, state, rank, device, write_status, check_cancel):
    spec = state["plan"]
    cfg = spec["config"]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    model = AutoModel.from_pretrained(spec["model"], device=device, base_model=spec["base"])
    stages = spec["stage"].split("-")
    report = dict(config=cfg, base=spec["model"], cpt="cpt" in stages,
                  cpt_only=stages == ["cpt"], dpo="dpo" in stages)
    if spec.get("validation_only"):
        report["validation_only"] = True
    if "snapshot" in spec:
        report["snapshot"] = spec["snapshot"]
    job = Job(folder, state, rank, device, write_status, check_cancel)
    resume = "checkpoint" in state

    def measure(when):
        for split in (("validation",) if spec.get("validation_only") else ("validation", "test")):
            check_cancel(folder)
            path = folder / "inputs/sft" / f"{split}.jsonl"
            report[f"{when}_{split}"] = evaluate(model, path, cfg["max_new_tokens"])

    if not resume and rank == 0:
        measure("before")
    if spec["world_size"] > 1:
        dist.barrier()
    if not run(model, report, folder, resume=resume, tensorboard=spec["tensorboard"], job=job):
        raise Paused
    if rank != 0:
        return
    check_cancel(folder)
    out = folder / "model.tmp"
    model.save(out)
    best = torch.load(job.restore_path(), map_location="cpu", weights_only=True, mmap=True)["best"]
    model.load_state_dict(best["weights"], strict=False)
    model.save(out / "best")
    del best, model
    model = AutoModel.from_pretrained(out, device=device, base_model=spec["base"])
    measure("after")
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return state["progress"]["mean_loss"]
