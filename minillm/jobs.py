"""Local CPU or single-GPU training jobs. Each immutable input snapshot owns a single output."""
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from . import AutoModel, LLM, Trainer, registry, resources
from .data.dataset import samples
from .data.incremental import file_digest
from .models.configuration import ModelConfig
from .models.registry import MODELS
from .tokenizer.tokenizer import VOCAB_SIZE


def job_dir(root, job_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", job_id):
        raise ValueError("任务名须以字母或数字开头，限 96 位字母、数字、点、下划线和短横线")
    return Path(root).resolve() / job_id


def read_status(folder):
    path = folder / "status.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["status"] in ("running", "queued"):
        # The submitter passes this open lock to the worker. Even SIGKILL releases it.
        if not (folder / "worker.lock").exists():
            return dict(state, status="interrupted")
        with (folder / "worker.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return dict(state, cancel_requested=True) if (folder / "cancel").exists() else state
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["status"] in ("running", "queued"):
                return dict(state, status="interrupted")
    return state


def list_jobs(root):
    for path in sorted(Path(root).glob("*/status.json")):
        yield read_status(path.parent)


def write_status(folder, state):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(folder / "status.json")
    return state


def validate(path, stage, limit):
    if not path.is_file() or path.suffix not in ((".txt", ".jsonl") if stage == "pretrain" else (".jsonl",)):
        raise ValueError("请指定单个训练文件，预训练支持 TXT 或 JSONL，微调与蒸馏使用 JSONL")
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for n, line in enumerate(stream, 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get("status", "approved") != "approved":
                        raise ValueError(f"第 {n} 行格式错误或尚未批准")
    count = sum(1 for _ in samples(path, limit, stage != "pretrain"))
    if not count:
        raise ValueError("没有训练样本")
    return count


def model_inputs(source, name, files):
    checkpoint = source.is_dir()
    if checkpoint:
        files[f"{name}/model.pt"] = source / "model.pt"
    config = source / "config.yaml" if checkpoint else source
    files[f"{name}/config.yaml"] = config
    cfg = ModelConfig.load(config, checkpoint=checkpoint)
    if cfg.architecture not in MODELS or cfg.vocab_size != VOCAB_SIZE:
        raise ValueError("本地训练仅支持 MiniLLM 字节模型")
    return cfg


def plan(args, folder):
    resources.candidates(args.device)
    data = Path(args.dataset).resolve()
    data_name = "train" + data.suffix
    files = {data_name: data}
    model = Path(registry.resolve(args.model, args.registry)).resolve()
    cfg = model_inputs(model, "student", files)
    limit = cfg.max_length
    if args.stage == "distill":
        teacher = Path(registry.resolve(args.teacher, args.registry)).resolve()
        if not teacher.is_dir():
            raise ValueError("教师必须是已保存的 MiniLLM 模型目录")
        limit = min(limit, model_inputs(teacher, "teacher", files).max_length)
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("学习率必须为正有限数")
    if not -(2**63) <= args.seed < 2**64:
        raise ValueError("随机种子超出 PyTorch 支持范围")
    hashes = {name: file_digest(path) for name, path in files.items()}
    count = validate(data, args.stage, limit)
    spec = dict(version=1, job_id=args.job_id, directory=str(folder), stage=args.stage,
                architecture=cfg.architecture, dataset=data_name, samples=count, max_length=limit,
                epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
                lora=getattr(args, "lora", False), hashes=hashes)
    # Keep pre-device CPU previews and submissions idempotent.
    if args.device != "cpu":
        spec["device"] = args.device
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    spec["device"] = args.device
    return dict(plan=spec, plan_hash=digest), files


class Cancelled(Exception):
    pass


def cancel(args):
    folder = job_dir(args.jobs_dir, args.job_id)
    if not (folder / "status.json").is_file():
        raise ValueError("任务不存在")
    # Serialize cancellation with publication, without signalling a potentially reused PID.
    with (folder / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_status(folder)
        if state["status"] in ("queued", "running"):
            (folder / "cancel").touch()
            state["cancel_requested"] = True
        return state


def run(folder):
    state = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if state["status"] != "queued":
        raise ValueError("任务不在排队状态")
    spec = state["plan"]
    reservations = ExitStack()
    last_update = 0
    steps_per_epoch = (spec["samples"] + spec["batch_size"] - 1) // spec["batch_size"]

    def check_cancel():
        if (folder / "cancel").exists():
            raise Cancelled

    def progress(epoch, step, loss):
        nonlocal last_update
        check_cancel()
        if not math.isfinite(loss):
            raise ValueError("训练损失不是有限数值")
        state["progress"] = dict(epoch=epoch, step=step, steps_per_epoch=steps_per_epoch,
                                 mean_loss=loss)
        now = time.monotonic()
        if now - last_update >= 1:
            write_status(folder, state)
            last_update = now

    try:
        check_cancel()
        allocation = reservations.enter_context(
            resources.reserve(folder.parent, spec.get("device", "cpu"), check_cancel))
        check_cancel()
        device = allocation["device"]
        state = write_status(folder, dict(state, status="running", pid=os.getpid(), allocation=allocation))
        src = folder / "inputs"
        validate(src / spec["dataset"], spec["stage"], spec["max_length"])
        for name, expected in spec["hashes"].items():
            if file_digest(src / name) != expected:
                raise ValueError("输入快照与训练计划不一致")
        check_cancel()
        torch.set_num_threads(1)
        torch.manual_seed(spec["seed"])
        if "student/model.pt" in spec["hashes"]:
            model = LLM(src / "student", device=device).model
        else:
            model = AutoModel.from_config(src / "student/config.yaml").to(device)
        trainer = Trainer(model, on_step=progress)
        options = {key: spec[key] for key in ("epochs", "lr", "batch_size")}
        data = src / spec["dataset"]
        if spec["stage"] == "distill":
            loss = trainer.distill(data, LLM(src / "teacher", device=device).model, **options)
        else:
            method = trainer.sft if spec["stage"] == "sft" else trainer.pretrain
            loss = method(data, use_lora=spec["lora"], **options)
        check_cancel()
        trainer.model.cpu()
        trainer.save(folder / "model.tmp")
        with (folder / "publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            check_cancel()
            (folder / "model.tmp").rename(folder / "model")
            state.pop("pid", None)
            return write_status(folder, dict(state, status="succeeded", loss=loss, model=str(folder / "model")))
    except Cancelled:
        shutil.rmtree(folder / "model.tmp", ignore_errors=True)
        state.pop("pid", None)
        return write_status(folder, dict(state, status="cancelled"))
    except (Exception, KeyboardInterrupt) as exc:
        state.pop("pid", None)
        write_status(folder, dict(state, status="failed", error=str(exc) or type(exc).__name__))
        raise
    finally:
        reservations.close()


def submit(args):
    folder = job_dir(args.jobs_dir, args.job_id)
    state, files = plan(args, folder)
    if args.plan_hash is not None and args.plan_hash != state["plan_hash"]:
        raise ValueError("计划摘要不匹配，请重新预览")
    if args.dry_run:
        return dict(state, status="preview")
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        previous = read_status(folder)
        if previous["plan_hash"] != state["plan_hash"]:
            raise ValueError("任务名已被其他计划使用")
        return previous
    with (folder / "worker.lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return launch(folder, state, files, args.wait, lock)


def launch(folder, state, files, wait, lock):
    try:
        state = write_status(folder, dict(state, status="queued"))
        for name, path in files.items():
            target = folder / "inputs" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        if not wait:
            with (folder / "worker.log").open("xb") as log:
                subprocess.Popen([sys.executable, "-m", "minillm.jobs", str(folder)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 start_new_session=True, pass_fds=(lock.fileno(),))
            return state
    except Exception as exc:
        write_status(folder, dict(state, status="failed", error=str(exc)))
        raise
    return run(folder)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
