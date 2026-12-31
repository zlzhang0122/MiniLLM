"""Local CPU and GPU training jobs. Each immutable input snapshot owns a single output."""
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch

from . import AutoModel, LLM, Trainer, registry, resources
from . import budget, dispatch, monitor, qwen_jobs, tenants
from .data import catalog
from .data.dataset import samples
from .data.incremental import file_digest
from .models.configuration import ModelConfig
from .models.registry import MODELS
from .tokenizer.tokenizer import VOCAB_SIZE
from .training.checkpoint import Paused, TrainingCheckpoint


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
                for action in ("cancel", "pause"):
                    if (folder / action).exists():
                        state[action + "_requested"] = True
                return state
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["status"] in ("running", "queued"):
                return dict(state, status="interrupted")
    if state.get("workflow", {}).get("status") in ("registering", "evaluating", "activating"):
        if not dispatch.alive(folder):
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["workflow"]["status"] in ("registering", "evaluating", "activating"):
                state["workflow"]["status"] = "interrupted"
    return state


def list_jobs(root):
    for path in sorted(Path(root).glob("*/status.json")):
        yield read_status(path.parent)


def write_status(folder, state):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(folder / "status.json")
    if folder.parent.name in (".goals", ".experiments", ".dags") or "workflow" in state:
        monitor.event(folder, state)
    return state


def transition(folder, state):
    if "meter" in state and state["status"] != "running":
        budget.finish(state)
    if "workflow" not in state:
        monitor.event(folder, state)
    return write_status(folder, state)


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


def plan_digest(spec):
    # Omit new defaults for compatibility with plans created by earlier releases.
    fields = spec.copy()
    for key, default in (("device", "cpu"), ("world_size", 1), ("save_every", 100), ("priority", 0)):
        if fields.get(key) == default:
            fields.pop(key)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def plan(args, folder):
    resources.training_devices(args.device, getattr(args, "local_world_size", args.world_size))
    data, snapshot = catalog.resolve(args.dataset, args.datasets_dir, args.stage)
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
    catalog.pin(spec, snapshot, {data_name: data})
    spec.update(device=args.device, world_size=args.world_size, save_every=args.save_every)
    if hasattr(args, "local_world_size"):
        spec["local_world_size"] = args.local_world_size
    if args.pause_after is not None:
        global_batch = args.batch_size * args.world_size
        if args.pause_after > args.epochs * ((count + global_batch - 1) // global_batch):
            raise ValueError("暂停步数超出训练总步数")
        spec["pause_after"] = args.pause_after
    return spec, files


class Cancelled(Exception):
    pass


def pause(args):
    return request_stop(args, "pause")


def cancel(args):
    return request_stop(args, "cancel")


def request_stop(args, action):
    folder = job_dir(args.jobs_dir, args.job_id)
    if not (folder / "status.json").is_file():
        raise ValueError("任务不存在")
    # Serialize cancellation with publication, without signalling a potentially reused PID.
    with (folder / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_status(folder)
        if state["status"] in ("queued", "running"):
            if action == "cancel":
                (folder / "pause").unlink(missing_ok=True)
                state.pop("pause_requested", None)
            if not state.get("cancel_requested"):
                (folder / action).touch()
                state[action + "_requested"] = True
        elif state["status"] == "paused" and action == "cancel":
            state = transition(folder, dict(state, status="cancelled"))
        return state


def check_cancel(folder):
    if (folder / "cancel").exists() or (folder / "budget-stop").exists():
        raise Cancelled


def train_rank(rank, folder, state):
    spec = state["plan"]
    world = spec.get("world_size", 1)
    allocation = state["allocation"]
    device = allocation["devices"][rank] if world > 1 else allocation["device"]
    if spec["architecture"] == "qwen3":
        return qwen_jobs.train(folder, state, rank, device, write_status, check_cancel)
    src = folder / "inputs"
    last_update = 0
    global_batch = spec["batch_size"] * world
    steps_per_epoch = (spec["samples"] + global_batch - 1) // global_batch

    checkpoint = TrainingCheckpoint(folder, state, rank, steps_per_epoch)
    previous = state.get("checkpoint")
    recorder = monitor.Recorder(folder, state, steps_per_epoch * spec["epochs"])

    def progress(epoch, step, loss):
        nonlocal last_update, previous
        if world == 1:
            check_cancel(folder)
        if not math.isfinite(loss):
            raise ValueError("训练损失不是有限数值")
        if rank != 0:
            return
        progress = dict(epoch=epoch, step=step, steps_per_epoch=steps_per_epoch, mean_loss=loss)
        index = (epoch - 1) * steps_per_epoch + step
        count = min(global_batch, spec["samples"] - (step - 1) * global_batch)
        recorder.record(progress, spec["stage"], index, trainer.step_loss, spec["lr"], count)
        if checkpoint.saved:
            state["checkpoint"].update(progress, metrics_bytes=recorder.offset)
        now = time.monotonic()
        if checkpoint.saved or now - last_update >= 1 or (epoch == spec["epochs"] and step == steps_per_epoch):
            if checkpoint.pausing:
                state["pausing"] = True
            write_status(folder, state)
            # Keep the last committed checkpoint until the new status points at its successor.
            if checkpoint.saved:
                if previous:
                    (folder / previous["file"]).unlink(missing_ok=True)
                previous = state["checkpoint"]
            last_update = now

    torch.set_num_threads(1)
    torch.manual_seed(spec["seed"])
    if "student/model.pt" in spec["hashes"]:
        model = LLM(src / "student", device=device).model
    else:
        model = AutoModel.from_config(src / "student/config.yaml").to(device)
    trainer = Trainer(model, on_step=progress, distributed=world > 1, checkpoint=checkpoint)
    options = {key: spec[key] for key in ("epochs", "lr", "batch_size")}
    data = src / spec["dataset"]
    if spec["stage"] == "distill":
        loss = trainer.distill(data, LLM(src / "teacher", device=device).model, **options)
    else:
        method = trainer.sft if spec["stage"] == "sft" else trainer.pretrain
        loss = method(data, use_lora=spec["lora"], **options)
    if rank != 0:
        return
    if world == 1:
        check_cancel(folder)
    trainer.model.cpu()
    trainer.save(folder / "model.tmp")
    return loss


def distributed_rank(rank, folder, state):
    import torch.distributed as dist

    # Native backend diagnostics must not corrupt the CLI JSON stream.
    os.dup2(2, 1)
    allocation = state["allocation"]
    if allocation["backend"] == "nccl":
        torch.cuda.set_device(allocation["devices"][rank])
    world = state["plan"]["world_size"]
    store = dist.FileStore(str(folder / "rendezvous"), world)
    dist.init_process_group(allocation["backend"], rank=rank, world_size=world,
                            store=store, timeout=timedelta(minutes=5))
    try:
        train_rank(rank, folder, state)
    except Paused:
        pass
    finally:
        dist.destroy_process_group()


def train_distributed(folder, state):
    workers = torch.multiprocessing.spawn(distributed_rank, args=(folder, state),
                                          nprocs=state["plan"]["world_size"], join=False)
    try:
        while not workers.join(timeout=0.2):
            check_cancel(folder)
    finally:
        # Reap every rank before releasing the GPU locks, including on cancellation.
        for proc in workers.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in workers.processes:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.kill()
                proc.join()
        state.update(json.loads((folder / "status.json").read_text(encoding="utf-8")))
    if state.get("pausing"):
        raise Paused
    return state["progress"]["mean_loss"]


def run(folder, external=None):
    state = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if state["status"] != "queued":
        raise ValueError("任务不在排队状态")
    spec = state["plan"]
    world = spec.get("world_size", 1)
    reservations = ExitStack()
    try:
        check_cancel(folder)
        if external:
            local = spec["local_world_size"]
            devices = ["cpu" if spec["device"] == "cpu" else f"cuda:{i % local}" for i in range(world)]
            allocation = dict(launcher="torchrun", devices=devices, nodes=world // local)
        else:
            allocation, priority = reservations.enter_context(
                dispatch.reserve(folder, lambda: check_cancel(folder)))
            state["priority"] = priority
        check_cancel(folder)
        state.update(status="running", pid=os.getpid(), allocation=allocation)
        if "budget" in state:
            budget.start(folder, state, reservations)
        transition(folder, state)
        src = folder / "inputs"
        if spec["architecture"] == "qwen3":
            qwen_jobs.verify(spec)
        else:
            validate(src / spec["dataset"], spec["stage"], spec["max_length"])
        for name, expected in spec["hashes"].items():
            if file_digest(src / name) != expected:
                raise ValueError("输入快照与训练计划不一致")
        check_cancel(folder)
        runner = external or train_distributed
        loss = runner(folder, state) if world > 1 else train_rank(0, folder, state)
        with (folder / "publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            check_cancel(folder)
            if "meter" in state:
                budget.finish(state)
                if state["budget_exhausted"]:
                    raise Cancelled
            (folder / "model.tmp").rename(folder / "model")
            state.pop("pid", None)
            state.update(status="succeeded", loss=loss, model=str(folder / "model"))
            if "workflow" in spec:
                state["workflow"] = dict(status="registering")
            transition(folder, state)
    except Paused:
        with (folder / "publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state.pop("pid", None)
            state.pop("pausing", None)
            status = "cancelled" if (folder / "cancel").exists() else "paused"
            return transition(folder, dict(state, status=status))
    except Cancelled:
        shutil.rmtree(folder / "model.tmp", ignore_errors=True)
        state.pop("pid", None)
        return transition(folder, dict(state, status="cancelled"))
    except (Exception, KeyboardInterrupt) as exc:
        shutil.rmtree(folder / "model.tmp", ignore_errors=True)
        state.pop("pid", None)
        transition(folder, dict(state, status="failed", error=str(exc) or type(exc).__name__))
        raise
    finally:
        reservations.close()
        if not external:
            dispatch.remove(folder)

    if "workflow" in spec:
        from .workflow import finish
        finish(folder, state)
    return state


def submit(args, *, external=None, workflow=None):
    folder = job_dir(args.jobs_dir, args.job_id)
    build_plan = qwen_jobs.plan if getattr(args, "backend", None) == "qwen3" else plan
    spec, files = build_plan(args, folder)
    tenants.validate(folder.parent, resources.candidates(spec["device"]), spec["world_size"])
    if workflow:
        spec["workflow"] = workflow
        files["workflow-suite.yaml"] = Path(workflow["suite"])
    spec["priority"] = args.priority
    state = dict(plan=spec, plan_hash=plan_digest(spec))
    if hasattr(args, "budget"):
        state["budget"] = args.budget
    if external and getattr(args, "elastic", None):
        state["elastic"] = args.elastic
    if args.plan_hash is not None and args.plan_hash != state["plan_hash"]:
        raise ValueError("计划摘要不匹配，请重新预览")
    if args.dry_run:
        return dict(state, status="preview")
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        if external:
            raise ValueError("任务已存在，请换名或使用 resume")
        previous = read_status(folder)
        if previous["plan_hash"] != state["plan_hash"]:
            raise ValueError("任务名已被其他计划使用")
        return previous
    with (folder / "worker.lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return launch(folder, state, files, args.wait, lock, external)


def resume(args, *, external=None):
    folder = job_dir(args.jobs_dir, args.job_id)
    if not (folder / "status.json").is_file():
        raise ValueError("任务不存在")
    with (folder / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("任务进程尚未退出") from exc
        with (folder / "publish.lock").open("a") as publish:
            fcntl.flock(publish, fcntl.LOCK_EX)
            state = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            session = getattr(args, "elastic", None) if external else None
            automatic = session is not None and session["restart_count"] > 0
            if automatic:
                previous = state.get("elastic", {})
                if (previous.get("run_id") != session["run_id"]
                        or previous.get("max_restarts") != session["max_restarts"]
                        or previous.get("restart_count", -1) >= session["restart_count"]):
                    raise ValueError("拒绝接管其他 torchrun 启动或重复的重启轮次")
                if state["status"] in ("paused", "cancelled", "succeeded"):
                    return state
            # Owning worker.lock proves that any queued/running status is stale.
            if "budget" in state:
                raise ValueError("目标实验不可脱离预算单独续训")
            if state["status"] not in ("paused", "failed", "queued", "running", "interrupted"):
                raise ValueError("只能恢复暂停、失败或中断的任务")
            entry = state.get("checkpoint", {})
            if not entry and not automatic:
                raise ValueError("任务没有可恢复的检查点")
            spec = state["plan"]
            if spec["directory"] != str(folder) or plan_digest(spec) != state["plan_hash"]:
                raise ValueError("任务目录或训练计划已变化")
            if entry and (entry["file"] != f"checkpoint-{entry['global_step']}.pt"
                          or file_digest(folder / entry["file"]) != entry["sha256"]):
                raise ValueError("检查点摘要不匹配")
            if ("local_world_size" in spec) != bool(external):
                raise ValueError("请使用与原任务相同的启动方式恢复训练")
            if external and (args.world_size, args.local_world_size, args.device) != (
                    spec["world_size"], spec["local_world_size"], spec["device"]):
                raise ValueError("恢复训练要求原节点布局和设备类型")
            devices = resources.training_devices(spec["device"], spec.get("local_world_size", spec["world_size"]))
            tenants.validate(folder.parent, devices, spec["world_size"])
            if entry and devices[0].split(":")[0] != entry["device_type"]:
                raise ValueError("恢复训练需要原设备类型")
            if automatic and (folder / "cancel").exists():
                state.pop("pid", None)
                return transition(folder, dict(state, status="cancelled"))
            if (folder / "model").exists() or (folder / "cancel").exists():
                raise ValueError("任务已导出模型或已请求取消")
            if automatic and state.get("pausing") and entry:
                state.pop("pid", None)
                return transition(folder, dict(state, status="paused"))
            if session:
                state["elastic"] = dict(session, restored_step=entry.get("global_step", 0))
            else:
                state.pop("elastic", None)
            monitor.rewind(folder, entry)
            if not automatic:
                (folder / "pause").unlink(missing_ok=True)
            (folder / "rendezvous").unlink(missing_ok=True)
            shutil.rmtree(folder / "model.tmp", ignore_errors=True)
            for key in ("error", "pid", "allocation", "pausing"):
                state.pop(key, None)
            fields = ("epoch", "step", "steps_per_epoch", "mean_loss", "stage", "global_step",
                      "total_steps", "loss", "lr", "time", "validation_loss", "skipped")
            state["progress"] = {key: entry[key] for key in fields if key in entry}
            if entry and entry["global_step"] == entry.get("total_steps"):
                state["progress"]["eta_seconds"] = 0
            state.pop("priority", None)
            state["resume_count"] = state.get("resume_count", 0) + 1
            state = transition(folder, dict(state, status="queued"))
        return launch(folder, state, {}, args.wait, lock, external)


def launch(folder, state, files, wait, lock, external=None):
    queued = False
    try:
        if files:
            state = transition(folder, dict(state, status="queued"))
        for name, path in files.items():
            target = folder / "inputs" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        if not external:
            dispatch.enqueue(folder, state["plan"])
            queued = True
        if not external and not wait:
            with (folder / "worker.log").open("ab") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "minillm.jobs", str(folder)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True, pass_fds=(lock.fileno(),))
                threading.Thread(target=proc.wait, daemon=True).start()
            return state
    except Exception as exc:
        if queued:
            dispatch.remove(folder)
        transition(folder, dict(state, status="failed", error=str(exc)))
        raise
    return run(folder, external)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
