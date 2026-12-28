"""Local training admission, coordinated by workers sharing a jobs directory."""
import fcntl
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from . import resources, tenants


def alive(folder):
    # The submitter holds this lock until the worker inherits it.
    try:
        with (folder / "worker.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


@contextmanager
def transaction(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".queue.json"
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = path.read_text() if path.exists() else ""
        queue = json.loads(original) if original else dict(max_running=0, sequence=0, jobs={})
        queue["jobs"] = {name: job for name, job in queue["jobs"].items() if alive(root / name)}
        yield queue
        content = json.dumps(queue, ensure_ascii=False)
        if content != original:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(content)
            tmp.replace(path)


def enqueue(folder, spec):
    device = spec.get("device", "cpu")
    world = spec.get("world_size", 1)
    gpus = resources.training_gpus(device, world)
    with transaction(folder.parent) as queue:
        queue["sequence"] += 1
        queue["jobs"][folder.name] = dict(
            job_id=folder.name, priority=spec.get("priority", 0), sequence=queue["sequence"],
            device=device, world_size=world, gpus=gpus, status="queued")


def remove(folder):
    with transaction(folder.parent) as queue:
        queue["jobs"].pop(folder.name, None)


def schedule(root, queue):
    """Simulate feasible admissions in order, using physical IDs across CUDA mappings."""
    jobs = queue["jobs"].values()
    running = [job for job in jobs if job["status"] == "running"]
    waiting = sorted((job for job in jobs if job["status"] == "queued"),
                     key=lambda job: (-job["priority"], job["sequence"]))
    limit = tenants.running_limit(root, queue["max_running"])
    policy = tenants.limits(root)
    available = policy["max_gpus"] - tenants.in_use(root) if policy else None
    slots = max(0, limit - len(running)) if limit else len(waiting)
    busy = {}
    for job in waiting:
        if (root / job["job_id"] / "cancel").exists():
            yield job, "cancelling", []
            continue
        if not slots:
            yield job, "concurrency_limit", []
            continue
        if available is not None and job["gpus"] and job["world_size"] > available:
            yield job, "gpu_quota", []
            continue
        selected = []
        for gpu in job["gpus"]:
            key = gpu["id"]
            if key not in busy:
                busy[key] = resources.reserved(root, gpu)
            if not busy[key]:
                selected.append(gpu)
                if len(selected) == job["world_size"]:
                    break
        if job["gpus"] and len(selected) < job["world_size"]:
            yield job, "devices_busy", []
            continue
        for gpu in selected:
            busy[gpu["id"]] = True
        if available is not None:
            available -= len(selected)
        slots -= 1
        yield job, "ready", selected


def overview(root, queue):
    def summary(job):
        return {k: v for k, v in job.items() if k != "gpus"}

    running = [summary(job) for job in queue["jobs"].values() if job["status"] == "running"]
    waiting = [dict(summary(job), position=i, reason=reason)
               for i, (job, reason, _) in enumerate(schedule(root, queue), 1)]
    return dict(max_running=tenants.running_limit(root, queue["max_running"]), running=running, queued=waiting)


def show(args):
    root = Path(args.jobs_dir).resolve()
    if not (root / ".queue.json").exists():
        return dict(max_running=tenants.running_limit(root, 0), running=[], queued=[])
    with transaction(root) as queue:
        return overview(root, queue)


def configure(args):
    if args.max_running < 0:
        raise ValueError("并发上限不能为负")
    root = Path(args.jobs_dir).resolve()
    if tenants.running_limit(root, args.max_running) != args.max_running:
        raise ValueError("并发上限不能超过租户配额或设为无限制")
    with transaction(root) as queue:
        queue["max_running"] = args.max_running
        return overview(root, queue)


def prioritize(args):
    root = Path(args.jobs_dir).resolve()
    with transaction(root) as queue:
        job = queue["jobs"].get(args.job_id)
        if not job or job["status"] != "queued" or (root / args.job_id / "cancel").exists():
            raise ValueError("只能调整等待中的任务")
        job["priority"] = args.priority
        return overview(root, queue)


@contextmanager
def reserve(folder, check_cancel):
    root = folder.parent
    while True:
        check_cancel()
        with ExitStack() as locks:
            allocation = None
            with transaction(root) as queue:
                if folder.name not in queue["jobs"]:
                    raise RuntimeError("训练任务未入队")
                for job, reason, selected in schedule(root, queue):
                    if job["job_id"] != folder.name:
                        continue
                    if reason == "ready":
                        # A service may have claimed a GPU since the availability probe.
                        allocation = resources.try_reserve(root, selected, job["world_size"], locks)
                        if allocation:
                            job["status"] = "running"
                    break
            if allocation:
                yield allocation, job["priority"]
                return
        time.sleep(0.25)
