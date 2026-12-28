"""Local inference service lifecycle. A worker owns its lock until it exits."""
import fcntl
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import jobs, registry, resources, tenants


def directory(args):
    return jobs.job_dir(args.services_dir, args.name)


def publish(folder, state):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(folder / "status.json")
    return state


def acquire(lock, mode=fcntl.LOCK_EX):
    try:
        fcntl.flock(lock, mode | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def read(folder):
    path = folder / "status.json"
    if not path.is_file():
        raise ValueError("服务不存在")
    with (folder / "worker.lock").open("rb") as lock:
        inactive = acquire(lock, fcntl.LOCK_SH)
        state = json.loads(path.read_text(encoding="utf-8"))
        if inactive:
            if state["status"] not in ("failed", "stopped"):
                state["status"] = "interrupted"
        elif state["status"] == "stopped" or (folder / "stop").exists():
            # Wait for the old worker to release its lock before reporting a safe restart.
            state["status"] = "stopping"
        elif state["status"] == "failed":
            state["status"] = "starting"
        return state


def list_services(args):
    return [read(p.parent) for p in sorted(Path(args.services_dir).glob("*/status.json"))]


def status(args):
    return read(directory(args))


def wait_for(folder, pending, timeout):
    deadline = time.monotonic() + timeout
    while True:
        state = read(folder)
        if state["status"] not in pending or time.monotonic() >= deadline:
            return state
        time.sleep(0.1)


def start(args):
    if not 0 <= args.port <= 65535:
        raise ValueError("端口必须在 0 到 65535 之间")
    tenants.validate(args.jobs_dir, resources.candidates(args.device))
    if args.follow_active and args.model != "@active":
        raise ValueError("--follow-active 需要 --model @active")
    model = args.model if args.follow_active else Path(registry.resolve(args.model, args.registry)).resolve()
    if not args.follow_active and not model.is_dir():
        raise ValueError("请指定本地模型目录或已注册版本")
    folder = directory(args)
    spec = dict(name=args.name, model=str(model), port=args.port, device=args.device,
                max_num_seqs=args.max_num_seqs, max_requests=args.max_requests,
                max_num_batched_tokens=args.max_num_batched_tokens,
                jobs_dir=str(Path(args.jobs_dir).resolve()))
    if args.canary_percent is not None:
        if not args.follow_active or args.canary_percent > 99:
            raise ValueError("灰度需要 --follow-active 和 1 到 99 的 --canary-percent")
        if args.canary_samples and args.canary_samples > 10000:
            raise ValueError("灰度样本数最多 10000")
        spec["canary"] = dict(percent=args.canary_percent, samples=args.canary_samples or 20,
                              max_p95_ms=args.canary_max_p95_ms)
    elif args.canary_samples or args.canary_max_p95_ms:
        raise ValueError("灰度参数需要 --canary-percent")
    if args.follow_active:
        spec["registry"] = str(Path(args.registry).resolve())
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "control.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX)
        with (folder / "worker.lock").open("a") as worker:
            if not acquire(worker):
                state = read(folder)
                if state["status"] not in ("interrupted", "stopped", "failed"):
                    if state["config"] != spec or state["status"] == "stopping":
                        raise ValueError("同名服务仍在运行或停止中")
                    return state
                # A concurrent status reader can hold a short shared lock.
                fcntl.flock(worker, fcntl.LOCK_EX)
            (folder / "stop").unlink(missing_ok=True)
            state = dict(name=args.name, config=spec, status="starting")
            if "canary" in spec and (folder / "status.json").is_file():
                old = read(folder)
                if old.get("config", {}).get("registry") == spec["registry"] and old.get("deployment"):
                    state["deployment"] = old["deployment"]
            publish(folder, state)
            try:
                with (folder / "worker.log").open("ab") as log:
                    proc = subprocess.Popen(
                        [sys.executable, "-m", "minillm.inference.server", str(folder)],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                        start_new_session=True, pass_fds=(worker.fileno(),))
                    threading.Thread(target=proc.wait, daemon=True).start()
            except OSError as exc:
                publish(folder, dict(state, status="failed", error=str(exc)))
                raise
    return wait_for(folder, {"starting"}, args.timeout)


def stop(args):
    folder = directory(args)
    if not (folder / "status.json").is_file():
        raise ValueError("服务不存在")
    with (folder / "control.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX)
        state = read(folder)
        if state["status"] in ("failed", "stopped", "interrupted"):
            return state
        (folder / "stop").touch()
        return wait_for(folder, {"starting", "running", "stopping"}, args.timeout)
