"""Local tenant limits shared by the API and its independently launched workers."""
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def validate_policy(policy):
    maximum = policy.get("max_running")
    gpus = policy.get("max_gpus")
    if type(maximum) is not int or maximum < 1 or type(gpus) is not int or gpus < 0:
        raise ValueError("租户需要正整数 max_running 和非负整数 max_gpus")
    return maximum, gpus


def configure(root, name, shared, policy):
    maximum, gpus = validate_policy(policy)
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=root, delete=False) as out:
        json.dump(dict(tenant=name, shared=str(shared), max_running=maximum, max_gpus=gpus), out)
    Path(out.name).replace(root / ".tenant.json")


def limits(root):
    try:
        return json.loads((Path(root) / ".tenant.json").read_text())
    except FileNotFoundError:
        return None


def validate(root, devices, world_size=1):
    policy = limits(root)
    if policy and devices != ["cpu"] and world_size > policy["max_gpus"]:
        raise ValueError("请求的 GPU 数量超过租户配额")


def running_limit(root, configured):
    policy = limits(root)
    if not policy:
        return configured
    maximum = policy["max_running"]
    return min(maximum, configured or maximum)


@contextmanager
def admission(root):
    # Serialize the count and reservation across both service and training workers.
    with (Path(root) / ".admission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def in_use(root):
    count = 0
    for path in (Path(root) / ".reservations").glob("*"):
        with path.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                count += 1
    return count
