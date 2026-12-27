"""Cooperative single-GPU reservations for workers sharing a jobs directory."""
import fcntl
import hashlib
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch


DEVICE_PATTERN = r"^(cpu|auto|cuda|cuda:(0|[1-9][0-9]*))$"


def candidates(request):
    if not re.fullmatch(DEVICE_PATTERN, request):
        raise ValueError("设备应为 cpu、auto、cuda 或 cuda:N")
    if request == "cpu":
        return ["cpu"]
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if request == "auto" and not count:
        return ["cpu"]
    devices = [f"cuda:{i}" for i in range(count)]
    if not devices or (request.startswith("cuda:") and request not in devices):
        raise ValueError(f"请求的 CUDA 设备不可用：{request}，可见 GPU 数量为 {count}")
    return [request] if request in devices else devices


def gpu_info(device):
    index = int(device.split(":")[1])
    props = torch.cuda.get_device_properties(index)
    # Logical ordinals can differ between workers with CUDA_VISIBLE_DEVICES.
    identity = getattr(props, "uuid", None)
    if not identity:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        identity = visible[index].strip() if index < len(visible) and visible[index].strip() else str(index)
    return dict(device=device, name=props.name, total_memory_bytes=props.total_memory,
                id=str(identity))


def lock_path(root, info):
    key = hashlib.sha256(info["id"].encode()).hexdigest()
    return Path(root).resolve() / ".devices" / key


def inventory(root):
    gpus = []
    for device in candidates("auto"):
        if device == "cpu":
            continue
        info = gpu_info(device)
        info["reserved"] = False
        try:
            with lock_path(root, info).open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except FileNotFoundError:
            pass
        except BlockingIOError:
            info["reserved"] = True
        gpus.append(info)
    return dict(cpu_threads=os.cpu_count(), cuda_available=bool(gpus), gpus=gpus)


@contextmanager
def reserve(root, request, check_cancel):
    devices = candidates(request)
    if devices == ["cpu"]:
        yield {"device": "cpu"}
        return
    gpus = [gpu_info(device) for device in devices]
    while True:
        check_cancel()
        for info in gpus:
            path = lock_path(root, info)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield info
                return
        time.sleep(0.25)
