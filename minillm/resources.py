"""Cooperative GPU reservations for workers sharing a jobs directory."""
import fcntl
import hashlib
import os
import re
import time
from contextlib import ExitStack, contextmanager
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


def reserved(root, info):
    try:
        with lock_path(root, info).open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def inventory(root):
    gpus = []
    for device in candidates("auto"):
        if device == "cpu":
            continue
        info = gpu_info(device)
        info["reserved"] = reserved(root, info)
        gpus.append(info)
    return dict(cpu_threads=os.cpu_count(), cuda_available=bool(gpus), gpus=gpus)


def training_devices(request, world_size):
    devices = candidates(request)
    if world_size == 1:
        return devices
    if world_size < 1:
        raise ValueError("进程数必须为正整数")
    if devices == ["cpu"]:
        if not torch.distributed.is_gloo_available():
            raise ValueError("多进程 CPU 训练需要 Gloo")
    else:
        if world_size > len(devices):
            raise ValueError("可选 GPU 数量不足，请用 cuda 并检查可见设备数量")
        if not torch.distributed.is_nccl_available():
            raise ValueError("多 GPU 训练需要 NCCL")
    return devices


def training_gpus(request, world_size):
    return [gpu_info(device) for device in training_devices(request, world_size) if device != "cpu"]


def try_reserve(root, gpus, world_size, locks):
    """Try once. The caller closes the stack on partial allocation or completion."""
    if not gpus:
        return ({"device": "cpu"} if world_size == 1 else
                {"backend": "gloo", "devices": ["cpu"] * world_size})
    selected = []
    for info in gpus:
        path = lock_path(root, info)
        path.parent.mkdir(exist_ok=True, parents=True)
        lock = locks.enter_context(path.open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        selected.append(info)
        if len(selected) == world_size:
            if world_size == 1:
                return info
            return dict(backend="nccl", devices=[gpu["device"] for gpu in selected], gpus=selected)
    return None


@contextmanager
def reserve(root, request, check_cancel, world_size=1):
    gpus = training_gpus(request, world_size)
    while True:
        check_cancel()
        with ExitStack() as locks:
            allocation = try_reserve(root, gpus, world_size, locks)
            if allocation:
                yield allocation
                return
        time.sleep(0.25)
