"""External DDP entry point for a fixed-size cluster with shared POSIX storage."""
import argparse
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from . import cli, jobs
from .training.checkpoint import Paused


def participate(folder, state, digest):
    rank = dist.get_rank()
    if rank:
        state = jobs.read_status(folder)
    spec = state["plan"]
    device = "cuda" if dist.get_backend() == "nccl" else "cpu"
    if (spec["directory"] != str(folder) or state["status"] != "running"
            or spec["world_size"] != dist.get_world_size() or spec["device"] != device
            or spec["local_world_size"] != int(os.environ["LOCAL_WORLD_SIZE"])
            or jobs.plan_digest(spec) != state["plan_hash"] or state["plan_hash"] != digest):
        raise ValueError("训练计划与 torchrun 环境不符")
    try:
        loss = jobs.train_rank(rank, folder, state)
    except Paused:
        dist.barrier()
        if not rank:
            raise
        return
    dist.barrier()
    return loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=["train", "distill", "resume"])
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    options, rest = parser.parse_known_args(argv)
    _, commands = cli.build()
    command = "job resume" if options.action == "resume" else options.action + " submit"
    args = commands[command].parse_args(rest)
    if getattr(args, "dry_run", False) or getattr(args, "priority", 0) or getattr(args, "world_size", 1) != 1:
        parser.error("torchrun 负责进程布局，请勿指定 --world-size、--priority 或 --dry-run")
    args.device = options.device
    args.wait = True
    return args


def elastic_session():
    limit = int(os.environ.get("TORCHELASTIC_MAX_RESTARTS", 0))
    if not limit:
        return None
    run_id = os.environ.get("TORCHELASTIC_RUN_ID")
    count = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0))
    if not run_id or run_id == "none" or not 0 <= count <= limit:
        raise ValueError("自动恢复需要有效的重启计数和本次启动独有的 --rdzv-id 或 --standalone")
    return dict(run_id=run_id, restart_count=count, max_restarts=limit)


def main():
    args = parse_args()
    args.world_size = int(os.environ.get("WORLD_SIZE", 1))
    args.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    if args.world_size < 2 or args.local_world_size < 1 or args.world_size % args.local_world_size:
        raise ValueError("需要 torchrun 启动至少两个进程，各节点进程数相同")
    args.elastic = elastic_session()
    folder = jobs.job_dir(args.jobs_dir, args.job_id)
    if args.device == "cuda":
        if torch.cuda.device_count() < args.local_world_size:
            raise ValueError("当前节点 GPU 数量不足")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    backend = "nccl" if args.device == "cuda" else "gloo"
    timeout = timedelta(minutes=30)
    if args.elastic:
        # A launcher can keep its TCPStore alive across worker restarts. Never
        # let a fresh process group discover addresses from a previous attempt.
        store, rank, world = next(dist.rendezvous("env://", timeout=timeout))
        prefix = f"minillm/{args.elastic['run_id']}/{args.elastic['restart_count']}"
        dist.init_process_group(backend, store=dist.PrefixStore(prefix, store),
                                rank=rank, world_size=world, timeout=timeout)
    else:
        dist.init_process_group(backend, timeout=timeout)
    try:
        # Release waiting peers even if rank zero fails validation or is cancelled during staging.
        signal = torch.zeros(33, dtype=torch.uint8, device=args.device)

        def start(directory, state):
            signal[1:] = torch.tensor(list(bytes.fromhex(state["plan_hash"])), dtype=torch.uint8)
            signal[0] = 1
            dist.broadcast(signal, src=0)
            return participate(directory, state, state["plan_hash"])

        if dist.get_rank() == 0:
            try:
                handler = args.handler
                if args.elastic and args.elastic["restart_count"] and folder.exists():
                    handler = jobs.resume
                state = handler(args, external=start)
                print(json.dumps(state, ensure_ascii=False))
            finally:
                if not signal[0].item():
                    dist.broadcast(signal, src=0)
        else:
            dist.broadcast(signal, src=0)
            if signal[0].item():
                participate(folder, None, bytes(signal[1:].tolist()).hex())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
