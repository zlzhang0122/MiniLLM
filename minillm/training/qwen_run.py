"""Single-device and distributed Qwen training with checkpoints at optimizer boundaries."""

import hashlib
import json
import math
from contextlib import ExitStack, nullcontext
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..data.collator import batches
from ..data.dataset import records
from ..data.snapshots import digest
from ..data.shards import Shards, build_index
from .dpo import margin


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def validation_loss(model, path):
    model.eval()
    total = count = 0
    data = (model.example(row, True) for row in records(path, True))
    for x, y in batches(data, 1, model.device):
        total += F.cross_entropy(model(x).transpose(1, 2), y, reduction="sum").item()
        count += (y != -100).sum().item()
    if not count or not math.isfinite(total):
        raise ValueError("验证集为空或损失非有限")
    return total / count


def run(model, report, out, *, resume=False, stop_after=None, tensorboard=False, job=None):
    """Return False on a requested pause. The caller exports the final model."""
    with ExitStack() as stack:
        writer = None
        if tensorboard and (not dist.is_initialized() or dist.get_rank() == 0):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError("请先安装 tensorboard，或去掉 --tensorboard") from error

            def writer(step):
                return stack.enter_context(SummaryWriter(
                    log_dir=str(out / "tensorboard"), flush_secs=5,
                    purge_step=step + 1 if resume else None))

        return _train(model, report, out, resume, stop_after, writer, job)


def _train(model, report, out, resume, stop_after, open_writer, job):
    cfg = report["config"]
    opts = cfg["training"]
    root = Path(cfg["dataset"])
    stages = (["cpt"] if report["cpt"] else []) + ["sft"] + (["dpo"] if report["dpo"] else [])
    if report.get("cpt_only"):
        stages = ["cpt"]
    elif "incremental" in report:
        stages = report["incremental"]["stages"]
    valid = root / "sft/validation.jsonl"
    shuffle = opts.get("shuffle_buffer", 0)
    if type(shuffle) is not int or shuffle < 0:
        raise ValueError("shuffle_buffer 必须为非负整数")
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if world > 1 else 0
    paths = [out / f"{stage}.idx" for stage in stages]
    metadata = [None, None]
    if rank == 0:
        metadata[0] = [build_index(root / stage, path) for stage, path in zip(stages, paths)]
        metadata[1] = [fingerprint(valid)]
        if not report.get("validation_only"):
            metadata[1].append(fingerprint(root / "sft/test.jsonl"))
    if world > 1:
        dist.broadcast_object_list(metadata, src=0)
    datasets = [Shards(root / stage, path, shards)
                for stage, path, shards in zip(stages, paths, metadata[0])]
    signature = dict(config=cfg, base=report["base"], stages=stages,
                     hashes=[data.signature for data in datasets] + metadata[1])
    files = {f"{stage}/{name}": dict(rows=count, sha256=sha)
             for stage, shards in zip(stages, metadata[0]) for name, count, sha in shards}
    for split, sha in zip(("validation", "test"), metadata[1]):
        files[f"sft/{split}.jsonl"] = dict(sha256=sha)
    report["dataset"] = dict(version=digest(files), files=files)
    if "snapshot" in report:
        signature["snapshot"] = report["snapshot"]
    if "incremental" in report:
        signature["incremental"] = report["incremental"]
    if world > 1:
        signature["world_size"] = world
        report["world_size"] = world
    accum = opts.get("gradient_accumulation_steps", 1)
    save_every = opts.get("save_steps", 100)
    eval_every = opts.get("eval_steps", 100)
    warmup = opts.get("warmup_steps", 0)
    clip = opts.get("max_grad_norm", 1.0)
    schedule = opts.get("scheduler", "constant")
    precision = opts.get("precision", "fp32")
    cuda = torch.device(model.device).type == "cuda"
    if min(accum, save_every, eval_every, opts["epochs"], opts["batch_size"]) < 1 or warmup < 0 or clip <= 0:
        raise ValueError("训练步数、批大小和梯度上限必须为正，预热步数不能为负")
    if schedule not in ("constant", "cosine") or precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("未知的 scheduler 或 precision")
    if precision != "fp32" and not cuda:
        raise ValueError("混合精度需要 CUDA")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("当前 GPU 不支持 BF16")
    if opts["use_lora"]:
        model.enable_lora(opts["rank"], opts["alpha"])
    elif report["dpo"]:
        raise ValueError("DPO 需要 use_lora: true")
    if opts.get("gradient_checkpointing"):
        model.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    forward = model
    if world > 1:
        forward = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[torch.cuda.current_device()] if cuda else None,
            broadcast_buffers=False)
    latest = job.restore_path() if job and resume else out / "latest.pt"
    state = torch.load(latest, map_location="cpu", mmap=True, weights_only=True) if resume else None
    log_path = out / "train.jsonl"
    step = 0
    best = None
    if state:
        if state["signature"] != signature or params.keys() != state["weights"].keys():
            raise ValueError("配置、训练阶段或数据已变化，无法恢复")
        model.load_state_dict(state["weights"], strict=False)
        step, best = state["step"], state["best"]
        if stop_after is not None and stop_after <= step:
            raise ValueError("--stop-after 必须大于已完成步数")
        if rank == 0 and log_path.exists() and log_path.stat().st_size > state["log_bytes"]:
            with log_path.open("rb+") as stream:
                stream.truncate(state["log_bytes"])
        report.update(state["report"])
        local = state["rank_rng"][rank] if world > 1 else state
        torch.set_rng_state(local["rng"])
        if cuda:
            torch.cuda.set_rng_state(local["cuda_rng"], model.device)

    elif rank == 0:
        log_path.touch(exist_ok=False)

    writer = open_writer(step) if open_writer else None
    for index, (stage, dataset) in enumerate(zip(stages, datasets)):
        if state and index < state["index"]:
            continue
        dpo = stage == "dpo"
        batch = 1 if dpo else opts["batch_size"]
        epochs = 1 if dpo else opts["epochs"]
        rate = 1e-5 if dpo else opts["lr"]
        optimizer = torch.optim.AdamW(params.values(), lr=rate)
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        offset = total = units = 0
        reference = None
        if state:
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            offset, total, units = state["offset"], state["total"], state["units"]
            reference = state["reference"]
            state = None
        elif dpo:
            model.eval()
            with torch.no_grad():
                reference = [margin(model, pair).item() for pair in dataset.rows(stage)]

        size = dataset.size
        group_size = batch * accum * world
        per_epoch = math.ceil(size / group_size)
        steps = epochs * per_epoch
        stage_start = perf_counter()
        initial_offset = offset
        for epoch in range(offset // per_epoch, epochs):
            start = offset % per_epoch
            sampling = dict(epoch=epoch, seed=cfg.get("seed", 0), shuffle_buffer=shuffle,
                            world=world, reference=reference)
            stream = dataset.rows(stage, start=start * group_size, rank=rank, **sampling)
            for position in range(start, per_epoch):
                if writer:
                    started = perf_counter()
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(model.device)
                forward.train()
                group_count = min(group_size, size - position * group_size)
                shard = list(islice(stream, batch * accum))
                # Empty ranks run a zero-weight backward to join the last reduction.
                local_rows = shard or [next(dataset.rows(stage, start=position * group_size, **sampling))]
                if dpo:
                    count = len(shard)
                    micro = iter(local_rows)
                else:
                    examples = [model.example(row, stage == "sft") for row in local_rows]
                    count = sum(v != -100 for _, labels in examples for v in labels) if shard else 0
                    micro = batches(iter(examples), batch, model.device)
                if world > 1:
                    global_count = torch.tensor(count, device=model.device)
                    dist.all_reduce(global_count)
                    count = global_count.item()
                if not count:
                    raise ValueError("没有可训练的 token")
                factor = 1.0
                if offset < warmup:
                    factor = (offset + 1) / warmup
                elif schedule == "cosine":
                    factor = (1 + math.cos(math.pi * (offset - warmup) / (steps - warmup))) / 2
                optimizer.param_groups[0]["lr"] = lr = rate * factor
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0
                num_batches = math.ceil(len(local_rows) / batch)
                for number, (a, b) in enumerate(micro, 1):
                    defer = world > 1 and number < num_batches
                    sync = forward.no_sync() if defer else nullcontext()
                    with sync:
                        with torch.autocast("cuda", enabled=precision != "fp32",
                                            dtype=torch.bfloat16 if precision == "bf16" else torch.float16):
                            if dpo:
                                loss = -F.logsigmoid(0.1 * (margin(model, a, forward=forward) - b))
                            else:
                                loss = F.cross_entropy(forward(a).transpose(1, 2), b, reduction="sum")
                        # DDP averages gradients across ranks.
                        scaler.scale(loss * (world if shard else 0) / count).backward()
                    if shard:
                        loss_sum += loss.item()
                if world > 1:
                    reduced = torch.tensor(loss_sum, dtype=torch.float64, device=model.device)
                    dist.all_reduce(reduced)
                    loss_sum = reduced.item()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(params.values(), clip, error_if_nonfinite=not scaler.is_enabled())
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped = scaler.get_scale() < old_scale
                step += 1
                offset += 1
                total += loss_sum
                units += count
                log = dict(stage=stage, epoch=epoch + 1, step=step, loss=loss_sum / count,
                           lr=lr, grad_norm=norm.item(), skipped=skipped)
                if rank == 0:
                    if writer:
                        if cuda:
                            torch.cuda.synchronize(model.device)
                        now = perf_counter()
                        seconds = max(now - started, 1e-9)
                        mean_time = (now - stage_start) / (offset - initial_offset)
                        writer.add_scalar(f"{stage}/loss", log["loss"], step)
                        for key in ("lr", "grad_norm", "skipped"):
                            writer.add_scalar(f"train/{key}", log[key], step)
                        writer.add_scalar("speed/samples_per_sec", group_count / seconds, step)
                        unit = "pairs" if dpo else "tokens"
                        writer.add_scalar(f"speed/{unit}_per_sec", count / seconds, step)
                        writer.add_scalar("progress/stage_eta_seconds", mean_time * (steps - offset), step)
                        writer.add_scalar("progress/epoch", epoch + 1, step)
                        if cuda:
                            peak = torch.cuda.max_memory_allocated(model.device)
                            writer.add_scalar("memory/rank0_peak_mib", peak / 2**20, step)
                    if step % eval_every == 0 or offset == steps:
                        score = validation_loss(model, valid)
                        log["validation_loss"] = score
                        if writer:
                            writer.add_scalar("validation/answer_loss", score, step)
                        if best is None or score < best["loss"]:
                            best = dict(loss=score, stage=stage, step=step,
                                        weights={k: p.detach().cpu().clone() for k, p in params.items()})
                            report["best"] = dict(loss=score, stage=stage, step=step)
                    print(json.dumps(log), flush=True)
                    with log_path.open("a") as stream_log:
                        stream_log.write(json.dumps(log) + "\n")
                key = "train_loss" if stage == "sft" else stage + "_loss"
                report[key] = total / units
                report["step"] = step
                pause = step == stop_after
                if job:
                    pause = job.update(log, position + 1, per_epoch, total / units, group_count)
                if position + 1 == per_epoch:
                    total = units = 0
                if pause or step % save_every == 0 or offset == steps:
                    rng = dict(rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state(model.device) if cuda else None)
                    if world > 1:
                        states = [None] * world
                        dist.all_gather_object(states, rng)
                        rng = dict(rank_rng=states)
                    if rank == 0:
                        if writer:
                            writer.flush()
                        atomic_save(dict(signature=signature, index=index, offset=offset, step=step,
                                         total=total, units=units, report=report, best=best,
                                         log_bytes=log_path.stat().st_size,
                                         weights=params, optimizer=optimizer.state_dict(),
                                         scaler=scaler.state_dict(), reference=reference,
                                         **rng), job.path(step) if job else latest)
                        if job:
                            job.saved(step, pause)
                    if world > 1:
                        dist.barrier()
                if pause:
                    return False
    return True
