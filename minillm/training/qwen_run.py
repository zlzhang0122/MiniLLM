"""Single-device Qwen training with checkpoints at optimizer boundaries."""

import hashlib
import json
import math
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.collator import batches
from ..data.dataset import records
from .dpo import margin, pairs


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


def run(model, report, out, *, resume=False, stop_after=None):
    """Return False on a requested pause. The caller exports the final model."""
    cfg = report["config"]
    opts = cfg["training"]
    root = Path(cfg["dataset"])
    stages = (["cpt"] if report["cpt"] else []) + ["sft"] + (["dpo"] if report["dpo"] else [])
    files = [root / stage / "train.jsonl" for stage in stages]
    valid = root / "sft/validation.jsonl"
    signature = dict(config=cfg, base=report["base"], stages=stages,
                     hashes=[fingerprint(p) for p in [*files, valid, root / "sft/test.jsonl"]])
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
    latest = out / "latest.pt"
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
        if log_path.exists() and log_path.stat().st_size > state["log_bytes"]:
            with log_path.open("rb+") as stream:
                stream.truncate(state["log_bytes"])
        report.update(state["report"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], model.device)

    else:
        log_path.touch(exist_ok=False)

    for index, (stage, path) in enumerate(zip(stages, files)):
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
                reference = [margin(model, pair).item() for pair in pairs(path)]

        def rows():
            if dpo:
                return zip(pairs(path), reference, strict=True)
            return records(path, stage == "sft")

        size = len(reference) if dpo else sum(1 for _ in rows())
        if not size:
            raise ValueError(f"{path} 中没有可用样本")
        per_epoch = math.ceil(size / (batch * accum))
        steps = epochs * per_epoch
        for epoch in range(offset // per_epoch, epochs):
            start = offset % per_epoch
            stream = islice(rows(), start * batch * accum, None)
            for position in range(start, per_epoch):
                model.train()
                group = list(islice(stream, batch * accum))
                if dpo:
                    count = len(group)
                    micro = group
                else:
                    examples = [model.example(row, stage == "sft") for row in group]
                    count = sum(v != -100 for _, labels in examples for v in labels)
                    micro = batches(iter(examples), batch, model.device)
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
                for a, b in micro:
                    with torch.autocast("cuda", enabled=precision != "fp32",
                                        dtype=torch.bfloat16 if precision == "bf16" else torch.float16):
                        if dpo:
                            loss = -F.logsigmoid(0.1 * (margin(model, a) - b))
                        else:
                            loss = F.cross_entropy(model(a).transpose(1, 2), b, reduction="sum")
                    scaler.scale(loss / count).backward()
                    loss_sum += loss.item()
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
                if step % eval_every == 0 or offset == steps:
                    score = validation_loss(model, valid)
                    log["validation_loss"] = score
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
                if position + 1 == per_epoch:
                    total = units = 0
                pause = step == stop_after
                if pause or step % save_every == 0 or offset == steps:
                    atomic_save(dict(signature=signature, index=index, offset=offset, step=step,
                                     total=total, units=units, report=report, best=best,
                                     log_bytes=log_path.stat().st_size,
                                     weights=params, optimizer=optimizer.state_dict(),
                                     scaler=scaler.state_dict(), reference=reference,
                                     rng=torch.get_rng_state(),
                                     cuda_rng=torch.cuda.get_rng_state(model.device) if cuda else None), latest)
                if pause:
                    return False
    return True
