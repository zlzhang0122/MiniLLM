from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.functional import cross_entropy

from ..data.collator import batches
from ..data.dataset import records, samples
from ..models.qwen3 import Qwen3
from .checkpoint import Paused
from .distillation import distillation_loss
from .lora import lora


def distributed_batches(dataset, batch_size, device):
    """Shard a global CPU batch, weighting local means by supervised token count."""
    world, rank = dist.get_world_size(), dist.get_rank()
    for inputs, labels in batches(dataset, batch_size * world, "cpu"):
        targets = labels[rank::world]
        count = (targets != -100).sum().item()
        # DDP averages gradients. An empty rank still participates with zero weight.
        scale = world * count / (labels != -100).sum().item()
        local = slice(rank, None, world) if count else slice(0, 1)
        yield inputs[local].to(device), labels[local].to(device), scale


class Trainer:
    def __init__(self, model, *, on_step=None, distributed=False, checkpoint=None):
        self.checkpoint = checkpoint
        self.distributed = distributed
        self.on_step = on_step
        self.model = model
        self.is_chat = False

    def pretrain(self, path, *, epochs=1, lr=None, batch_size=1, use_lora=False, rank=8, alpha=8):
        return self._fit(path, epochs, lr, batch_size, sft=False, use_lora=use_lora, rank=rank, alpha=alpha)

    def sft(self, path, *, use_lora=False, epochs=1, lr=None, batch_size=1, rank=8, alpha=8):
        loss = self._fit(path, epochs, lr, batch_size, sft=True, use_lora=use_lora, rank=rank, alpha=alpha)
        self.is_chat = True
        return loss

    def distill(self, path, teacher, *, epochs=1, lr=None, batch_size=1):
        if teacher is self.model or isinstance(teacher, Qwen3) or isinstance(self.model, Qwen3):
            raise ValueError("蒸馏需要两个独立的 MiniLLM 字节模型")
        if teacher.config.vocab_size != self.model.config.vocab_size:
            raise ValueError("教师与学生词表不一致")
        training = teacher.training
        try:
            loss = self._fit(path, epochs, lr, batch_size, sft=True, use_lora=False,
                             teacher=teacher.eval())
        finally:
            teacher.train(training)
        self.is_chat = True
        return loss

    def _fit(self, path, epochs, lr, batch_size, *, sft, use_lora, rank=8, alpha=8, teacher=None):
        if epochs < 1:
            raise ValueError("epochs 必须为正整数")
        qwen = isinstance(self.model, Qwen3)
        if lr is None:
            lr = (0.0001 if use_lora else 0.00001) if qwen else 0.003
        if qwen and use_lora:
            self.model.enable_lora(rank, alpha)
        model = self.model.train()
        device = next(model.parameters()).device
        with lora(model, rank, alpha) if use_lora and not qwen else nullcontext():
            forward = model
            if self.distributed:
                forward = torch.nn.parallel.DistributedDataParallel(
                    model, device_ids=[device.index] if device.type == "cuda" else None,
                    broadcast_buffers=False)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            start, steps, total = 1, 0, 0.0
            if self.checkpoint is not None:
                start, steps, total = self.checkpoint.restore(model, optimizer, device)
            for epoch in range(start, epochs + 1):
                if epoch != start:
                    total = steps = 0
                if qwen:
                    dataset = (model.example(r, sft) for r in records(path, sft))
                else:
                    dataset = samples(path, model.config.max_length, sft)
                if steps:
                    world = dist.get_world_size() if self.distributed else 1
                    dataset = islice(dataset, steps * batch_size * world, None)
                if self.distributed:
                    microbatches = distributed_batches(dataset, batch_size, device)
                else:
                    microbatches = ((x, y, 1) for x, y in batches(dataset, batch_size, device))
                for inputs, labels, scale in microbatches:
                    optimizer.zero_grad(set_to_none=True)
                    logits = forward(inputs)
                    if teacher is None:
                        loss = cross_entropy(logits.transpose(1, 2), labels)
                    else:
                        with torch.no_grad():
                            targets = teacher(inputs)
                        loss = distillation_loss(logits, targets, labels)
                    if self.distributed:
                        loss = loss * scale
                        metric = loss.detach().clone()
                        dist.all_reduce(metric)
                        metric /= dist.get_world_size()
                    else:
                        metric = loss
                    loss.backward()
                    optimizer.step()
                    self.step_loss = metric.item()
                    total += self.step_loss
                    steps += 1
                    if self.checkpoint is not None:
                        self.checkpoint.update(model, optimizer, device, epoch, steps, total)
                    if self.on_step is not None:
                        self.on_step(epoch, steps, total / steps)
                    if self.checkpoint is not None and self.checkpoint.pausing:
                        raise Paused
                if not steps:
                    raise ValueError(f"{path} 中没有可用的训练样本")
        return total / steps

    def dpo(self, path, *, epochs=1, lr=1e-5, beta=0.1, rank=8, alpha=16):
        from .dpo import fit_dpo

        if not isinstance(self.model, Qwen3):
            raise ValueError("DPO 当前仅支持 Qwen3")
        if not hasattr(self.model.net, "peft_config"):
            self.model.enable_lora(rank, alpha)
        return fit_dpo(self.model, path, epochs=epochs, lr=lr, beta=beta)

    def save(self, path):
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        if isinstance(self.model, Qwen3):
            return self.model.save(folder)
        config = yaml.safe_dump(vars(self.model.config))
        (folder / "config.yaml").write_text(config, encoding="utf-8")
        torch.save({"weights": self.model.state_dict(), "is_chat": self.is_chat},
                   folder / "model.pt")
