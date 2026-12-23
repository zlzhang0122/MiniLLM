from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from torch.nn.functional import cross_entropy

from ..data.collator import batches
from ..data.dataset import records, samples
from ..models.qwen3 import Qwen3
from .lora import lora


class Trainer:
    def __init__(self, model):
        self.model = model
        self.is_chat = False

    def pretrain(self, path, *, epochs=1, lr=None, batch_size=1, use_lora=False, rank=8, alpha=8):
        return self._fit(path, epochs, lr, batch_size, sft=False, use_lora=use_lora, rank=rank, alpha=alpha)

    def sft(self, path, *, use_lora=False, epochs=1, lr=None, batch_size=1, rank=8, alpha=8):
        loss = self._fit(path, epochs, lr, batch_size, sft=True, use_lora=use_lora, rank=rank, alpha=alpha)
        self.is_chat = True
        return loss

    def _fit(self, path, epochs, lr, batch_size, *, sft, use_lora, rank=8, alpha=8):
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
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            for _ in range(epochs):
                total = steps = 0
                if qwen:
                    dataset = (model.example(r, sft) for r in records(path, sft))
                else:
                    dataset = samples(path, model.config.max_length, sft)
                for inputs, labels in batches(dataset, batch_size, device):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(inputs)
                    loss = cross_entropy(logits.transpose(1, 2), labels)
                    loss.backward()
                    optimizer.step()
                    total += loss.item()
                    steps += 1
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
