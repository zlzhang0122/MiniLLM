from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from torch.nn.functional import cross_entropy

from ..data.collator import batches
from ..data.dataset import samples
from .lora import lora


class Trainer:
    def __init__(self, model):
        self.model = model
        self.is_chat = False

    def pretrain(self, path, *, epochs=1, lr=0.003, batch_size=1):
        return self._fit(path, epochs, lr, batch_size, sft=False, use_lora=False)

    def sft(self, path, *, use_lora=False, epochs=1, lr=0.003, batch_size=1, rank=8, alpha=8):
        loss = self._fit(path, epochs, lr, batch_size, sft=True, use_lora=use_lora, rank=rank, alpha=alpha)
        self.is_chat = True
        return loss

    def _fit(self, path, epochs, lr, batch_size, *, sft, use_lora, rank=8, alpha=8):
        if epochs < 1:
            raise ValueError("epochs 必须为正整数")
        model = self.model.train()
        device = next(model.parameters()).device
        with lora(model, rank, alpha) if use_lora else nullcontext():
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            for _ in range(epochs):
                total = steps = 0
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

    def save(self, path):
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        config = yaml.safe_dump(vars(self.model.config))
        (folder / "config.yaml").write_text(config, encoding="utf-8")
        torch.save({"weights": self.model.state_dict(), "is_chat": self.is_chat},
                   folder / "model.pt")
