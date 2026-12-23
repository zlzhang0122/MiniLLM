from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from torch.nn.functional import cross_entropy

from ..data.dataset import samples
from .lora import lora


class Trainer:
    def __init__(self, model):
        self.model = model
        self.is_chat = False

    def pretrain(self, path, *, epochs=1, lr=0.003):
        return self._fit(path, epochs, lr, sft=False, use_lora=False)

    def sft(self, path, *, use_lora=False, epochs=1, lr=0.003):
        loss = self._fit(path, epochs, lr, sft=True, use_lora=use_lora)
        self.is_chat = True
        return loss

    def _fit(self, path, epochs, lr, *, sft, use_lora):
        if epochs < 1:
            raise ValueError("epochs 必须为正整数")
        model = self.model.train()
        device = next(model.parameters()).device
        with lora(model) if use_lora else nullcontext():
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            for _ in range(epochs):
                total = steps = 0
                for inputs, labels in samples(path, model.config.max_length, sft):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(torch.tensor([inputs], device=device))
                    loss = cross_entropy(logits[0], torch.tensor(labels, device=device))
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
