"""小数据集 DPO，更新前缓存参考模型的回答对数概率差。"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..data.collator import batches


def pairs(path):
    root = Path(path)
    files = sorted(root.rglob("*.jsonl")) if root.is_dir() else [root]
    for file in files:
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt, chosen, rejected = (row[k].strip() for k in ("prompt", "chosen", "rejected"))
                if not all((prompt, chosen, rejected)) or chosen == rejected:
                    raise ValueError("偏好对不能为空或完全相同")
                yield (prompt, chosen), (prompt, rejected)


def margin(model, pair, *, forward=None):
    data = (model.example(record, True) for record in pair)
    x, y = next(batches(data, 2, model.device))
    logits = model(x) if forward is None else forward(x)
    nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").sum(1)
    return nll[1] - nll[0]


def fit_dpo(model, path, *, epochs=1, lr=1e-5, beta=0.1):
    if epochs < 1 or beta <= 0:
        raise ValueError("epochs 和 beta 必须为正")
    model.eval()
    with torch.no_grad():
        reference = [(pair, margin(model, pair).item()) for pair in pairs(path)]
    if not reference:
        raise ValueError("缺少偏好对")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(epochs):
        total = 0
        for pair, frozen in reference:
            optimizer.zero_grad(set_to_none=True)
            loss = -F.logsigmoid(beta * (margin(model, pair) - frozen))
            loss.backward()
            optimizer.step()
            total += loss.item()
    return total / len(reference)
