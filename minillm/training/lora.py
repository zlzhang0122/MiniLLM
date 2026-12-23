"""在注意力投影和输出层上训练低秩增量。"""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankUpdate(nn.Module):
    def __init__(self, weight, rank, alpha):
        super().__init__()
        rows, cols = weight.shape
        self.scale = alpha / rank
        self.a = nn.Parameter(weight.new_empty(rank, cols))
        self.b = nn.Parameter(weight.new_zeros(rows, rank))
        nn.init.normal_(self.a, std=cols ** -0.5)

    def forward(self, weight):
        return weight + self.scale * (self.b @ self.a)


@contextmanager
def lora(model, rank, alpha):
    if rank < 1 or alpha <= 0:
        raise ValueError("rank 和 alpha 必须为正")
    original = [(p, p.requires_grad) for p in model.parameters()]
    targets = []
    for block in model.blocks:
        attn = block.self_attn
        if isinstance(attn, nn.MultiheadAttention):
            targets.append((attn, "in_proj_weight"))
        else:
            targets.extend((proj, "weight") for proj in (attn.q_proj, attn.k_proj, attn.v_proj))
    targets.append((model.head, "weight"))
    model.requires_grad_(False)
    success = False
    try:
        for module, name in targets:
            update = LowRankUpdate(getattr(module, name), rank, alpha)
            parametrize.register_parametrization(module, name, update)
        yield
        success = True
    finally:
        # 成功时合并增量，异常时丢弃，恢复普通模型的参数名。
        for module, name in targets:
            if parametrize.is_parametrized(module, name):
                parametrize.remove_parametrizations(module, name, leave_parametrized=success)
        for parameter, trainable in original:
            parameter.requires_grad_(trainable)
