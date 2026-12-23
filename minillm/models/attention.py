import torch
from torch import nn

from .embedding import rotate


class CausalAttention(nn.Module):
    """相邻的多个查询头共享一个 KV 头，缓存仅保存未展开的 K/V。"""

    def __init__(self, config):
        super().__init__()
        self.dim = config.head_dim
        self.groups = config.num_heads // config.num_kv_heads
        width = config.hidden_size
        kv_width = self.dim * config.num_kv_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, rotary, mask, past=None):
        batch, length, width = x.shape

        def split_heads(tensor):
            return tensor.view(batch, length, -1, self.dim).transpose(1, 2)

        q = rotate(split_heads(self.q_proj(x)), *rotary)
        k = rotate(split_heads(self.k_proj(x)), *rotary)
        v = split_heads(self.v_proj(x))
        if callable(past):
            k, v = past(k, v)
        elif past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        keys = k.repeat_interleave(self.groups, dim=1)
        values = v.repeat_interleave(self.groups, dim=1)
        scores = (q @ keys.transpose(-1, -2)) * self.dim ** -0.5
        scores = scores.masked_fill(mask, -torch.inf)
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
        context = (weights @ values).transpose(1, 2).reshape(batch, length, width)
        return self.o_proj(context), (k, v)
