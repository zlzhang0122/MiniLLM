"""Axial rotary embeddings for video patch sequences."""
import torch
from torch import nn
from torch.nn import functional as F


class Rotary3D(nn.Module):
    def __init__(self, grid, head_dim):
        super().__init__()
        if head_dim < 6 or head_dim % 2:
            raise ValueError("3D RoPE needs an even head dimension of at least 6")
        # Conv3d flatten order: frame, patch row, patch column (fastest).
        coords = torch.cartesian_prod(*(torch.arange(n) for n in grid))
        spatial = head_dim // 6
        pairs = (head_dim // 2 - 2 * spatial, spatial, spatial)
        angles = []
        for axis, count in enumerate(pairs):
            freq = 10000.0 ** (-torch.arange(count, dtype=torch.float32) / count)
            angles.append(coords[:, axis, None] * freq)
        phase = torch.cat(angles, dim=-1)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, x):
        even, odd = x[..., ::2], x[..., 1::2]
        cos, sin = self.cos.to(x.dtype), self.sin.to(x.dtype)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class RotaryAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, rope):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(rope(q), rope(k), v)
        return self.out(h.transpose(1, 2).reshape_as(x))
