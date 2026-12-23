import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        dims = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        self.register_buffer("inv_freq", 1 / config.rope_theta ** (dims / config.head_dim),
                             persistent=False)

    def forward(self, positions, dtype):
        angles = torch.outer(positions.float(), self.inv_freq.float())
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin
