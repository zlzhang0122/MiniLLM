import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x, condition):
        a, b, gate, c, d, scale = self.mod(condition[:, None]).chunk(6, -1)
        h = self.norm(x) * (1 + a) + b
        x = x + gate * self.attn(h, h, h, need_weights=False)[0]
        return x + scale * self.mlp(self.norm(x) * (1 + c) + d)


class VideoDiT(nn.Module):
    """Class-conditioned velocity model for [batch, channels, frames, height, width]."""

    def __init__(self, shape=(1, 4, 8, 8), patch=4, width=64, heads=4, depth=2, classes=2):
        super().__init__()
        channels, frames, height, width_px = shape
        if patch < 1 or height % patch or width_px % patch:
            raise ValueError("patch must divide both spatial dimensions")
        self.shape = tuple(shape)
        self.patch = patch
        tokens = frames * (height // patch) * (width_px // patch)
        self.embed = nn.Conv3d(channels, width, (1, patch, patch), stride=(1, patch, patch))
        self.pos = nn.Parameter(torch.randn(1, tokens, width) * 0.1)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.label = nn.Embedding(classes, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels * patch**2))

    def forward(self, video, t, labels):
        batch = video.size(0)
        if video.shape[1:] != self.shape or t.shape != (batch,) or labels.shape != (batch,):
            raise ValueError("expected videos matching model shape and one time and label per video")
        x = self.embed(video).flatten(2).transpose(1, 2) + self.pos
        condition = self.time(t[:, None]) + self.label(labels)
        for block in self.blocks:
            x = block(x, condition)
        channels, frames, height, width = self.shape
        p = self.patch
        pixels = self.out(x).reshape(batch, frames, height // p, width // p, channels, p, p)
        return pixels.permute(0, 4, 1, 2, 5, 3, 6).reshape_as(video)
