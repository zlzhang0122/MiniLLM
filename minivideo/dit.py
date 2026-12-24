import torch
from torch import nn

from .rope_3d import Rotary3D, RotaryAttention
from .text import TextEncoder


class Block(nn.Module):
    def __init__(self, width, heads, text=False, rope=False):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = (RotaryAttention(width, heads) if rope else
                     nn.MultiheadAttention(width, heads, batch_first=True))
        if text:
            self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x, condition, context=None, rope=None):
        a, b, gate, c, d, scale = self.mod(condition[:, None]).chunk(6, -1)
        h = self.norm(x) * (1 + a) + b
        attended = self.attn(h, rope) if rope is not None else self.attn(h, h, h, need_weights=False)[0]
        x = x + gate * attended
        if context is not None:
            tokens, mask = context
            x = x + self.cross(self.norm(x), tokens, tokens, key_padding_mask=mask,
                               need_weights=False)[0]
        return x + scale * self.mlp(self.norm(x) * (1 + c) + d)


class VideoDiT(nn.Module):
    """Set classes=None for text conditioning. Input: [batch, channels, frames, height, width]."""

    def __init__(self, shape=(1, 4, 8, 8), patch=4, width=64, heads=4, depth=2, classes=2,
                 rope=False):
        super().__init__()
        channels, frames, height, width_px = shape
        if patch < 1 or height % patch or width_px % patch:
            raise ValueError("patch must divide both spatial dimensions")
        self.shape = tuple(shape)
        self.patch = patch
        tokens = frames * (height // patch) * (width_px // patch)
        self.embed = nn.Conv3d(channels, width, (1, patch, patch), stride=(1, patch, patch))
        if heads < 1 or width % heads:
            raise ValueError("heads must be positive and divide width")
        grid = (frames, height // patch, width_px // patch)
        self.rope = Rotary3D(grid, width // heads) if rope else None
        self.pos = nn.Parameter(torch.randn(1, tokens, width) * 0.1)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.text = TextEncoder(width, heads) if classes is None else None
        if self.text is None:
            self.label = nn.Embedding(classes, width)
        self.blocks = nn.ModuleList(
            Block(width, heads, text=self.text is not None, rope=rope) for _ in range(depth)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels * patch**2))

    def forward(self, video, t, labels):
        batch = video.size(0)
        if video.shape[1:] != self.shape or t.shape != (batch,) or labels.size(0) != batch:
            raise ValueError("expected videos matching model shape and one time and label per video")
        x = self.embed(video).flatten(2).transpose(1, 2)
        x = x + self.pos
        condition = self.time(t[:, None])
        context = None
        if self.text is None:
            if labels.ndim != 1:
                raise ValueError("expected one class per video")
            condition = condition + self.label(labels)
        else:
            if labels.ndim != 2:
                raise ValueError("expected padded token IDs")
            context = self.text(labels)
        for block in self.blocks:
            x = block(x, condition, context, self.rope)
        channels, frames, height, width = self.shape
        p = self.patch
        pixels = self.out(x).reshape(batch, frames, height // p, width // p, channels, p, p)
        return pixels.permute(0, 4, 1, 2, 5, 3, 6).reshape_as(video)
