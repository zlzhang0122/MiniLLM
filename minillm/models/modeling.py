import torch
from torch import nn

from ..tokenizer.tokenizer import VOCAB_SIZE
from .configuration import ModelConfig


class MiniLM(nn.Module):
    """自回归语言模型，输入 [batch, length]，输出各位置的下一字节分数。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.tokens = nn.Embedding(VOCAB_SIZE, width)
        self.positions = nn.Embedding(config.max_length, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, config.num_heads, 4 * width, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(config.num_layers)
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, VOCAB_SIZE, bias=False)

    def forward(self, ids):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        mask = positions[None, :] > positions[:, None]
        for block in self.blocks:
            x = block(x, src_mask=mask, is_causal=True)
        return self.head(self.norm(x))


class AutoModel:
    @classmethod
    def from_config(cls, path) -> MiniLM:
        return MiniLM(ModelConfig.load(path))
