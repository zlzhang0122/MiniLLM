"""Character-level conditioning for the small Chinese motion corpus."""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

VOCAB = "白色小方块向往左右移动滑行"


def tokenize(prompts):
    if isinstance(prompts, str) or not prompts:
        raise ValueError("expected a nonempty batch of prompts")
    rows = []
    for prompt in prompts:
        if not prompt or any(c not in VOCAB for c in prompt):
            raise ValueError(f"expected characters from {VOCAB}")
        rows.append(torch.tensor([VOCAB.index(c) + 1 for c in prompt]))
    return pad_sequence(rows, batch_first=True)


class TextEncoder(nn.Module):
    def __init__(self, width, heads, max_length=32):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB) + 1, width, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(max_length, width) * 0.02)
        self.layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0, batch_first=True
        )

    def forward(self, ids):
        mask = ids.eq(0)
        if ids.size(1) > len(self.pos) or mask.all(dim=1).any():
            raise ValueError("empty or overlong prompt")
        x = self.embed(ids) + self.pos[:ids.size(1)]
        return self.layer(x, src_key_padding_mask=mask), mask
