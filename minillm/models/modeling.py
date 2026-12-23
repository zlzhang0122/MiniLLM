import torch
from torch import nn

from .attention import CausalAttention
from .configuration import ModelConfig
from .embedding import RotaryEmbedding
from .mlp import SwiGLU
from .normalization import RMSNorm
from .weight_loader import load_hf_weights


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = CausalAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, rotary, mask, past=None):
        delta, present = self.self_attn(self.input_layernorm(x), rotary, mask, past)
        x = x + delta
        return x + self.mlp(self.post_attention_layernorm(x)), present


class MiniLLM(nn.Module):
    """LLaMA 风格的因果语言模型，默认返回 [batch, length, vocab] 张量。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(config)
        self.blocks = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def load_hf_weights(self, state_dict):
        return load_hf_weights(self, state_dict)

    def forward(self, ids, *, cache=None, batch_cache=None):
        if batch_cache is not None:
            return self._paged_forward(ids, batch_cache)
        offset = cache[0][0].size(2) if cache else 0
        end = offset + ids.size(1)
        if end > self.config.max_length:
            raise ValueError("输入及缓存长度超过 max_length")
        positions = torch.arange(offset, end, device=ids.device)
        mask = torch.arange(end, device=ids.device) > positions[:, None]
        x = self.tokens(ids)
        rotary = self.rotary(positions, x.dtype)
        updated = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, rotary, mask, cache[i] if cache else None)
            if cache is not None:
                updated.append(present)
        if cache is not None:
            cache[:] = updated
            x = x[:, -1:]
        return self.head(self.norm(x))

    def _paged_forward(self, ids, cache):
        x = self.tokens(ids)
        cos, sin = self.rotary(cache.positions.flatten(), x.dtype)
        shape = (ids.size(0), 1, ids.size(1), -1)
        rotary = (cos.view(shape), sin.view(shape))
        for i, block in enumerate(self.blocks):
            def update(k, v, layer=i):
                return cache.update(k, v, layer)
            x, _ = block(x, rotary, cache.mask, update)
        return self.head(self.norm(x[:, -1]))


class AutoModel:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        from .qwen3 import Qwen3
        return Qwen3(path, **kwargs)

    @classmethod
    def from_config(cls, path, *, checkpoint=False):
        from .registry import MODELS

        config = path if isinstance(path, ModelConfig) else ModelConfig.load(path, checkpoint=checkpoint)
        if config.architecture not in MODELS:
            raise ValueError(f"未知模型架构 {config.architecture}")
        return MODELS[config.architecture](config)
