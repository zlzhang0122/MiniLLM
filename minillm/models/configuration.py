from dataclasses import dataclass
from pathlib import Path

import yaml

from ..tokenizer.tokenizer import VOCAB_SIZE


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 64
    num_heads: int = 4
    num_layers: int = 2
    max_length: int = 256
    architecture: str = "llama"
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    vocab_size: int = VOCAB_SIZE
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.num_kv_heads is None:
            object.__setattr__(self, "num_kv_heads", self.num_heads)
        if self.intermediate_size is None:
            object.__setattr__(self, "intermediate_size", 4 * self.hidden_size)
        dims = (self.hidden_size, self.num_heads, self.num_layers, self.max_length,
                self.num_kv_heads, self.intermediate_size, self.vocab_size)
        if any(type(v) is not int or v < 1 for v in dims):
            raise ValueError("模型维度必须是正整数")
        if self.hidden_size % self.num_heads or self.num_heads % self.num_kv_heads:
            raise ValueError("hidden_size、num_heads、num_kv_heads 必须依次整除")
        if self.architecture == "llama" and self.head_dim % 2:
            raise ValueError("RoPE 需要偶数维度的注意力头")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("rms_norm_eps 和 rope_theta 必须为正")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_heads

    @classmethod
    def from_hf(cls, config):
        """仅转换标准 LLaMA，不静默忽略影响数值的结构选项。"""
        if (config.model_type != "llama" or config.hidden_act != "silu"
                or config.rope_scaling or config.attention_bias or config.mlp_bias
                or config.tie_word_embeddings or config.attention_dropout
                or config.head_dim * config.num_attention_heads != config.hidden_size):
            raise ValueError("需要标准无偏置、无 RoPE 缩放、独立输出权重的 LLaMA 配置")
        return cls(hidden_size=config.hidden_size, num_heads=config.num_attention_heads,
                   num_kv_heads=config.num_key_value_heads, num_layers=config.num_hidden_layers,
                   max_length=config.max_position_embeddings, vocab_size=config.vocab_size,
                   intermediate_size=config.intermediate_size, rms_norm_eps=config.rms_norm_eps,
                   rope_theta=config.rope_theta)

    @classmethod
    def load(cls, path, *, checkpoint=False):
        options = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if checkpoint:
            options.setdefault("architecture", "legacy")
        return cls(**options)
