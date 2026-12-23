from dataclasses import dataclass, field

import torch

from .sampling_params import SamplingParams


@dataclass
class Sequence:
    request_id: str
    tokens: list[int]
    params: SamplingParams
    limit: int
    generator: torch.Generator | None = None
    computed: int = 0
    blocks: list[int] = field(default_factory=list)

    def __post_init__(self):
        self.prompt_length = len(self.tokens)

    @property
    def generated(self):
        return self.tokens[self.prompt_length:]
