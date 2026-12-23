from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    use_cache: bool = True
    seed: int | None = None

    def __post_init__(self):
        for n in (self.max_tokens, self.top_k):
            if type(n) is not int or n < 0:
                raise ValueError("max_tokens 和 top_k 必须是非负整数")
        if not all(map(isfinite, (self.temperature, self.repetition_penalty,
                                 self.frequency_penalty, self.presence_penalty))):
            raise ValueError("采样参数必须有限")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.repetition_penalty <= 0:
            raise ValueError("需要 temperature >= 0, 0 < top_p <= 1, repetition_penalty > 0")

    @classmethod
    def parse(cls, params=None, **options):
        if params is not None:
            if options or not isinstance(params, cls):
                raise TypeError("请使用 SamplingParams 或关键字参数之一")
            return params
        if "max_new_tokens" in options:
            if "max_tokens" in options:
                raise TypeError("生成长度重复指定")
            options["max_tokens"] = options.pop("max_new_tokens")
        return cls(**options)
