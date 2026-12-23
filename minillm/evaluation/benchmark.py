import math
from time import perf_counter

import torch
import torch.nn.functional as F

from ..data.dataset import records, samples
from ..inference.llm import LLM
from .accuracy import accuracy, recall_at_k


class Evaluator:
    def __init__(self, path, *, device="cpu"):
        self.llm = LLM(path, device=device)

    @torch.inference_mode()
    def loss(self, path):
        model = self.llm.model
        total = count = 0
        if self.llm.qwen:
            dataset = (model.example(r, False) for r in records(path, False))
        else:
            dataset = samples(path, model.config.max_length, False)
        for ids, labels in dataset:
            logits = model(torch.tensor([ids], device=self.llm.device))[0]
            targets = torch.tensor(labels, device=self.llm.device)
            total += F.cross_entropy(logits, targets, reduction="sum").item()
            count += len(labels)
        if not count:
            raise ValueError("缺少验证文本")
        return total / count

    def perplexity(self, path):
        return math.exp(self.loss(path))

    def accuracy(self, path, **options):
        return accuracy(self.llm, path, **options)

    recall_at_k = staticmethod(recall_at_k)

    def benchmark(self, prompt="你好", *, max_new_tokens=64, **options):
        """单请求，计时从提交到生成结束，TTFT 按首个非 EOS 字节计算。"""
        model = self.llm.model
        start = perf_counter()
        times = [perf_counter() for _ in self.llm.generate_tokens(
            prompt, max_new_tokens=max_new_tokens, **options)]
        elapsed = perf_counter() - start
        count = len(times)
        return {
            "tokens": count,
            "tokens_per_second": count / elapsed,
            "ttft_ms": (times[0] - start) * 1000 if count else None,
            "tpot_ms": (times[-1] - times[0]) * 1000 / (count-1) if count > 1 else None,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        }
