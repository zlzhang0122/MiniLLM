import codecs
from .kv_cache import cached_logits
from .sampler import sample
from pathlib import Path

import torch

from ..models.modeling import AutoModel
from ..tokenizer.tokenizer import ANSWER, BOS, EOS, VOCAB_SIZE, encode, prompt_ids


class LLM:
    def __init__(self, path, *, device="cpu", base_model=None):
        folder = Path(path)
        self.device = device
        self.qwen = not (folder / "config.yaml").exists() and (
            (folder / "adapter_config.json").exists() or (folder / "config.json").exists()
            or str(path).startswith("Qwen/"))
        if self.qwen:
            self.model = AutoModel.from_pretrained(path, device=device, base_model=base_model)
            self.context_length = self.model.context_length
            return
        self.model = AutoModel.from_config(folder / "config.yaml", checkpoint=True)
        if self.model.config.vocab_size != VOCAB_SIZE:
            raise ValueError("LLM 使用固定字节词表，其他词表请直接调用模型并使用对应分词器")
        checkpoint = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
        self.model.load_state_dict(checkpoint["weights"])
        self.model.to(device).eval()
        self.context_length = self.model.config.max_length
        self.is_chat = checkpoint["is_chat"]

    def generate_tokens(self, prompt, *, max_new_tokens=128, temperature=0.0,
                        top_k=0, top_p=1.0, use_cache=True):
        if self.qwen:
            yield from self.model.generate_tokens(prompt, max_new_tokens=max_new_tokens,
                                                  temperature=temperature, top_k=top_k,
                                                  top_p=top_p, use_cache=use_cache)
            return
        ids = prompt_ids(prompt) if self.is_chat else [BOS, *encode(prompt)]
        limit = self.model.config.max_length
        if len(ids) > limit or max_new_tokens < 0:
            raise ValueError("提示词超出上下文或生成长度为负")
        cache = []
        for _ in range(min(max_new_tokens, limit - len(ids) + 1)):
            with torch.inference_mode():
                inputs = torch.tensor([ids], device=self.device)
                if use_cache:
                    logits = cached_logits(self.model, inputs, cache)[0]
                else:
                    logits = self.model(inputs)[0, -1]
                token = sample(logits, temperature, top_k, top_p)
            if token == EOS:
                break
            yield token
            ids = [token] if use_cache else ids + [token]

    def stream(self, prompt, **options):
        if self.qwen:
            yield from self.model.stream(prompt, **options)
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token in self.generate_tokens(prompt, **options):
            if text := decoder.decode(bytes([token])):
                yield text
        if tail := decoder.decode(b"", final=True):
            yield tail

    def generate(self, prompt: str, **options) -> str:
        return "".join(self.stream(prompt, **options))
