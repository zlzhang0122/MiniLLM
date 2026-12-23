from pathlib import Path

import torch
from torch.nn import functional as F

from ..models.modeling import AutoModel
from ..models.qwen3 import Qwen3
from ..tokenizer.tokenizer import ANSWER, BOS, EOS, VOCAB_SIZE, decode, encode, prompt_ids
from .kv_cache import KVCache
from .sampler import Sampler


class ModelRunner:
    def __init__(self, path, device, base_model=None):
        loaded = isinstance(path, Qwen3)
        folder = None if loaded else Path(path)
        self.device = device
        self.qwen = loaded or not (folder / "config.yaml").exists() and (
            (folder / "adapter_config.json").exists() or (folder / "config.json").exists()
            or str(path).startswith("Qwen/"))
        if self.qwen:
            if loaded:
                self.model = path.eval()
                self.device = path.device
            else:
                self.model = AutoModel.from_pretrained(path, device=device, base_model=base_model)
            self.context_length = self.model.context_length
            eos = self.model.net.generation_config.eos_token_id
            self.stops = set(eos if isinstance(eos, list) else [eos])
            self.stops.add(self.model.tokenizer.eos_token_id)
            self.sampler = Sampler()
        else:
            self.model = AutoModel.from_config(folder / "config.yaml", checkpoint=True)
            if self.model.config.vocab_size != VOCAB_SIZE:
                raise ValueError("自研模型文本接口需要字节词表")
            state = torch.load(folder / "model.pt", weights_only=True, map_location="cpu")
            self.model.load_state_dict(state["weights"])
            self.model.to(device).eval()
            self.context_length = self.model.config.max_length
            self.is_chat = state["is_chat"]
            self.stops = {EOS}
            self.sampler = Sampler((BOS, ANSWER))

    def encode(self, prompt):
        if self.qwen:
            return self.model.prompt(prompt)
        return prompt_ids(prompt) if self.is_chat else [BOS, *encode(prompt)]

    def decode(self, tokens):
        if self.qwen:
            return self.model.tokenizer.decode(tokens, skip_special_tokens=True)
        return decode(tokens)

    def configure_cache(self, manager):
        self.cache = KVCache(self.model, manager, self.qwen)

    @torch.inference_mode()
    def run(self, seqs, width):
        ids = torch.tensor([s.tokens[s.computed:s.computed + width] for s in seqs],
                           device=self.device)
        if not seqs[0].params.use_cache:
            return self.model(ids)[:, -1]
        batch = self.cache.batch(seqs, width)
        if self.qwen:
            mask = torch.zeros_like(batch.mask, dtype=next(self.model.parameters()).dtype)
            mask.masked_fill_(batch.mask, torch.finfo(mask.dtype).min)
            out = self.model.net(input_ids=ids, use_cache=True, past_key_values=batch.hf_cache(),
                                 position_ids=batch.positions, attention_mask=mask,
                                 logits_to_keep=1)
            return out.logits[:, -1]
        if self.model.config.architecture == "legacy":
            return self._legacy(ids, batch)
        return self.model(ids, batch_cache=batch)

    def _legacy(self, ids, batch):
        model = self.model
        x = model.tokens(ids) + model.positions(batch.positions)
        for i, block in enumerate(model.blocks):
            attn = block.self_attn
            qkv = F.linear(block.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (t.reshape(*ids.shape, attn.num_heads, attn.head_dim).transpose(1, 2)
                       for t in qkv.chunk(3, dim=-1))
            k, v = batch.update(k, v, i)
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=~batch.mask)
            x = x + attn.out_proj(context.transpose(1, 2).reshape_as(x))
            x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
        return model.head(model.norm(x[:, -1]))
