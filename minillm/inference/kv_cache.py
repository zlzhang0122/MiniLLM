"""每个生成请求独享各层的 K/V。首次处理提示词，之后每次追加一个位置。"""

import torch
import torch.nn.functional as F


def cached_logits(model, ids, cache):
    if model.config.architecture == "llama":
        return model(ids, cache=cache)[:, -1]
    return _legacy_logits(model, ids, cache)


def _legacy_logits(model, ids, cache):
    offset = cache[0][0].size(2) if cache else 0
    length = ids.size(1)
    if offset and length != 1:
        raise ValueError("缓存解码每次只接受一个新 token")
    positions = torch.arange(offset, offset + length, device=ids.device)
    x = model.tokens(ids) + model.positions(positions)
    for i, block in enumerate(model.blocks):
        attn = block.self_attn
        projected = F.linear(block.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = (
            t.reshape(x.size(0), length, attn.num_heads, attn.head_dim).transpose(1, 2)
            for t in projected.chunk(3, dim=-1)
        )
        if offset:
            old_k, old_v = cache[i]
            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)
            cache[i] = (k, v)
        else:
            cache.append((k, v))
        context = F.scaled_dot_product_attention(q, k, v, is_causal=not offset)
        x = x + attn.out_proj(context.transpose(1, 2).reshape_as(x))
        x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
    return model.head(model.norm(x[:, -1]))


class KVCache:
    """按物理 token 槽预分配，布局为 [层, K/V, 槽, KV 头, 头维度]。"""

    def __init__(self, model, manager, qwen):
        c = model.net.config if qwen else model.config
        layers = c.num_hidden_layers if qwen else c.num_layers
        heads = c.num_key_value_heads if qwen else c.num_kv_heads
        if not qwen and c.architecture == "legacy":
            heads = c.num_heads
        self.block_size = manager.block_size
        slots = manager.capacity * manager.block_size
        self.shape = (layers, 2, slots, heads, c.head_dim)
        self.model = model
        self.storage = None

    def batch(self, sequences, width):
        if self.storage is None:
            self.storage = next(self.model.parameters()).new_empty(self.shape)
        return BatchCache(self.storage, self.block_size, sequences, width)


class BatchCache:
    """同一批次输入宽度相同，历史长度可以不同。按页表收集稠密注意力所需的 K/V。"""

    def __init__(self, storage, block_size, sequences, width):
        self.storage = storage
        device = storage.device
        offsets = [s.computed for s in sequences]
        self.offset = max(offsets)
        length = self.offset + width
        n = (length + block_size - 1) // block_size
        tables = [s.blocks[:n] + [s.blocks[0]] * max(0, n - len(s.blocks)) for s in sequences]
        pages = torch.tensor(tables, device=device)
        history = torch.tensor(offsets, device=device)[:, None]
        self.positions = history + torch.arange(width, device=device)
        index = torch.arange(length, device=device)
        slots = pages[:, index // block_size] * block_size + index % block_size
        self.write = slots.gather(1, self.positions)
        # 填充位置指向已写入的第一个槽，避免未初始化的 NaN 进入矩阵乘法。
        self.read = torch.where(index < history + width, slots, slots[:, :1])
        self.mask = index > self.positions[:, None, :, None]

    def update(self, key, value, layer):
        k, v = self.storage[layer].unbind()
        k[self.write] = key.transpose(1, 2)
        v[self.write] = value.transpose(1, 2)
        return k[self.read].transpose(1, 2), v[self.read].transpose(1, 2)

    def hf_cache(self):
        from transformers.cache_utils import Cache

        batch = self

        class Adapter(Cache):
            def get_seq_length(self, layer_idx=0):
                return batch.offset

            def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
                return batch.update(key_states, value_states, layer_idx)

        return Adapter()
