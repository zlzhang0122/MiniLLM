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
