from collections import OrderedDict
from hashlib import sha256


class BlockManager:
    """为在途请求预留空间。空闲完整前缀可命中或按 LRU 淘汰。"""

    def __init__(self, num_blocks, block_size, prefix_cache=False):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        self.capacity = num_blocks
        self.prefix_cache = prefix_cache
        self.prefixes = OrderedDict()
        self.hits = 0

    @property
    def available(self):
        return len(self.free) + len(self.prefixes)

    def required(self, seq):
        if not seq.params.use_cache or not seq.limit:
            return 0
        return (seq.prompt_length + seq.limit - 2) // self.block_size + 1

    def _keys(self, seq):
        # 至少重算最后一个提示 token 以获得下一步 logits。
        previous = b""
        for end in range(self.block_size, seq.prompt_length, self.block_size):
            chunk = seq.tokens[end-self.block_size:end]
            previous = sha256(previous + str(chunk).encode()).digest()
            yield previous

    def reserve(self, seq):
        count = self.required(seq)
        if count > self.available:
            return False
        if count and self.prefix_cache:
            for key in self._keys(seq):
                if key not in self.prefixes:
                    break
                seq.blocks.append(self.prefixes.pop(key))
                seq.computed += self.block_size
                self.hits += 1
        while len(seq.blocks) < count:
            block = self.free.pop() if self.free else self.prefixes.popitem(last=False)[1]
            seq.blocks.append(block)
        return True

    def release(self, seq):
        if self.prefix_cache and seq.blocks:
            for i, key in enumerate(self._keys(seq)):
                if (i + 1) * self.block_size > seq.computed:
                    break
                if key in self.prefixes:
                    self.free.append(self.prefixes.pop(key))
                self.prefixes[key] = seq.blocks[i]
                seq.blocks[i] = None
        self.free.extend(b for b in seq.blocks if b is not None)
        seq.blocks.clear()
