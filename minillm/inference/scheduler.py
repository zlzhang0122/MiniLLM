from collections import OrderedDict


class Scheduler:
    """FCFS 准入，逐步轮转执行。长提示分块，完成后下一步补位。"""

    def __init__(self, manager, max_num_seqs, max_num_batched_tokens):
        self.manager = manager
        self.max_num_seqs = max_num_seqs
        self.budget = max_num_batched_tokens
        self.waiting = OrderedDict()
        self.running = OrderedDict()
        self.last_tokens = 0

    def add(self, seq):
        rid = seq.request_id
        if rid in self.waiting or rid in self.running:
            raise ValueError(f"请求编号重复 {rid}")
        if self.manager.required(seq) > self.manager.capacity:
            raise ValueError("单请求超出 KV 缓存容量，请增大 num_blocks 或缩短输入输出")
        if not seq.params.use_cache and seq.limit and seq.prompt_length + seq.limit - 1 > self.budget:
            raise ValueError("关闭缓存时完整序列必须能放入单步 token 预算")
        self.waiting[rid] = seq

    def remove(self, rid):
        seq = self.running.pop(rid, None)
        if seq is None:
            return self.waiting.pop(rid, None) is not None
        self.manager.release(seq)
        return True

    def preempt(self, rid):
        """退回队尾，保留生成历史与随机数状态。重新准入时重算缺失的 K/V。"""
        seq = self.running.pop(rid, None)
        if seq is None:
            return False
        self.manager.release(seq)
        seq.computed = 0
        self.waiting[rid] = seq
        return True

    def schedule(self):
        while self.waiting and len(self.running) < self.max_num_seqs:
            rid, seq = next(iter(self.waiting.items()))
            if not self.manager.reserve(seq):
                break
            self.running[rid] = self.waiting.pop(rid)
        budget = self.budget
        work = []
        for rid, seq in list(self.running.items()):
            remaining = len(seq.tokens) - seq.computed if seq.limit else 0
            if remaining > budget and not seq.params.use_cache:
                break
            size = min(remaining, budget)
            work.append((seq, size))
            self.running.move_to_end(rid)
            budget -= size
            if not budget:
                break
        self.last_tokens = self.budget - budget
        return work
