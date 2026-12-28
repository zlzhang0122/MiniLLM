from collections import defaultdict

import torch

from .block_manager import BlockManager
from .model_runner import ModelRunner
from .outputs import RequestOutput
from .sampling_params import SamplingParams
from .scheduler import Scheduler
from .sequence import Sequence


class LLMEngine:
    """单线程、按步驱动的连续批处理引擎。"""

    def __init__(self, path, *, device="cpu", base_model=None, max_num_seqs=16,
                 max_num_batched_tokens=4096, block_size=16, num_blocks=None,
                 enable_prefix_caching=False):
        for n in (max_num_seqs, max_num_batched_tokens, block_size):
            if type(n) is not int or n < 1:
                raise ValueError("并发数、token 预算和块大小必须是正整数")
        self.runner = ModelRunner(path, device, base_model)
        if num_blocks is None:
            capacity = min(4096, self.runner.context_length * max_num_seqs)
            num_blocks = (capacity + block_size - 1) // block_size
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("num_blocks 必须是正整数")
        self.block_manager = BlockManager(num_blocks, block_size, enable_prefix_caching)
        self.runner.configure_cache(self.block_manager)
        self.scheduler = Scheduler(self.block_manager, max_num_seqs, max_num_batched_tokens)

    def add_request(self, request_id, prompt, params=None, **options):
        params = SamplingParams.parse(params, **options)
        ids = self.runner.encode(prompt)
        remaining = self.runner.context_length - len(ids)
        if remaining < 0:
            raise ValueError("提示词超出上下文")
        limit = min(params.max_tokens, remaining + 1)
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device=self.runner.device).manual_seed(params.seed)
        self.scheduler.add(Sequence(request_id, ids, params, limit, generator))
        return len(ids)

    def abort_request(self, request_id):
        return self.scheduler.remove(request_id)

    def preempt_request(self, request_id):
        return self.scheduler.preempt(request_id)

    def has_unfinished_requests(self):
        return bool(self.scheduler.waiting or self.scheduler.running)

    def _output(self, seq, reason):
        if reason:
            self.scheduler.remove(seq.request_id)
        ids = seq.generated
        return RequestOutput(seq.request_id, self.runner.decode(ids), tuple(ids), reason)

    def step(self):
        outputs = []
        groups = defaultdict(list)
        for seq, width in self.scheduler.schedule():
            if width == 0:
                outputs.append(self._output(seq, "length"))
            else:
                groups[width, seq.params.use_cache].append(seq)
        for (width, cached), batch in groups.items():
            logits = self.runner.run(batch, width)
            ready = []
            rows = []
            for i, seq in enumerate(batch):
                if cached:
                    seq.computed += width
                    if seq.computed < len(seq.tokens):
                        continue
                ready.append(seq)
                rows.append(i)
            if not ready:
                continue
            tokens = self.runner.sampler.batch(logits[rows], ready)
            for seq, token in zip(ready, tokens):
                reason = None
                if token in self.runner.stops:
                    reason = "stop"
                else:
                    seq.tokens.append(token)
                    if len(seq.tokens) - seq.prompt_length >= seq.limit:
                        reason = "length"
                outputs.append(self._output(seq, reason))
        return outputs
