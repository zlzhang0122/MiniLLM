import codecs

from .engine import LLMEngine
from .sampling_params import SamplingParams


class LLM:
    def __init__(self, path, **options):
        self.engine = LLMEngine(path, **options)
        runner = self.engine.runner
        self.model = runner.model
        self.qwen = runner.qwen
        self.device = runner.device
        self.context_length = runner.context_length
        self.is_chat = self.qwen or runner.is_chat

    def _steps(self, prompts, params):
        if self.engine.has_unfinished_requests():
            raise RuntimeError("共享引擎有未完成请求，请使用 LLMEngine.step() 驱动并发请求")
        try:
            for i, prompt in enumerate(prompts):
                self.engine.add_request(str(i), prompt, params)
            while self.engine.has_unfinished_requests():
                yield from self.engine.step()
        finally:
            for i in range(len(prompts)):
                self.engine.abort_request(str(i))

    def generate_tokens(self, prompt, params=None, **options):
        params = SamplingParams.parse(params, **options)
        count = 0
        for result in self._steps([prompt], params):
            if len(result.token_ids) > count:
                count += 1
                yield result.token_ids[-1]

    def stream(self, prompt, params=None, **options):
        if self.qwen:
            pending = []
            for token in self.generate_tokens(prompt, params, **options):
                pending.append(token)
                text = self.engine.runner.decode(pending)
                if text and not text.endswith("�"):
                    yield text
                    pending.clear()
            if pending:
                yield self.engine.runner.decode(pending)
            return
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token in self.generate_tokens(prompt, params, **options):
            if text := decoder.decode(bytes([token])):
                yield text
        if tail := decoder.decode(b"", final=True):
            yield tail

    def generate(self, prompt, params=None, **options):
        if isinstance(prompt, str):
            return "".join(self.stream(prompt, params, **options))
        prompts = list(prompt)
        results = [None] * len(prompts)
        for output in self._steps(prompts, SamplingParams.parse(params, **options)):
            if output.finished:
                results[int(output.request_id)] = output
        return results
