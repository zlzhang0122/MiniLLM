import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from minillm import AutoModel, LLM, LLMEngine, SamplingParams, Trainer
from minillm.models import ModelConfig
from minillm.inference.batching import Batcher
from minillm.inference.sampler import Sampler


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = tmp.name
        with torch.random.fork_rng():
            torch.manual_seed(12)
            model = AutoModel.from_config(ModelConfig(hidden_size=32, num_kv_heads=2))
            Trainer(model).save(cls.path)

    def test_continuous_service_batch(self):
        engine = LLMEngine(self.path, max_num_seqs=2)
        entered, release = threading.Event(), threading.Event()
        original = engine.runner.run
        groups = []

        def run(seqs, width):
            groups.append([s.request_id for s in seqs])
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test timeout")
            return original(seqs, width)

        engine.runner.run = run
        batcher = Batcher(engine, 4)
        params = SamplingParams(max_tokens=3)
        try:
            first = batcher.submit("first", "a", params)
            self.assertTrue(entered.wait(5))
            first.cancelled.set()
            left = batcher.submit("left", "b", params)
            right = batcher.submit("right", "c", params)
            bad = batcher.submit("bad", "x" * 10000, params)
            self.assertIsNone(batcher.submit("overload", "e", params))
        finally:
            release.set()
            batcher.close()
        self.assertIn(["left", "right"], groups)
        self.assertFalse(batcher.health()["busy"])
        self.assertEqual(engine.block_manager.available, engine.block_manager.capacity)
        with self.assertRaises(ValueError):
            bad.receive()
        for request, expected in zip([left, right], LLM(self.path).generate(["b", "c"], params)):
            result = request.receive()
            self.assertTrue(result.finished)
            self.assertEqual(result.token_ids, expected.token_ids)

    def test_service_recovers_from_step_error(self):
        engine = LLMEngine(self.path)
        batcher = Batcher(engine, 1)
        self.addCleanup(batcher.close)
        with patch.object(engine.runner, "run", side_effect=RuntimeError("failed")), patch("traceback.print_exc"):
            failed = batcher.submit("failed", "a", SamplingParams(max_tokens=1))
            with self.assertRaises(RuntimeError):
                failed.receive()
        self.assertEqual(engine.block_manager.available, engine.block_manager.capacity)
        retry = batcher.submit("retry", "b", SamplingParams(max_tokens=1))
        self.assertTrue(retry.receive().finished)

    def test_batch_cache(self):
        prompts = ["A", "ABCDE", "EFG", "A"]
        llm = LLM(self.path, block_size=2, num_blocks=32, enable_prefix_caching=True)
        ref = llm.generate(prompts, max_tokens=6, use_cache=False)
        with patch.object(llm.engine.runner, "run", wraps=llm.engine.runner.run) as run:
            results = llm.generate(prompts, SamplingParams(max_tokens=6))
            self.assertTrue(any(len(call.args[0]) > 1 for call in run.call_args_list))
        self.assertEqual(results, ref)
        self.assertEqual(llm.generate(prompts, max_tokens=6), ref)
        self.assertGreater(llm.engine.block_manager.hits, 0)
        self.assertEqual(results[0].text, llm.generate("A", max_new_tokens=6))

    def test_chunking_and_preemption(self):
        llm = LLM(self.path, max_num_seqs=1, max_num_batched_tokens=2, block_size=2,
                  num_blocks=8, enable_prefix_caching=True)
        params = SamplingParams(max_tokens=5, temperature=0.7, top_k=10, seed=42)
        engine = llm.engine
        engine.add_request("a", "ABCDE", params)
        engine.add_request("b", "F", params)
        self.assertEqual(engine.step(), [])
        for _ in range(3):
            engine.step()
        self.assertTrue(engine.preempt_request("a"))
        completed = []
        for _ in range(30):
            if not engine.has_unfinished_requests():
                break
            completed.extend(o for o in engine.step() if o.finished)
            self.assertLessEqual(engine.scheduler.last_tokens, 2)
        self.assertEqual([o.request_id for o in completed], ["b", "a"])
        expected = LLM(self.path).generate(["ABCDE"], params)[0]
        self.assertEqual(completed[-1].token_ids, expected.token_ids)
        self.assertEqual(engine.block_manager.available, 8)

    def test_admission_abort_and_eos(self):
        engine = LLMEngine(self.path, max_num_seqs=2, num_blocks=4, block_size=2)
        for key in ("a", "b", "c"):
            engine.add_request(key, "A", max_tokens=3)
        with self.assertRaises(ValueError):
            engine.add_request("a", "duplicate")
        with patch.object(engine.runner.sampler, "batch", side_effect=[[42, 42], [257], [257]]):
            engine.step()
            self.assertEqual(list(engine.scheduler.waiting), ["c"])
            self.assertTrue(engine.abort_request("b"))
            self.assertFalse(engine.abort_request("b"))
            self.assertEqual(engine.block_manager.available, 2)
            outputs = engine.step()
            self.assertEqual({o.request_id for o in outputs}, {"a", "c"})
            self.assertTrue(all(o.finish_reason == "stop" for o in outputs))
        self.assertFalse(engine.has_unfinished_requests())
        self.assertEqual(engine.block_manager.available, 4)
        with self.assertRaises(ValueError):
            engine.add_request("large", "X", max_tokens=9)

    def test_stream_cleanup(self):
        llm = LLM(self.path)
        self.assertEqual(llm.generate("A", max_tokens=0), "")
        stream = llm.generate_tokens("A")
        next(stream)
        stream.close()
        self.assertFalse(llm.engine.has_unfinished_requests())

    def test_penalties(self):
        sampler = Sampler()
        x = torch.tensor([3.0, 2.5, 1.0])
        for params in (SamplingParams(repetition_penalty=2),
                       SamplingParams(frequency_penalty=0.4),
                       SamplingParams(presence_penalty=1)):
            self.assertEqual(sampler.draw(x, params, [0, 0]), 1)
        self.assertEqual(x[0], 3)
