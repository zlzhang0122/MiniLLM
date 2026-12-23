import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from minillm import AutoModel, Evaluator, RAG, Trainer
from minillm.inference.kv_cache import cached_logits
from minillm.inference.sampler import sample

ROOT = Path(__file__).resolve().parents[1]


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        data = cls.folder / "tiny.jsonl"
        data.write_text('{"text":"abc"}\n{"text":"中文"}', encoding="utf-8")
        trainer = Trainer(AutoModel.from_config(ROOT / "configs/model/mini.yaml"))
        trainer.pretrain(data, batch_size=2)
        trainer.sft(ROOT / "data/sft", use_lora=True, rank=2, alpha=4)
        trainer.save(cls.folder)
        cls.evaluator = Evaluator(cls.folder)
        cls.llm = cls.evaluator.llm

    @torch.inference_mode()
    def test_cached_decoding(self):
        model = self.llm.model
        ids = torch.tensor([[256, 1, 2, 3, 4]])
        cache = []
        for end in range(3, 6):
            inputs = ids[:, :end] if not cache else ids[:, end-1:end]
            torch.testing.assert_close(cached_logits(model, inputs, cache),
                                       model(ids[:, :end])[:, -1])
        with patch.object(self.llm, "generate_tokens", return_value=iter("中文".encode())):
            self.assertEqual(list(self.llm.stream("Q")), ["中", "文"])
        scores = torch.arange(259, dtype=torch.float)
        self.assertEqual(sample(scores.clone(), 1, 1, 1), 257)
        self.assertEqual(sample(scores.clone(), 1, 0, 0.01), 257)

    def test_retrieval(self):
        rag = RAG(self.llm)
        folder = ROOT / "data/documents"
        rag.add_documents(folder)
        rag.build_index()
        cases = [("Flink", [folder / "flink.txt"]), ("Kafka", [folder / "kafka.txt"])]
        self.assertEqual(self.evaluator.recall_at_k(rag, cases, 1), 1)
        self.assertFalse(rag.query("unmatched")["sources"])
        self.assertIn("Kafka", rag.query("Kafka", extractive=True)["answer"])
        with patch.object(self.llm, "generate", return_value="回答") as generate:
            result = rag.query("Flink", top_k=1)
            self.assertEqual(result["answer"], "回答")
            self.assertIn(result["sources"][0]["text"], generate.call_args.args[0])

    def test_evaluation(self):
        path = self.folder / "tiny.jsonl"
        self.assertAlmostEqual(self.evaluator.perplexity(path), math.exp(self.evaluator.loss(path)))
        with patch.object(self.llm, "generate", return_value="A"):
            qa = self.folder / "qa.jsonl"
            qa.write_text('{"prompt":"X","response":"A"}\n{"prompt":"Y","response":"B"}')
            self.assertEqual(self.evaluator.accuracy(qa), 0.5)
        self.assertLessEqual(self.evaluator.benchmark(max_new_tokens=3)["tokens"], 3)
