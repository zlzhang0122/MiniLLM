import tempfile
import unittest
from pathlib import Path

import torch

from minillm import AutoModel, Trainer, LLM
from minillm.data.dataset import samples
from minillm.tokenizer.tokenizer import prompt_ids, EOS

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_roundtrip(self):
        model = AutoModel.from_config(ROOT / "configs/model/mini.yaml")
        trainer = Trainer(model)
        before = model.tokens.weight.detach().clone()
        trainer.pretrain(ROOT / "data/pretrain")
        self.assertFalse(torch.equal(before, model.tokens.weight))
        before = model.tokens.weight.detach().clone()
        head = model.head.weight.detach().clone()
        trainer.sft(ROOT / "data/sft", use_lora=True)
        self.assertTrue(torch.equal(before, model.tokens.weight))
        self.assertFalse(torch.equal(head, model.head.weight))
        with tempfile.TemporaryDirectory() as folder:
            trainer.save(folder)
            llm = LLM(folder)
            self.assertTrue(llm.is_chat)
            ids = torch.tensor([prompt_ids("测试")])
            torch.testing.assert_close(model.eval()(ids), llm.model(ids))
            self.assertIsInstance(llm.generate("测试", max_new_tokens=4), str)

    def test_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "text.txt").write_text("abcd", encoding="utf-8")
            chunks = list(samples(path, 3, False))
            self.assertEqual([y for _, labels in chunks for y in labels], [*b"abcd", EOS])
            (path / "qa.jsonl").write_text('{"prompt":"Q","response":"A"}', encoding="utf-8")
            self.assertEqual(next(samples(path, 5, True))[1], [-100, -100, 65, EOS])

    def test_unversioned_legacy_checkpoint(self):
        from minillm.models import ModelConfig

        model = AutoModel.from_config(ModelConfig(architecture="legacy")).eval()
        ids = torch.tensor([[256, 7, 9]])
        with tempfile.TemporaryDirectory() as folder:
            Trainer(model).save(folder)
            Path(folder, "config.yaml").write_text(
                "hidden_size: 64\nnum_heads: 4\nnum_layers: 2\nmax_length: 256\n")
            llm = LLM(folder)
            torch.testing.assert_close(llm.model(ids), model(ids))
            self.assertEqual(llm.generate("Q", max_new_tokens=4),
                             llm.generate("Q", max_new_tokens=4, use_cache=False))
