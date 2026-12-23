import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from minillm import AutoModel, LLM, Trainer
from minillm.data.builder import build
from minillm.evaluation.qwen3 import evaluate

DATA = Path(__file__).resolve().parents[1] / "data/bigdata"


class DataTests(unittest.TestCase):
    def test_rebuild_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(DATA / "raw", root / "raw")
            shutil.copy(DATA / "questions.tsv", root)
            report = build(root)
            self.assertEqual(report, json.loads((DATA / "manifest.json").read_text()))
            seen = set()
            for split in ("train", "validation", "test"):
                sources = set()
                for kind in ("sft", "cpt"):
                    name = f"{kind}/{split}.jsonl"
                    self.assertEqual((root / name).read_bytes(), (DATA / name).read_bytes())
                    sources.update(json.loads(row)["source"] for row in
                                   (root / name).read_text().splitlines())
                if split == "train":
                    for row in (DATA / "dpo/train.jsonl").read_text().splitlines():
                        self.assertIn(json.loads(row)["source"], sources)
                self.assertTrue(sources.isdisjoint(seen))
                seen.update(sources)


@unittest.skipUnless(importlib.util.find_spec("peft"), "需要 qwen3 可选依赖")
class QwenTests(unittest.TestCase):
    def test_local_model(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "base"
            out = Path(temp) / "out"
            raw = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "Q": 2,
                                               "A": 3, "B": 4}, unk_token="[UNK]"))
            raw.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="[EOS]",
                                               unk_token="[UNK]", pad_token="[EOS]")
            tokenizer.chat_template = "{{ messages[0]['content'] }} Q"
            tokenizer.save_pretrained(base)
            config = Qwen3Config(vocab_size=5, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, head_dim=8,
                                 num_key_value_heads=1, sliding_window=None, eos_token_id=1, bos_token_id=2)
            Qwen3ForCausalLM(config).save_pretrained(base)
            model = AutoModel.from_pretrained(base)
            self.assertEqual(model.example(("Q", "A"), True), ([2, 2, 3], [-100, 3, 1]))
            trainer = Trainer(model)
            qa = Path(temp) / "qa.jsonl"
            qa.write_text('{"prompt":"Q","response":"A"}')
            trainer.sft(qa, use_lora=True)
            pair = Path(temp) / "pair.jsonl"
            pair.write_text('{"prompt":"Q","chosen":"A","rejected":"B"}')
            self.assertAlmostEqual(trainer.dpo(pair), 0.693147, places=5)
            trainer.save(out)
            llm = LLM(out)
            x = torch.tensor([[2, 2]])
            torch.testing.assert_close(model.eval()(x), llm.model(x))
            self.assertEqual(llm.generate("Q", max_new_tokens=3),
                             llm.generate("Q", max_new_tokens=3, use_cache=False))
            self.assertGreater(evaluate(llm.model, qa, 3)["answer_loss"], 0)
