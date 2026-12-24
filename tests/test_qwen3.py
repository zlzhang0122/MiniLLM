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
    def setUp(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.root = Path(tempdir.name)
        base = self.base = self.root / "base"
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

    def test_local_model(self):
        temp, base, out = self.root, self.base, self.root / "out"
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

    def test_resume(self):
        root, base = self.root, self.base
        from minillm.training.qwen_run import run

        for stage, row in (("cpt", {"text": "A B"}),
                           ("sft", {"prompt": "Q", "response": "A"}),
                           ("dpo", {"prompt": "Q", "chosen": "A", "rejected": "B"})):
            folder = root / stage
            folder.mkdir()
            for split in ("train", "validation", "test"):
                (folder / f"{split}.jsonl").write_text((json.dumps(row) + "\n") * 3)
        opts = dict(epochs=2, batch_size=1, lr=0.002, use_lora=True, rank=2, alpha=4,
                    gradient_accumulation_steps=2, scheduler="cosine", warmup_steps=1,
                    gradient_checkpointing=True, eval_steps=2)
        cfg = dict(dataset=str(root), training=opts)

        def train(name, resume=False, stop=None):
            folder = root / name
            folder.mkdir(exist_ok=True)
            torch.manual_seed(123)
            model = AutoModel.from_pretrained(base)
            report = dict(config=cfg, base=str(base), cpt=True, dpo=True)
            return run(model, report, folder, resume=resume, stop_after=stop)

        self.assertTrue(train("full"))
        self.assertFalse(train("split", stop=1))
        with (root / "split/train.jsonl").open("a") as stream:
            stream.write("partial record")
        self.assertFalse(train("split", True, 4))
        self.assertFalse(train("split", True, 7))
        self.assertFalse(train("split", True, 9))
        self.assertTrue(train("split", True))
        full, split = [torch.load(root / name / "latest.pt", weights_only=True)
                       for name in ("full", "split")]
        self.assertEqual(full["report"], split["report"])
        self.assertEqual(split["step"], 10)
        for key, weight in full["weights"].items():
            torch.testing.assert_close(weight, split["weights"][key], rtol=0, atol=0)
        self.assertEqual((root / "full/train.jsonl").read_bytes(), (root / "split/train.jsonl").read_bytes())
        opts["lr"] *= 2
        with self.assertRaisesRegex(ValueError, "配置"):
            train("split", True)

    def test_training_cli(self):
        from unittest.mock import patch
        from scripts.train_qwen3 import main

        out = self.root / "run"
        args = ["train_qwen3.py", "--model", str(self.base), "--output", str(out)]
        with patch("sys.argv", args + ["--stop-after", "1"]):
            main()
        self.assertTrue((out / "latest.pt").exists())
        with patch("sys.argv", args + ["--resume"]):
            main()
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["step"], 13)
        self.assertIn("after_test", report)
        self.assertTrue((out / "best/adapter_model.safetensors").exists())
