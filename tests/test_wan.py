import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch


def tiny_pipe():
    from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,
                           WanPipeline, WanTransformer3DModel)
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

    tokenizer = Tokenizer(models.WordLevel({"<pad>": 0, "<unk>": 1, "向左": 2}, unk_token="<unk>"))
    return WanPipeline(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>"),
        text_encoder=UMT5EncoderModel(UMT5Config(vocab_size=3, d_model=16, d_ff=32,
                                                num_layers=1, num_heads=2, d_kv=8)).eval(),
        vae=AutoencoderKLWan(base_dim=4, num_res_blocks=1).eval(),
        transformer=WanTransformer3DModel(num_layers=1, num_attention_heads=2,
                                          attention_head_dim=16, text_dim=16, ffn_dim=64),
        scheduler=FlowMatchEulerDiscreteScheduler(),
    )


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("diffusers", "av", "ftfy", "peft")),
                     "install wan extra")
class WanTests(unittest.TestCase):
    def test_pipeline(self):
        from minivideo.wan import prepare, write_mp4
        from minivideo.data import VideoDataset, CachedPairs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = tiny_pipe()
            frames = pipe("向左", num_frames=5, height=32, width=32, guidance_scale=1,
                          num_inference_steps=2, output_type="np").frames[0]
            self.assertEqual(frames.shape, (5, 32, 32, 3))
            write_mp4(root/"sample.mp4", frames, 8)
            manifest = root/"manifest.jsonl"
            manifest.write_text('{"video":"sample.mp4","caption":"向左"}', encoding="utf8")
            prepare(pipe, VideoDataset(manifest, 5, 8, 32, 32), root/"cache", "tiny")
            z, text = CachedPairs(root/"cache", "tiny")[0]
            self.assertEqual(z.shape, (16, 2, 4, 4))
            self.assertEqual(text.shape, (512, 16))

    def test_lora_roundtrip(self):
        import copy
        from peft import PeftModel
        from minivideo.wan_lora import add_lora, train

        base = tiny_pipe().transformer
        original = copy.deepcopy(base)
        adapter = add_lora(base, 2)
        self.assertTrue(all("lora_" in k for k, p in adapter.named_parameters() if p.requires_grad))
        z = torch.randn(16, 2, 4, 4)
        text = torch.randn(8, 16)
        train(adapter, [(z, text)], 2, 0.001)
        args = (z[None], torch.tensor([500.]), text[None])
        expected = adapter.eval()(*args).sample
        self.assertFalse(torch.allclose(expected, original(*args).sample))
        with tempfile.TemporaryDirectory() as tmp:
            adapter.save_pretrained(tmp)
            merged = PeftModel.from_pretrained(original, tmp).merge_and_unload()
            torch.testing.assert_close(expected, merged.eval()(*args).sample, atol=1e-5, rtol=1e-4)

    def test_resume(self):
        import copy
        from minivideo.wan_lora import add_lora, train
        base = tiny_pipe().transformer
        base.enable_gradient_checkpointing()
        adapter = add_lora(base, 2)
        full = copy.deepcopy(adapter)
        pairs = [(torch.randn(16, 2, 4, 4), torch.randn(8, 16)) for _ in range(3)]
        opts = dict(lr=.001, accumulation=2, sampling="logit-normal", warmup=1)
        train(full, pairs, 4, **opts)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            resumed = copy.deepcopy(adapter)
            train(adapter, pairs, 2, output=output, **opts)
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(resumed, pairs, 4, output=output, resume=True, seed=123, **opts)
            train(resumed, pairs, 4, output=output, resume=True, **opts)
            for a, b in zip(full.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_bucket_preference_and_dropout(self):
        import random
        import numpy as np
        from minivideo.wan import prepare, write_mp4
        from minivideo.data import VideoDataset, CachedPairs
        from minivideo.wan_training import Batches, learning_rate
        from minivideo.wan_lora import add_lora, train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipe = tiny_pipe()
            write_mp4(root/"a.mp4", np.zeros((5, 32, 32, 3)), 8)
            write_mp4(root/"b.mp4", np.ones((5, 32, 64, 3)), 8)
            manifest = root/"train.jsonl"
            manifest.write_text(
                '{"video":"a.mp4","caption":"向左","rejected_video":"b.mp4","quality_score":0.2}\n'
                '{"video":"b.mp4","caption":"向左","rejected_video":"a.mp4"}', encoding="utf8")
            dataset = VideoDataset(manifest, 5, 8, buckets=[(32, 32), (32, 64)])
            prepare(pipe, dataset, root/"cache", "tiny")
            pairs = CachedPairs(root/"cache", "tiny")
            self.assertEqual(pairs.info["shapes"], [[16, 2, 4, 4], [16, 2, 4, 8]])
            batches = Batches(pairs, 1., True, True)
            clips, texts = batches.sample(2, random.Random(42))
            self.assertEqual(clips.shape, (4, 16, 2, 4, 8))
            torch.testing.assert_close(texts, batches.empty.expand_as(texts))
            self.assertFalse(torch.equal(clips[0], clips[2]))
            adapter = add_lora(pipe.transformer, 2)
            train(adapter, pairs, 2, .001, batch_size=2, beta=10, weighted=True)
            self.assertTrue(any(p.abs().sum() > 0 for k, p in adapter.named_parameters()
                                if "lora_B" in k))
            self.assertAlmostEqual(learning_rate(1., 3, 1, "cosine", 3), .5)
