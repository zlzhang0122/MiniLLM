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
