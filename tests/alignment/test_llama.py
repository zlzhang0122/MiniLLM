"""CPU FP32 对齐，参考模型只从配置初始化，不下载权重。"""

import importlib.util
import unittest

import torch
import torch.nn.functional as F

from minillm.models import MiniLLM, ModelConfig
from minillm.models.embedding import rotate
from minillm.models.weight_loader import local_name
from minillm.inference.kv_cache import cached_logits

HAS_HF = importlib.util.find_spec("transformers") is not None
if HAS_HF:
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def check(actual, expected, name):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5,
                               msg=lambda message: f"{name}\n{message}")


@unittest.skipUnless(HAS_HF, "请安装 minillm[alignment]")
class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(123)
        self.ids = torch.randint(0, 259, (2, 17))
        self.build(2)

    def build(self, kv_heads):
        c = ModelConfig(hidden_size=32, num_heads=4, num_kv_heads=kv_heads,
                        intermediate_size=80, max_length=64, rope_theta=50000.0)
        ref = LlamaConfig(
            vocab_size=c.vocab_size, hidden_size=c.hidden_size, num_attention_heads=c.num_heads,
            num_key_value_heads=c.num_kv_heads, intermediate_size=c.intermediate_size,
            num_hidden_layers=c.num_layers, max_position_embeddings=c.max_length,
            rope_theta=c.rope_theta, rms_norm_eps=c.rms_norm_eps, attn_implementation="eager",
            bos_token_id=256, eos_token_id=257, tie_word_embeddings=False,
        )
        self.hf = LlamaForCausalLM(ref).eval()
        self.assertEqual(ModelConfig.from_hf(ref), c)
        self.mini = MiniLLM(c).eval()
        self.mini.load_hf_weights(self.hf.state_dict())

    def test_norm_and_swiglu(self):
        x = torch.randn(2, 17, 32)
        a, b = self.mini.blocks[0], self.hf.model.layers[0]
        check(a.input_layernorm(x), b.input_layernorm(x), "RMSNorm")
        check(a.mlp(x), b.mlp(x), "SwiGLU")

    def test_rotary(self):
        positions = torch.arange(13, 30)
        q = torch.randn(2, 4, 17, 8)
        k = torch.randn(2, 2, 17, 8)
        rotary = self.mini.rotary(positions, q.dtype)
        ref = self.hf.model.rotary_emb(q, positions[None])
        q_ref, k_ref = apply_rotary_pos_emb(q, k, *ref)
        check(rotate(q, *rotary), q_ref, "RoPE Q")
        check(rotate(k, *rotary), k_ref, "RoPE K")

    def test_attention_decoder_logits(self):
        for heads in (1, 2, 4):
            with self.subTest(kv_heads=heads):
                self.build(heads)
                x = self.mini.tokens(self.ids)
                positions = torch.arange(x.shape[1])
                mask = positions[None, :] > positions[:, None]
                additive = torch.zeros_like(mask, dtype=x.dtype).masked_fill(mask, -torch.inf)
                rotary = self.mini.rotary(positions, x.dtype)
                kwargs = dict(attention_mask=additive[None, None],
                              position_embeddings=self.hf.model.rotary_emb(x, positions[None]))
                for i, (layer, ref) in enumerate(zip(self.mini.blocks, self.hf.model.layers)):
                    check(layer.self_attn(x, rotary, mask)[0], ref.self_attn(x, **kwargs)[0],
                          f"Attention {i}")
                    output = layer(x, rotary, mask)[0]
                    check(output, ref(x, **kwargs)[0], f"Decoder {i}")
                    x = output
                check(self.mini(self.ids), self.hf(self.ids).logits, "Logits")

    def test_loss_gradients_update(self):
        labels = self.ids.clone()
        labels[0, :5] = -100
        logits = self.mini(self.ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               labels[:, 1:].reshape(-1))
        reference = self.hf(self.ids, labels=labels, use_cache=False).loss
        check(loss, reference, "Loss")
        loss.backward()
        reference.backward()
        params = dict(self.mini.named_parameters())
        for name, weight in self.hf.named_parameters():
            self.assertIsNotNone(weight.grad)
            check(params[local_name(name)].grad, weight.grad, name)
        for model in (self.mini, self.hf):
            torch.optim.AdamW(model.parameters(), lr=0.001).step()
        for name, weight in self.hf.named_parameters():
            check(params[local_name(name)], weight, f"AdamW {name}")

    @torch.inference_mode()
    def test_prefill_and_decode(self):
        cache = []
        ref = self.hf(self.ids, use_cache=False).logits
        start = 0
        for end in (6, 7, 8, 13, 17):
            actual = cached_logits(self.mini, self.ids[:, start:end], cache)
            check(actual, ref[:, end-1], f"position {end-1}")
            self.assertEqual(cache[0][0].shape, (2, 2, end, 8))
            start = end
