import unittest

import torch

from minivideo import VideoDiT, flow_loss
from minivideo.rope_3d import Rotary3D
from minivideo.text import tokenize


class RotaryTests(unittest.TestCase):
    def test_axis_order_and_norm(self):
        rope = Rotary3D((2, 3, 4), 6)
        x = torch.tensor([1., 0.] * 3).expand(24, -1)
        y = rope(x)
        torch.testing.assert_close(y[0], x[0])
        for axis, offset in enumerate((12, 4, 1)):
            angles = torch.eye(3)[axis]
            expected = torch.stack((angles.cos(), angles.sin()), -1).flatten()
            torch.testing.assert_close(y[offset], expected)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))

    def test_relative_scores(self):
        rope = Rotary3D((2, 3, 4), 16)
        q, k = rope(torch.randn(2, 1, 16).expand(2, 24, 16))
        # Same displacement (1, 1, 1) from two different origins.
        torch.testing.assert_close(q[0] @ k[17], q[6] @ k[23])

    def test_attention_gradients(self):
        model = VideoDiT(shape=(1, 2, 4, 6), patch=2, width=24, heads=3,
                         depth=1, classes=None, rope=True)
        self.assertNotIn("rope.cos", model.state_dict())
        # AdaLN-Zero initially closes the residual gate.
        with torch.no_grad():
            model.blocks[0].mod[-1].bias.chunk(6)[2].fill_(1)
        flow_loss(model, torch.randn(2, *model.shape), tokenize(["向左", "向右移动"])).backward()
        for grad in model.blocks[0].attn.qkv.weight.grad.chunk(3):
            self.assertGreater(grad.norm().item(), 0)

    def test_invalid_heads(self):
        for width in (16, 25, 28):
            with self.assertRaises(ValueError):
                VideoDiT(width=width, heads=4, rope=True)
