import unittest

import torch

from minivideo import VideoDiT, flow_loss, sample


class VideoTests(unittest.TestCase):
    def test_velocity_and_euler(self):
        video = torch.randn(2, 1, 3, 4, 4)
        labels = torch.arange(2)

        def oracle(x, t, labels):
            return (video - x) / (1 - t[:, None, None, None, None])

        torch.manual_seed(7)
        self.assertLess(flow_loss(oracle, video, labels).item(), 1e-9)
        noise = torch.randn_like(video)
        torch.testing.assert_close(sample(oracle, noise, labels, 5), video)
        with self.assertRaises(ValueError):
            sample(oracle, noise, labels, 0)

    def test_video_gradients(self):
        model = VideoDiT(shape=(2, 3, 4, 6), patch=2, width=16, depth=1)
        video = torch.randn(2, *model.shape)
        labels = torch.arange(2)
        loss = flow_loss(model, video, labels)
        loss.backward()
        self.assertGreater(model.embed.weight.grad.norm().item(), 0)
        self.assertGreater(model.blocks[0].mod[-1].weight.grad.norm().item(), 0)
        result = sample(model, video, labels, 2)
        self.assertEqual(result.shape, video.shape)
        self.assertFalse(result.requires_grad)

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            VideoDiT(patch=3)

    def test_text_conditioning(self):
        from minivideo.text import tokenize

        model = VideoDiT(classes=None, width=16, depth=1)
        video = torch.randn(1, *model.shape)
        ids = tokenize(["向右", "向左", "小方块向左移动"])
        batch = video.expand(3, *model.shape)
        output = model(batch, torch.zeros(3), ids)
        single = model(video, torch.zeros(1), tokenize(["向右"]))
        torch.testing.assert_close(output[:1], single)
        self.assertFalse(torch.allclose(output[0], output[1]))
        flow_loss(model, batch, ids).backward()
        self.assertGreater(model.text.embed.weight.grad.norm().item(), 0)
        self.assertGreater(model.blocks[0].cross.in_proj_weight.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            model(video, torch.zeros(1), torch.zeros(1, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            tokenize(["未知"])
