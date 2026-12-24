import tempfile
import unittest
from pathlib import Path

import torch

from minivideo import VideoVAE, vae_loss
from minivideo.demo import preview, train


class VideoVAETests(unittest.TestCase):
    def test_shapes_and_gradients(self):
        model = VideoVAE(channels=3)
        video = torch.randn(2, 3, 4, 6, 8)
        reconstruction, mean, logvar = model(video)
        self.assertEqual(mean.shape, (2, 2, 2, 3, 4))
        self.assertEqual(reconstruction.shape, video.shape)
        self.assertFalse(torch.equal(reconstruction, model.decode(mean)))
        vae_loss(video, reconstruction, mean, logvar).backward()
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(), 0)
        model.eval()
        torch.testing.assert_close(model(video)[0], model.decode(mean))

    def test_loss(self):
        x = torch.zeros(2)
        y = torch.ones(2)
        self.assertEqual(vae_loss(x, x, x, x).item(), 0)
        self.assertEqual(vae_loss(x, y, y, x, beta=2, weights=3*y).item(), 4)

    def test_odd_frames(self):
        with self.assertRaises(ValueError):
            VideoVAE().encode(torch.randn(1, 1, 3, 8, 8))

    def test_latent_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            train(path / "model.pt", 1, text=True, rope=True, latent=True, vae_steps=1)
            preview(path, text=True, rope=True, latent=True)
            self.assertTrue((path / "preview.html").is_file())
