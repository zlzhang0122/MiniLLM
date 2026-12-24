import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from minivideo.data import CachedPairs, VideoDataset, cache_pairs


@unittest.skipUnless(importlib.util.find_spec("av"), "install video extra")
class DataTests(unittest.TestCase):
    def test_mp4_and_cache(self):
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with av.open(str(root / "test.mp4"), "w") as out:
                stream = out.add_stream("mpeg4", rate=8)
                stream.width, stream.height = 64, 32
                for i in range(9):
                    array = np.full((32, 64, 3), 30 * i, dtype=np.uint8)
                    array[:, :14] = 255
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")))
                out.mux(stream.encode())
            manifest = root / "data.jsonl"
            manifest.write_text('{"video":"test.mp4","caption":"渐亮"}', encoding="utf8")
            data = VideoDataset(manifest, 5, 4, 16, 16)
            x, caption = data[0]
            self.assertEqual(caption, "渐亮")
            self.assertEqual(x.shape, (3, 5, 16, 16))
            torch.testing.assert_close(x.mean((0, 2, 3)), torch.arange(5)*60/127.5-1,
                                       atol=0.04, rtol=0)
            cache_pairs(data, root/"cache", lambda v: v, lambda s: torch.tensor([[len(s)]]), "test")
            z, t = CachedPairs(root/"cache", "test")[0]
            torch.testing.assert_close(z, x)
            self.assertEqual(t.item(), 2)
            with self.assertRaises(ValueError):
                CachedPairs(root/"cache", "other")
            with self.assertRaisesRegex(ValueError, "too short"):
                VideoDataset(manifest, 6, 4, 16, 16)[0]
