import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


@unittest.skipUnless(importlib.util.find_spec("av"), "install video extra")
class PreprocessTests(unittest.TestCase):
    def test_cuts_offsets_groups_and_filters(self):
        import av
        import numpy as np
        from minivideo.preprocess import main
        from minivideo.data import VideoDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, levels in {"a": [10]*3 + [200]*5 + [180]*5,
                                 "b": [20, 25, 30, 35, 40], "c": [0]*3}.items():
                with av.open(str(root / f"{name}.mp4"), "w") as out:
                    stream = out.add_stream("mpeg4", rate=8)
                    stream.width, stream.height = 64, 32
                    for level in levels:
                        rgb = np.full((32, 64, 3), level, dtype=np.uint8)
                        out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
                    out.mux(stream.encode())
            manifest = root / "raw.jsonl"
            manifest.write_text("".join(json.dumps(dict(video=x+".mp4", caption=x))+"\n"
                                        for x in "aabc"))
            dest = root / "processed"
            with patch("sys.argv", ["prepare", str(manifest), str(dest), "--frames", "5"]):
                main()
            summary = json.loads((dest / "summary.json").read_text())
            self.assertEqual(summary["accepted"], 3)
            self.assertEqual(summary["duplicate"], 2)
            self.assertEqual(summary["no_complete_window"], 1)
            groups = []
            for split in ("train", "val"):
                data = VideoDataset(dest / f"{split}.jsonl", 5, 8, 16, 16)
                groups.append({caption for _, caption in data.rows})
                if len(data) == 2:
                    for i, expected in enumerate([200, 180]):
                        clip, _ = data[i]
                        torch.testing.assert_close(clip.mean(), torch.tensor(expected/127.5-1),
                                                   atol=.04, rtol=0)
            self.assertFalse(groups[0] & groups[1])
            filtered = root / "filtered"
            with patch("sys.argv", ["prepare", str(manifest), str(filtered), "--frames", "5",
                                    "--min-motion", "1"]):
                main()
            self.assertEqual(json.loads((filtered / "summary.json").read_text())["static"], 4)
