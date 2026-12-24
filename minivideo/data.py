"""Manifest-backed RGB clips and cached training pairs."""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    def __init__(self, manifest, frames=17, fps=8, height=256, width=256):
        if min(frames, fps, height, width) <= 0:
            raise ValueError("clip dimensions and fps must be positive")
        self.frames, self.fps = frames, fps
        self.height, self.width = height, width
        manifest = Path(manifest)
        self.rows = []
        for line in manifest.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = manifest.parent / row["video"]
            caption = row["caption"].strip()
            if not path.is_file() or not caption:
                raise ValueError(f"missing video or caption: {path}")
            self.rows.append((path, caption))
        if not self.rows:
            raise ValueError("empty manifest")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import av

        path, caption = self.rows[index]
        images = []
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                if frame.time is None:
                    raise ValueError(f"missing frame timestamp: {path}")
                if not images:
                    start = frame.time
                elapsed = frame.time - start
                if elapsed + 1e-7 < len(images) / self.fps:
                    continue
                image = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                _, h, w = image.shape
                ch = min(h, max(1, w * self.height // self.width))
                cw = min(w, max(1, h * self.width // self.height))
                y, x = (h - ch) // 2, (w - cw) // 2
                crop = image[:, y:y+ch, x:x+cw].float()
                resized = torch.nn.functional.interpolate(
                    crop[None], (self.height, self.width), mode="bilinear",
                    align_corners=False, antialias=True
                )[0]
                while len(images) < self.frames and len(images) / self.fps <= elapsed + 1e-7:
                    images.append(resized)
                if len(images) == self.frames:
                    break
        if len(images) != self.frames:
            raise ValueError(f"video too short for requested timestamps: {path}")
        return torch.stack(images, dim=1).div_(127.5).sub_(1), caption


@torch.no_grad()
def cache_pairs(dataset, directory, encode_video, encode_text, model):
    """Publish an index only after all samples have been encoded."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for i in range(len(dataset)):
        video, caption = dataset[i]
        latent = encode_video(video.unsqueeze(0))[0].cpu()
        text = encode_text(caption)[0].cpu()
        torch.save((latent, text), directory / f"{i}.pt")
    info = {"count": len(dataset), "model": str(model)}
    (directory / "index.json").write_text(json.dumps(info), encoding="utf8")


class CachedPairs(Dataset):
    def __init__(self, directory, model):
        self.directory = Path(directory)
        info = json.loads((self.directory / "index.json").read_text(encoding="utf8"))
        if info["model"] != str(model):
            raise ValueError("cache model mismatch")
        self.count = info["count"]

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return torch.load(self.directory / f"{index}.pt", weights_only=True, map_location="cpu")
