"""Manifest-backed RGB clips and cached training pairs."""
import json
import math
import uuid
from pathlib import Path

import torch
from torch.utils.data import Dataset


class VideoDataset(Dataset):
    def __init__(self, manifest, frames=17, fps=8, height=256, width=256, buckets=()):
        if min(frames, fps, height, width) <= 0:
            raise ValueError("clip dimensions and fps must be positive")
        self.frames, self.fps = frames, fps
        self.height, self.width = height, width
        manifest = Path(manifest)
        self.rows = []
        self.buckets = buckets
        self.starts = []
        self.weights = []
        self.rejected = []
        for line in manifest.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = manifest.parent / row["video"]
            caption = row["caption"].strip()
            if not path.is_file() or not caption:
                raise ValueError(f"missing video or caption: {path}")
            weight = float(row.get("quality_score", 1))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("quality_score must be finite and positive")
            start = float(row.get("start_seconds", 0))
            if not math.isfinite(start) or start < 0:
                raise ValueError("invalid start_seconds")
            if row.get("fps", fps) != fps or row.get("frames", frames) != frames:
                raise ValueError("manifest sampling settings differ from requested fps or frames")
            self.starts.append(start)
            self.weights.append(weight)
            self.rejected.append(manifest.parent / row["rejected_video"] if "rejected_video" in row else None)
            self.rows.append((path, caption))
        if not self.rows:
            raise ValueError("empty manifest")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, caption = self.rows[index]
        return self.decode(path, offset=self.starts[index]), caption

    def decode(self, path, size=None, offset=0):
        import av

        images = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            origin = None
            if offset and stream.start_time is not None:
                origin = float(stream.start_time * stream.time_base)
                container.seek(stream.start_time + int(offset / stream.time_base), stream=stream)
            for frame in container.decode(video=0):
                if frame.time is None:
                    raise ValueError(f"missing frame timestamp: {path}")
                if origin is None:
                    origin = frame.time
                elapsed = frame.time - origin - offset
                if elapsed + 1e-7 < len(images) / self.fps:
                    continue
                image = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                _, h, w = image.shape
                if size is None:
                    size = min(self.buckets or [(self.height, self.width)],
                               key=lambda b: abs(math.log(w * b[0] / (h * b[1]))))
                height, width = size
                ch = min(h, max(1, w * height // width))
                cw = min(w, max(1, h * width // height))
                y, x = (h - ch) // 2, (w - cw) // 2
                crop = image[:, y:y+ch, x:x+cw].float()
                resized = torch.nn.functional.interpolate(
                    crop[None], size, mode="bilinear",
                    align_corners=False, antialias=True
                )[0]
                while len(images) < self.frames and len(images) / self.fps <= elapsed + 1e-7:
                    images.append(resized)
                if len(images) == self.frames:
                    break
        if len(images) != self.frames:
            raise ValueError(f"video too short for requested timestamps: {path}")
        return torch.stack(images, dim=1).div_(127.5).sub_(1)


@torch.no_grad()
def cache_pairs(dataset, directory, encode_video, encode_text, model):
    """Publish an index only after all samples have been encoded."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    shapes = []
    preferences = []
    for i in range(len(dataset)):
        video, caption = dataset[i]
        latent = encode_video(video.unsqueeze(0))[0].cpu()
        text = encode_text(caption)[0].cpu()
        shapes.append(list(latent.shape))
        if isinstance(dataset, VideoDataset) and dataset.rejected[i]:
            other = dataset.decode(dataset.rejected[i], video.shape[-2:])
            torch.save(encode_video(other.unsqueeze(0))[0].cpu(), directory / f"reject-{i}.pt")
            preferences.append(i)
        torch.save((latent, text), directory / f"{i}.pt")
    info = {"count": len(dataset), "model": str(model)}
    if isinstance(dataset, VideoDataset):
        info.update(id=uuid.uuid4().hex, shapes=shapes, weights=dataset.weights,
                    preferences=preferences, frames=dataset.frames, fps=dataset.fps)
        torch.save(encode_text("")[0].cpu(), directory / "empty.pt")
    (directory / "index.json").write_text(json.dumps(info), encoding="utf8")


class CachedPairs(Dataset):
    def __init__(self, directory, model):
        self.directory = Path(directory)
        info = json.loads((self.directory / "index.json").read_text(encoding="utf8"))
        if info["model"] != str(model):
            raise ValueError("cache model mismatch")
        self.info = info
        self.count = info["count"]
        if self.count < 1:
            raise ValueError("empty cache")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return torch.load(self.directory / f"{index}.pt", weights_only=True, map_location="cpu")
