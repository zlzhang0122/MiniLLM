"""Build timestamped Wan manifests without transcoding the source videos."""
import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

import av
import numpy as np


def windows(path, frames, fps, cut):
    """Detect cuts before subsampling. Keep only one window of thumbnails."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = None if stream.start_time is None else float(stream.start_time * stream.time_base)
        last = None
        samples = []
        start = None
        for frame in container.decode(video=0):
            if frame.time is None:
                raise ValueError(f"missing timestamps in {path}")
            if origin is None:
                origin = frame.time
            t = max(0., frame.time - origin)
            thumb = frame.reformat(width=96, height=64, format="rgb24").to_ndarray()
            if last is not None and np.abs(thumb.astype(np.int16) - last).mean() >= cut:
                samples = []
                start = None
            last = thumb
            if start is None:
                start = t
            while len(samples) < frames and t - start + 1e-7 >= len(samples) / fps:
                samples.append(thumb)
            if len(samples) == frames:
                yield start, np.stack(samples)
                samples = []
                start = None


def analyze(rgb):
    gray = rgb.mean(axis=3, dtype=np.float32)
    motion = float(np.abs(np.diff(gray, axis=0)).mean())
    center = gray[:, 1:-1, 1:-1]
    laplace = (gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1] +
               gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:] - 4 * center)
    sharpness = float(laplace.var())
    # Static edges in corners can also be part of the background.
    fixed = (np.abs(laplace).min(axis=0) > 30) & (center.std(axis=0) < 4)
    corner = max(fixed[y:y+14, x:x+22].mean() for y in (0, 48) for x in (0, 72))
    small = rgb.reshape(len(rgb), 8, 8, 12, 8, 3).mean(axis=(2, 4))
    fingerprint = hashlib.sha256((small // 16).astype("uint8").tobytes()).hexdigest()
    return dict(motion=motion, sharpness=sharpness, review_watermark=bool(corner > .08),
                fingerprint=fingerprint)


def generate(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    seen = set()
    rows = []
    with (out / "audit.jsonl").open("w", encoding="utf8") as audit:
        for line in args.manifest.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            path = (args.manifest.parent / item["video"]).resolve(strict=True)
            group = str(item.get("source_id", os.path.relpath(path, args.manifest.parent)))
            weight = float(item.get("quality_score", 1))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"invalid quality_score for {path}")
            found = False
            for start, images in windows(path, args.frames, args.fps, args.cut):
                found = True
                metrics = analyze(images)
                row = dict(video=os.path.relpath(path, out), source_id=group,
                           start_seconds=start, fps=args.fps, frames=args.frames, **metrics)
                if metrics["sharpness"] < args.min_sharpness:
                    reason = "blur"
                elif metrics["motion"] < args.min_motion:
                    reason = "static"
                elif metrics["fingerprint"] in seen:
                    reason = "duplicate"
                else:
                    caption = item.get("caption", "").strip()
                    if args.captioner:
                        caption = subprocess.check_output(
                            [str(args.captioner.resolve()), str(path), str(start),
                             str(args.frames), str(args.fps)], text=True, timeout=300).strip()
                    if not caption:
                        raise ValueError(f"missing caption for {path}")
                    seen.add(metrics["fingerprint"])
                    row.update(caption=caption, quality_score=weight)
                    rows.append(row)
                    reason = "accepted"
                counts[reason] += 1
                print(json.dumps(dict(row, status=reason), ensure_ascii=False), file=audit)
            if not found:
                counts["no_complete_window"] += 1
                print(json.dumps(dict(video=str(path), status="no_complete_window")), file=audit)
    groups = sorted({r["source_id"] for r in rows},
                    key=lambda group: hashlib.sha256(group.encode()).digest())
    n = min(len(groups)-1, max(1, round(len(groups)*args.val_fraction))) if groups and args.val_fraction else 0
    val = set(groups[:n])
    for split in ("train", "val"):
        selected = [r for r in rows if (r["source_id"] in val) == (split == "val")]
        counts[split] = len(selected)
        with (out / f"{split}.jsonl").open("w", encoding="utf8") as f:
            for row in selected:
                print(json.dumps(row, ensure_ascii=False), file=f)
    (out / "summary.json").write_text(json.dumps(counts, indent=2))
    print(dict(counts))
    if not rows:
        raise ValueError("no usable clips, inspect audit.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--cut", type=float, default=60)
    parser.add_argument("--min-motion", type=float, default=0)
    parser.add_argument("--min-sharpness", type=float, default=0)
    parser.add_argument("--val-fraction", type=float, default=.1)
    parser.add_argument("--captioner", type=Path)
    args = parser.parse_args()
    if (args.frames < 5 or args.frames % 4 != 1 or args.fps < 1 or not 0 < args.cut <= 256
            or not 0 <= args.val_fraction < 1 or min(args.min_motion, args.min_sharpness) < 0):
        parser.error("invalid sampling settings, thresholds or validation fraction")
    generate(args)


if __name__ == "__main__":
    main()
