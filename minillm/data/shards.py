"""Disk-backed JSONL offsets and deterministic, bounded-memory sampling."""

import hashlib
import random
from array import array

from .dataset import parse_pair, parse_record


def build_index(folder, index_path):
    """Scan each byte once, recording nonblank line offsets and content hashes."""
    single = folder / "train.jsonl"
    directory = folder / "train"
    if single.exists() and directory.exists():
        raise ValueError(f"{folder} 同时存在 train.jsonl 和 train/，请只保留一种")
    files = sorted(directory.rglob("*.jsonl")) if directory.is_dir() else [single]
    if not files:
        raise ValueError(f"{directory} 没有 JSONL 分片")
    shards = []
    tmp = index_path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        for path in files:
            digest = hashlib.sha256()
            offset = count = 0
            offsets = array("Q")
            with path.open("rb") as source:
                for line in source:
                    digest.update(line)
                    if line.strip():
                        offsets.append(offset)
                        count += 1
                        if len(offsets) == 8192:
                            offsets.tofile(output)
                            del offsets[:]
                    offset += len(line)
            offsets.tofile(output)
            shards.append((path.relative_to(folder).as_posix(), count, digest.hexdigest()))
    tmp.replace(index_path)
    return shards


class Shards:
    def __init__(self, folder, index_path, shards):
        self.folder = folder
        self.index_path = index_path
        self.shards = []
        self.size = 0
        for name, count, digest in shards:
            self.shards.append((folder / name, self.size, count))
            self.size += count
        # Preserve the original single-file checkpoint signature.
        self.signature = shards[0][2] if shards[0][0] == "train.jsonl" else shards
        if not self.size:
            raise ValueError(f"{folder} 中没有可用样本")

    def rows(self, stage, *, seed=0, epoch=0, shuffle_buffer=0, start=0,
             rank=0, world=1, reference=None):
        """Yield the rank's stride of the global order, with stable DPO row IDs."""
        order = self.shards.copy()
        if shuffle_buffer:
            random.Random(f"{seed}:{epoch}").shuffle(order)
        block = shuffle_buffer or 8192
        cursor = 0
        with self.index_path.open("rb") as index:
            for path, base, size in order:
                if cursor + size <= start:
                    cursor += size
                    continue
                first = max(0, start - cursor) // block * block
                with path.open("rb") as source:
                    index.seek((base + first) * array("Q").itemsize)
                    for begin in range(first, size, block):
                        offsets = array("Q")
                        offsets.fromfile(index, min(block, size - begin))
                        ids = list(range(len(offsets)))
                        if shuffle_buffer:
                            random.Random(f"{seed}:{epoch}:{base + begin}").shuffle(ids)
                        position = cursor + begin
                        skip = max(0, start - position)
                        skip += (rank - position - skip) % world
                        for slot in range(skip, len(ids), world):
                            local = ids[slot]
                            source.seek(offsets[local])
                            line = source.readline()
                            if stage == "dpo":
                                pair = parse_pair(line)
                                if reference is None:
                                    yield pair
                                else:
                                    yield pair, reference[base + begin + local]
                            else:
                                yield parse_record(line, stage == "sft", path, base + begin + local + 1)
                cursor += size
