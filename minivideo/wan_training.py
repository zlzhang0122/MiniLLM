"""Sampling and flow objectives for cached Wan clips."""
import math
import random
from collections import defaultdict
from itertools import accumulate

import torch
import torch.nn.functional as F


class Batches:
    def __init__(self, pairs, dropout, weighted, preference):
        self.pairs = pairs
        self.dropout = dropout
        self.preference = preference
        info = getattr(pairs, "info", {})
        if dropout:
            if not (pairs.directory / "empty.pt").is_file():
                raise ValueError("rebuild cache for caption dropout")
            self.empty = self.load("empty.pt")
        if preference and info.get("preferences") != list(range(len(pairs))):
            raise ValueError("preference training requires rejected_video for every clip")
        if weighted and "weights" not in info:
            raise ValueError("rebuild cache for quality weighting")
        groups = defaultdict(list)
        for i, shape in enumerate(info.get("shapes", [()] * len(pairs))):
            groups[tuple(shape)].append(i)
        self.groups = list(groups.values())
        self.cumulative = [
            list(accumulate(info["weights"][i] if weighted else 1 for i in group))
            for group in self.groups
        ]
        self.totals = list(accumulate(c[-1] for c in self.cumulative))

    def load(self, name):
        return torch.load(self.pairs.directory / name, map_location="cpu", weights_only=True)

    def sample(self, size, rng):
        group = rng.choices(range(len(self.groups)), cum_weights=self.totals)[0]
        indices = rng.choices(self.groups[group], cum_weights=self.cumulative[group], k=size)
        clips, texts = [], []
        for i in indices:
            clip, text = self.pairs[i]
            clips.append(clip)
            texts.append(self.empty if rng.random() < self.dropout else text)
        if self.preference:
            clips.extend(self.load(f"reject-{i}.pt") for i in indices)
            texts *= 2
        return torch.stack(clips), torch.stack(texts)


def flow_loss(model, adapter, batch, sampling, beta):
    clean, text = batch
    clean = clean.to(adapter.device, torch.float32)
    text = text.to(adapter.device, adapter.dtype)
    size = len(clean) // 2 if beta else len(clean)
    if sampling == "logit-normal":
        t = torch.randn(size, device=clean.device).sigmoid() * 1000
    else:
        t = torch.randint(1, 1001, (size,), device=clean.device).float()
    noise = torch.randn_like(clean[:size])
    if beta:
        # Matched noise and time keep the two errors comparable.
        t = t.repeat(2)
        noise = torch.cat([noise, noise])
    noisy = torch.lerp(clean, noise, t.view(-1, 1, 1, 1, 1) / 1000).to(adapter.dtype)

    def errors(network):
        pred = network(hidden_states=noisy, timestep=t, encoder_hidden_states=text).sample
        return (pred.float() - (noise - clean)).square().flatten(1).mean(1)

    if not beta:
        return errors(model).mean()
    with torch.no_grad(), adapter.disable_adapter():
        reference = errors(adapter)
    chosen, rejected = (errors(model) - reference).chunk(2)
    return -F.logsigmoid(beta * (rejected - chosen)).mean()


def learning_rate(lr, step, warmup, schedule, steps):
    if step <= warmup:
        return lr * step / warmup
    if schedule == "cosine":
        progress = (step - warmup - 1) / (steps - warmup)
        return lr * (1 + math.cos(math.pi * progress)) / 2
    return lr


def step_rng(seed, step, rank, world):
    # Reconstruct the next batch and diffusion noise without replaying an epoch.
    value = (seed + step * world + rank) % (2**63)
    torch.manual_seed(value)
    return random.Random(value)
