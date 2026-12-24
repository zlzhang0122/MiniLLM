"""Straight paths from Gaussian noise at t=0 to data at t=1."""
import torch
from torch.nn import functional as F


def flow_loss(model, video, labels):
    noise = torch.randn_like(video)
    t = torch.rand(video.size(0), device=video.device, dtype=video.dtype)
    mixed = torch.lerp(noise, video, t[:, None, None, None, None])
    return F.mse_loss(model(mixed, t, labels), video - noise)


@torch.no_grad()
def sample(model, noise, labels, steps=32):
    """Integrate the learned velocity with explicit Euler steps."""
    if steps < 1:
        raise ValueError("steps must be positive")
    x = noise
    for i in range(steps):
        t = x.new_full((x.size(0),), i / steps)
        x = x + model(x, t, labels) / steps
    return x
