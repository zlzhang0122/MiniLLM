"""Small non-causal video VAE for B,C,T,H,W tensors in [-1, 1]."""
import torch
from torch import nn
from torch.nn import functional as F


class VideoVAE(nn.Module):
    def __init__(self, channels=1, latent_channels=2, hidden=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1), nn.SiLU(),
            nn.Conv3d(hidden, hidden, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(hidden, 2 * latent_channels, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(latent_channels, hidden, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose3d(hidden, hidden, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv3d(hidden, channels, 3, padding=1), nn.Tanh(),
        )

    def encode(self, video):
        if video.ndim != 5 or any(n < 2 or n % 2 for n in video.shape[2:]):
            raise ValueError("expected B,C,T,H,W with positive even T,H,W")
        mean, logvar = self.encoder(video).chunk(2, dim=1)
        return mean, logvar.clamp(-20, 10)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, video):
        mean, logvar = self.encode(video)
        z = mean
        if self.training:
            z = mean + torch.randn_like(mean) * (0.5 * logvar).exp()
        return self.decode(z), mean, logvar


def vae_loss(video, reconstruction, mean, logvar, beta=0.001, weights=None):
    errors = F.mse_loss(reconstruction, video, reduction="none")
    mse = errors.mean() if weights is None else (errors * weights).mean()
    kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).mean()
    return mse + beta * kl
