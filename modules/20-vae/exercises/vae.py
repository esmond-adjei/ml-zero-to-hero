import torch
import torch.nn as nn


class VAE(nn.Module):
    def __init__(self, in_dim: int, hidden: int, latent: int): ...

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 1, 28, 28) -> (mu (B, latent), logvar (B, latent))."""
        raise NotImplementedError

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, latent) -> (B, 1, 28, 28) Bernoulli logits."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """-> (x_logits, mu, logvar)."""
        raise NotImplementedError


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """(B, latent) x2 -> (B,) KL(q(z|x) || N(0, I)), closed form."""
    raise NotImplementedError


def monte_carlo_kl(mu: torch.Tensor, logvar: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Same output as gaussian_kl, estimated by sampling."""
    raise NotImplementedError


def elbo_loss(x: torch.Tensor, x_logits: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (loss, recon, kl), each averaged over the batch, summed over dimensions."""
    raise NotImplementedError


@torch.no_grad()
def sample(model: VAE, n: int, device: torch.device) -> torch.Tensor:
    """-> (n, 1, 28, 28) images in [0, 1]."""
    raise NotImplementedError
