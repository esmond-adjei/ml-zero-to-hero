import torch


@torch.no_grad()
def manifold_grid(decode, n: int = 20, lim: float = 3.0) -> torch.Tensor:
    """2-D latent only -> (n*28, n*28) image tiling decodes over a grid (use Gaussian quantiles, as in the paper)."""
    raise NotImplementedError


@torch.no_grad()
def interpolate(decode, z0: torch.Tensor, z1: torch.Tensor, steps: int) -> torch.Tensor:
    """-> (steps, 1, 28, 28)."""
    raise NotImplementedError


def plot_latent_scatter(mu: torch.Tensor, labels: torch.Tensor, path: str) -> None:
    raise NotImplementedError
