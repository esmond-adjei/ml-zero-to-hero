import torch


def pos_embed_similarity(pos_embed: torch.Tensor, grid: int) -> torch.Tensor:
    """(1, 1 + g*g, dim) -> (g, g, g, g) cosine similarity of each patch position to every other."""
    raise NotImplementedError


@torch.no_grad()
def mean_attention_distance(model, images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """-> (depth, heads) average pixel distance attended to."""
    raise NotImplementedError


@torch.no_grad()
def attention_rollout(model, image: torch.Tensor) -> torch.Tensor:
    """(C, H, W) -> (H/p, W/p) map of CLS attention propagated through all layers."""
    raise NotImplementedError
