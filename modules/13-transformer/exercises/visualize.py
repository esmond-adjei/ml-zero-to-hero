import torch


def plot_heads(weights: torch.Tensor, src_tokens: list[str], tgt_tokens: list[str], path: str) -> None:
    """(H, Tq, Tk) attention for one example -> grid of H heatmaps."""
    raise NotImplementedError
