import torch


@torch.no_grad()
def layer_response_stds(model: torch.nn.Module, x: torch.Tensor) -> list[float]:
    """-> std of each block's output before the final addition/ReLU, via forward hooks."""
    raise NotImplementedError


def plot_curves(runs: dict[str, dict], path: str) -> None:
    """Training (dashed) and test (solid) error vs epoch, one colour per run."""
    raise NotImplementedError
