import numpy as np
import torch


def forge_to_torch(forge_model, torch_model: torch.nn.Module) -> None:
    """Copies every forge parameter into the matching torch parameter (mind the layout of Linear weights)."""
    raise NotImplementedError


def compare(forge_model, torch_model: torch.nn.Module, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """-> {'logits': max_abs_diff, '<param name>': max_abs_grad_diff, ...} after one forward/backward."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
