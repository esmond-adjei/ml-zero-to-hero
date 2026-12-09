import torch

from gpt import GPT


def load_hf_state_dict(model_name: str = "gpt2") -> dict[str, torch.Tensor]:
    """Downloads the reference weights only (safetensors/transformers)."""
    raise NotImplementedError


def map_into(model: GPT, hf_sd: dict[str, torch.Tensor]) -> None:
    """Copies every tensor into your model, asserting shapes; transposes where layouts differ."""
    raise NotImplementedError


def check_logits(model: GPT, reference_logits: torch.Tensor, idx: torch.Tensor) -> float:
    """-> max abs diff."""
    raise NotImplementedError
