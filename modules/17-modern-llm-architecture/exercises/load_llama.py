import torch

from llama import Llama, LlamaConfig


def config_from_hf(config_json: dict) -> LlamaConfig:
    raise NotImplementedError


def map_into(model: Llama, hf_sd: dict[str, torch.Tensor]) -> None:
    """Asserts every shape; mind the RoPE layout convention used by the checkpoint."""
    raise NotImplementedError


def check_logits(model: Llama, reference_logits: torch.Tensor, idx: torch.Tensor) -> float:
    raise NotImplementedError
