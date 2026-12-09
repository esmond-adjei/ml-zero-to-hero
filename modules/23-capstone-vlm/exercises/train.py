import torch.nn as nn


def set_trainable(vlm: nn.Module, stage: int, use_lora: bool) -> list[str]:
    """Freezes/unfreezes per stage -> names of trainable parameters."""
    raise NotImplementedError


def param_checksums(model: nn.Module) -> dict[str, float]:
    raise NotImplementedError


def train_stage(vlm: nn.Module, dataset, stage: int, cfg: dict) -> list[float]:
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
