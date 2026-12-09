import torch


def train_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, batches: list[tuple[torch.Tensor, torch.Tensor]], scaler, amp_dtype: torch.dtype | None, clip: float) -> float:
    """One optimiser step over len(batches) micro-batches (gradient accumulation) -> mean loss."""
    raise NotImplementedError


def benchmark(config: dict, steps: int) -> dict[str, float]:
    """-> {'tokens_per_sec', 'mfu', 'peak_mem_gb'} for one speed-ladder configuration."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
