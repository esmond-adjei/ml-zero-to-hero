import torch


def paper_schedule(optimizer: torch.optim.Optimizer, iters_per_epoch: int):
    """-> LR scheduler matching section 4.2's iteration-based decay."""
    raise NotImplementedError


def run(depth_n: int, residual: bool, augment: bool, seed: int, device: str) -> dict:
    """-> {'train_err': [...], 'test_err': [...]} per epoch; saves a checkpoint."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
