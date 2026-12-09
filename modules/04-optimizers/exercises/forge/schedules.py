def step_decay(step: int, base_lr: float, drop: float, every: int) -> float:
    """step_decay(250, 0.1, 0.5, 100) -> 0.025."""
    raise NotImplementedError


def linear_warmup(step: int, base_lr: float, warmup_steps: int) -> float:
    raise NotImplementedError


def cosine_with_warmup(step: int, base_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0) -> float:
    """0 at step 0, base_lr at warmup_steps, min_lr at total_steps."""
    raise NotImplementedError
