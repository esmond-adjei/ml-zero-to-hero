from typing import Callable


def time_fn(fn: Callable[[], None], warmup: int = 3, repeats: int = 10, cuda: bool = False) -> float:
    """-> median seconds per call."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
