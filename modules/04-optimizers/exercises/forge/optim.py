from forge.tensor import Tensor


class Optimizer:
    def __init__(self, params: list[Tensor], lr: float): ...

    def zero_grad(self) -> None:
        raise NotImplementedError

    def step(self) -> None:
        """Updates every param in place using its .grad."""
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params: list[Tensor], lr: float, momentum: float = 0.0, nesterov: bool = False): ...


class RMSProp(Optimizer):
    def __init__(self, params: list[Tensor], lr: float = 1e-3, alpha: float = 0.99, eps: float = 1e-8): ...


class Adam(Optimizer):
    def __init__(self, params: list[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, bias_correction: bool = True): ...


def clip_grad_norm(params: list[Tensor], max_norm: float) -> float:
    """Rescales all grads in place so their global L2 norm <= max_norm; returns the norm before clipping."""
    raise NotImplementedError
