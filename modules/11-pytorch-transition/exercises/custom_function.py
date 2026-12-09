import torch


class Im2ColConv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, stride: int, pad: int) -> torch.Tensor:
        """(N, C, H, W), (F, C, KH, KW), (F,) -> (N, F, OH, OW) using unfold-free im2col you write with tensor ops."""
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        """-> (dx, dw, db, None, None)."""
        raise NotImplementedError
