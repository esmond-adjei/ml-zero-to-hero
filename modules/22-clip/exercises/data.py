import torch
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    def __init__(self, records: list[tuple[str, str]], tokenizer, context_len: int, transform): ...

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (image (3, H, W), tokens (context_len,)); pick one caption at random if an image has several."""
        raise NotImplementedError


def templated_cifar_captions(labels: list[int], classnames: list[str], templates: list[str]) -> list[str]:
    raise NotImplementedError
