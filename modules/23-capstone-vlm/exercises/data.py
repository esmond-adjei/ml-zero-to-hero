import torch
from torch.utils.data import Dataset


class CaptionAlignmentDataset(Dataset):
    """Stage 1: (image, caption) -> a single-turn sample asking for a short description."""

    def __init__(self, records: list[dict], image_root: str, tokenizer, transform, max_len: int): ...

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """-> {'image', 'input_ids', 'labels'}."""
        raise NotImplementedError


class VisualConversationDataset(Dataset):
    """Stage 2: multi-turn conversations in LLaVA's JSON format."""

    def __init__(self, records: list[dict], image_root: str, tokenizer, transform, max_len: int): ...

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        raise NotImplementedError


def collate(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    raise NotImplementedError
