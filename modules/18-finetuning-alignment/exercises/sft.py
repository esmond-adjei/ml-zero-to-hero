import torch

IGNORE_INDEX = -100


def apply_chat_template(messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """[{'role': 'user', 'content': ...}, ...] -> a single prompt string with your role markers."""
    raise NotImplementedError


def tokenize_with_mask(messages: list[dict[str, str]], tokenizer, max_len: int) -> tuple[list[int], list[int]]:
    """-> (input_ids, labels) where labels are IGNORE_INDEX for every non-assistant token."""
    raise NotImplementedError


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (input_ids (B, T), labels (B, T), attention_mask (B, T))."""
    raise NotImplementedError


def train_sft(model, tokenizer, dataset, cfg: dict) -> None:
    raise NotImplementedError
