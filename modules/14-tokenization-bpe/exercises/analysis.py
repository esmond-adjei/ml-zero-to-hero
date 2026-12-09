def bytes_per_token(tokenizer, text: str) -> float:
    raise NotImplementedError


def longest_tokens(tokenizer, k: int = 30) -> list[tuple[int, str]]:
    raise NotImplementedError


def compare_with_tiktoken(tokenizer, samples: dict[str, str]) -> dict[str, tuple[int, int]]:
    """{'prose': text, ...} -> {'prose': (your token count, tiktoken gpt2 count), ...}."""
    raise NotImplementedError
