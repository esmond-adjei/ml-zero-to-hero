from bpe import BPETokenizer

GPT2_SPLIT_PATTERN = None  # Copy it yourself from openai/gpt-2 src/encoder.py.


class RegexTokenizer(BPETokenizer):
    def __init__(self, pattern: str | None = None, special_tokens: dict[str, int] | None = None): ...

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Merges are learned within regex chunks only."""
        raise NotImplementedError

    def encode_ordinary(self, text: str) -> list[int]:
        """Ignores special tokens."""
        raise NotImplementedError

    def encode(self, text: str, allowed_special: str | set[str] = "none_raise") -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError
