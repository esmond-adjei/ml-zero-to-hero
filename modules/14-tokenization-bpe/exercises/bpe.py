def get_pair_counts(ids: list[int], counts: dict[tuple[int, int], int] | None = None) -> dict[tuple[int, int], int]:
    """get_pair_counts([1, 2, 3, 1, 2]) -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}."""
    raise NotImplementedError


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """merge([1, 2, 3, 1, 2], (1, 2), 4) -> [4, 3, 4]."""
    raise NotImplementedError


class BPETokenizer:
    def __init__(self): ...

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learns vocab_size - 256 merges on top of the 256 byte tokens."""
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        """Invalid UTF-8 must not crash (use errors='replace')."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    def load(self, path: str) -> None:
        raise NotImplementedError
