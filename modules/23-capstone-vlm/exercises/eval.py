def caption_samples(vlm, images: list, tokenizer) -> list[str]:
    raise NotImplementedError


def vqa_exact_match(vlm, items: list[dict], tokenizer) -> float:
    """items: [{'image', 'question', 'answers': [...]}] -> accuracy."""
    raise NotImplementedError


def pope_probe(vlm, items: list[dict], tokenizer) -> dict[str, float]:
    """items: [{'image', 'object', 'present': bool}] -> {'accuracy', 'precision', 'recall', 'yes_ratio'}."""
    raise NotImplementedError


def chat(vlm, tokenizer, image_path: str) -> None:
    """Interactive loop: ask questions about one image."""
    raise NotImplementedError
