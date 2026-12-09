import torch


@torch.no_grad()
def build_classifier(model, tokenizer, classnames: list[str], templates: list[str]) -> torch.Tensor:
    """-> (num_classes, D) averaged and re-normalised prompt embeddings."""
    raise NotImplementedError


@torch.no_grad()
def zero_shot_accuracy(model, classifier: torch.Tensor, loader) -> float:
    raise NotImplementedError


def recall_at_k(sim: torch.Tensor, k: int) -> tuple[float, float]:
    """(N_images, N_texts) with matches on the diagonal -> (image->text R@k, text->image R@k)."""
    raise NotImplementedError


def linear_probe(train_feats: torch.Tensor, train_y: torch.Tensor, test_feats: torch.Tensor, test_y: torch.Tensor) -> float:
    """Logistic regression on frozen features -> test accuracy."""
    raise NotImplementedError
