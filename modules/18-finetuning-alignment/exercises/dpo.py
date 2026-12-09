import torch


def sequence_logprob(model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """(B, T), (B, T) with IGNORE_INDEX -> (B,) summed log-prob of the response tokens."""
    raise NotImplementedError


def dpo_loss(pi_chosen: torch.Tensor, pi_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> tuple[torch.Tensor, dict[str, float]]:
    """All (B,) -> (scalar loss, {'reward_chosen', 'reward_rejected', 'margin', 'accuracy'})."""
    raise NotImplementedError


def train_dpo(policy, reference, tokenizer, pairs, cfg: dict) -> list[dict]:
    """Reference stays frozen; returns per-step metrics."""
    raise NotImplementedError
