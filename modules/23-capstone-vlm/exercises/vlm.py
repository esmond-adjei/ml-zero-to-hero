import torch
import torch.nn as nn

IGNORE_INDEX = -100


class Projector(nn.Module):
    def __init__(self, vision_dim: int, llm_dim: int, kind: str = "mlp2x"): ...

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, P, vision_dim) -> (B, P, llm_dim)."""
        raise NotImplementedError


class VLM(nn.Module):
    def __init__(self, vision_encoder: nn.Module, projector: Projector, llm: nn.Module, image_token_id: int, feature_layer: int = -2): ...

    def image_features(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, P, vision_dim) patch features from the chosen encoder layer."""
        raise NotImplementedError

    def build_inputs(self, input_ids: torch.Tensor, labels: torch.Tensor, image_embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replaces each image placeholder with P embeddings -> (inputs_embeds (B, T', D), labels (B, T'), attention_mask (B, T'))."""
        raise NotImplementedError

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """-> scalar loss on response tokens only."""
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt_ids: torch.Tensor, max_new_tokens: int, **sampling) -> torch.Tensor:
        raise NotImplementedError
