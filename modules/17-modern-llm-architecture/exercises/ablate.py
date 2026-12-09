def build_variant(base_cfg: dict, rmsnorm: bool, rope: bool, swiglu: bool):
    """-> a model with the chosen components swapped in, params kept within ~5% of baseline."""
    raise NotImplementedError


def run_ablation(variants: dict[str, dict], tokens: int, seed: int) -> dict[str, dict]:
    """-> {name: {'val_loss', 'tokens_per_sec', 'params'}}."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
