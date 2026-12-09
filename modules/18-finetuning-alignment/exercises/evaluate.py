def side_by_side(models: dict, tokenizer, prompts: list[str], gen_kwargs: dict) -> list[dict]:
    """-> [{'prompt', 'outputs': {name: text}}]; shuffle order per prompt for blind judging."""
    raise NotImplementedError


def win_rate(judgements: list[str], a: str, b: str) -> dict[str, float]:
    """judgements like ['a', 'tie', 'b', ...] -> {'a_wins', 'b_wins', 'ties'} fractions."""
    raise NotImplementedError
