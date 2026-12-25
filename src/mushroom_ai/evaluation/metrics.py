from typing import Iterable, Sequence


def recall_at_k(ranked_ids: Sequence[Sequence[str]], relevant_ids: Sequence[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(relevant in ranked[:k] for relevant, ranked in zip(relevant_ids, ranked_ids))
    return hits / len(relevant_ids)


def mrr(ranked_ids: Sequence[Sequence[str]], relevant_ids: Sequence[str]) -> float:
    if not relevant_ids:
        return 0.0
    reciprocal = 0.0
    for relevant, ranked in zip(relevant_ids, ranked_ids):
        if relevant in ranked:
            reciprocal += 1.0 / (ranked.index(relevant) + 1)
    return reciprocal / len(relevant_ids)
