"""Binary relevance metrics from task.md, with zero for empty target sets."""
from math import log2
from collections.abc import Sequence, Set


def _validate(ranked: Sequence[int], k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")
    if len(ranked) != len(set(ranked)):
        raise ValueError("Recommendations must be unique")


def ndcg_at_k(ranked: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    _validate(ranked, k)
    if not relevant:
        return 0.0
    dcg = sum(1 / log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    idcg = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg


def recall_at_k(ranked: Sequence[int], relevant: Set[int], k: int = 100) -> float:
    _validate(ranked, k)
    if not relevant:
        return 0.0
    return sum(item in relevant for item in ranked[:k]) / len(relevant)
