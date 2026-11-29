"""Ranking quality metrics and paired user-level bootstrap intervals."""
from __future__ import annotations

import math
import random
from statistics import mean


def validate_order(order: list[str], candidate_ids: list[str]) -> list[str]:
    if type(order) is not list or any(type(item) is not str for item in order):
        raise ValueError("invalid_order")
    if len(order) != len(candidate_ids) or len(set(order)) != len(order) or set(order) != set(candidate_ids):
        raise ValueError("invalid_permutation")
    return order


def ranking_metrics(order: list[str], relevance: dict[str, int | float], k: int = 5) -> dict[str, float]:
    validate_order(order, list(relevance))

    def dcg(values: list[int | float]) -> float:
        return sum((2**gain - 1) / math.log2(idx + 2) for idx, gain in enumerate(values[:k]))

    gains = [relevance[item_id] for item_id in order]
    ideal = dcg(sorted(relevance.values(), reverse=True))
    positive_ranks = [idx + 1 for idx, gain in enumerate(gains) if gain > 0]
    return {
        "ndcg_at_5": dcg(gains) / ideal if ideal else 0.0,
        "hit_at_5": float(any(rank <= k for rank in positive_ranks)),
        "mrr": 1.0 / min(positive_ranks) if positive_ranks else 0.0,
    }


def paired_bootstrap(
    left: dict[str, float],
    right: dict[str, float],
    draws: int = 2000,
    seed: int = 20261128,
) -> dict:
    if set(left) != set(right) or not left:
        raise ValueError("paired_users_required")
    deltas = [left[user_id] - right[user_id] for user_id in sorted(left)]
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    lo = samples[int(0.025 * draws)]
    hi = samples[min(draws - 1, int(0.975 * draws))]
    return {
        "mean_difference": mean(deltas),
        "ci95": [lo, hi],
        "paired_units": len(deltas),
        "bootstrap_draws": draws,
    }
