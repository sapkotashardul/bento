"""Candidate-ID metrics compatible with the previous prototype's nDCG definition."""
import math
import random
from statistics import mean


def validate_order(order,candidate_ids):
    if type(order) is not list or any(type(i) is not str for i in order):
        raise ValueError("invalid_order")
    if len(order)!=len(candidate_ids) or len(set(order))!=len(order) or set(order)!=set(candidate_ids):
        raise ValueError("invalid_permutation")
    return order


def ranking_metrics(order,relevance,k=5):
    validate_order(order,list(relevance))
    def dcg(values): return sum((2**g-1)/math.log2(i+2) for i,g in enumerate(values[:k]))
    gains=[relevance[i] for i in order]
    ideal=dcg(sorted(relevance.values(),reverse=True))
    ranks=[i+1 for i,g in enumerate(gains) if g>0]
    return {"ndcg_at_5":dcg(gains)/ideal if ideal else 0.0,
            "hit_at_5":float(any(r<=k for r in ranks)),"mrr":1/min(ranks) if ranks else 0.0}


def paired_bootstrap(left,right,draws=2000,seed=20261128):
    if set(left)!=set(right) or not left: raise ValueError("paired_users_required")
    deltas=[left[k]-right[k] for k in sorted(left)]
    rng=random.Random(seed)
    samples=sorted(mean(rng.choices(deltas,k=len(deltas))) for _ in range(draws))
    return {"mean_difference":mean(deltas),"ci95":[samples[int(.025*draws)],samples[min(draws-1,int(.975*draws))]],
            "paired_units":len(deltas),"bootstrap_draws":draws}

