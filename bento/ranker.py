"""Candidate-only feature extraction and a stateless ranking boundary."""

from bento.eval.metrics import validate_order


def extract_candidate_features(candidates, schema, target, model):
    """Run once per candidate set and share across conditions; no user inputs."""
    response = model.complete(
        "features", {"candidates": candidates, "schema": schema.features[target]}
    )
    if (
        type(response) is not dict
        or set(response) != {"features"}
        or type(response["features"]) is not dict
    ):
        raise ValueError("candidate_features")
    features = response["features"]
    if set(features) != {c["id"] for c in candidates}:
        raise ValueError("candidate_feature_ids")
    for values in features.values():
        if type(values) is not list or any(
            type(v) is not str or v not in schema.features[target] for v in values
        ):
            raise ValueError("unknown_candidate_feature")
    return {key: sorted(set(values)) for key, values in features.items()}


class Ranker:
    def __init__(self, model, fetch_view):
        self.model, self.fetch_view = model, fetch_view

    def rank_context(self, context, candidates, task, top_k=5, feature_matches=None):
        ids = [c["id"] for c in candidates]
        if len(set(ids)) != len(ids) or not 1 <= top_k <= len(ids) <= 20:
            raise ValueError("ranking_request")
        if feature_matches is None or set(feature_matches) != set(ids):
            raise ValueError("shared_candidate_features_required")
        response = self.model.complete(
            "rank",
            {
                "context": context,
                "candidates": candidates,
                "task": task,
                "candidate_features": feature_matches,
            },
        )
        if type(response) is not dict or set(response) != {"order"}:
            raise ValueError("rank_response")
        order = validate_order(response["order"], ids)
        last = {
            e["feature"] for e in context.get("enums", []) if e["action"] == "RANK_LAST"
        }
        # Guarantee demotion relative to validated feature matches. Feature classification
        # itself is empirical; an unlisted property is unknown, not certified absent.
        order = sorted(
            order, key=lambda ident: bool(last & set(feature_matches[ident]))
        )
        return {"order": order, "top_ids": order[:top_k]}

    def rank(
        self, *, user, app, grant, candidates, task, top_k=5, feature_matches=None
    ):
        context = self.fetch_view(user=user, app=app, grant=grant)
        return self.rank_context(context, candidates, task, top_k, feature_matches)
