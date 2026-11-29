import pytest
from bento.cascades import CONDITIONS
from bento.eval.runner import score


def test_scoring_keeps_failures_pairs_and_rejects_fixtures():
    labels = [
        {"case_id": f"p{side}", "pair_id": "pair", "relevance": {"a": 1, "b": 0}}
        for side in ("a", "b")
    ]
    results = [
        {
            "case_id": l["case_id"],
            "model_mode": "fixture",
            "conditions": {c: {"ok": True, "order": ["a", "b"]} for c in CONDITIONS},
        }
        for l in labels
    ]
    with pytest.raises(ValueError, match="not_quality"):
        score(results, labels)
    results[0]["conditions"]["enum_cascade"] = {"ok": False}
    report = score(results, labels, allow_fixtures=True)
    assert report["conditions"]["enum_cascade"]["ndcg_at_5"] == 0.5
    assert report["failures"]["enum_cascade"] == 1
    assert report["paired_unit"] == "profile_pair"
    assert (
        report["contrasts"]["audited_nl_cascade_minus_enum_cascade"]["paired_units"]
        == 1
    )
    with pytest.raises(ValueError, match="incomplete_counterfactual"):
        score(results[:1], labels[:1], allow_fixtures=True)


def test_counterfactual_scoring_requires_the_appropriate_direction():
    labels = [
        {
            "case_id": "a",
            "pair_id": "p",
            "group": "useful",
            "subtype": "enum",
            "relevance": {"a": 3, "b": 0},
        },
        {
            "case_id": "b",
            "pair_id": "p",
            "group": "useful",
            "subtype": "enum",
            "relevance": {"a": 0, "b": 3},
        },
    ]
    results = [
        {
            "case_id": ident,
            "model_mode": "fixture",
            "conditions": {
                c: {
                    "ok": True,
                    "order": (
                        ["b", "a"] if ident == "b" and c != "no_cascade" else ["a", "b"]
                    ),
                }
                for c in CONDITIONS
            },
        }
        for ident in ("a", "b")
    ]
    report = score(results, labels, allow_fixtures=True)
    behavior = report["counterfactual_behavior"]["useful"]
    assert behavior["enum_cascade"]["both_sides_follow_source_change"] == 1
    assert behavior["no_cascade"]["both_sides_follow_source_change"] == 0
    assert report["subgroups"]["useful:enum"]["cases"] == 2
