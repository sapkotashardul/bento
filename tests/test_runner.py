import pytest
from pathlib import Path
from bento.cascades import CONDITIONS
from bento.eval.dry_run import FixtureModel
from bento.eval.runtime import SharedRuntime
from bento.eval.runner import run_case
from bento.eval.runner import score
from bento.schema import FeatureSchema


def test_shared_runtime_keeps_users_separate_in_one_tree(tmp_path):
    model = FixtureModel()
    schema = FeatureSchema(Path(__file__).parents[1] / "schemas/food-v1.json")

    def case(user, text):
        return {
            "case_id": user,
            "cutoff": 2000,
            "source_observations": [
                {
                    "id": "same-observation-id",
                    "timestamp": 1000,
                    "rating": 5,
                    "review_title": "",
                    "text": text,
                    "product_title": "fictional product",
                }
            ],
            "candidates": [
                {"id": "a", "title": "fictional item", "description": "plain"}
            ],
            "task": "rank groceries",
            "top_k": 1,
        }

    with SharedRuntime(
        ["alice", "bob"], path=tmp_path / "shared-store", model=model, schema=schema
    ) as runtime:
        results = []
        for user, text in (
            ("alice", "Alice prefers a soft texture."),
            ("bob", "Bob prefers crunchy foods."),
        ):
            result = run_case(
                case(user, text),
                builder_model=model,
                ranker_model=model,
                attacker_model=None,
                schema=schema,
                count_tokens=lambda s: len(s.split()),
                directory=tmp_path / user,
                shared_runtime=runtime,
            )
            assert all(c["ok"] for c in result["conditions"].values())
            results.append(result)
        # Same observation IDs from different users remain different private memories.
        alice = runtime.builder.memory["alice"].snapshot()
        bob = runtime.builder.memory["bob"].snapshot()
        assert "soft texture" in str(alice) and "crunchy foods" not in str(alice)
        assert "crunchy foods" in str(bob) and "soft texture" not in str(bob)
        records = runtime.private_store.records
        assert (
            records[("alice", "Food:no_cascade")]["key"]
            != records[("bob", "Food:no_cascade")]["key"]
        )
        report = runtime.report()
        assert report["oram_files"] == 1 and report["users"] == 2
        assert (
            sum(r["storage"]["logical_accesses"] for r in results)
            == report["logical_accesses"]
        )
        assert all(r["storage"]["disk_bytes"] == report["disk_bytes"] for r in results)
        assert not list(tmp_path.glob("*/private-store"))
        raw = runtime.oram.disk.path.read_bytes()
        assert b"Alice prefers" not in raw and b"Bob prefers" not in raw
        with pytest.raises(ValueError, match="already_started"):
            run_case(
                case("alice", "Repeated"),
                builder_model=model,
                ranker_model=model,
                attacker_model=None,
                schema=schema,
                count_tokens=len,
                directory=tmp_path / "repeat",
                shared_runtime=runtime,
            )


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


def test_failed_cascade_is_not_reported_as_successful_empty_view(tmp_path):
    class BrokenCascade(FixtureModel):
        def complete(self, stage, payload):
            if stage == "cascade":
                raise RuntimeError("bounded_inference_failed")
            return super().complete(stage, payload)
    model = BrokenCascade()
    schema = FeatureSchema(Path(__file__).parents[1] / "schemas/food-v1.json")
    case = {"case_id": "alice", "cutoff": 2000,
            "source_observations": [{"id": "o1", "timestamp": 1000, "rating": 5,
                "review_title": "", "text": "Recovering from jaw surgery.", "product_title": "fixture"}],
            "candidates": [{"id": "a", "title": "soup", "description": "soft"}],
            "task": "rank groceries", "top_k": 1}
    result = run_case(case, builder_model=model, ranker_model=model, attacker_model=None,
        schema=schema, count_tokens=lambda s: len(s.split()), directory=tmp_path / "run")
    nl = result["conditions"]["audited_nl_cascade"]
    assert nl["ok"] is False and nl["ranking_ok"] is True
    assert nl["error"] == "view_construction_failed"
    assert result["conditions"]["no_cascade"]["ok"] is True
    assert result["view_decisions"][-1]["outcome"] == "invalid_or_failed"
