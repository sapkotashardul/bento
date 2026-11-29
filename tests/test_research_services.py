from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import secrets

from fastapi.testclient import TestClient
import pytest

from bento.eval.dry_run import FixtureModel
from bento.eval.research_services import (
    ResearchClient,
    ResearchViewFetcher,
    create_research_builder_app,
    create_research_ranker_app,
    research_app,
)
from bento.eval.runner import run_case, score
from bento.eval.runtime import SharedRuntime
from bento.schema import FeatureSchema
from bento.transport import TransportProfile


class RecordedFixture(FixtureModel):
    def __init__(self, role, events):
        super().__init__()
        self.role, self.events, self.records = role, events, []

    def complete(self, stage, payload):
        self.events.append((self.role, stage, deepcopy(payload)))
        self.records.append({"stage": stage, "ok": True})
        return super().complete(stage, payload)


def case(user):
    return {
        "case_id": user,
        "cutoff": 1000,
        "split": "dev",
        "target_view": "Food",
        "source_observations": [
            {
                "id": f"o{i}",
                "timestamp": 100 + i,
                "rating": 5,
                "review_title": "PRIVATE_REVIEW_TITLE",
                "product_title": "PRIVATE_SOURCE_PRODUCT",
                "text": f"Source observation {i} for {user}.",
            }
            for i in range(3)
        ],
        "candidates": [
            {
                "id": str(i),
                "title": f"PUBLIC_CANDIDATE_{i}",
                "description": "Fictional grocery item",
            }
            for i in range(6)
        ],
        "task": "Rank groceries",
        "top_k": 5,
    }


@pytest.fixture
def services(tmp_path):
    schema = FeatureSchema(Path(__file__).parents[1] / "schemas/food-v1.json")
    profile, key, events = TransportProfile.load(), secrets.token_bytes(32), []
    builder_model, ranker_model = (
        RecordedFixture("builder", events),
        RecordedFixture("ranker", events),
    )
    with ExitStack() as stack:
        runtime = stack.enter_context(
            SharedRuntime(
                ["alice", "bob"],
                path=tmp_path / "tree",
                model=builder_model,
                schema=schema,
            )
        )
        clients, sizes = {}, []

        def remote(payload):
            assert not runtime.builder.dirty
            return (
                clients["ranker"]
                .post(
                    "/research/rank",
                    json=payload,
                    headers={"Authorization": "Bearer builder-to-ranker"},
                )
                .raise_for_status()
                .json()
            )

        app = create_research_builder_app(
            runtime,
            controller_token="controller",
            ranker_token="ranker-to-builder",
            frame_sender=profile.channel("view", key, "research-test"),
            remote_ranking=remote,
            count_tokens=lambda s: len(s.split()),
            directory=tmp_path / "builder-results",
            max_reviews=1,
            enabled=True,
        )
        clients["builder"] = stack.enter_context(TestClient(app))
        fetcher = ResearchViewFetcher(
            ResearchClient(
                "http://testserver", "ranker-to-builder", client=clients["builder"]
            ),
            profile.channel("view", key, "research-test"),
        )
        original_post = fetcher.client.post

        def measured_post(path, payload):
            response = original_post(path, payload)
            sizes.append(len(response.content))
            return response

        fetcher.client.post = measured_post
        rank_app = create_research_ranker_app(
            builder_token="builder-to-ranker",
            allowed_cases=runtime.users,
            fetch_view=fetcher,
            ranker_model=ranker_model,
            attacker_model=ranker_model,
            schema=schema,
            enabled=True,
        )
        clients["ranker"] = stack.enter_context(TestClient(rank_app))
        yield clients, runtime, builder_model, ranker_model, events, sizes


def post_run(clients, payload):
    return clients["builder"].post(
        "/research/run", json=payload, headers={"Authorization": "Bearer controller"}
    )


def test_remote_matches_local_and_builds_views_once(services, tmp_path):
    clients, runtime, builder, ranker, events, sizes = services
    results = []
    for user in ("alice", "bob"):
        response = post_run(clients, case(user))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["batches"] == 3 and not result["errors"]
        assert all(v["ok"] for v in result["conditions"].values())
        local_model = FixtureModel()
        local = run_case(
            case(user),
            builder_model=local_model,
            ranker_model=local_model,
            attacker_model=local_model,
            schema=runtime.schema,
            count_tokens=lambda s: len(s.split()),
            directory=tmp_path / f"local-{user}",
            max_reviews=1,
        )
        for condition in local["conditions"]:
            assert (
                result["conditions"][condition]["order"]
                == local["conditions"][condition]["order"]
            )
            remote = result["view_storage"][condition]
            assert {k: remote[k] for k in local["view_storage"][condition]} == local[
                "view_storage"
            ][condition]
            assert (
                remote["view_frame_bytes"]
                == remote["view_wrapper_bytes"]
                + remote["view_padding_and_encryption_bytes"]
            )
            assert remote["view_frame_bytes"] == sizes[-1]
        assert "PRIVATE_REVIEW_TITLE" not in response.text
        assert "Source observation" not in response.text
        assert not (tmp_path / "builder-results").exists()
        assert {r["client_role"] for r in result["inference_attempts"]} == {
            "builder",
            "ranker",
        }
        results.append(result)
    assert builder.calls == Counter(propose=6, revise=4, enum=2, cascade=2, audit=2)
    assert ranker.calls == Counter(features=2, rank=8, attacker=10)
    assert sizes == [69632] * 8
    for role, stage, payload in events:
        if role == "builder":
            assert "PUBLIC_CANDIDATE" not in str(payload)
        else:
            assert stage in {"features", "rank", "attacker"}
            assert "PRIVATE_REVIEW_TITLE" not in str(payload)
            assert "PRIVATE_SOURCE_PRODUCT" not in str(payload)
    with pytest.raises(ValueError, match="not_quality"):
        score(
            results, [{"case_id": r["case_id"], "relevance": {"0": 1}} for r in results]
        )


def test_research_identity_labels_and_view_lifecycle(services):
    clients, runtime, builder, ranker, _, _ = services
    request = {"case_id": "alice", "condition": "full_gum"}
    backend = clients["builder"]
    for token, status in (("controller", 401), ("ranker-to-builder", 403)):
        assert (
            backend.post(
                "/research/view",
                json=request,
                headers={"Authorization": f"Bearer {token}"},
            ).status_code
            == status
        )
    assert backend.post("/research/run", json=case("alice")).status_code == 401
    for injected in (
        {"positive_id": "0"},
        {"relevance": {"0": 1}},
        {"source_facts": ["secret"]},
    ):
        assert post_run(clients, {**case("alice"), **injected}).status_code == 422
    modified = case("alice")
    modified["source_observations"][0]["user_id"] = "original-ID"
    assert post_run(clients, modified).status_code == 422
    assert post_run(clients, case("unregistered")).status_code == 403
    rank_request = {
        k: case("alice")[k] for k in ("case_id", "candidates", "task", "top_k")
    }
    assert (
        clients["ranker"]
        .post(
            "/research/rank",
            json={**rank_request, "source_observations": []},
            headers={"Authorization": "Bearer builder-to-ranker"},
        )
        .status_code
        == 422
    )
    assert (
        clients["ranker"]
        .post(
            "/research/rank",
            json=rank_request,
            headers={"Authorization": "Bearer controller"},
        )
        .status_code
        == 401
    )
    assert not builder.calls and not ranker.calls
    assert post_run(clients, case("alice")).status_code == 200
    before = builder.calls.copy(), ranker.calls.copy()
    assert post_run(clients, case("alice")).status_code == 409
    assert (
        clients["ranker"]
        .post(
            "/research/rank",
            json=rank_request,
            headers={"Authorization": "Bearer builder-to-ranker"},
        )
        .status_code
        == 409
    )
    assert before == (builder.calls, ranker.calls)
    assert (
        backend.post(
            "/research/view",
            json=request,
            headers={"Authorization": "Bearer ranker-to-builder"},
        ).status_code
        == 403
    )
    assert backend.post("/ingest").status_code == 404
    assert clients["ranker"].post("/rank").status_code == 404


def test_research_requires_explicit_mode_and_secure_remote_transport():
    with pytest.raises(ValueError, match="opt_in"):
        research_app("test", False)
    with pytest.raises(ValueError, match="tls_or_loopback"):
        ResearchClient("http://example.com", "secret")
