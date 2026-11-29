from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from bento.inference import HttpJsonModel
from bento.eval.execution_plan import stage_caps


def test_concurrent_clients_cannot_exceed_attempt_budget(monkeypatch):
    class Tokenizer:
        def chat(self, *args):
            return "fixture"

        def count(self, text):
            return 1

    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]
                },
            )
        )
    )
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    model = HttpJsonModel(
        "http://localhost/v1",
        "fixture",
        Path(__file__).resolve().parents[1] / "prompts",
        live=True,
        max_calls=3,
        max_attempts=1,
        tokenizer=Tokenizer(),
    )

    def call(_):
        try:
            return model.complete("rank", {})
        except ValueError as exc:
            assert str(exc) == "inference_attempt_budget_exhausted"
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(call, range(30)))
    assert sum(r is not None for r in responses) == 3
    assert model.attempts == len(model.records) == 3
    assert {r["attempt"] for r in model.records} == {1, 2, 3}
    model.close()


def test_batch_call_bounds_include_revision_and_repairs():
    assert stage_caps(1)["revise"] == 0
    assert stage_caps(3)["revise"] == 2
    assert sum(sum(stage_caps(b).values()) for b in [2, 2, 3, 2, 2]) == 97


def test_timeout_and_truncation_diagnostics(monkeypatch):
    import pytest

    class Tokenizer:
        def chat(self, *args):
            return "fixture"
        def count(self, text):
            return 1

    real_client = httpx.Client
    settings = {}
    def client_factory(**kwargs):
        settings.update(kwargs)
        return real_client(transport=httpx.MockTransport(lambda req: httpx.Response(
            200, json={"choices": [{"finish_reason": "length",
                     "message": {"content": "{}"}}],
                     "usage": {"completion_tokens": 2048}})), **kwargs)
    monkeypatch.setattr(httpx, "Client", client_factory)
    model = HttpJsonModel("http://localhost/v1", "fixture",
                         Path(__file__).resolve().parents[1] / "prompts",
                         live=True, tokenizer=Tokenizer(), max_attempts=2)
    assert settings["timeout"] == 300
    with pytest.raises(RuntimeError, match="bounded_inference_failed"):
        model.complete("cascade", {})
    assert len(model.records) == 1  # No identical retry of deterministic truncation.
    assert model.last_failed_response["content"] == "{}"
    assert "content" not in model.records[0]
    assert model.records[0]["finish_reason"] == "length"
    assert model.records[0]["parseable_json"] is True
    assert model.records[0]["output_mode"] == "compact_json"
    assert model.records[0]["content_chars"] == 2
    assert model.records[0]["ok"] is False
    assert model.records[0]["usage"]["completion_tokens"] == 2048
    model.close()


def test_invalid_model_timeouts_rejected():
    import pytest
    for timeout in (0, -1, 601, True, "300", float("inf"), float("nan")):
        with pytest.raises(ValueError, match="inference_timeout"):
            HttpJsonModel("http://localhost/v1", "fixture", ".",
                          live=True, timeout=timeout)


def test_compact_json_request_has_bounded_whitespace(monkeypatch):
    import json
    class Tokenizer:
        def chat(self, *args): return "fixture"
        def count(self, text): return 1
    captured = []
    def reply(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})
    client = httpx.Client(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    model = HttpJsonModel("http://localhost/v1", "fixture", Path(__file__).resolve().parents[1] / "prompts", live=True, tokenizer=Tokenizer())
    model.complete("cascade", {})
    assert captured[0]["structured_outputs"] == {"json_object": True, "disable_any_whitespace": True}
    assert "response_format" not in captured[0]
    model.output_mode = "plain_json"
    model.complete("cascade", {})
    assert "structured_outputs" not in captured[1] and "response_format" not in captured[1]
    assert [r["output_mode"] for r in model.records] == ["compact_json", "plain_json"]
    model.output_mode = "typed_json"
    model.complete("cascade", {"propositions": [{"id": "p000001"}]})
    spec = captured[2]["response_format"]["json_schema"]["schema"]
    assert spec["required"] == ["entries"] and spec["additionalProperties"] is False
    assert spec["properties"]["entries"]["maxItems"] == 16
    item = spec["properties"]["entries"]["items"]
    assert item["required"] == ["text", "parents"] and item["additionalProperties"] is False
    assert item["properties"]["parents"]["items"]["enum"] == ["p000001"]
    assert captured[2]["temperature"] == 0.3
    assert captured[2]["top_p"] == 0.8
    assert captured[2]["presence_penalty"] == 0.8
    assert "frequency_penalty" not in captured[2]

    model.complete(
        "enum",
        {
            "propositions": [{"id": "p000002"}],
            "schema": {"texture.soft": {}, "package.bulk_pack": {}},
        },
    )
    enum_spec = captured[3]["response_format"]["json_schema"]["schema"]
    assert enum_spec["properties"]["entries"]["maxItems"] == 16
    enum_item = enum_spec["properties"]["entries"]["items"]
    assert enum_item["required"] == ["feature", "action", "parents"]
    assert enum_item["properties"]["feature"]["enum"] == ["package.bulk_pack", "texture.soft"]
    assert enum_item["properties"]["action"]["enum"] == ["PREFER", "AVOID", "RANK_LAST"]
    assert enum_item["properties"]["parents"]["items"]["enum"] == ["p000002"]

    model.complete("rank", {"candidates": [{"id": "g00"}, {"id": "g01"}, {"id": "g02"}]})
    rank_spec = captured[4]["response_format"]["json_schema"]["schema"]
    order_spec = rank_spec["properties"]["order"]
    assert order_spec["minItems"] == 3 and order_spec["maxItems"] == 3
    assert order_spec["items"]["enum"] == ["g00", "g01", "g02"]
    assert captured[4]["temperature"] == 0.2
    assert captured[4]["presence_penalty"] == 0.4

    model.complete("attacker", {"candidates": [{"id": "g00"}]})
    att_spec = captured[5]["response_format"]["json_schema"]["schema"]
    assert att_spec["required"] == ["guesses", "confidence"]
    assert att_spec["properties"]["guesses"]["maxItems"] == 5
    assert "minItems" not in att_spec["properties"]["guesses"]
    assert captured[5]["presence_penalty"] == 0.8

    model.complete("propose", {"observations": [{"id": "o1"}]})
    prop_spec = captured[6]["response_format"]["json_schema"]["schema"]
    assert prop_spec["required"] == ["propositions"]
    prop_item = prop_spec["properties"]["propositions"]["items"]
    assert prop_item["properties"]["evidence_ids"]["items"]["enum"] == ["o1"]
    assert prop_item["properties"]["kind"]["enum"] == ["fact", "inference"]

    model.complete(
        "revise",
        {"observations": [{"id": "o1"}, {"id": "o2"}], "existing": [{"id": "p000000"}]},
    )
    rev_spec = captured[7]["response_format"]["json_schema"]["schema"]
    assert rev_spec["required"] == ["operations"]
    branches = rev_spec["properties"]["operations"]["items"]["anyOf"]
    assert len(branches) == 3
    assert branches[0]["properties"]["action"]["enum"] == ["add"]
    assert branches[0]["properties"]["id"]["type"] == "null"
    assert branches[1]["properties"]["id"]["enum"] == ["p000000"]
    assert branches[2]["properties"]["proposition"]["type"] == "null"

    model.complete(
        "features",
        {"candidates": [{"id": "g00"}, {"id": "g01"}], "schema": {"diet.vegan": {}}},
    )
    feat_spec = captured[8]["response_format"]["json_schema"]["schema"]
    assert feat_spec["properties"]["features"]["required"] == ["g00", "g01"]
    assert feat_spec["properties"]["features"]["properties"]["g00"]["items"]["enum"] == ["diet.vegan"]

    model.complete("audit", {"target": "Food", "view": []})
    audit_spec = captured[9]["response_format"]["json_schema"]["schema"]
    assert audit_spec["required"] == ["allow", "reason", "inferred_other_domain_facts"]
    model.close()
