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
    item = spec["properties"]["entries"]["items"]
    assert item["required"] == ["text", "parents"] and item["additionalProperties"] is False
    assert item["properties"]["parents"]["items"]["enum"] == ["p000001"]
    model.close()
