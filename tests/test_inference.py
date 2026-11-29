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
