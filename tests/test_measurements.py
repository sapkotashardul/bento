import json
from pathlib import Path

import httpx
import pytest

from bento.eval.overheads import estimate_cost, summarize, write_report
from bento.measurements import RpcMeasurements, inference_summary
from bento.scheduling import ScheduledViewStore
from bento.storage import PathORAMStore
from bento.views import PrivateViewStore


def test_body_counts_include_failures_without_retaining_payload():
    m = RpcMeasurements()
    m.add("research", 40, httpx.Response(200, content=b"private-reply"), 0.2)
    m.add("research", 70, None, 0.4)
    m.add("control", 10, httpx.Response(403, content=b"no"), 0.1)
    snap = m.snapshot()
    assert snap["phases"]["research"] == {
        "requests": 2,
        "request_body_bytes": 110,
        "response_body_bytes": 13,
        "missing_responses": 1,
        "http_errors": 0,
        "request_seconds": pytest.approx(0.6),
    }
    assert snap["phases"]["control"]["http_errors"] == 1
    assert "private-reply" not in json.dumps(snap)
    snap["phases"]["research"]["requests"] = 99
    assert m.snapshot()["phases"]["research"]["requests"] == 2


def test_failed_attempts_tokens_attacker_and_shared_allocation_not_double_counted(
    tmp_path,
):
    attempts = [
        {"stage": "rank", "ok": False, "seconds": 2, "input_tokens": 10},
        {
            "stage": "rank",
            "ok": True,
            "seconds": 3,
            "input_tokens": 10,
            "usage": {"completion_tokens": 5},
        },
        {
            "stage": "attacker",
            "ok": True,
            "seconds": 7,
            "input_tokens": 20,
            "usage": {"completion_tokens": 6},
        },
    ]
    cases = [
        {
            "model_mode": "fixture",
            "conditions": {
                "enum_cascade": {
                    "ok": True,
                    "ranking_seconds": 5,
                    "seconds": 6,
                    "retrieval_seconds": 1,
                }
            },
            "storage": {"disk_bytes": 900, "physical_io_bytes": 300},
            "inference_attempts": attempts,
        },
        {
            "model_mode": "fixture",
            "conditions": {"enum_cascade": {"ok": False}},
            "storage": {"disk_bytes": 900, "physical_io_bytes": 200},
        },
    ]
    value = summarize({"cases": cases})
    assert value["storage"]["shared_tree_allocation_bytes_max"] == 900
    assert value["storage"]["case_interval_totals"]["physical_io_bytes"] == 500
    stage = value["inference_by_stage_excluding_warmup"]
    assert stage["rank"]["attempts"] == 2 and stage["rank"]["failed_attempts"] == 1
    assert stage["rank"]["request_seconds"]["total"] == 5
    assert stage["rank"]["attempts_with_completion_usage"] == 1
    assert stage["attacker"]["evaluation_only"] is True
    assert (
        value["latency_seconds_by_condition"]["enum_cascade"]["failed_or_missing_cases"]
        == 1
    )
    assert value["cost"]["status"] == "not_measured"
    write_report(value, tmp_path)
    assert "fixture" in (tmp_path / "OVERHEADS.md").read_text()
    assert json.loads((tmp_path / "overheads.json").read_text()) == value


def test_cost_uses_full_lifetime_of_both_vms_including_idle():
    lifecycle = {
        "vms": [
            {
                "name": r,
                "created_at_unix": 100,
                "deleted_at_unix": 3700,
                "usd_per_hour": 8,
                "rate_source": "fixture",
            }
            for r in ["builder", "ranker"]
        ],
        "other_cost_usd": 2,
    }
    cost = estimate_cost(lifecycle, 2, 8)
    assert cost["total_usd"] == 18
    assert cost["all_in_usd_per_completed_user"] == 9
    assert cost["all_in_usd_per_completed_ranking"] == 2.25
    assert estimate_cost(lifecycle, 0, 0)["all_in_usd_per_completed_user"] is None
    for bad in [float("nan"), float("inf"), -1, True]:
        with pytest.raises(ValueError):
            estimate_cost({**lifecycle, "other_cost_usd": bad}, 2, 8)
    lifecycle["vms"][0]["deleted_at_unix"] = 50
    with pytest.raises(ValueError):
        estimate_cost(lifecycle, 2, 8)


def test_idle_slots_and_real_operation_padding_are_separate(tmp_path):
    oram = PathORAMStore(tmp_path / "store", capacity=4, payload_bytes=256)
    store = PrivateViewStore(oram, {("u", "small"): 1, ("u", "large"): 3})
    schedule = ScheduledViewStore(store)
    try:
        schedule.tick()  # idle read
        future = schedule._submit(schedule._writes, {("u", "small"): {"x": 1}})
        schedule.tick()
        future.result()
        assert [x["dummy_slot"] for x in schedule.trace] == [True, False]
        assert store.measurements["view_block_accesses"] == 1
        assert store.measurements["padding_block_accesses"] == 3
        assert store.measurements["written_json_bytes"] == 7
        assert store.measurements["written_reserved_bytes"] == 228
        assert oram.accesses == 3 + 4
    finally:
        schedule.close()
        oram.close()


def test_rejected_model_output_still_counts_reported_tokens(monkeypatch):
    from types import SimpleNamespace

    from bento.inference import HttpJsonModel

    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "length", "message": {"content": "bad"}}
                    ],
                    "usage": {"completion_tokens": 20},
                },
            )
        )
    )
    monkeypatch.setattr(httpx, "Client", lambda **kw: client)
    model = HttpJsonModel(
        "http://localhost/v1",
        "fixture",
        Path(__file__).parents[1] / "prompts",
        live=True,
        max_attempts=1,
        tokenizer=SimpleNamespace(chat=lambda *a: "test", count=lambda x: 1),
    )
    try:
        with pytest.raises(RuntimeError):
            model.complete("rank", {})
        stats = inference_summary(model.records)["rank"]
        assert stats["failed_attempts"] == 1
        assert stats["reported_completion_tokens"] == 20
    finally:
        model.close()


def test_startup_phase_failure_is_measured_without_exporting_secrets(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from bento.cloud.workload import Workload

    key = (
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    work = Workload(tmp_path, {"role": "builder", "controller_public": key.hex()})
    with pytest.raises(ValueError), work.phase("model_download_and_hash_verification"):
        raise ValueError("fixture download failure")
    metrics = work.metrics()
    assert metrics["startup_phase_seconds"]["model_download_and_hash_verification"] >= 0
    assert metrics["ready_elapsed_seconds"] is None
    assert work.local_controller_token not in json.dumps(metrics)
