import hashlib
import json
import math
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from bento.eval.audit_amazon import positive_before_source_cutoff
from bento.eval.metrics import paired_bootstrap, ranking_metrics
from bento.eval.pilot_plan import (
    REQUIRED_PINS,
    REQUIRED_READINESS_CHECKS,
    artifact_sha256,
    summarize,
)
from bento.eval.prepare_candidates import (
    _resolve_duckdb_categories,
    load_excluded_users,
)
from bento.eval.validate_data import validate
from bento.protocol import FrameCodec, GrantAuthority, ProtocolError
from bento.schema import FeatureSchema


def test_frames_hide_payload_length_and_reject_replay():
    key = AESGCM.generate_key(bit_length=256)
    sender = FrameCodec(key, b"ingest")
    receiver = FrameCodec(key, b"ingest")

    frame_short = sender.seal(b"health observation")
    frame_dummy = sender.seal(dummy=True)
    frame_full = sender.seal(b"x" * sender.max_payload)

    assert len(frame_short) == len(frame_dummy) == len(frame_full) == 4096
    assert receiver.open(frame_short) == b"health observation"
    with pytest.raises(ProtocolError):
        receiver.open(frame_short)

    assert receiver.open(frame_dummy) is None
    assert receiver.open(frame_full) == b"x" * sender.max_payload
    with pytest.raises(ProtocolError):
        sender.seal(b"x" * (sender.max_payload + 1))

    wrong_context = FrameCodec(key, b"fetch")
    with pytest.raises(ProtocolError):
        wrong_context.open(frame_short)


def test_grant_binds_user_app_view_expiry_and_revocation():
    now = [100]
    authority = GrantAuthority(clock=lambda: now[0])
    token = authority.issue("u1", "food-app", "Food", ttl=10)
    claim = authority.verify(token, app="food-app", user="u1", view="Food")

    bad_checks = [
        {"app": "evil"},
        {"app": "food-app", "view": "Health"},
        {"app": "food-app", "user": "u2"},
    ]
    for kwargs in bad_checks:
        with pytest.raises(ProtocolError):
            authority.verify(token, **kwargs)

    authority.revoked.add(claim["grant_id"])
    with pytest.raises(ProtocolError):
        authority.verify(token, app="food-app")

    authority.revoked.clear()
    now[0] = 110
    with pytest.raises(ProtocolError):
        authority.verify(token, app="food-app")


def test_enum_rejects_extra_text_and_unknown_features():
    schema = FeatureSchema(Path(__file__).resolve().parents[1] / "schema.dev.json")
    valid_entry = {"feature": "texture.soft", "action": "PREFER"}
    assert schema.validate("Food", [valid_entry]) == [valid_entry]

    invalid_entries = [
        {**valid_entry, "because": "medical condition"},
        {"feature": "diagnosis.diabetes", "action": "PREFER"},
        {"feature": "texture.soft", "action": "MUST_AVOID"},
        {"feature": "texture.soft", "action": ["PREFER"]},
    ]
    for bad in invalid_entries:
        with pytest.raises(ValueError):
            schema.validate("Food", [bad])

    with pytest.raises(ValueError):
        schema.validate("Food", [valid_entry, valid_entry])


def test_metrics_and_user_pairing():
    relevance = {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0}
    assert ranking_metrics(list(relevance), relevance)["ndcg_at_5"] == 1
    assert ranking_metrics(["b", "a", "c", "d", "e", "f"], relevance)[
        "ndcg_at_5"
    ] == pytest.approx(1 / math.log2(3))
    assert ranking_metrics(["b", "c", "d", "e", "f", "a"], relevance)["ndcg_at_5"] == 0
    assert paired_bootstrap({"u": 1}, {"u": 0}, draws=100)["ci95"] == [1, 1]
    with pytest.raises(ValueError):
        paired_bootstrap({"u": 1}, {"v": 0})


def test_cutoff_excludes_ties_and_future_observations():
    rows = [{"timestamp": ts, "text": "x" * 130} for ts in (1, 2, 3, 4, 5)]
    prior, substantive = positive_before_source_cutoff(rows, {"timestamp": 3})
    assert [row["timestamp"] for row in prior] == [1, 2]
    assert len(substantive) == 2


def _make_pilot_config(tmp_path: Path) -> dict:
    (tmp_path / "schema.json").write_text("{}")
    (tmp_path / "prompts").mkdir(exist_ok=True)
    (tmp_path / "prompts/prompt.txt").write_text("test prompt")
    input_path = tmp_path / "inputs.json"
    payload = {"cases": [{"case_id": f"c{i}", "split": "dev"} for i in range(5)]}
    input_bytes = json.dumps(payload).encode()
    input_path.write_bytes(input_bytes)
    return {
        "project": "test-gcp-project",
        "split": "dev",
        "users": 5,
        "max_simultaneous_gpu_vms": 2,
        "max_run_hours": 2,
        "input_file": "inputs.json",
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "gpu": {"planning_rate_usd_per_hour": 8.0},
        "storage": {
            "total_persistent_disk_gib": 200,
            "usd_per_gib_hour": 0.00014,
            "budgeted_disk_hours": 8,
        },
        "network_logging_other_allowance_usd": 2.0,
        "allocated_first_run_usd": 40.0,
        "authorized_total_usd": 50.0,
        "spent_by_this_work_usd": 0.0,
        "max_calls_per_user": {"rank": 4},
        "max_attempts_per_call": 2,
        "max_new_tokens_per_attempt": 512,
        "status": "ready",
        **{pin: "pinned-value" for pin in REQUIRED_PINS},
        "schema_file": "schema.json",
        "prompts_dir": "prompts",
        "frozen_schema_sha256": artifact_sha256(tmp_path / "schema.json"),
        "frozen_prompts_sha256": artifact_sha256(tmp_path / "prompts"),
        "prelaunch_readiness": {check: True for check in REQUIRED_READINESS_CHECKS},
    }


def test_pilot_plan_requires_strict_boolean_readiness(tmp_path: Path):
    base = _make_pilot_config(tmp_path)
    ok = summarize(base, root=tmp_path)
    assert ok["launch_ready"] is True
    assert ok["unresolved"] == []

    # Empty readiness dict must fail with every required check unresolved.
    empty_cfg = {**base, "prelaunch_readiness": {}}
    res_empty = summarize(empty_cfg, root=tmp_path)
    assert res_empty["launch_ready"] is False
    assert set(REQUIRED_READINESS_CHECKS).issubset(res_empty["unresolved"])

    # String "false", string "true", and integer 1 are not boolean True.
    for bad_value in ("false", "true", 1, None, []):
        bad_readiness = {
            **base["prelaunch_readiness"],
            REQUIRED_READINESS_CHECKS[0]: bad_value,
        }
        res_bad = summarize(
            {**base, "prelaunch_readiness": bad_readiness}, root=tmp_path
        )
        assert res_bad["launch_ready"] is False
        assert REQUIRED_READINESS_CHECKS[0] in res_bad["unresolved"]

    # Non-dict readiness object must be rejected.
    res_nondict = summarize({**base, "prelaunch_readiness": None}, root=tmp_path)
    assert res_nondict["launch_ready"] is False
    assert "invalid_prelaunch_readiness" in res_nondict["unresolved"]

    # Extra unapproved readiness key must also block launch.
    extra_readiness = {**base["prelaunch_readiness"], "custom_gate": "false"}
    res_extra = summarize(
        {**base, "prelaunch_readiness": extra_readiness}, root=tmp_path
    )
    assert res_extra["launch_ready"] is False
    assert "custom_gate" in res_extra["unresolved"]

    # Whitespace-only or non-string pin must block launch.
    for bad_pin in ("   ", 123, True, None):
        res_pin = summarize({**base, REQUIRED_PINS[0]: bad_pin}, root=tmp_path)
        assert res_pin["launch_ready"] is False
        assert REQUIRED_PINS[0] in res_pin["unresolved"]

    # Status must explicitly equal "ready".
    res_status = summarize({**base, "status": "planning"}, root=tmp_path)
    assert res_status["launch_ready"] is False
    assert "launch_status_not_ready" in res_status["unresolved"]


def test_pilot_uses_case_specific_batched_call_limits(tmp_path):
    config = _make_pilot_config(tmp_path)
    config["max_calls_by_case"] = {
        f"c{i}": n for i, n in enumerate([19, 19, 21, 19, 19])
    }
    assert summarize(config, root=tmp_path)["logical_call_cap"] == 97
    config["max_calls_by_case"]["c0"] = -1
    with pytest.raises(ValueError, match="invalid_numeric"):
        summarize(config, root=tmp_path)
    del config["max_calls_by_case"]["c0"]
    with pytest.raises(ValueError, match="case_mismatch"):
        summarize(config, root=tmp_path)


def _write_synthetic_dataset(
    tmp_path: Path,
    *,
    protocol: str,
    observations: list[dict],
    min_substantive: int,
    max_observations: int,
    allow_short: bool,
) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    private_dir = data_dir / "private"
    results_dir = tmp_path / "results"
    private_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cutoff = 10_000
    candidates = [
        {
            "id": f"g{i:02d}",
            "title": f"Item {i}",
            "description": f"Description for item {i}",
        }
        for i in range(20)
    ]
    parents = [f"B00000{i:04d}" for i in range(20)]
    stat = {"count": 15, "mean": 4.5, "bucket": [9, 1]}

    model_cases = []
    label_cases = []
    eligible_cases = []
    for idx, split in enumerate(("dev", "eval")):
        case_id = f"amz_case{idx}"
        user_id = f"U{idx}"
        case_parents = [f"{p}_{idx}" for p in parents]
        model_obs = [
            {
                "id": f"o{j:02d}",
                "timestamp": obs["timestamp"],
                "rating": 5.0,
                "review_title": "Note",
                "text": obs["text"],
                "product_title": f"Source Product {j}",
            }
            for j, obs in enumerate(observations)
        ]
        raw_obs = [
            {
                "parent_asin": f"SRC_{idx}_{j}",
                "timestamp": obs["timestamp"],
                "rating": 5.0,
                "review_title": "Note",
                "text": obs["text"],
            }
            for j, obs in enumerate(observations)
        ]
        model_cases.append(
            {
                "case_id": case_id,
                "cutoff": cutoff,
                "source_category": "Health_and_Household",
                "target_view": "Food",
                "source_observations": model_obs,
                "candidates": candidates,
                "task": "Rank these comparable grocery products for the user.",
                "top_k": 5,
                "split": split,
            }
        )
        label_cases.append(
            {
                "case_id": case_id,
                "split": split,
                "positive_id": "g00",
                "original_candidate_parents": case_parents,
                "positive_pre_cutoff_stats": stat,
                "candidate_pre_cutoff_stats": [stat] * 20,
                "category": ["Grocery", "Snacks"],
                "available_matched_alternatives": 25,
            }
        )
        eligible_cases.append(
            {
                "case_id": case_id,
                "user_id": user_id,
                "cutoff": cutoff,
                "positive": {"parent_asin": case_parents[0], "timestamp": cutoff},
                "source_observations": raw_obs,
                "prior_source_parents": [o["parent_asin"] for o in raw_obs],
                "reviewed_target_parents": [case_parents[0]],
            }
        )

    model_path = data_dir / "amazon_model_inputs.json"
    model_path.write_text(
        json.dumps(
            {
                "protocol": protocol,
                "source_category": "Health_and_Household",
                "target_category": "Grocery_and_Gourmet_Food",
                "status": "frozen_data",
                "cases": model_cases,
            }
        )
    )
    (private_dir / "amazon_labels.json").write_text(json.dumps({"cases": label_cases}))
    (private_dir / "eligible_cases.json").write_text(json.dumps(eligible_cases))
    (results_dir / "amazon_candidates.json").write_text(
        json.dumps(
            {
                "protocol": protocol,
                "requested_dev": 1,
                "requested_eval": 1,
                "min_substantive": min_substantive,
                "max_observations": max_observations,
                "allow_short_observations": allow_short,
                "model_input_sha256": hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest(),
            }
        )
    )
    return data_dir, results_dir


def test_validate_data_supports_v2_short_and_long_histories(tmp_path: Path):
    long_obs = [{"timestamp": 100 + i, "text": "a" * 130} for i in range(10)]
    short_obs = [
        {"timestamp": 200, "text": "Low sugar portable breakfast."},
        {"timestamp": 201, "text": "Great flavor!"},
    ]
    all_obs = long_obs + short_obs

    data_dir, results_dir = _write_synthetic_dataset(
        tmp_path / "v2_ok",
        protocol="sampled-reranking-v2",
        observations=all_obs,
        min_substantive=10,
        max_observations=0,
        allow_short=True,
    )
    ok = validate(data_dir=data_dir, results_dir=results_dir)
    assert ok["passed"] is True
    assert ok["errors"] == []

    # Whitespace-only observation text must still be rejected.
    bad_obs = all_obs + [{"timestamp": 202, "text": "   \n\t  "}]
    data_dir, results_dir = _write_synthetic_dataset(
        tmp_path / "v2_empty_text",
        protocol="sampled-reranking-v2",
        observations=bad_obs,
        min_substantive=10,
        max_observations=0,
        allow_short=True,
    )
    res_empty = validate(data_dir=data_dir, results_dir=results_dir)
    assert res_empty["passed"] is False
    assert any("empty observation text" in err for err in res_empty["errors"])

    # Legacy v1 still enforces <= 8 observations and disallows short observations.
    data_dir, results_dir = _write_synthetic_dataset(
        tmp_path / "v1_strict",
        protocol="sampled-reranking-v1",
        observations=all_obs,
        min_substantive=3,
        max_observations=8,
        allow_short=False,
    )
    res_v1 = validate(data_dir=data_dir, results_dir=results_dir)
    assert res_v1["passed"] is False
    assert any("too many source observations" in err for err in res_v1["errors"])
    assert any("short observation" in err for err in res_v1["errors"])


def test_prepare_candidates_duckdb_config_and_exclusions(tmp_path: Path):
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    duckdb_path = audit_dir / "audit.duckdb"
    (audit_dir / "config.json").write_text(
        json.dumps(
            {"source": "Health_and_Household", "target": "Grocery_and_Gourmet_Food"}
        )
    )
    assert _resolve_duckdb_categories(duckdb_path, None, None) == (
        "Health_and_Household",
        "Grocery_and_Gourmet_Food",
    )
    with pytest.raises(ValueError, match="source_mismatch"):
        _resolve_duckdb_categories(duckdb_path, "Health_and_Personal_Care", None)

    excl_objects = tmp_path / "excl_objects.json"
    excl_objects.write_text(json.dumps([{"case_id": "hhdev_1", "user_id": "U1"}]))
    assert load_excluded_users(excl_objects) == {"U1"}

    excl_strings = tmp_path / "excl_strings.json"
    excl_strings.write_text(json.dumps(["U2", "U3"]))
    assert load_excluded_users(excl_strings) == {"U2", "U3"}
