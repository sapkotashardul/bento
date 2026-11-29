import pytest
from bento.batching import chronological_batches


def test_batching_preserves_all_evidence_and_boundaries():
    observations = [
        {"id": str(i), "timestamp": i, "text": "x" * (20 + i)} for i in range(10)
    ]
    batches = chronological_batches(
        observations, len, max_reviews=3, max_tokens=250, cutoff=11
    )
    assert [o for batch in batches for o in batch] == observations
    assert all(len(batch) <= 3 for batch in batches)
    with pytest.raises(ValueError, match="oversized"):
        chronological_batches(observations, len, max_tokens=10)
    with pytest.raises(ValueError, match="timeline"):
        chronological_batches(observations[::-1], len)
    with pytest.raises(ValueError, match="timeline"):
        chronological_batches(observations, len, cutoff=9)


def test_pilot_rejects_changed_artifacts_and_invalid_numbers(tmp_path):
    from test_contracts import _make_pilot_config
    from bento.eval.pilot_plan import summarize

    config = _make_pilot_config(tmp_path)
    (tmp_path / "prompts/prompt.txt").write_text("changed after review")
    assert "artifact_mismatch:prompts_dir" in summarize(config, tmp_path)["unresolved"]
    for value in (True, -1, 0, float("nan"), float("inf"), "2"):
        with pytest.raises(ValueError):
            summarize({**config, "max_run_hours": value}, tmp_path)
