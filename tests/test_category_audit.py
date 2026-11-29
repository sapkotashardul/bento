import gzip
import json

import pytest

duckdb = pytest.importorskip("duckdb")
from bento.eval import audit_category as audit


def write_rows(path, rows):
    with gzip.open(path, "wt") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def make_review(user, ts, parent="p", verified=True, rating=5, text="a" * 125):
    return {
        "user_id": user,
        "timestamp": ts,
        "parent_asin": parent,
        "verified_purchase": verified,
        "rating": rating,
        "text": text,
        "title": "Review",
        "ignored_field": ["x"],
    }


def test_complete_overlap_cutoffs_and_untruncated_dev_history(tmp_path):
    src = tmp_path / "src.gz"
    gro = tmp_path / "gro.gz"
    meta = tmp_path / "meta.gz"

    source = [make_review("a", ts) for ts in (10, 10, 20, 30, 35)]
    source += [make_review("b", 10, verified=False), make_review("source_only", 10)]
    source += [make_review("long", ts, parent=f"p{ts}") for ts in range(1, 13)]

    target = [
        make_review("a", 30, "good"),
        make_review("a", 40, "missing_metadata"),
        make_review("b", 30, "good", verified=False),
        make_review("grocery_only", 30, "good"),
        make_review("long", 30, "good"),
    ]
    write_rows(src, source)
    write_rows(gro, target)
    write_rows(meta, [{"parent_asin": "good", "title": "Product", "features": ["Details"], "description": []}])

    db = duckdb.connect()
    audit.build_tables(db, src, gro, meta, min_chars=120)
    report = audit.summarize(db)

    assert report["counts"]["overlap_any_review"] == 3
    assert report["counts"]["overlap_verified_in_both"] == 2
    assert report["counts"]["verified_source_duplicates_removed"] == 1
    assert db.execute(
        "SELECT cutoff, prior_verified, prior_substantive FROM user_audit WHERE user_id = 'a'"
    ).fetchone() == (30, 2, 2)

    cases, exclusions = audit.sample_dev(db, "test", 32)
    assert len(cases) == 1
    assert len(cases[0]["source_observations"]) == 12
    assert exclusions[0]["user_id"] == "long"
    assert all(obs["timestamp"] < cases[0]["cutoff"] for obs in cases[0]["source_observations"])
    assert "positive_parent" not in cases[0]

    # Resuming against existing tables must preserve counts and sampled cases.
    audit.build_tables(db, src, gro, meta, min_chars=120)
    assert audit.summarize(db) == report
    assert audit.sample_dev(db, "test", 32) == (cases, exclusions)
    db.close()
