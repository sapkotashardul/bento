import gzip
import json

import pytest

duckdb = pytest.importorskip("duckdb")
from bento.eval import audit_category as audit
from bento.eval.prepare_candidates import prepare
from bento.eval.validate_data import validate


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


def test_duckdb_to_candidates_and_validation_end_to_end(tmp_path):
    cache = tmp_path / "cache"
    audit_dir = tmp_path / "audit"
    data_dir = tmp_path / "data_hh"
    results_dir = tmp_path / "results_hh"
    cache.mkdir()
    audit_dir.mkdir()

    src_gz = cache / "Health_and_Household.jsonl.gz"
    gro_gz = cache / "Grocery_and_Gourmet_Food.jsonl.gz"
    gro_meta_gz = cache / "meta_Grocery_and_Gourmet_Food.jsonl.gz"
    src_meta_gz = cache / "meta_Health_and_Household.jsonl.gz"

    # Build 3 users: u_dev, u_eval, and u_excluded.
    # Each has 10 substantive reviews + 2 short nonempty reviews + 1 whitespace-only review before T=500.
    source_rows = []
    source_meta = []
    for user in ("u_dev", "u_eval", "u_excluded"):
        for i in range(10):
            asin = f"SRC_{user}_{i}"
            source_rows.append(make_review(user, 100 + i, parent=asin, text="s" * 130))
            source_meta.append({"parent_asin": asin, "title": f"Household Item {i}"})
        source_rows.append(make_review(user, 200, parent=f"SRC_{user}_short1", text="Low sugar snack."))
        source_meta.append({"parent_asin": f"SRC_{user}_short1", "title": "Short Item 1"})
        source_rows.append(make_review(user, 201, parent=f"SRC_{user}_short2", text="Works well."))
        source_meta.append({"parent_asin": f"SRC_{user}_short2", "title": "Short Item 2"})
        # Whitespace-only review on a Grocery ASIN must be dropped from text but excluded from alternatives.
        source_rows.append(make_review(user, 202, parent="ALT_BLOCKED", text="   \n "))

    # Build 21 comparable Grocery products (1 positive + 19 alternatives + 1 blocked alt) in the same
    # leaf category and pre-T popularity/rating bucket (5 reviews @ 5.0 -> bucket [9, 0]).
    grocery_meta = []
    grocery_rows = []
    all_grocery_asins = ["POS_ITEM", "ALT_BLOCKED"] + [f"ALT_{i:02d}" for i in range(20)]
    for idx, asin in enumerate(all_grocery_asins):
        grocery_meta.append(
            {
                "parent_asin": asin,
                "title": f"Comparable Snack Product {idx}",
                "features": [f"Feature details for {asin}"],
                "description": [],
                "categories": ["Grocery & Gourmet Food", "Snacks", "Bars"],
                "store": f"Brand{idx}",
            }
        )
        for r in range(5):
            grocery_rows.append(make_review(f"other_{r}", 50 + r, parent=asin, rating=5.0, text="good"))

    for user in ("u_dev", "u_eval", "u_excluded"):
        grocery_rows.append(make_review(user, 500, parent="POS_ITEM", rating=5.0, text="loved it"))

    write_rows(src_gz, source_rows)
    write_rows(gro_gz, grocery_rows)
    write_rows(gro_meta_gz, grocery_meta)
    write_rows(src_meta_gz, source_meta)

    db_path = audit_dir / "audit.duckdb"
    db = duckdb.connect(str(db_path))
    audit.build_tables(db, src_gz, gro_gz, gro_meta_gz, min_chars=120)
    db.close()

    (audit_dir / "config.json").write_text(
        json.dumps({"source": "Health_and_Household", "target": "Grocery_and_Gourmet_Food", "min_chars": 120})
    )
    excl_path = audit_dir / "exclusions.json"
    excl_path.write_text(json.dumps([{"case_id": "hhdev_0", "user_id": "u_excluded"}]))

    summary = prepare(
        dev=1,
        test=1,
        cache_dir=cache,
        data_dir=data_dir,
        results_dir=results_dir,
        duckdb_path=db_path,
        min_substantive=10,
        exclude_users_path=excl_path,
    )
    assert summary["protocol"] == "sampled-reranking-v2"
    assert summary["source"] == "Health_and_Household"
    assert summary["enough"] is True
    assert summary["selected_users"] == 2
    assert summary["excluded_users_count"] == 1

    model_inputs = json.loads((data_dir / "amazon_model_inputs.json").read_text())
    for case in model_inputs["cases"]:
        # 10 substantive + 2 short nonempty reviews retained (no 8-review cap; whitespace-only omitted).
        assert len(case["source_observations"]) == 12

    labels = json.loads((data_dir / "private/amazon_labels.json").read_text())["cases"]
    for label in labels:
        assert "ALT_BLOCKED" not in label["original_candidate_parents"]

    validation = validate(data_dir=data_dir, results_dir=results_dir)
    assert validation["passed"] is True
    assert validation["errors"] == []
    assert validation["users"] == 2
