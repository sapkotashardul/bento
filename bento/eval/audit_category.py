"""DuckDB-backed overlap and history-depth audit across Amazon Reviews 2023 categories."""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import time


def sql_literal(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def save(path: str | Path, value) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w") as out:
        os.chmod(tmp, 0o600)
        json.dump(value, out, indent=2)
        out.write("\n")
    tmp.replace(dest)


def emit(stage: str, **fields) -> None:
    print(json.dumps({"stage": stage, **fields}), flush=True)


def build_tables(db, source: Path, grocery: Path, metadata: Path, min_chars: int) -> None:
    def create_if_missing(name: str, query: str) -> None:
        exists = db.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0]
        if exists:
            emit("reuse_table", name=name)
            return
        start = time.monotonic()
        emit("start_table", name=name)
        db.execute(f"CREATE TABLE {name} AS {query}")
        row_count = db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        emit("table_complete", name=name, rows=row_count, seconds=round(time.monotonic() - start, 1))

    create_if_missing(
        "grocery_raw",
        f"""
        SELECT
            user_id,
            parent_asin AS parent,
            timestamp AS ts,
            rating,
            coalesce(verified_purchase, false) AS verified
        FROM read_json(
            {sql_literal(grocery)},
            format='newline_delimited',
            columns={{
                user_id: 'VARCHAR',
                parent_asin: 'VARCHAR',
                timestamp: 'BIGINT',
                rating: 'DOUBLE',
                verified_purchase: 'BOOLEAN'
            }}
        )
        """,
    )
    create_if_missing("grocery", "SELECT DISTINCT * FROM grocery_raw")

    create_if_missing(
        "usable_metadata",
        f"""
        SELECT DISTINCT parent_asin AS parent
        FROM read_json(
            {sql_literal(metadata)},
            format='newline_delimited',
            columns={{
                parent_asin: 'VARCHAR',
                title: 'VARCHAR',
                description: 'JSON',
                features: 'JSON'
            }}
        )
        WHERE length(trim(coalesce(title, ''))) > 0
          AND (
              coalesce(json_array_length(description), 0) > 0
              OR coalesce(json_array_length(features), 0) > 0
          )
        """,
    )

    create_if_missing(
        "grocery_users",
        """
        SELECT
            g.user_id,
            bool_or(g.verified) AS any_verified,
            max(struct_pack(ts := g.ts, parent := g.parent))
                FILTER (WHERE g.verified AND g.rating = 5 AND m.parent IS NOT NULL) AS positive,
            bool_or(g.verified AND g.rating = 5) AS has_verified_5star
        FROM grocery g
        LEFT JOIN usable_metadata m USING (parent)
        GROUP BY g.user_id
        """,
    )

    create_if_missing(
        "source_raw",
        f"""
        SELECT
            user_id,
            parent_asin AS parent,
            timestamp AS ts,
            rating,
            coalesce(verified_purchase, false) AS verified,
            coalesce(title, '') AS review_title,
            coalesce(text, '') AS text
        FROM read_json(
            {sql_literal(source)},
            format='newline_delimited',
            columns={{
                user_id: 'VARCHAR',
                parent_asin: 'VARCHAR',
                timestamp: 'BIGINT',
                rating: 'DOUBLE',
                verified_purchase: 'BOOLEAN',
                title: 'VARCHAR',
                text: 'VARCHAR'
            }}
        )
        """,
    )

    create_if_missing(
        "source_users",
        """
        SELECT user_id, bool_or(verified) AS any_verified
        FROM source_raw
        GROUP BY user_id
        """,
    )

    # Deduplicate on (user, parent, timestamp, text); break metadata ties deterministically.
    create_if_missing(
        "source",
        f"""
        SELECT
            user_id,
            parent,
            ts,
            text,
            min(rating) AS rating,
            min(review_title) AS review_title,
            length(trim(text, chr(9) || chr(10) || chr(11) || chr(12) || chr(13) || ' ')) >= {int(min_chars)}
                AS substantive
        FROM source_raw
        WHERE verified
        GROUP BY user_id, parent, ts, text
        """,
    )

    create_if_missing(
        "cutoffs",
        """
        SELECT
            s.user_id,
            g.positive.ts AS cutoff,
            g.positive.parent AS positive_parent
        FROM source_users s
        JOIN grocery_users g USING (user_id)
        WHERE g.positive IS NOT NULL
        """,
    )

    create_if_missing(
        "history",
        """
        SELECT
            c.user_id,
            c.cutoff,
            c.positive_parent,
            count(s.user_id) AS prior_verified,
            count(s.user_id) FILTER (WHERE s.substantive) AS prior_substantive,
            coalesce(sum(length(s.text)) FILTER (WHERE s.substantive), 0) AS substantive_chars,
            min(s.ts) FILTER (WHERE s.substantive) AS oldest_substantive,
            max(s.ts) FILTER (WHERE s.substantive) AS newest_substantive,
            count(s.user_id) FILTER (
                WHERE s.substantive AND c.cutoff - s.ts <= 365.25 * 86400000
            ) AS substantive_past_year
        FROM cutoffs c
        LEFT JOIN source s ON s.user_id = c.user_id AND s.ts < c.cutoff
        GROUP BY c.user_id, c.cutoff, c.positive_parent
        """,
    )

    create_if_missing(
        "grocery_prior",
        """
        SELECT
            c.user_id,
            count(g.user_id) FILTER (WHERE g.verified) AS prior_grocery_verified,
            count(g.user_id) FILTER (WHERE g.parent = c.positive_parent) AS earlier_positive_reviews
        FROM cutoffs c
        LEFT JOIN grocery g ON g.user_id = c.user_id AND g.ts < c.cutoff
        GROUP BY c.user_id
        """,
    )

    create_if_missing("user_audit", "SELECT * FROM history JOIN grocery_prior USING (user_id)")


def summarize(db) -> dict:
    def scalar(query: str):
        return db.execute(query).fetchone()[0]

    counts = {
        "source_raw_reviews": scalar("SELECT count(*) FROM source_raw"),
        "source_raw_users": scalar("SELECT count(*) FROM source_users"),
        "grocery_raw_reviews": scalar("SELECT count(*) FROM grocery_raw"),
        "grocery_raw_users": scalar("SELECT count(*) FROM grocery_users"),
        "overlap_any_review": scalar("SELECT count(*) FROM source_users JOIN grocery_users USING (user_id)"),
        "overlap_verified_in_both": scalar(
            "SELECT count(*) FROM source_users s JOIN grocery_users g USING (user_id) "
            "WHERE s.any_verified AND g.any_verified"
        ),
        "overlap_with_verified_5star_grocery": scalar(
            "SELECT count(*) FROM source_users JOIN grocery_users USING (user_id) WHERE has_verified_5star"
        ),
        "overlap_with_usable_positive_metadata": scalar("SELECT count(*) FROM cutoffs"),
        "verified_source_duplicates_removed": (
            scalar("SELECT count(*) FROM source_raw WHERE verified") - scalar("SELECT count(*) FROM source")
        ),
    }

    subsets = {
        "all_usable_cutoffs": "true",
        "at_least_one_prior_substantive": "prior_substantive >= 1",
        "at_least_three_prior_substantive": "prior_substantive >= 3",
        "legacy_history_limits": "prior_substantive >= 3 AND prior_verified <= 40 AND prior_grocery_verified <= 60",
        "legacy_history_limits_and_novel_positive": (
            "prior_substantive >= 3 AND prior_verified <= 40 "
            "AND prior_grocery_verified <= 60 AND earlier_positive_reviews = 0"
        ),
        "no_upper_history_limits_and_novel_positive": "prior_substantive >= 3 AND earlier_positive_reviews = 0",
    }

    stat_keys = [
        "users",
        "min_substantive",
        "substantive_p25_p50_p75_p90_p95_p99",
        "max_substantive",
        "verified_p25_p50_p75_p90_p95_p99",
        "max_verified",
        "chars_p50_p90_p95_p99",
        "median_oldest_substantive_age_days",
        "median_newest_substantive_age_days",
        "users_with_substantive_review_in_past_year",
    ]
    distributions = {}
    for name, where in subsets.items():
        row = db.execute(
            f"""
            SELECT
                count(*),
                min(prior_substantive),
                quantile_disc(prior_substantive, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]),
                max(prior_substantive),
                quantile_disc(prior_verified, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]),
                max(prior_verified),
                quantile_disc(substantive_chars, [0.5, 0.9, 0.95, 0.99]),
                median((cutoff - oldest_substantive) / 86400000.0),
                median((cutoff - newest_substantive) / 86400000.0),
                count(*) FILTER (WHERE substantive_past_year >= 1)
            FROM user_audit
            WHERE {where}
            """
        ).fetchone()
        distributions[name] = dict(zip(stat_keys, row))

    thresholds = {
        str(n): scalar(f"SELECT count(*) FROM user_audit WHERE prior_substantive >= {n}")
        for n in (1, 3, 5, 9, 10, 20, 40)
    }
    return {
        "counts": counts,
        "history_distributions": distributions,
        "users_by_minimum_prior_substantive_reviews": thresholds,
    }


def sample_dev(db, seed: str, count: int) -> tuple[list[dict], list[dict]]:
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE dev_selection AS
        SELECT
            user_id,
            cutoff,
            prior_verified,
            prior_substantive,
            sha256(? || ':' || user_id) AS selection_hash
        FROM user_audit
        WHERE prior_substantive >= 3 AND earlier_positive_reviews = 0
        ORDER BY selection_hash
        LIMIT ?
        """,
        [seed, count],
    )
    selected_rows = db.execute("SELECT * FROM dev_selection ORDER BY selection_hash").fetchall()
    by_user: dict[str, list] = {row[0]: [] for row in selected_rows}

    observations = db.execute(
        """
        SELECT s.user_id, s.parent, s.ts, s.rating, s.review_title, s.text, s.substantive
        FROM source s
        JOIN dev_selection d ON s.user_id = d.user_id AND s.ts < d.cutoff
        ORDER BY d.selection_hash, s.ts, s.parent, s.text
        """
    ).fetchall()
    for user_id, *obs in observations:
        by_user[user_id].append(obs)

    obs_keys = ["parent_asin", "timestamp", "rating", "review_title", "text", "substantive"]
    cases = []
    exclusions = []
    for user_id, cutoff, verified, substantive, digest in selected_rows:
        case_id = f"hhdev_{digest[:16]}"
        cases.append(
            {
                "case_id": case_id,
                "cutoff": cutoff,
                "prior_verified": verified,
                "prior_substantive": substantive,
                "source_observations": [dict(zip(obs_keys, row)) for row in by_user[user_id]],
            }
        )
        exclusions.append({"case_id": case_id, "user_id": user_id})
    return cases, exclusions


def add_source_titles(cases: list[dict], metadata_path: Path) -> int:
    wanted = {obs["parent_asin"] for case in cases for obs in case["source_observations"]}
    titles = {}
    with gzip.open(metadata_path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("parent_asin") in wanted:
                titles[row["parent_asin"]] = row.get("title", "")

    for case in cases:
        for obs in case["source_observations"]:
            obs["product_title"] = titles.get(obs["parent_asin"], "")
    return sum(not obs["product_title"] for case in cases for obs in case["source_observations"])


def main() -> None:
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", default="Health_and_Household")
    parser.add_argument("--target", default="Grocery_and_Gourmet_Food")
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--seed", default="bento-hh-feasibility-v1")
    parser.add_argument("--dev-users", type=int, default=32)
    args = parser.parse_args()

    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.cache / f"{args.source}.jsonl.gz"
    grocery = args.cache / f"{args.target}.jsonl.gz"
    metadata = args.cache / f"meta_{args.target}.jsonl.gz"
    inputs = [source, grocery, metadata]

    config = {
        "version": "category-audit-v1",
        "source": args.source,
        "target": args.target,
        "min_chars": args.min_chars,
        "seed": args.seed,
        "dev_users": args.dev_users,
        "files": [
            {"path": str(path.resolve()), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in inputs
        ],
    }
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Audit inputs/settings changed: choose a new --out directory")
    save(config_path, config)

    db = duckdb.connect(str(args.out / "audit.duckdb"))
    db.execute("SET memory_limit='4GB'")
    db.execute("SET threads=4")
    db.execute("SET preserve_insertion_order=false")
    db.execute(f"SET temp_directory={sql_literal(args.out / 'spill')}")

    build_tables(db, source, grocery, metadata, args.min_chars)
    report = summarize(db)
    report["protocol"] = config
    report["input_manifests"] = {}
    for path in inputs:
        manifest = path.with_suffix(path.suffix + ".manifest.json")
        if manifest.exists():
            report["input_manifests"][path.name] = json.loads(manifest.read_text())

    report["validation"] = {
        "null_source_user_or_timestamp": db.execute(
            "SELECT count(*) FROM source_raw WHERE user_id IS NULL OR ts IS NULL"
        ).fetchone()[0],
        "null_grocery_user_or_timestamp": db.execute(
            "SELECT count(*) FROM grocery_raw WHERE user_id IS NULL OR ts IS NULL"
        ).fetchone()[0],
        "substantive_exceeds_verified": db.execute(
            "SELECT count(*) FROM user_audit WHERE prior_substantive > prior_verified"
        ).fetchone()[0],
        "future_or_tied_history_endpoints": db.execute(
            "SELECT count(*) FROM user_audit WHERE oldest_substantive >= cutoff OR newest_substantive >= cutoff"
        ).fetchone()[0],
    }
    if any(report["validation"].values()):
        raise ValueError(f"Audit validation failed: {report['validation']}")

    save(args.out / "report.json", report)
    emit("summary", **report["counts"], thresholds=report["users_by_minimum_prior_substantive_reviews"])

    cases, exclusions = sample_dev(db, args.seed, args.dev_users)
    source_metadata = args.cache / f"meta_{args.source}.jsonl.gz"
    missing_titles = add_source_titles(cases, source_metadata) if source_metadata.exists() else None
    save(
        args.out / "development_review.json",
        {
            "seed": args.seed,
            "development_only": True,
            "target_outcomes_hidden": True,
            "missing_product_titles": missing_titles,
            "cases": cases,
        },
    )
    save(args.out / "development_exclusions.json", exclusions)
    db.close()
    emit("audit_complete", out=str(args.out), development_users=len(cases), missing_product_titles=missing_titles)


if __name__ == "__main__":
    main()
