"""Build 20-item sampled reranking cases using leaf categories and pre-T stats."""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
import difflib
import hashlib
import json
import math
from pathlib import Path
import random
import re

import orjson

from .audit_amazon import BASE, ROOT, SOURCE, TARGET, download, emit, records, save


def category_path(meta: dict) -> tuple[str, ...]:
    return tuple(meta.get("categories") or [])


def is_usable(meta: dict) -> bool:
    return bool(meta.get("title") and (meta.get("description") or meta.get("features")))


def flatten_text(value) -> str:
    if isinstance(value, list):
        return " ".join(map(str, value))
    return str(value or "")


def product_text(meta: dict) -> dict[str, str]:
    description = (flatten_text(meta.get("features")) + " " + flatten_text(meta.get("description"))).strip()
    return {
        "title": str(meta["title"])[:200],
        "description": description[:1400],
    }


def normalize_title(meta: dict) -> str:
    return re.sub(r"\W+", " ", str(meta.get("title", "")).casefold()).strip()


def load_excluded_users(path: Path | None) -> set[str]:
    if path is None:
        return set()
    raw = json.loads(path.read_text())
    if isinstance(raw, list):
        return {entry["user_id"] if isinstance(entry, dict) else str(entry) for entry in raw}
    raise ValueError("exclude_users_format")


def load_eligible_from_duckdb(
    duckdb_path: Path,
    *,
    seed: str,
    min_substantive: int,
    max_source_reviews: int,
    max_prior_grocery: int,
    exclude_users: set[str],
    limit: int,
    target_meta_path: Path,
) -> list[dict]:
    """Export eligible users and complete pre-T verified histories from an audit.duckdb."""
    import duckdb

    db = duckdb.connect(str(duckdb_path), read_only=True)
    db.execute("SET memory_limit='4GB'")
    db.execute("SET threads=4")
    clauses = ["prior_substantive >= ?", "earlier_positive_reviews = 0"]
    params: list = [min_substantive]
    if max_source_reviews > 0:
        clauses.append("prior_verified <= ?")
        params.append(max_source_reviews)
    if max_prior_grocery > 0:
        clauses.append("prior_grocery_verified <= ?")
        params.append(max_prior_grocery)

    where_sql = " AND ".join(clauses)
    rows = db.execute(
        f"""
        SELECT
            user_id,
            cutoff,
            positive_parent,
            prior_verified,
            prior_substantive,
            prior_grocery_verified,
            sha256(? || ':' || user_id) AS sort_key
        FROM user_audit
        WHERE {where_sql}
        ORDER BY sort_key
        """,
        [seed, *params],
    ).fetchall()

    selected = [row for row in rows if row[0] not in exclude_users]
    if limit > 0:
        selected = selected[:limit]
    if not selected:
        db.close()
        return []

    db.execute("CREATE TEMP TABLE chosen_users (user_id VARCHAR, cutoff BIGINT)")
    db.executemany("INSERT INTO chosen_users VALUES (?, ?)", [(r[0], r[1]) for r in selected])

    source_by_user: dict[str, list[dict]] = defaultdict(list)
    prior_source_parents: dict[str, set[str]] = defaultdict(set)
    source_rows = db.execute(
        """
        SELECT s.user_id, s.parent, s.ts, s.rating, s.review_title, s.text, s.substantive
        FROM source s
        JOIN chosen_users c ON s.user_id = c.user_id AND s.ts < c.cutoff
        ORDER BY s.user_id, s.ts, s.parent, s.text
        """
    ).fetchall()
    for user_id, parent, ts, rating, review_title, text, substantive in source_rows:
        prior_source_parents[user_id].add(parent)
        if not text or not text.strip():
            continue
        source_by_user[user_id].append(
            {
                "parent_asin": parent,
                "timestamp": ts,
                "rating": rating,
                "review_title": review_title,
                "text": text,
                "substantive": bool(substantive),
            }
        )

    reviewed_by_user: dict[str, list[str]] = defaultdict(list)
    grocery_rows = db.execute(
        """
        SELECT DISTINCT g.user_id, g.parent
        FROM grocery g
        JOIN chosen_users c ON g.user_id = c.user_id
        """
    ).fetchall()
    for user_id, parent in grocery_rows:
        reviewed_by_user[user_id].append(parent)
    db.close()

    wanted_positives = {row[2] for row in selected}
    meta_fields = ("parent_asin", "title", "description", "features", "categories", "details", "store")
    pos_meta: dict[str, dict] = {}
    for row in records(target_meta_path):
        if row["parent_asin"] in wanted_positives and is_usable(row):
            pos_meta[row["parent_asin"]] = {key: row.get(key) for key in meta_fields}

    eligible = []
    for user_id, cutoff, positive_parent, prior_verified, prior_substantive, prior_grocery, sort_key in selected:
        if positive_parent not in pos_meta or not source_by_user[user_id]:
            continue
        eligible.append(
            {
                "case_id": f"amz_{sort_key[:16]}",
                "sort_key": sort_key,
                "user_id": user_id,
                "cutoff": cutoff,
                "positive": {
                    "timestamp": cutoff,
                    "parent_asin": positive_parent,
                    "rating": 5.0,
                    "verified_purchase": True,
                },
                "positive_metadata": pos_meta[positive_parent],
                "source_observations": source_by_user[user_id],
                "prior_source_parents": sorted(prior_source_parents[user_id]),
                "source_reviews_before": prior_verified,
                "substantive_source_reviews_before": prior_substantive,
                "grocery_reviews_before": prior_grocery,
                "reviewed_target_parents": reviewed_by_user[user_id],
            }
        )
    return eligible


def _resolve_duckdb_categories(
    duckdb_path: Path, source: str | None, target: str | None
) -> tuple[str, str]:
    config_path = duckdb_path.parent / "config.json"
    cfg = json.loads(config_path.read_text()) if config_path.exists() else {}
    resolved_source = source or cfg.get("source") or "Health_and_Household"
    resolved_target = target or cfg.get("target") or TARGET
    if cfg.get("source") and resolved_source != cfg["source"]:
        raise ValueError(f"source_mismatch: --source={resolved_source} != audit config {cfg['source']}")
    if cfg.get("target") and resolved_target != cfg["target"]:
        raise ValueError(f"target_mismatch: --target={resolved_target} != audit config {cfg['target']}")
    return resolved_source, resolved_target


def prepare(
    root: Path = ROOT,
    dev: int = 10,
    test: int = 80,
    *,
    source: str | None = None,
    target: str | None = None,
    cache_dir: Path | None = None,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    duckdb_path: Path | None = None,
    seed: str = "bento-amazon-v2",
    min_substantive: int = 10,
    max_source_reviews: int = 40,
    max_prior_grocery: int = 60,
    exclude_users_path: Path | None = None,
    candidate_pool_limit: int = 0,
) -> dict:
    data_root = data_dir or (root / "data")
    private_dir = data_root / "private"
    out_results = results_dir or (root / "results")
    cache = cache_dir or (root / "data/cache")
    if (data_root / "amazon_model_inputs.json").exists():
        raise FileExistsError("benchmark_output_exists: choose a new versioned --data-dir")

    excluded_users = load_excluded_users(exclude_users_path)
    if duckdb_path is not None:
        resolved_source, resolved_target = _resolve_duckdb_categories(duckdb_path, source, target)
        meta_path = cache / f"meta_{resolved_target}.jsonl.gz"
        if not meta_path.exists():
            download(f"{BASE}/meta_categories/meta_{resolved_target}.jsonl.gz", meta_path)
        eligible = load_eligible_from_duckdb(
            duckdb_path,
            seed=seed,
            min_substantive=min_substantive,
            max_source_reviews=max_source_reviews,
            max_prior_grocery=max_prior_grocery,
            exclude_users=excluded_users,
            limit=candidate_pool_limit,
            target_meta_path=meta_path,
        )
        save(private_dir / "eligible_cases.json", eligible)
        protocol = "sampled-reranking-v2"
        effective_min_substantive = min_substantive
        effective_allow_short = True
        effective_max_observations = 0
    else:
        elig_path = out_results / "amazon_eligibility.json"
        elig_report = json.loads(elig_path.read_text()) if elig_path.exists() else {}
        resolved_source = source or elig_report.get("source") or SOURCE
        resolved_target = target or elig_report.get("target") or TARGET
        meta_path = cache / f"meta_{resolved_target}.jsonl.gz"
        if not meta_path.exists():
            download(f"{BASE}/meta_categories/meta_{resolved_target}.jsonl.gz", meta_path)
        eligible = orjson.loads((private_dir / "eligible_cases.json").read_bytes())
        if excluded_users:
            eligible = [case for case in eligible if case["user_id"] not in excluded_users]
        if elig_report.get("protocol_version") == "eligibility-v2":
            protocol = "sampled-reranking-v2"
            effective_min_substantive = elig_report.get("min_substantive", 3)
            effective_allow_short = elig_report.get("keep_short_reviews", True)
            effective_max_observations = elig_report.get("max_observations", 0)
        else:
            protocol = "sampled-reranking-v1"
            effective_min_substantive = 3
            effective_allow_short = False
            effective_max_observations = 8

    wanted_categories = {
        category_path(case["positive_metadata"])
        for case in eligible
        if category_path(case["positive_metadata"])
    }

    catalog: dict[str, dict] = {}
    by_category: dict[tuple[str, ...], list[str]] = defaultdict(list)
    meta_fields = ("parent_asin", "title", "description", "features", "categories", "store")
    if wanted_categories:
        for meta in records(meta_path):
            cat = category_path(meta)
            if cat in wanted_categories and is_usable(meta):
                entry = {key: meta.get(key) for key in meta_fields}
                catalog[entry["parent_asin"]] = entry
                by_category[cat].append(entry["parent_asin"])
    emit("candidate_catalog", products=len(catalog), leaf_categories=len(by_category))
    by_category = defaultdict(list)
    for asin, meta in catalog.items():
        by_category[category_path(meta)].append(asin)

    rating_events: dict[str, list[tuple[int, float]]] = defaultdict(list)
    if eligible and catalog:
        max_cutoff = max(case["cutoff"] for case in eligible)
        for row in records(cache / f"{resolved_target}.jsonl.gz"):
            asin = row["parent_asin"]
            if asin in catalog and row["timestamp"] < max_cutoff:
                rating_events[asin].append((row["timestamp"], float(row["rating"])))

    prefix_stats: dict[str, tuple[array, array]] = {}
    for asin, rows in rating_events.items():
        rows.sort()
        times = array("q")
        sums = array("d", [0.0])
        for timestamp, rating in rows:
            times.append(timestamp)
            sums.append(sums[-1] + rating)
        prefix_stats[asin] = (times, sums)
    del rating_events

    def stats_before(asin: str, cutoff: int) -> dict | None:
        if asin not in prefix_stats:
            return None
        times, sums = prefix_stats[asin]
        count = bisect_left(times, cutoff)
        if not count:
            return None
        mean_rating = sums[count] / count
        return {
            "count": count,
            "mean": mean_rating,
            "bucket": [min(9, int(mean_rating * 2)), int(math.log10(count))],
        }

    funnel: Counter[str] = Counter(input_eligible_users=len(eligible))
    ready = []
    labels = []

    for case_index, case in enumerate(eligible):
        if case_index and case_index % 5000 == 0:
            emit("matching_progress", users=case_index, survivors=funnel["users_with_19_matched_alternatives"])
        positive = case["positive"]["parent_asin"]
        cutoff = case["cutoff"]
        if positive not in catalog:
            continue
        funnel["positive_has_usable_leaf_category"] += 1

        pos_stats = stats_before(positive, cutoff)
        if not pos_stats:
            continue
        funnel["positive_has_pre_cutoff_ratings"] += 1

        excluded = set(case["reviewed_target_parents"])
        excluded.update(case.get("prior_source_parents", ()))
        excluded.update(obs["parent_asin"] for obs in case["source_observations"])
        if positive in set(case.get("prior_source_parents", ())) | {
            obs["parent_asin"] for obs in case["source_observations"]
        }:
            funnel["excluded_positive_already_in_source"] += 1
            continue

        pos_meta = catalog[positive]
        pos_title = normalize_title(pos_meta)
        pool = []
        for asin in by_category[category_path(pos_meta)]:
            if asin in excluded:
                continue
            stat = stats_before(asin, cutoff)
            if not stat or stat["bucket"] != pos_stats["bucket"]:
                continue
            meta = catalog[asin]
            alt_title = normalize_title(meta)
            if alt_title == pos_title:
                continue
            same_store = bool(meta.get("store") and meta["store"] == pos_meta.get("store"))
            if same_store and difflib.SequenceMatcher(None, alt_title, pos_title).ratio() > 0.85:
                continue
            pool.append(asin)

        if len(pool) < 19:
            continue
        funnel["users_with_19_matched_alternatives"] += 1
        # Count the complete cohort but materialize only the seeded frozen sample.
        if len(ready) >= dev + test:
            continue

        rng = random.Random(f"{case['sort_key']}:candidates-v1")
        choices = rng.sample(sorted(pool), 19) + [positive]
        rng.shuffle(choices)
        candidates = [{"id": f"g{i:02d}", **product_text(catalog[asin])} for i, asin in enumerate(choices)]

        ready.append(
            {
                "case_id": case["case_id"],
                "cutoff": cutoff,
                "source_category": resolved_source,
                "target_view": "Food",
                "source_observations": [
                    {
                        "id": f"o{i:02d}",
                        "timestamp": obs["timestamp"],
                        "rating": obs["rating"],
                        "review_title": obs["review_title"],
                        "text": obs["text"],
                        "_parent": obs["parent_asin"],
                    }
                    for i, obs in enumerate(case["source_observations"])
                ],
                "candidates": candidates,
                "task": "Rank these comparable grocery products for the user.",
                "top_k": 5,
            }
        )
        labels.append(
            {
                "case_id": case["case_id"],
                "positive_id": f"g{choices.index(positive):02d}",
                "original_candidate_parents": choices,
                "positive_pre_cutoff_stats": pos_stats,
                "candidate_pre_cutoff_stats": [stats_before(asin, cutoff) for asin in choices],
                "category": list(category_path(pos_meta)),
                "available_matched_alternatives": len(pool),
            }
        )

    wanted_source = {obs["_parent"] for case in ready for obs in case["source_observations"]}
    source_titles = {}
    if wanted_source:
        source_meta_path = cache / f"meta_{resolved_source}.jsonl.gz"
        if not source_meta_path.exists():
            download(f"{BASE}/meta_categories/meta_{resolved_source}.jsonl.gz", source_meta_path)
        for row in records(source_meta_path):
            if row["parent_asin"] in wanted_source:
                source_titles[row["parent_asin"]] = row.get("title", "")

    for case in ready:
        for obs in case["source_observations"]:
            obs["product_title"] = source_titles.get(obs.pop("_parent"), "")[:300]

    enough = len(ready) >= dev + test
    selected = ready[: dev + test] if enough else ready
    selected_labels = labels[: len(selected)]
    for idx, (case, label) in enumerate(zip(selected, selected_labels)):
        split = "dev" if idx < dev else "eval"
        case["split"] = split
        label["split"] = split

    model_file = data_root / "amazon_model_inputs.json"
    save(
        model_file,
        {
            "protocol": protocol,
            "source_category": resolved_source,
            "target_category": resolved_target,
            "status": "frozen_data" if enough else "insufficient_cohort",
            "cases": selected,
        },
    )
    save(private_dir / "amazon_labels.json", {"cases": selected_labels})

    result = {
        "protocol": protocol,
        "source": resolved_source,
        "target": resolved_target,
        "funnel": dict(funnel),
        "requested_dev": dev,
        "requested_eval": test,
        "enough": enough,
        "selected_users": len(selected),
        "excluded_users_count": len(excluded_users),
        "min_substantive": effective_min_substantive,
        "max_observations": effective_max_observations,
        "allow_short_observations": effective_allow_short,
        "max_source_reviews": max_source_reviews,
        "max_prior_grocery": max_prior_grocery,
        "candidate_pool_limit": candidate_pool_limit,
        "seed": seed,
        "excluded_users_sha256": hashlib.sha256(exclude_users_path.read_bytes()).hexdigest() if exclude_users_path else None,
        "target_review_exclusion": "all observed target reviews, including after cutoff; exclusion only, never model input",
        "model_input_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "matching": "exact leaf category path, pre-T half-star rating bin, and floor(log10(count))",
    }
    save(out_results / "amazon_candidates.json", result)
    emit("candidates_complete", **result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None, help="Source category (inferred from audit config if omitted)")
    parser.add_argument("--target", default=None, help="Target category (inferred from audit config if omitted)")
    parser.add_argument("--cache", type=Path, default=None, help="Directory holding cached .jsonl.gz files")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--duckdb", type=Path, default=None, help="Read eligible users from audit_category DuckDB")
    parser.add_argument("--seed", default="bento-amazon-v2")
    parser.add_argument("--dev", type=int, default=10)
    parser.add_argument("--test", type=int, default=80)
    parser.add_argument("--min-substantive", type=int, default=10)
    parser.add_argument("--max-source-reviews", type=int, default=40)
    parser.add_argument("--max-prior-grocery", type=int, default=60)
    parser.add_argument("--exclude-users", type=Path, default=None, help="JSON list of user IDs to exclude")
    parser.add_argument("--pool-limit", type=int, default=0, help="Optional cap on eligible users scanned")
    args = parser.parse_args()
    prepare(
        dev=args.dev,
        test=args.test,
        source=args.source,
        target=args.target,
        cache_dir=args.cache,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        duckdb_path=args.duckdb,
        seed=args.seed,
        min_substantive=args.min_substantive,
        max_source_reviews=args.max_source_reviews,
        max_prior_grocery=args.max_prior_grocery,
        exclude_users_path=args.exclude_users,
        candidate_pool_limit=args.pool_limit,
    )


if __name__ == "__main__":
    main()
