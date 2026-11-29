"""In-memory streaming audit for smaller Amazon Reviews 2023 categories.

For multi-million-row categories such as Health_and_Household, use the
DuckDB-backed audit in bento/eval/audit_category.py instead.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import orjson

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
SOURCE = "Health_and_Personal_Care"
TARGET = "Grocery_and_Gourmet_Food"


def emit(stage: str, **fields) -> None:
    print(json.dumps({"stage": stage, **fields}), flush=True)


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as out:
        os.chmod(tmp, 0o600)
        out.write(orjson.dumps(value, option=orjson.OPT_INDENT_2))
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def download(url: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    if path.exists() and manifest_path.exists():
        record = json.loads(manifest_path.read_text())
        if path.stat().st_size == record["bytes"]:
            emit("cached", file=path.name, bytes=record["bytes"])
            return record

    started = time.monotonic()
    tmp = path.with_suffix(path.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, open(tmp, "wb") as out:
        expected = int(response.headers.get("Content-Length", 0))
        digest = hashlib.sha256()
        count = 0
        last_report = started
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            count += len(chunk)
            if time.monotonic() - last_report >= 15:
                emit("download", file=path.name, bytes=count, expected=expected)
                last_report = time.monotonic()
        if expected and expected != count:
            raise ValueError(f"Incomplete download: {path.name}")

    tmp.replace(path)
    record = {"url": url, "bytes": count, "sha256": digest.hexdigest()}
    save(manifest_path, record)
    emit("downloaded", file=path.name, bytes=count, seconds=round(time.monotonic() - started, 2))
    return record


def records(path: Path):
    with gzip.open(path, "rb") as stream:
        for index, line in enumerate(stream, 1):
            if index % 1_000_000 == 0:
                emit("scan", file=path.name, records=index)
            yield orjson.loads(line)


def positive_before_source_cutoff(history: list[dict], event: dict, min_chars: int = 120):
    """Return all source reviews strictly before event['timestamp'] and those >= min_chars."""
    before = [row for row in history if row["timestamp"] < event["timestamp"]]
    substantive = [row for row in before if len(row["text"].strip()) >= min_chars]
    return before, substantive


def audit(
    root: Path = ROOT,
    seed: str = "bento-amazon-v1",
    *,
    source: str = SOURCE,
    target: str = TARGET,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    min_chars: int = 120,
    min_substantive: int = 3,
    max_source_reviews: int = 40,
    max_prior_grocery: int = 60,
    max_observations: int = 0,
    keep_short_reviews: bool = True,
) -> dict:
    cache = root / "data/cache"
    data_root = data_dir or (root / "data")
    private = data_root / "private"
    out_results = results_dir or (root / "results")

    source_path = cache / f"{source}.jsonl.gz"
    manifest = {"source": download(f"{BASE}/review_categories/{source}.jsonl.gz", source_path)}

    histories: dict[str, list[dict]] = defaultdict(list)
    raw_users: set[str] = set()
    seen_source: set[tuple] = set()
    counts: Counter[str] = Counter()

    for row in records(source_path):
        counts["source_raw_rows"] += 1
        user = row["user_id"]
        raw_users.add(user)
        if row.get("verified_purchase") is not True:
            continue
        dedup_key = (user, row["parent_asin"], row["timestamp"], row.get("text", ""))
        if dedup_key in seen_source:
            counts["source_exact_duplicates_removed"] += 1
            continue
        seen_source.add(dedup_key)
        histories[user].append(
            {
                "parent_asin": row["parent_asin"],
                "timestamp": row["timestamp"],
                "rating": row["rating"],
                "review_title": row.get("title", ""),
                "text": row.get("text", ""),
            }
        )

    counts["source_raw_users"] = len(raw_users)
    counts["source_verified_users"] = len(histories)
    histories = {
        user: sorted(rows, key=lambda r: (r["timestamp"], r["parent_asin"]))
        for user, rows in histories.items()
        if sum(len(r["text"].strip()) >= min_chars for r in rows) >= min_substantive
    }
    counts[f"source_users_with_{min_substantive}_substantive_verified_reviews_any_time"] = len(histories)
    del raw_users, seen_source
    emit("source_funnel", **counts)
    save(out_results / "amazon_source_funnel.json", dict(counts))
    save(private / "source_history_candidates.json", histories)

    grocery_path = cache / f"{target}.jsonl.gz"
    manifest["target"] = download(f"{BASE}/review_categories/{target}.jsonl.gz", grocery_path)
    target_histories: dict[str, list[dict]] = defaultdict(list)
    seen_target: set[tuple] = set()

    for row in records(grocery_path):
        counts["target_raw_rows_scanned"] += 1
        user = row["user_id"]
        if user not in histories:
            continue
        event = (row["timestamp"], row["parent_asin"], row["rating"], row.get("verified_purchase") is True)
        if (user, event) in seen_target:
            continue
        seen_target.add((user, event))
        target_histories[user].append(
            {
                "timestamp": event[0],
                "parent_asin": event[1],
                "rating": event[2],
                "verified_purchase": event[3],
            }
        )
    del seen_target
    counts["source_users_with_any_grocery_review"] = len(target_histories)
    save(private / "target_history_candidates.json", target_histories)

    wanted_parents = {
        row["parent_asin"]
        for rows in target_histories.values()
        for row in rows
        if row["verified_purchase"] and row["rating"] == 5
    }
    meta_path = cache / f"meta_{target}.jsonl.gz"
    manifest["metadata"] = download(f"{BASE}/meta_categories/meta_{target}.jsonl.gz", meta_path)

    meta_fields = ("parent_asin", "title", "description", "features", "categories", "details", "store")
    usable_meta = {}
    for row in records(meta_path):
        if row["parent_asin"] in wanted_parents and row.get("title") and (row.get("description") or row.get("features")):
            usable_meta[row["parent_asin"]] = {key: row.get(key) for key in meta_fields}

    eligible = []
    for user, target_history in target_histories.items():
        positives = [row for row in target_history if row["verified_purchase"] and row["rating"] == 5]
        if not positives:
            continue
        counts["users_with_verified_5star_grocery"] += 1
        positives = [row for row in positives if row["parent_asin"] in usable_meta]
        if not positives:
            continue
        counts["users_with_usable_positive_metadata"] += 1

        event = max(positives, key=lambda r: (r["timestamp"], r["parent_asin"]))
        before, substantive = positive_before_source_cutoff(histories[user], event, min_chars)
        if len(before) < min_substantive or (max_source_reviews and len(before) > max_source_reviews):
            continue
        counts["users_within_source_review_bounds_before_T"] += 1
        if len(substantive) < min_substantive:
            continue
        counts["users_with_min_substantive_source_reviews_before_T"] += 1

        grocery_before = [row for row in target_history if row["timestamp"] < event["timestamp"]]
        if max_prior_grocery and sum(row["verified_purchase"] for row in grocery_before) > max_prior_grocery:
            continue
        counts["users_within_prior_grocery_limit"] += 1
        if any(row["parent_asin"] == event["parent_asin"] for row in grocery_before):
            continue
        counts["eligible_users_novel_positive_parent"] += 1

        retained = [r for r in before if r["text"].strip()] if keep_short_reviews else list(substantive)
        if max_observations:
            retained = retained[-max_observations:]

        sort_key = hashlib.sha256(f"{seed}:{user}".encode()).hexdigest()
        eligible.append(
            {
                "case_id": f"amz_{sort_key[:16]}",
                "sort_key": sort_key,
                "user_id": user,
                "cutoff": event["timestamp"],
                "positive": event,
                "positive_metadata": usable_meta[event["parent_asin"]],
                "source_observations": retained,
                "source_reviews_before": len(before),
                "substantive_source_reviews_before": len(substantive),
                "grocery_reviews_before": len(grocery_before),
                "reviewed_target_parents": [row["parent_asin"] for row in target_history],
            }
        )

    eligible.sort(key=lambda item: item["sort_key"])
    save(private / "eligible_cases.json", eligible)
    report = {
        "protocol_version": "eligibility-v2",
        "seed": seed,
        "source": source,
        "target": target,
        "min_chars": min_chars,
        "min_substantive": min_substantive,
        "max_source_reviews": max_source_reviews,
        "max_prior_grocery": max_prior_grocery,
        "max_observations": max_observations,
        "keep_short_reviews": keep_short_reviews,
        "funnel": dict(counts),
        "requested_development_users": 10,
        "requested_evaluation_users": 80,
        "enough_for_requested_split": len(eligible) >= 90,
        "inputs": manifest,
    }
    save(out_results / "amazon_eligibility.json", report)
    emit("eligibility_complete", eligible_users=len(eligible), enough_for_requested_split=len(eligible) >= 90)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--seed", default="bento-amazon-v1")
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--min-substantive", type=int, default=3)
    parser.add_argument("--max-source-reviews", type=int, default=40)
    parser.add_argument("--max-prior-grocery", type=int, default=60)
    parser.add_argument("--max-observations", type=int, default=0, help="0 retains all pre-T reviews")
    parser.add_argument("--substantive-only", action="store_true", help="Drop reviews shorter than --min-chars")
    args = parser.parse_args()
    audit(
        args.root,
        args.seed,
        source=args.source,
        target=args.target,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        min_chars=args.min_chars,
        min_substantive=args.min_substantive,
        max_source_reviews=args.max_source_reviews,
        max_prior_grocery=args.max_prior_grocery,
        max_observations=args.max_observations,
        keep_short_reviews=not args.substantive_only,
    )


if __name__ == "__main__":
    main()
