"""Stream Amazon Reviews 2023 source/target categories and compute user eligibility."""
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


def audit(root: Path = ROOT, seed: str = "bento-amazon-v1", min_chars: int = 120) -> dict:
    cache = root / "data/cache"
    private = root / "data/private"
    source_path = cache / f"{SOURCE}.jsonl.gz"
    manifest = {"source": download(f"{BASE}/review_categories/{SOURCE}.jsonl.gz", source_path)}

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
        if sum(len(r["text"].strip()) >= min_chars for r in rows) >= 3
    }
    counts["source_users_with_3_substantive_verified_reviews_any_time"] = len(histories)
    del raw_users, seen_source
    emit("source_funnel", **counts)
    save(root / "results/amazon_source_funnel.json", dict(counts))
    save(private / "source_history_candidates.json", histories)

    grocery_path = cache / f"{TARGET}.jsonl.gz"
    manifest["target"] = download(f"{BASE}/review_categories/{TARGET}.jsonl.gz", grocery_path)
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
    meta_path = cache / f"meta_{TARGET}.jsonl.gz"
    manifest["metadata"] = download(f"{BASE}/meta_categories/meta_{TARGET}.jsonl.gz", meta_path)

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
        if not 3 <= len(before) <= 40:
            continue
        counts["users_with_3_to_40_verified_source_reviews_before_T"] += 1
        if len(substantive) < 3:
            continue
        counts["users_with_3_substantive_source_reviews_before_T"] += 1

        grocery_before = [row for row in target_history if row["timestamp"] < event["timestamp"]]
        if sum(row["verified_purchase"] for row in grocery_before) > 60:
            continue
        counts["users_with_at_most_60_prior_verified_grocery_reviews"] += 1
        if any(row["parent_asin"] == event["parent_asin"] for row in grocery_before):
            continue
        counts["eligible_users_novel_positive_parent"] += 1

        sort_key = hashlib.sha256(f"{seed}:{user}".encode()).hexdigest()
        eligible.append(
            {
                "case_id": f"amz_{sort_key[:16]}",
                "sort_key": sort_key,
                "user_id": user,
                "cutoff": event["timestamp"],
                "positive": event,
                "positive_metadata": usable_meta[event["parent_asin"]],
                "source_observations": substantive[-8:],
                "source_reviews_before": len(before),
                "grocery_reviews_before": len(grocery_before),
                "reviewed_target_parents": [row["parent_asin"] for row in target_history],
            }
        )

    eligible.sort(key=lambda item: item["sort_key"])
    save(private / "eligible_cases.json", eligible)
    report = {
        "protocol_version": "eligibility-v1",
        "seed": seed,
        "source": SOURCE,
        "target": TARGET,
        "funnel": dict(counts),
        "requested_development_users": 10,
        "requested_evaluation_users": 80,
        "enough_for_requested_split": len(eligible) >= 90,
        "inputs": manifest,
    }
    save(root / "results/amazon_eligibility.json", report)
    emit("eligibility_complete", eligible_users=len(eligible), enough_for_requested_split=len(eligible) >= 90)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", default="bento-amazon-v1")
    args = parser.parse_args()
    audit(args.root, args.seed)


if __name__ == "__main__":
    main()
