"""Read-only public-data preparation. No LLM calls and no cloud provisioning.

The complete small source category is used. Grocery is scanned in full but only
matching users' rating/time records are retained; no held-out review text is saved.
The output is an eligibility audit, NOT a frozen candidate benchmark.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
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


def emit(stage, **fields):
    print(json.dumps({"stage": stage, **fields}), flush=True)


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as out:
        os.chmod(tmp, 0o600)
        out.write(orjson.dumps(value, option=orjson.OPT_INDENT_2))
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def download(url: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.with_suffix(path.suffix + ".manifest.json").exists():
        record = json.loads(path.with_suffix(path.suffix + ".manifest.json").read_text())
        if path.stat().st_size == record["bytes"]:
            emit("cached", file=path.name, bytes=record["bytes"])
            return record
    started = time.monotonic()
    tmp = path.with_suffix(path.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=90) as response, open(tmp, "wb") as out:
        expected = int(response.headers.get("Content-Length", 0))
        digest = hashlib.sha256()
        count = 0
        report = started
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            count += len(chunk)
            if time.monotonic() - report >= 15:
                emit("download", file=path.name, bytes=count, expected=expected)
                report = time.monotonic()
        if expected and expected != count:
            raise ValueError(f"Incomplete download: {path.name}")
    tmp.replace(path)
    record = {"url": url, "bytes": count, "sha256": digest.hexdigest()}
    save(path.with_suffix(path.suffix + ".manifest.json"), record)
    emit("downloaded", file=path.name, bytes=count, seconds=round(time.monotonic()-started, 2))
    return record


def records(path):
    with gzip.open(path, "rb") as stream:
        for n, line in enumerate(stream, 1):
            if n % 1_000_000 == 0:
                emit("scan", file=path.name, records=n)
            yield orjson.loads(line)


def positive_before_source_cutoff(history, event, min_chars=120):
    """Pure eligibility helper; decisions depend only on events strictly before T."""
    before = [r for r in history if r["timestamp"] < event["timestamp"]]
    substantive = [r for r in before if len(r["text"].strip()) >= min_chars]
    return before, substantive


def audit(root=ROOT, seed="bento-amazon-v1", min_chars=120):
    cache = root / "data/cache"
    private = root / "data/private"
    source_path = cache / f"{SOURCE}.jsonl.gz"
    manifest = {"source": download(f"{BASE}/review_categories/{SOURCE}.jsonl.gz", source_path)}
    histories = defaultdict(list)
    raw_users = set()
    seen = set()
    counts = Counter()
    for r in records(source_path):
        counts["source_raw_rows"] += 1
        user = r["user_id"]
        raw_users.add(user)
        if r.get("verified_purchase") is not True:
            continue
        key = (user, r["parent_asin"], r["timestamp"], r.get("text", ""))
        if key in seen:
            counts["source_exact_duplicates_removed"] += 1
            continue
        seen.add(key)
        histories[user].append({
            "parent_asin": r["parent_asin"], "timestamp": r["timestamp"],
            "rating": r["rating"], "review_title": r.get("title", ""),
            "text": r.get("text", ""),
        })
    counts["source_raw_users"] = len(raw_users)
    counts["source_verified_users"] = len(histories)
    histories = {u: sorted(h, key=lambda r:(r["timestamp"],r["parent_asin"]))
                 for u,h in histories.items()
                 if sum(len(r["text"].strip()) >= min_chars for r in h) >= 3}
    counts["source_users_with_3_substantive_verified_reviews_any_time"] = len(histories)
    del raw_users, seen
    emit("source_funnel", **counts)
    save(root / "results/amazon_source_funnel.json", dict(counts))
    save(private / "source_history_candidates.json", histories)

    grocery_path = cache / f"{TARGET}.jsonl.gz"
    manifest["target"] = download(f"{BASE}/review_categories/{TARGET}.jsonl.gz", grocery_path)
    target_histories = defaultdict(list)
    seen = set()
    for r in records(grocery_path):
        counts["target_raw_rows_scanned"] += 1
        user = r["user_id"]
        if user not in histories:
            continue
        event = (r["timestamp"],r["parent_asin"],r["rating"],r.get("verified_purchase") is True)
        if (user,event) in seen:
            continue
        seen.add((user,event))
        target_histories[user].append({"timestamp":event[0],"parent_asin":event[1],
                                       "rating":event[2],"verified_purchase":event[3]})
    del seen
    counts["source_users_with_any_grocery_review"] = len(target_histories)
    save(private / "target_history_candidates.json", target_histories)

    wanted = {r["parent_asin"] for h in target_histories.values() for r in h
              if r["verified_purchase"] and r["rating"] == 5}
    existing = root.parent / "output/amazon-feasibility/data" / f"meta_{TARGET}.jsonl.gz"
    meta_path = existing if existing.exists() else cache / f"meta_{TARGET}.jsonl.gz"
    if not meta_path.exists():
        manifest["metadata"] = download(f"{BASE}/meta_categories/meta_{TARGET}.jsonl.gz", meta_path)
    else:
        manifest["metadata"] = {"local_path":str(meta_path),"bytes":meta_path.stat().st_size,
                                "note":"Reused complete metadata from earlier audit"}
    usable_meta = {}
    for r in records(meta_path):
        if r["parent_asin"] in wanted and r.get("title") and (r.get("description") or r.get("features")):
            usable_meta[r["parent_asin"]] = {k:r.get(k) for k in
                ("parent_asin","title","description","features","categories","details","store")}

    eligible = []
    for user, target_history in target_histories.items():
        positives = [r for r in target_history if r["verified_purchase"] and r["rating"] == 5]
        if not positives:
            continue
        counts["users_with_verified_5star_grocery"] += 1
        positives = [r for r in positives if r["parent_asin"] in usable_meta]
        if not positives:
            continue
        counts["users_with_usable_positive_metadata"] += 1
        event = max(positives, key=lambda r:(r["timestamp"],r["parent_asin"]))
        before, substantive = positive_before_source_cutoff(histories[user],event,min_chars)
        if not 3 <= len(before) <= 40:
            continue
        counts["users_with_3_to_40_verified_source_reviews_before_T"] += 1
        if len(substantive) < 3:
            continue
        counts["users_with_3_substantive_source_reviews_before_T"] += 1
        grocery_before = [r for r in target_history if r["timestamp"] < event["timestamp"]]
        if sum(r["verified_purchase"] for r in grocery_before) > 60:
            continue
        counts["users_with_at_most_60_prior_verified_grocery_reviews"] += 1
        if any(r["parent_asin"] == event["parent_asin"] for r in grocery_before):
            continue
        counts["eligible_users_novel_positive_parent"] += 1
        key = hashlib.sha256(f"{seed}:{user}".encode()).hexdigest()
        eligible.append({"case_id":"amz_"+key[:16],"sort_key":key,"user_id":user,
            "cutoff":event["timestamp"],"positive":event,"positive_metadata":usable_meta[event["parent_asin"]],
            "source_observations":substantive[-8:],"source_reviews_before":len(before),
            "grocery_reviews_before":len(grocery_before),
            "reviewed_target_parents":[r["parent_asin"] for r in target_history]})
    eligible.sort(key=lambda c:c["sort_key"])
    save(private / "eligible_cases.json", eligible)
    report = {"protocol_version":"eligibility-v1", "seed":seed, "source":SOURCE,"target":TARGET,
        "funnel":dict(counts),"requested_development_users":10,"requested_evaluation_users":80,
        "enough_for_requested_split":len(eligible)>=90,
        "candidate_sampling_complete":False,"model_runs":0,
        "limitations":["Simulated app cold-start; prior Grocery observations withheld, not proven absent.",
            "Complete source/target scans; no 5-core filtering in this new audit.",
            "Verified purchase and review length are heuristics, not authenticity or relevance guarantees.",
            "Product metadata is a later snapshot, not a historical catalog.",
            "20-item candidate construction and pre-cutoff popularity matching remain separate work.",
            "No semantic cascade-opportunity labels have been assigned."],"inputs":manifest}
    save(root / "results/amazon_eligibility.json",report)
    emit("eligibility_complete",eligible_users=len(eligible),enough_for_requested_split=len(eligible)>=90)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--seed",default="bento-amazon-v1")
    args=p.parse_args()
    audit(args.root,args.seed)
