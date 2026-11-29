"""Build 20-item sampled reranking cases using leaf categories and pre-T stats."""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
import difflib
import hashlib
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


def prepare(root: Path = ROOT, dev: int = 10, test: int = 80) -> dict:
    eligible = orjson.loads((root / "data/private/eligible_cases.json").read_bytes())
    wanted_categories = {
        category_path(case["positive_metadata"])
        for case in eligible
        if category_path(case["positive_metadata"])
    }

    meta_path = root / "data/cache" / f"meta_{TARGET}.jsonl.gz"
    download(f"{BASE}/meta_categories/meta_{TARGET}.jsonl.gz", meta_path)

    catalog: dict[str, dict] = {}
    by_category: dict[tuple[str, ...], list[str]] = defaultdict(list)
    meta_fields = ("parent_asin", "title", "description", "features", "categories", "store")
    for meta in records(meta_path):
        cat = category_path(meta)
        if cat in wanted_categories and is_usable(meta):
            entry = {key: meta.get(key) for key in meta_fields}
            catalog[entry["parent_asin"]] = entry
            by_category[cat].append(entry["parent_asin"])
    emit("candidate_catalog", products=len(catalog), leaf_categories=len(by_category))

    rating_events: dict[str, list[tuple[int, float]]] = defaultdict(list)
    max_cutoff = max(case["cutoff"] for case in eligible)
    for row in records(root / "data/cache" / f"{TARGET}.jsonl.gz"):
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

    for case in eligible:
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
        excluded.update(obs["parent_asin"] for obs in case["source_observations"])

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

        rng = random.Random(f"{case['sort_key']}:candidates-v1")
        choices = rng.sample(sorted(pool), 19) + [positive]
        rng.shuffle(choices)
        candidates = [{"id": f"g{i:02d}", **product_text(catalog[asin])} for i, asin in enumerate(choices)]

        ready.append(
            {
                "case_id": case["case_id"],
                "cutoff": cutoff,
                "source_category": SOURCE,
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
    source_meta_path = root / "data/cache" / f"meta_{SOURCE}.jsonl.gz"
    download(f"{BASE}/meta_categories/meta_{SOURCE}.jsonl.gz", source_meta_path)
    source_titles = {}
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

    model_file = root / "data/amazon_model_inputs.json"
    save(
        model_file,
        {
            "protocol": "sampled-reranking-v1",
            "status": "frozen_data" if enough else "insufficient_cohort",
            "cases": selected,
        },
    )
    save(root / "data/private/amazon_labels.json", {"cases": selected_labels})

    result = {
        "funnel": dict(funnel),
        "requested_dev": dev,
        "requested_eval": test,
        "enough": enough,
        "selected_users": len(selected),
        "model_input_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "matching": "exact leaf category path, pre-T half-star rating bin, and floor(log10(count))",
    }
    save(root / "results/amazon_candidates.json", result)
    emit("candidates_complete", **result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=int, default=10)
    parser.add_argument("--test", type=int, default=80)
    args = parser.parse_args()
    prepare(dev=args.dev, test=args.test)


if __name__ == "__main__":
    main()
