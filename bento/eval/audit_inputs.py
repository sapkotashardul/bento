"""Local token and explicit candidate-attribute audit. Makes no inference calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from bento.batching import PinnedTokenizer, chronological_batches, wire_json


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return {
        name: values[min(len(values) - 1, math.ceil(q * len(values)) - 1)]
        for name, q in [("median", 0.5), ("p95", 0.95), ("max", 1)]
    }


ATTRIBUTE_PATTERNS = {
    "sugar_grams": r"(?:\d+(?:\.\d+)?\s*g(?:rams)?\s+(?:of\s+)?sugar|sugar\s*[:=]?\s*\d+(?:\.\d+)?\s*g)",
    "pack_count": r"(?:pack\s+of\s+\d+|\d+\s*[- ]\s*(?:pack|count|ct)\b)",
    "texture": r"\b(?:soft|crunchy|chewy|smooth|crispy|creamy)\b",
    "dietary_labels": r"\b(?:gluten[- ]free|sugar[- ]free|vegan|vegetarian|low[- ]sodium|low[- ]carb)\b",
}


def audit(model_path: Path, tokenizer_dir: Path):
    payload = json.loads(model_path.read_text())
    tokenizer = PinnedTokenizer(tokenizer_dir)
    rows = []
    for case in payload["cases"]:
        observations = case["source_observations"]
        attributes = {}
        for name, pattern in ATTRIBUTE_PATTERNS.items():
            signatures = [
                tuple(
                    sorted(
                        set(
                            re.findall(
                                pattern,
                                (item["title"] + " " + item["description"]).casefold(),
                            )
                        )
                    )
                )
                for item in case["candidates"]
            ]
            present = [signature for signature in signatures if signature]
            attributes[name] = {
                "candidates_with_explicit_text": len(present),
                "distinct_present_values": len(set(present)),
                "has_observed_variation": len(set(present)) > 1,
            }
        plans = {}
        for size in (1, 4, 8):
            for budget in (4096, 8192):
                name = f"reviews{size}_tokens{budget}"
                try:
                    batches = chronological_batches(
                        observations,
                        tokenizer.count,
                        max_reviews=size,
                        max_tokens=budget,
                        cutoff=case["cutoff"],
                    )
                    plans[name] = {
                        "batches": len(batches),
                        "largest_batch_tokens": max(
                            tokenizer.count(wire_json(b)) for b in batches
                        ),
                    }
                except ValueError as exc:
                    plans[name] = {"error": str(exc)}
        rows.append(
            {
                "case_id": case["case_id"],
                "split": case["split"],
                "reviews": len(observations),
                "short_reviews": sum(
                    len(o["text"].strip()) < 120 for o in observations
                ),
                "history_tokens": tokenizer.count(wire_json(observations)),
                "candidate_tokens": tokenizer.count(wire_json(case["candidates"])),
                "history_span_days": (
                    observations[-1]["timestamp"] - observations[0]["timestamp"]
                )
                / 86400000,
                "oldest_age_days": (case["cutoff"] - observations[0]["timestamp"])
                / 86400000,
                "newest_age_days": (case["cutoff"] - observations[-1]["timestamp"])
                / 86400000,
                "distinct_nonempty_product_titles": len(
                    {o["product_title"] for o in observations if o["product_title"]}
                ),
                "batch_plans": plans,
                "attributes": attributes,
            }
        )
    return {
        "model_input_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "tokenizer": tokenizer.manifest,
        "scope": "Exact token counts for supplied JSON only; complete prompt and retrieval costs require the execution planner. Attribute matches are lexical coverage, not semantic labels; absent means unknown. Product-title count is a proxy, not exact product identity.",
        "summary_by_split": {
            split: {
                field: distribution([r[field] for r in rows if r["split"] == split])
                for field in (
                    "reviews",
                    "history_tokens",
                    "candidate_tokens",
                    "history_span_days",
                )
            }
            for split in ("dev", "eval")
        },
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.inputs, args.tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary_by_split"], indent=2))


if __name__ == "__main__":
    main()
