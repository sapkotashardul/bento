"""Structural integrity checks for frozen Amazon benchmark inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .audit_amazon import ROOT

MODEL_CASE_FIELDS = {
    "case_id",
    "cutoff",
    "source_category",
    "target_view",
    "source_observations",
    "candidates",
    "task",
    "top_k",
    "split",
}
OBSERVATION_FIELDS = {"id", "timestamp", "rating", "review_title", "text", "product_title"}


def validate(
    root: Path = ROOT,
    *,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    min_chars: int = 120,
) -> dict:
    data_root = data_dir or (root / "data")
    private_dir = data_root / "private"
    out_results = results_dir or (root / "results")

    model_path = data_root / "amazon_model_inputs.json"
    payload = json.loads(model_path.read_text())
    cases = payload["cases"]
    labels = json.loads((private_dir / "amazon_labels.json").read_text())["cases"]
    eligible = {
        case["case_id"]: case
        for case in json.loads((private_dir / "eligible_cases.json").read_text())
    }
    manifest = json.loads((out_results / "amazon_candidates.json").read_text())

    source_history_path = private_dir / "source_history_candidates.json"
    source_histories = json.loads(source_history_path.read_text()) if source_history_path.exists() else None

    expected_dev = manifest.get("requested_dev", 10)
    expected_eval = manifest.get("requested_eval", 80)
    legacy_protocol = payload.get("protocol") == "sampled-reranking-v1"
    min_substantive = manifest.get("min_substantive", 3)
    max_observations = manifest.get("max_observations", 8 if legacy_protocol else 0)
    allow_short = manifest.get("allow_short_observations", not legacy_protocol)

    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    check(digest == manifest["model_input_sha256"], "model input hash changed")
    check(payload["status"] == "frozen_data", "incomplete cohort")
    check(len(cases) == len(labels) == expected_dev + expected_eval, "unexpected case count")
    check(len({case["case_id"] for case in cases}) == len(cases), "duplicate case IDs")
    check(Counter(case["split"] for case in cases) == {"dev": expected_dev, "eval": expected_eval}, "wrong split")
    check(len({eligible[case["case_id"]]["user_id"] for case in cases}) == len(cases), "duplicate users")

    positive_positions: Counter[int] = Counter()
    missing_source_titles = 0
    expected_aliases = [f"g{i:02d}" for i in range(20)]

    for case, label in zip(cases, labels):
        tag = case["case_id"]
        raw = eligible[tag]
        check(tag == label["case_id"] and case["split"] == label["split"], f"{tag}: label alignment")
        check(set(case) == MODEL_CASE_FIELDS, f"{tag}: unexpected model fields")
        check(case["cutoff"] == raw["cutoff"], f"{tag}: wrong cutoff")
        check(case["top_k"] == 5, f"{tag}: wrong top_k")

        ids = [item["id"] for item in case["candidates"]]
        check(ids == expected_aliases, f"{tag}: candidate aliases")
        parents = label["original_candidate_parents"]
        check(len(parents) == len(set(parents)) == 20, f"{tag}: duplicate parent products")
        check(label["positive_id"] in ids, f"{tag}: positive missing")
        if label["positive_id"] in ids:
            pos_index = ids.index(label["positive_id"])
            positive_positions[pos_index] += 1
            check(parents[pos_index] == raw["positive"]["parent_asin"], f"{tag}: wrong positive")

        if source_histories is not None:
            prior_source_parents = {
                row["parent_asin"]
                for row in source_histories[raw["user_id"]]
                if row["timestamp"] < raw["cutoff"]
            }
        else:
            prior_source_parents = set(raw.get("prior_source_parents", ())) | {
                obs["parent_asin"] for obs in raw["source_observations"]
            }
        check(not (set(parents) & prior_source_parents), f"{tag}: prior source product is a candidate")

        alternatives = set(parents) - {raw["positive"]["parent_asin"]}
        check(not (alternatives & set(raw["reviewed_target_parents"])), f"{tag}: previously reviewed alternative")

        pos_bucket = label["positive_pre_cutoff_stats"]["bucket"]
        check(
            all(stat["count"] >= 1 and stat["bucket"] == pos_bucket for stat in label["candidate_pre_cutoff_stats"]),
            f"{tag}: popularity bucket mismatch",
        )
        for item in case["candidates"]:
            check(set(item) == {"id", "title", "description"}, f"{tag}: candidate label leakage")
            check(bool(item["title"] and item["description"]), f"{tag}: empty product description")

        observations = case["source_observations"]
        if not legacy_protocol and not max_observations:
            expected = [(o["timestamp"], o["rating"], o["review_title"], o["text"]) for o in raw["source_observations"] if o["text"].strip()]
            actual = [(o["timestamp"], o["rating"], o["review_title"], o["text"]) for o in observations]
            check(actual == expected, f"{tag}: incomplete or reordered source history")
        check([o["timestamp"] for o in observations] == sorted(o["timestamp"] for o in observations), f"{tag}: nonchronological observations")
        check(len(observations) >= min_substantive, f"{tag}: too few source observations")
        if max_observations:
            check(len(observations) <= max_observations, f"{tag}: too many source observations")

        substantive_count = 0
        for obs in observations:
            check(set(obs) == OBSERVATION_FIELDS, f"{tag}: unexpected observation fields")
            check(obs["timestamp"] < case["cutoff"], f"{tag}: future observation")
            text = obs["text"].strip()
            check(bool(text), f"{tag}: empty observation text")
            if len(text) >= min_chars:
                substantive_count += 1
            elif not allow_short:
                check(False, f"{tag}: short observation")
            missing_source_titles += not bool(obs["product_title"])
        check(substantive_count >= min_substantive, f"{tag}: insufficient substantive observations")

    result = {
        "passed": not errors,
        "errors": errors,
        "protocol": payload.get("protocol"),
        "users": len(cases),
        "splits": dict(Counter(case["split"] for case in cases)),
        "model_input_sha256": digest,
        "positive_position_counts": dict(sorted(positive_positions.items())),
        "source_observations_missing_product_title": missing_source_titles,
    }
    (out_results / "data-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--min-chars", type=int, default=120)
    args = parser.parse_args()
    result = validate(data_dir=args.data_dir, results_dir=args.results_dir, min_chars=args.min_chars)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
