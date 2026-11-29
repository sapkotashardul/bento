"""Structural integrity checks for frozen Amazon benchmark inputs."""
from __future__ import annotations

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


def validate(root: Path = ROOT) -> dict:
    model_path = root / "data/amazon_model_inputs.json"
    payload = json.loads(model_path.read_text())
    cases = payload["cases"]
    labels = json.loads((root / "data/private/amazon_labels.json").read_text())["cases"]
    eligible = {
        case["case_id"]: case
        for case in json.loads((root / "data/private/eligible_cases.json").read_text())
    }
    source_histories = json.loads((root / "data/private/source_history_candidates.json").read_text())
    manifest = json.loads((root / "results/amazon_candidates.json").read_text())

    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    check(digest == manifest["model_input_sha256"], "model input hash changed")
    check(payload["status"] == "frozen_data", "incomplete cohort")
    check(len(cases) == len(labels) == 90, "expected 90 paired cases")
    check(len({case["case_id"] for case in cases}) == len(cases), "duplicate case IDs")
    check(Counter(case["split"] for case in cases) == {"dev": 10, "eval": 80}, "wrong split")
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

        prior_source_parents = {
            row["parent_asin"]
            for row in source_histories[raw["user_id"]]
            if row["timestamp"] < raw["cutoff"]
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
        check(3 <= len(observations) <= 8, f"{tag}: source observation count")
        for obs in observations:
            check(set(obs) == OBSERVATION_FIELDS, f"{tag}: unexpected observation fields")
            check(obs["timestamp"] < case["cutoff"], f"{tag}: future observation")
            check(len(obs["text"]) >= 120, f"{tag}: short observation")
            missing_source_titles += not bool(obs["product_title"])

    result = {
        "passed": not errors,
        "errors": errors,
        "users": len(cases),
        "splits": dict(Counter(case["split"] for case in cases)),
        "model_input_sha256": digest,
        "positive_position_counts": dict(sorted(positive_positions.items())),
        "source_observations_missing_product_title": missing_source_titles,
    }
    (root / "results/data-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    result = validate()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
