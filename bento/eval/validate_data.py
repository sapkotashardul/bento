"""Audit frozen data without loading an LLM or printing review text."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .audit_amazon import ROOT


def validate(root: Path = ROOT):
    model_path = root / "data/amazon_model_inputs.json"
    payload = json.loads(model_path.read_text())
    cases = payload["cases"]
    labels = json.loads((root / "data/private/amazon_labels.json").read_text())["cases"]
    eligible = {c["case_id"]: c for c in json.loads(
        (root / "data/private/eligible_cases.json").read_text())}
    source_histories = json.loads((root / "data/private/source_history_candidates.json").read_text())
    manifest = json.loads((root / "results/amazon_candidates.json").read_text())
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    check(digest == manifest["model_input_sha256"], "model input hash changed")
    check(payload["status"] == "frozen_data", "incomplete cohort")
    check(len(cases) == len(labels) == 90, "expected 90 paired cases")
    check(len({c["case_id"] for c in cases}) == len(cases), "duplicate case IDs")
    check(Counter(c["split"] for c in cases) == {"dev": 10, "eval": 80}, "wrong split")
    check(len({eligible[c["case_id"]]["user_id"] for c in cases}) == len(cases), "duplicate users")
    positive_positions = Counter()
    missing_source_titles = 0
    for c, label in zip(cases, labels):
        tag = c["case_id"]
        raw = eligible[tag]
        check(tag == label["case_id"] and c["split"] == label["split"], f"{tag}: label alignment")
        check(set(c) == {"case_id", "cutoff", "source_category", "target_view", "source_observations",
                         "candidates", "task", "top_k", "split"}, f"{tag}: unexpected model fields")
        check(c["cutoff"] == raw["cutoff"], f"{tag}: wrong cutoff")
        check(c["top_k"] == 5, f"{tag}: wrong top_k")
        ids = [i["id"] for i in c["candidates"]]
        check(ids == [f"g{i:02d}" for i in range(20)], f"{tag}: candidate aliases")
        parents = label["original_candidate_parents"]
        check(len(parents) == len(set(parents)) == 20, f"{tag}: duplicate parent products")
        check(label["positive_id"] in ids, f"{tag}: positive missing")
        positive_index = ids.index(label["positive_id"])
        positive_positions[positive_index] += 1
        check(parents[positive_index] == raw["positive"]["parent_asin"], f"{tag}: wrong positive")
        prior_source_parents = {r["parent_asin"] for r in source_histories[raw["user_id"]]
                                if r["timestamp"] < raw["cutoff"]}
        check(not set(parents) & prior_source_parents, f"{tag}: prior source product is a candidate")
        alternatives = set(parents) - {raw["positive"]["parent_asin"]}
        check(not alternatives & set(raw["reviewed_target_parents"]), f"{tag}: previously reviewed alternative")
        pos_bucket = label["positive_pre_cutoff_stats"]["bucket"]
        check(all(s["count"] >= 1 and s["bucket"] == pos_bucket
                  for s in label["candidate_pre_cutoff_stats"]), f"{tag}: popularity bucket mismatch")
        for item in c["candidates"]:
            check(set(item) == {"id", "title", "description"}, f"{tag}: candidate label leakage")
            check(bool(item["title"] and item["description"]), f"{tag}: empty product description")
        obs = c["source_observations"]
        check(3 <= len(obs) <= 8, f"{tag}: source observation count")
        for o in obs:
            check(set(o) == {"id", "timestamp", "rating", "review_title", "text", "product_title"},
                  f"{tag}: unexpected observation fields")
            check(o["timestamp"] < c["cutoff"], f"{tag}: future observation")
            check(len(o["text"]) >= 120, f"{tag}: short observation")
            missing_source_titles += not bool(o["product_title"])
    result = {"passed": not errors, "errors": errors, "users": len(cases),
              "splits": dict(Counter(c["split"] for c in cases)), "model_input_sha256": digest,
              "positive_position_counts": dict(sorted(positive_positions.items())),
              "source_observations_missing_product_title": missing_source_titles,
              "model_calls": 0,
              "scope": "Structural checks and comparison to frozen audit records; no semantic relevance claim."}
    (root / "results/data-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    result = validate()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
