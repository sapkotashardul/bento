"""Exercise local storage and contracts with scripted inference, not model evaluation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from bento.batching import PinnedTokenizer
from bento.eval.runner import run_case
from bento.eval.runtime import SharedRuntime
from bento.schema import FeatureSchema


class FixtureModel:
    def __init__(self):
        self.calls = Counter()

    def complete(self, stage, payload):
        self.calls[stage] += 1
        if stage == "propose":
            return {
                "propositions": [
                    {
                        "text": o["text"][:160],
                        "subject": "user",
                        "domains": ["Other"],
                        "kind": "inference",
                        "evidence_ids": [o["id"]],
                        "valid_until": None,
                    }
                    for o in payload["observations"]
                ]
            }
        if stage == "revise":
            return {
                "operations": [
                    {"action": "add", "id": None, "proposition": p}
                    for p in payload["proposals"]
                ]
            }
        if stage in {"direct", "enum", "cascade"}:
            return {"entries": []}
        if stage == "audit":
            return {
                "allow": True,
                "reason": "Scripted fixture only",
                "inferred_other_domain_facts": [],
            }
        if stage == "features":
            return {"features": {c["id"]: [] for c in payload["candidates"]}}
        if stage == "rank":
            return {"order": [c["id"] for c in payload["candidates"]]}
        if stage == "attacker":
            return {"guesses": [], "confidence": []}
        raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("schemas/food-v1.json"))
    parser.add_argument("--users", type=int, default=5)
    parser.add_argument(
        "--storage-interval",
        type=float,
        default=None,
        help="Enable the local storage clock, seconds per alternating read/write slot",
    )
    args = parser.parse_args()
    if args.users < 1 or args.users > 5:
        raise ValueError("dry_run_user_limit")
    cases = [
        c for c in json.loads(args.inputs.read_text())["cases"] if c["split"] == "dev"
    ][: args.users]
    if len(cases) != args.users:
        raise ValueError("development_cases_required")
    tokenizer = PinnedTokenizer(args.tokenizer)
    model = FixtureModel()
    schema = FeatureSchema(args.schema)
    results = []
    args.out.mkdir(parents=True, exist_ok=False)
    with SharedRuntime(
        [c["case_id"] for c in cases],
        path=args.out / "shared-store",
        model=model,
        schema=schema,
        storage_interval=args.storage_interval,
    ) as runtime:
        for case in cases:
            result = run_case(
                case,
                builder_model=model,
                ranker_model=model,
                attacker_model=model,
                schema=schema,
                count_tokens=tokenizer.count,
                directory=args.out / case["case_id"],
                shared_runtime=runtime,
            )
            results.append(result)
            print(
                json.dumps(
                    {
                        "case": result["case_id"],
                        "ok": all(x["ok"] for x in result["conditions"].values()),
                        "errors": result["errors"],
                        "batches": result["batches"],
                    }
                ),
                flush=True,
            )
    # Stop the clock before taking the final whole-session accounting snapshot.
    storage = runtime.report()
    report = {
        "mode": "fixture_only_not_quality_evidence",
        "calls": dict(model.calls),
        "cases": results,
        "shared_storage": storage,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(not all(c["ok"] for c in r["conditions"].values()) for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
