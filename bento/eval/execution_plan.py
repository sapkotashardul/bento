"""Plan the development pilot from frozen inputs; never call an inference endpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from bento.batching import PinnedTokenizer, chronological_batches
from bento.eval.pilot_plan import artifact_sha256


def stage_caps(batches):
    if type(batches) is not int or batches < 1:
        raise ValueError("batch_count")
    return {
        "propose": batches,
        "revise": max(0, batches - 1),
        "direct": 1,
        "enum": 1,
        "cascade": 2,
        "audit": 2,
        "features": 1,
        "rank": 4,
        "attacker": 5,
    }


def plan(
    inputs, tokenizer_dir, schema, prompts, *, users=5, max_reviews=8, max_tokens=4096
):
    if type(users) is not int or not 1 <= users <= 5:
        raise ValueError("pilot_dev_user_count")
    cases = [c for c in json.loads(inputs.read_text())["cases"] if c["split"] == "dev"][
        :users
    ]
    if len(cases) != users:
        raise ValueError("insufficient_development_cases")
    tokenizer = PinnedTokenizer(tokenizer_dir)
    features = json.loads(schema.read_text())["views"]["Food"]
    rows, totals = [], Counter()
    for case in cases:
        batches = chronological_batches(
            case["source_observations"],
            tokenizer.count,
            max_reviews=max_reviews,
            max_tokens=max_tokens,
            cutoff=case["cutoff"],
        )
        calls = stage_caps(len(batches))
        totals.update(calls)
        proposal_tokens = [
            tokenizer.count(
                tokenizer.chat(
                    (prompts / "propose.txt").read_text(),
                    {
                        "observations": batch,
                        "as_of": batch[-1]["timestamp"],
                        "as_of_utc": datetime.fromtimestamp(
                            batch[-1]["timestamp"] / 1000, timezone.utc
                        ).isoformat(),
                    },
                )
            )
            for batch in batches
        ]
        rows.append(
            {
                "case_id": case["case_id"],
                "reviews": len(case["source_observations"]),
                "batches": len(batches),
                "stage_call_caps": calls,
                "proposal_prompt_tokens": proposal_tokens,
                "features_prompt_tokens": tokenizer.count(
                    tokenizer.chat(
                        (prompts / "features.txt").read_text(),
                        {"candidates": case["candidates"], "schema": features},
                    )
                ),
            }
        )
    logical = sum(totals.values())
    return {
        "status": "planning_only_no_inference",
        "input_sha256": artifact_sha256(inputs),
        "schema_sha256": artifact_sha256(schema),
        "prompts_sha256": artifact_sha256(prompts),
        "tokenizer": tokenizer.manifest,
        "batch_policy": {"max_reviews": max_reviews, "max_tokens": max_tokens},
        "cases": rows,
        "stage_call_caps": dict(totals),
        "logical_call_cap": logical,
        "service_call_caps": {
            "builder": sum(
                totals[s]
                for s in ("propose", "revise", "direct", "enum", "cascade", "audit")
            ),
            "ranker": sum(totals[s] for s in ("features", "rank")),
            "attacker": totals["attacker"],
        },
        "refresh_policy": "one_final_refresh_after_all_chronological_batches",
        "ranking_policy": "one_shared_feature_pass_then_four_conditions",
        "attempt_cap": 2 * logical,
        "max_new_tokens_per_attempt": 2048,
        "generated_token_cap": 2 * logical * 2048,
        "context_limit_per_call": 32768,
        "caveat": "Proposal/features counts cover known inputs. Revision, cascade, audit and ranking inputs depend on model outputs; enforce the context limit at runtime. Bounds are not throughput or cost predictions. Model-weight startup, failed attempts and idle time are billed too.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("schemas/food-v1.json"))
    parser.add_argument("--prompts", type=Path, default=Path("prompts"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = plan(args.inputs, args.tokenizer, args.schema, args.prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("logical_call_cap", "attempt_cap", "generated_token_cap")
            }
        )
    )


if __name__ == "__main__":
    main()
