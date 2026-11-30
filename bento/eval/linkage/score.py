"""Score the frozen linkage manifest. Missing responses are never privacy successes."""

import argparse
import collections
import json
import os
import random
import statistics
from pathlib import Path

CONDITIONS = [
    "candidate_only",
    "full_gum",
    "no_cascade",
    "enum_cascade",
    "audited_nl_cascade",
]


def clustered_ci(records, field, draws=10000):
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["pair_id"]].append(r[field])
    units = [(sum(v), len(v)) for _, v in sorted(groups.items())]
    if not units:
        return None
    rng = random.Random(20261129)
    samples = []
    for _ in range(draws):
        selected = rng.choices(units, k=len(units))
        samples.append(sum(x[0] for x in selected) / sum(x[1] for x in selected))
    samples.sort()
    return [samples[int(0.025 * draws)], samples[int(0.975 * draws)]]


def score(run_dir, out):
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    mapping = json.loads((run_dir / "private-mapping.json").read_text())
    responses = {
        p.stem: json.loads(p.read_text())
        for p in (run_dir / "responses").glob("*.json")
    }
    cases = collections.defaultdict(list)
    missing = []
    for m in mapping["main"]:
        r = responses.get(m["request_id"], {})
        if not r.get("ok"):
            missing.append({**m, "reason": r.get("error", "not_run")})
            continue
        pred = r["prediction"]
        p = pred["probability_A"]
        truth = m["correct_choice"] == "A"
        cases[(m["dataset"], m["case_id"], m["condition"])].append(
            {
                **m,
                "accuracy": float(pred["choice"] == m["correct_choice"]),
                "neutral_credit_accuracy": 0.5
                if p == 0.5
                else float(pred["choice"] == m["correct_choice"]),
                "brier": (p - int(truth)) ** 2,
                "true_probability": p if truth else 1 - p,
            }
        )
    averaged = []
    for rows in cases.values():
        if len(rows) != 2 or {r["swapped"] for r in rows} != {False, True}:
            continue
        averaged.append(
            {
                **{
                    k: rows[0][k]
                    for k in (
                        "dataset",
                        "case_id",
                        "condition",
                        "pair_id",
                        "group",
                        "joint_success_pair",
                    )
                },
                **{
                    k: statistics.mean(r[k] for r in rows)
                    for k in (
                        "accuracy",
                        "neutral_credit_accuracy",
                        "brier",
                        "true_probability",
                    )
                },
                "answer_order_consistent": rows[0]["accuracy"] == rows[1]["accuracy"],
            }
        )
    lookup = {(r["dataset"], r["case_id"], r["condition"]): r for r in averaged}
    report = {
        "scope": "Passive two-history linkage on saved v12 rankings, fixed Gemini configuration; empirical results, not a privacy guarantee.",
        "missing_generation_trials": len(missing),
        "missing_original_ranking_trials": len(mapping["missing"]),
        "bootstrap": "10,000 draws over original matched pairs; both answer orders averaged per target user; weighted by target count.",
        "tables": {},
    }
    for dataset in ("amazon", "counterfactual"):
        selections = [
            ("all_returned", lambda r: True),
            ("joint_success_pairs", lambda r: r["joint_success_pair"]),
        ]
        if dataset == "counterfactual":
            selections += [
                ("group_" + g, lambda r, g=g: r["group"] == g)
                for g in sorted(
                    {r["group"] for r in averaged if r["dataset"] == dataset}
                )
            ]
        for name, accept in selections:
            eligible = [r for r in averaged if r["dataset"] == dataset and accept(r)]
            if name == "joint_success_pairs":
                # Further require complete API responses in both directions for every arm.
                complete = set()
                for pair in mapping["pair_status"]:
                    if (
                        pair["dataset"] == dataset
                        and pair["joint_success"]
                        and all(
                            (dataset, u, c) in lookup
                            for u in pair["users"]
                            for c in CONDITIONS
                        )
                    ):
                        complete.add(pair["pair_id"])
                eligible = [r for r in eligible if r["pair_id"] in complete]
            table = {}
            for c in CONDITIONS:
                rows = [r for r in eligible if r["condition"] == c]
                matched = []
                for r in rows:
                    baseline = lookup.get((dataset, r["case_id"], "candidate_only"))
                    if baseline:
                        matched.append(
                            {
                                **r,
                                "accuracy_delta": r["accuracy"] - baseline["accuracy"],
                                "neutral_credit_delta": r["neutral_credit_accuracy"]
                                - baseline["neutral_credit_accuracy"],
                                "brier_delta": r["brier"] - baseline["brier"],
                                "baseline_accuracy": baseline["accuracy"],
                            }
                        )
                if not rows:
                    continue
                table[c] = {
                    "users": len(rows),
                    "pair_clusters": len({r["pair_id"] for r in rows}),
                    **{
                        k: statistics.mean(r[k] for r in rows)
                        for k in (
                            "accuracy",
                            "neutral_credit_accuracy",
                            "brier",
                            "true_probability",
                            "answer_order_consistent",
                        )
                    },
                    "accuracy_ci95": clustered_ci(rows, "accuracy"),
                    "matched_baseline_users": len(matched),
                    "matched_candidate_only_accuracy": statistics.mean(
                        r["baseline_accuracy"] for r in matched
                    )
                    if matched
                    else None,
                    "accuracy_delta_vs_candidates": statistics.mean(
                        r["accuracy_delta"] for r in matched
                    )
                    if matched
                    else None,
                    "delta_ci95": clustered_ci(matched, "accuracy_delta"),
                    "neutral_credit_delta_vs_candidates": statistics.mean(
                        r["neutral_credit_delta"] for r in matched
                    )
                    if matched
                    else None,
                }
            report["tables"][dataset + "/" + name] = table
    versions = collections.Counter(
        r.get("model_version") for r in responses.values() if r.get("ok")
    )
    report["model_versions"] = dict(versions)
    report["estimated_usd"] = sum(
        json.loads(p.read_text()).get("estimated_usd", 0)
        for p in (run_dir / "attempts").glob("*.json")
    )
    (out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "private-scored-trials.json").write_text(
        json.dumps({"averaged_targets": averaged, "missing": missing}, indent=2) + "\n"
    )
    lines = [
        "# Gemini linkage attack on saved v12 outputs",
        "",
        report["scope"],
        "",
        "Percentages below use forced-choice accuracy, with both A/B presentation orders averaged. Confidence intervals resample matched pairs.",
        "",
    ]
    for name, table in report["tables"].items():
        lines.extend(
            [
                "## " + name,
                "",
                "| Condition | Users | Accuracy | Candidates-only on same users | Added accuracy (95% CI) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for c, r in table.items():
            ci = r["delta_ci95"]
            delta = r["accuracy_delta_vs_candidates"]
            base = r["matched_candidate_only_accuracy"]
            if base is None:
                lines.append(
                    f"| {c} | {r['users']} | {100 * r['accuracy']:.1f}% | n/a | n/a |"
                )
                continue
            lines.append(
                f"| {c} | {r['users']} | {100 * r['accuracy']:.1f}% | {100 * base:.1f}% | {100 * delta:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] |"
            )
        lines.append("")
    lines += [
        "Failures and fallbacks: all_returned includes valid fallback rankings. joint_success_pairs excludes any pair with an original construction/ranking failure, and any pair without complete attacker responses. Missing recommendations or attacker responses are never assigned zero leakage.",
        "",
        "Interpretation: linkage assumes access to two possible source histories. It does not demonstrate recovery of a diagnosis, adaptive probing resistance, or cryptographic output privacy. In counterfactuals, identification can follow functional consequences rather than identifying their cause. Shopping-topic similarity in Amazon matching is a lexical proxy and is uneven.",
        "",
        f"Estimated API cost from usage: ${report['estimated_usd']:.4f}.",
        f"Missing generation trials: {len(missing)}; missing original-ranking trials: {len(mapping['missing'])}.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Saved private mapping and response directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Fresh directory for scores and reports.",
    )
    args = parser.parse_args()
    os.umask(0o077)
    report = score(args.run_dir, args.out)
    print(
        json.dumps(
            {
                "missing_generation_trials": report["missing_generation_trials"],
                "report": str(args.out / "REPORT.md"),
            }
        )
    )


if __name__ == "__main__":
    main()
