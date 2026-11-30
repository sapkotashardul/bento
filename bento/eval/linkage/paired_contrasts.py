"""Offline direct Enum contrasts; no model calls, costs, or historical result edits."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean

CONDITIONS = [
    "candidate_only",
    "full_gum",
    "no_cascade",
    "enum_cascade",
    "audited_nl_cascade",
]


def bootstrap(deltas):
    # Exact empirical pair-bootstrap distribution, avoiding Monte Carlo jitter
    # at the discrete percentile boundaries. Each pair has two target users.
    units = [round(4 * d) for d in deltas]
    assert all(abs(u / 4 - d) < 1e-10 for u, d in zip(units, deltas))
    frequencies = Counter(units)
    distribution = Counter({0: 1})
    for _ in units:
        updated = Counter()
        for s, n in distribution.items():
            for u, f in frequencies.items():
                updated[s + u] += n * f
        distribution = updated
    total = len(units) ** len(units)
    assert sum(distribution.values()) == total

    def quantile(numerator, denominator):
        cumulative = 0
        for s, count in sorted(distribution.items()):
            cumulative += count
            if cumulative * denominator >= numerator * total:
                return s / (4 * len(units))
        raise AssertionError("missing quantile")

    return {
        "ci95": [quantile(1, 40), quantile(39, 40)],
        "ci97_5": [quantile(1, 80), quantile(79, 80)],
    }


def exact_sign_flip(deltas):
    # With 2 users and 2 answer orders per pair, differences lie on a .25 grid.
    units = [round(4 * d) for d in deltas]
    assert all(abs(u / 4 - d) < 1e-10 for u, d in zip(units, deltas))
    nonzero = [u for u in units if u]
    distribution = Counter({0: 1})
    for u in nonzero:
        updated = Counter()
        for s, n in distribution.items():
            updated[s + u] += n
            updated[s - u] += n
        distribution = updated
    observed = abs(sum(units))
    extreme = sum(n for s, n in distribution.items() if abs(s) >= observed)
    total = 2 ** len(nonzero)
    return {
        "two_sided_p": extreme / total,
        "nonzero_pairs": len(nonzero),
        "extreme_assignments": extreme,
        "sign_assignments": total,
    }


def compare(run_dir, scored_dir, out):
    source = scored_dir / "private-scored-trials.json"
    rows = json.loads(source.read_text())["averaged_targets"]
    mapping = json.loads((run_dir / "private-mapping.json").read_text())
    lookup = {(r["dataset"], r["case_id"], r["condition"]): r for r in rows}
    report = {
        "direction": "Comparator attack accuracy minus Enum attack accuracy; positive means lower observed attack accuracy under Enum.",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "bootstrap_method": "Exact empirical percentile bootstrap over matched pairs, computed by discrete convolution; no Monte Carlo approximation.",
        "unit": "Original matched pair; average both target users and both A/B answer orders within each pair.",
        "exact_test": "Two-sided sign-flip test swapping condition labels together within each matched pair; exchangeability under the null is assumed.",
        "multiple_comparisons": "Holm adjustment across the two requested exact tests within each dataset. Pointwise 95% bootstrap CIs are unadjusted; 97.5% intervals are also supplied for Bonferroni sensitivity.",
        "datasets": {},
    }
    for dataset in ("counterfactual", "amazon"):
        pairs = [
            p
            for p in mapping["pair_status"]
            if p["dataset"] == dataset
            and p["joint_success"]
            and all((dataset, u, c) in lookup for u in p["users"] for c in CONDITIONS)
        ]
        assert all(len(p["users"]) == 2 for p in pairs)
        comparisons = []
        if not pairs:
            report["datasets"][dataset] = []
            continue
        for comparator in ("full_gum", "audited_nl_cascade"):
            units = []
            for pair in sorted(pairs, key=lambda p: p["pair_id"]):
                enum = mean(
                    lookup[(dataset, u, "enum_cascade")]["accuracy"]
                    for u in pair["users"]
                )
                other = mean(
                    lookup[(dataset, u, comparator)]["accuracy"] for u in pair["users"]
                )
                units.append(
                    {
                        "pair_id": pair["pair_id"],
                        "enum_accuracy": enum,
                        "comparator_accuracy": other,
                        "reduction": other - enum,
                    }
                )
            ds = [u["reduction"] for u in units]
            exact = exact_sign_flip(ds)
            comparisons.append(
                {
                    "comparator": comparator,
                    "matched_pairs": len(pairs),
                    "users": 2 * len(pairs),
                    "enum_accuracy": mean(u["enum_accuracy"] for u in units),
                    "comparator_accuracy": mean(
                        u["comparator_accuracy"] for u in units
                    ),
                    "reduction": mean(ds),
                    **bootstrap(ds),
                    "exact_test": exact,
                    "pairs_with_lower_enum_accuracy": sum(d > 0 for d in ds),
                    "pairs_with_higher_enum_accuracy": sum(d < 0 for d in ds),
                    "tied_pairs": sum(d == 0 for d in ds),
                    "pair_details": units,
                }
            )
        previous = 0
        for rank, item in enumerate(
            sorted(comparisons, key=lambda x: x["exact_test"]["two_sided_p"])
        ):
            adjusted = min(
                1,
                max(
                    previous,
                    (len(comparisons) - rank) * item["exact_test"]["two_sided_p"],
                ),
            )
            item["exact_test"]["holm_adjusted_p"] = adjusted
            previous = adjusted
        report["datasets"][dataset] = comparisons
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    (out / "paired-contrasts.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Direct paired comparisons of Enum linkage accuracy",
        "",
        report["direction"],
        "",
        "Bootstrap: exact empirical resampling distribution over matched pairs, averaging both target users and both answer orders. Discrete convolution avoids Monte Carlo jitter at percentile boundaries. Exact p-values use two-sided pair-level label swaps.",
        "",
    ]
    for dataset, comparisons in report["datasets"].items():
        lines.extend(
            [
                "## " + dataset,
                "",
                "| Comparator | Pairs / users | Comparator accuracy | Enum accuracy | Reduction (95% bootstrap CI) | Exact p | Holm p |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in comparisons:
            lo, hi = c["ci95"]
            e = c["exact_test"]
            lines.append(
                f"| {c['comparator']} | {c['matched_pairs']} / {c['users']} | {100 * c['comparator_accuracy']:.2f}% | {100 * c['enum_accuracy']:.2f}% | {100 * c['reduction']:+.2f} pp [{100 * lo:+.2f}, {100 * hi:+.2f}] | {e['two_sided_p']:.4f} | {e['holm_adjusted_p']:.4f} |"
            )
        lines.append("")
    (out / "PAIRED-CONTRASTS.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="Saved private mapping directory."
    )
    parser.add_argument(
        "--scored-dir",
        type=Path,
        required=True,
        help="Directory produced by the score command.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh report directory."
    )
    args = parser.parse_args()
    os.umask(0o077)
    compare(args.run_dir, args.scored_dir, args.out)
    print(args.out / "PAIRED-CONTRASTS.md")


if __name__ == "__main__":
    main()
