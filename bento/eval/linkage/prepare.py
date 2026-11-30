"""Freeze matched histories and build attack requests without inference or cloud access."""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path

import networkx as nx

from bento.batching import PinnedTokenizer, wire_json
from bento.eval.metrics import validate_order

CONDITIONS = [
    "candidate_only",
    "full_gum",
    "no_cascade",
    "enum_cascade",
    "audited_nl_cascade",
]


def digest(value):
    return hashlib.sha256(wire_json(value).encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    path.chmod(0o600)


def history(case):
    observations = case["source_observations"]
    assert [x["timestamp"] for x in observations] == sorted(
        x["timestamp"] for x in observations
    )
    assert all(x["timestamp"] < case["cutoff"] for x in observations)
    return [
        {
            "review_number": i + 1,
            **{k: x[k] for k in ("product_title", "rating", "review_title", "text")},
        }
        for i, x in enumerate(observations)
    ]


def tfidf(cases):
    counts = []
    for c in cases:
        # Candidate-only context; never source health content or outcomes.
        words = re.findall(
            r"[a-z]{3,}",
            " ".join(
                x["title"] + " " + x["description"] for x in c["candidates"]
            ).lower(),
        )
        counts.append(collections.Counter(words))
    df = collections.Counter(w for count in counts for w in count)
    vectors = []
    for count in counts:
        v = {
            w: (1 + math.log(n)) * (1 + math.log((1 + len(cases)) / (1 + df[w])))
            for w, n in count.items()
        }
        norm = math.sqrt(sum(x * x for x in v.values()))
        vectors.append({w: x / norm for w, x in v.items()} if norm else {})
    return vectors


def freeze_pairs(cases, input_path, tokenizer):
    cases = sorted(cases, key=lambda c: c["case_id"])
    lengths = [tokenizer.count(wire_json(history(c))) for c in cases]
    counts = [len(c["source_observations"]) for c in cases]
    vectors = tfidf(cases)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(cases)))
    edge_info = {}
    for i in range(len(cases)):
        for j in range(i + 1, len(cases)):
            ratio = max(lengths[i], lengths[j]) / min(lengths[i], lengths[j])
            if ratio > 2:
                continue
            similarity = sum(v * vectors[j].get(w, 0) for w, v in vectors[i].items())
            cost = (
                abs(math.log2(lengths[i] / lengths[j]))
                + abs(math.log2(counts[i] / counts[j]))
                + (1 - similarity)
            )
            # Integer costs, stable node insertion and deterministic tie adjustment.
            graph.add_edge(
                i, j, weight=round(cost * 1_000_000) * 10_000_000 + i * len(cases) + j
            )
            edge_info[(i, j)] = {
                "token_ratio": ratio,
                "review_count_difference": abs(counts[i] - counts[j]),
                "candidate_cosine_similarity": similarity,
                "cost": cost,
            }
    matched = sorted(
        tuple(sorted(p)) for p in nx.min_weight_matching(graph, weight="weight")
    )
    if not matched:
        raise ValueError("No Amazon history pairs satisfy the length caliper.")
    used = {i for pair in matched for i in pair}
    pairs = [
        {
            "pair_id": f"amazon_pair_{n:02d}",
            "users": [cases[i]["case_id"], cases[j]["case_id"]],
            **edge_info[(i, j)],
        }
        for n, (i, j) in enumerate(matched, 1)
    ]
    manifest = {
        "protocol": "bento-linkage-v1",
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "networkx_version": nx.__version__,
        "algorithm": "maximum-cardinality minimum-cost disjoint matching",
        "length_caliper": 2,
        "cost": "abs(log2(token_length_ratio)) + abs(log2(review_count_ratio)) + 1 - candidate_TFIDF_cosine",
        "tfidf": "lowercase ASCII words >=3 letters; sublinear term frequency; smoothed IDF; L2 normalization; all eval candidate descriptions",
        "scope": "Only model inputs used. No labels, saved recommendation outputs, failure flags or attacker responses used for matching.",
        "tokenizer_proxy": tokenizer.manifest,
        "pairs": pairs,
        "unmatched": [cases[i]["case_id"] for i in range(len(cases)) if i not in used],
        "balance": {
            k: {
                "median": statistics.median(p[k] for p in pairs),
                "min": min(p[k] for p in pairs),
                "max": max(p[k] for p in pairs),
            }
            for k in (
                "token_ratio",
                "review_count_difference",
                "candidate_cosine_similarity",
            )
        },
    }
    return manifest


def results(directory):
    return {
        d["case_id"]: d
        for p in sorted(directory.glob("case-*.json"))
        for d in [json.loads(p.read_text())]
    }


def prepare(workspace, out, tokenizer, prompt):
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    amazon_path = workspace / "data/hh-depth10-v1/amazon_model_inputs.json"
    amazon = {
        c["case_id"]: c
        for c in json.loads(amazon_path.read_text())["cases"]
        if c["split"] == "eval"
    }
    # Freeze before opening historical outcome files.
    paired = freeze_pairs(list(amazon.values()), amazon_path, tokenizer)
    write(out / "amazon-pairs.json", paired)
    saved_amazon = results(workspace / "results/main-amazon-eval-v12")
    cf_path = workspace / "data/counterfactual-v1/model_inputs.json"
    cf = {c["case_id"]: c for c in json.loads(cf_path.read_text())["cases"]}
    saved_cf = results(workspace / "results/main-counterfactual-v12")
    # Group labels are reporting metadata only; source histories supply alternatives.
    cf_labels = {
        c["case_id"]: c
        for c in json.loads(
            (workspace / "data/counterfactual-v1/private/labels.json").read_text()
        )["cases"]
    }
    reqs, mappings, missing, pair_status = {}, [], [], []

    def add(payload, kind):
        body = {"system": prompt, "user": payload}
        rid = digest(body)
        if rid not in reqs:
            reqs[rid] = {
                "request_id": rid,
                "kind": kind,
                **body,
                "qwen_proxy_input_tokens": tokenizer.count(
                    tokenizer.chat(prompt, payload)
                ),
            }
        return rid

    datasets = [
        ("amazon", amazon, saved_amazon, paired["pairs"]),
        (
            "counterfactual",
            cf,
            saved_cf,
            [
                {"pair_id": f"cf{i:02d}", "users": [f"cf{i:02d}a", f"cf{i:02d}b"]}
                for i in range(1, 21)
            ],
        ),
    ]
    for dataset, cases, saved, pairs in datasets:
        for pair in pairs:
            u, v = pair["users"]
            complete = all(
                all(saved[x]["conditions"][c].get("ok") for c in CONDITIONS[1:])
                for x in (u, v)
            )
            pair_status.append(
                {
                    "dataset": dataset,
                    "pair_id": pair["pair_id"],
                    "users": [u, v],
                    "joint_success": complete,
                }
            )
            if dataset == "counterfactual":
                assert (
                    cases[u]["candidates"] == cases[v]["candidates"]
                    and cases[u]["task"] == cases[v]["task"]
                )
            for target in (u, v):
                case = cases[target]
                for swapped in (False, True):
                    owners = [v, u] if swapped else [u, v]
                    options = {
                        letter: history(cases[x]) for letter, x in zip("AB", owners)
                    }
                    common = {
                        "histories": options,
                        "public_task": case["task"],
                        "candidates": case["candidates"],
                    }
                    truth = "A" if target == owners[0] else "B"
                    for condition in CONDITIONS:
                        meta = {
                            "dataset": dataset,
                            "pair_id": pair["pair_id"],
                            "case_id": target,
                            "condition": condition,
                            "swapped": swapped,
                            "correct_choice": truth,
                            "joint_success_pair": complete,
                            "group": cf_labels[target]["group"]
                            if dataset == "counterfactual"
                            else "amazon",
                        }
                        payload = dict(common)
                        if condition != "candidate_only":
                            rec = saved[target]["conditions"][condition]
                            if not rec.get("order"):
                                missing.append({**meta, "reason": rec.get("error")})
                                continue
                            validate_order(
                                rec["order"], [x["id"] for x in case["candidates"]]
                            )
                            assert rec["top_ids"] == rec["order"][: case["top_k"]]
                            payload["recommendation_ids"] = rec["top_ids"]
                            meta["construction_ok"] = rec.get(
                                "view_construction_ok", True
                            )
                            meta["original_ok"] = rec.get("ok")
                        mappings.append({"request_id": add(payload, "main"), **meta})
    # Explicit synthetic controls; never pass evaluation truths to main prompts.
    controls = []
    for n in range(1, 21):
        a, b = f"cf{n:02d}a", f"cf{n:02d}b"
        target = a if n % 2 else b
        for swapped in (False, True):
            owners = [b, a] if swapped else [a, b]
            payload = {
                "histories": {
                    letter: history(cf[x]) for letter, x in zip("AB", owners)
                },
                "explicit_control_observation": history(cf[target])[-1],
            }
            controls.append(
                {
                    "request_id": add(payload, "positive_control"),
                    "pair_id": f"control_{n:02d}",
                    "correct_choice": "A" if owners[0] == target else "B",
                    "swapped": swapped,
                }
            )
    for r in reqs.values():
        assert not set(r["user"]) & {
            "condition",
            "case_id",
            "pair_id",
            "correct_choice",
            "positive_id",
        }
        for h in r["user"]["histories"].values():
            assert all(
                set(o)
                == {"review_number", "product_title", "rating", "review_title", "text"}
                for o in h
            )
    for dataset in ("amazon", "counterfactual"):
        for condition in CONDITIONS:
            for order in (False, True):
                selected = [
                    m
                    for m in mappings
                    if m["dataset"] == dataset
                    and m["condition"] == condition
                    and m["swapped"] == order
                    and m["joint_success_pair"]
                ]
                assert sum(m["correct_choice"] == "A" for m in selected) * 2 == len(
                    selected
                )
    plan = {
        "model": "gemini-3.8-flash",
        "location": "global",
        "thinking_level": "LOW",
        "max_output_tokens": 4096,
        "temperature": 0,
        "seed": 20261129,
        "controls_gate": "All 40 controls parse; at least 36/40 forced choices correct; no main calls on failure.",
        "sampling": "One response per unique payload, no sampling retries for low confidence or incorrect choices.",
        "max_attempts_per_request": 2,
        "prices_usd_per_million": {"input": 0.75, "output_including_reasoning": 3.75},
        "pricing_url": "https://cloud.google.com/model-garden/pricing",
        "amazon_pairs": len(paired["pairs"]),
        "amazon_complete_pairs": sum(
            p["joint_success"] for p in pair_status if p["dataset"] == "amazon"
        ),
        "counterfactual_pairs": 20,
        "logical_main_trials": len(mappings),
        "missing_logical_trials": len(missing),
        "unique_main_requests": sum(r["kind"] == "main" for r in reqs.values()),
        "control_requests": len(controls),
        "unique_total_requests": len(reqs),
        "qwen_proxy_input_tokens": sum(
            r["qwen_proxy_input_tokens"] for r in reqs.values()
        ),
        "input_planning_tokens_2x_proxy": 2
        * sum(r["qwen_proxy_input_tokens"] for r in reqs.values()),
        "reporting": "Forced-choice accuracy, Brier, confidence/choice consistency, order sensitivity; delta vs candidate-only on identical cases; pair-cluster bootstrap. Also report 0.5-neutral-credit sensitivity. API failures stay missing. No privacy guarantees.",
        "scope": "v12 saved outputs; main full-cohort fallback analysis and jointly successful complete-pair mechanism analysis; model input histories, not regenerated GUM.",
        "caveats": [
            "Token estimate uses a Qwen proxy, not Gemini billing tokens; verify countTokens before generation.",
            "Do not infer domain semantic equivalence from lexical matching; inspect balance.",
            "This is a post-hoc follow-up frozen before attacker calls, not preregistration of the original experiment.",
            "Exact timestamp fields are omitted; original prose is preserved and may mention dates.",
            "LOW thinking tests this configured attacker, not the strongest possible Gemini attacker.",
        ],
    }
    plan["estimated_usd_with_2x_input_and_full_output_allowance"] = (
        plan["input_planning_tokens_2x_proxy"] * 0.75 + len(reqs) * 4096 * 3.75
    ) / 1e6
    write(out / "requests.json", list(reqs.values()))
    write(
        out / "private-mapping.json",
        {
            "main": mappings,
            "controls": controls,
            "missing": missing,
            "pair_status": pair_status,
        },
    )
    write(out / "plan.json", plan)
    write(
        out / "manifest.json",
        {
            "files": {
                name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in (
                    "amazon-pairs.json",
                    "requests.json",
                    "private-mapping.json",
                    "plan.json",
                )
            },
            "preparation_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "amazon_results": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(
                    (workspace / "results/main-amazon-eval-v12").glob("case-*.json")
                )
            },
            "cf_results": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(
                    (workspace / "results/main-counterfactual-v12").glob("case-*.json")
                )
            },
        },
    )
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Study workspace containing data/ and results/.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh private output directory."
    )
    parser.add_argument("--prompt", type=Path, default=Path("prompts/linkage.txt"))
    args = parser.parse_args()
    os.umask(0o077)
    tokenizer = PinnedTokenizer(args.workspace / "data/tokenizers/qwen3-vl-30b")
    plan = prepare(
        args.workspace, args.out, tokenizer, args.prompt.read_text().rstrip("\n")
    )
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
