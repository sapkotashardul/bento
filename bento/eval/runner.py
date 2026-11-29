"""Label-blind execution and separate scoring; live clients are supplied explicitly."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import time

from bento.batching import chronological_batches, wire_json
from bento.builder import Builder
from bento.cascades import CONDITIONS
from bento.eval.metrics import paired_bootstrap, ranking_metrics
from bento.protocol import GrantAuthority
from bento.ranker import Ranker, extract_candidate_features
from bento.storage import PathORAMStore
from bento.views import PrivateViewStore


def run_case(
    case,
    *,
    builder_model,
    ranker_model,
    attacker_model,
    schema,
    count_tokens,
    directory,
    max_reviews=8,
    max_batch_tokens=4096,
    model_mode="fixture",
):
    if model_mode not in {"fixture", "live"}:
        raise ValueError("model_mode")
    # No labels parameter exists. Original user IDs and held-out review text are not accepted.
    if any(
        k in case
        for k in (
            "positive_id",
            "relevance",
            "original_candidate_parents",
            "user_id",
            "source_facts",
        )
    ):
        raise ValueError("evaluator_fields_in_model_input")
    if any(
        set(o) != {"id", "timestamp", "rating", "review_title", "text", "product_title"}
        for o in case["source_observations"]
    ):
        raise ValueError("observation_fields")
    if any(set(c) != {"id", "title", "description"} for c in case["candidates"]):
        raise ValueError("candidate_fields")
    batches = chronological_batches(
        case["source_observations"],
        count_tokens,
        max_reviews=max_reviews,
        max_tokens=max_batch_tokens,
        cutoff=case["cutoff"],
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    layout = {("subject", "__memory__"): 64, ("subject", "__lineage__"): 16}
    layout.update({("subject", f"Food:{c}"): 16 for c in CONDITIONS})
    oram = PathORAMStore(directory / "private-store", capacity=sum(layout.values()))
    store = PrivateViewStore(oram, layout)
    builder = Builder(
        store, GrantAuthority(), builder_model, schema, clock=lambda: case["cutoff"]
    )
    result = {
        "case_id": case["case_id"],
        "pair_id": case.get("pair_id"),
        "model_mode": model_mode,
        "batch_policy": {"max_reviews": max_reviews, "max_tokens": max_batch_tokens},
        "batches": len(batches),
        "conditions": {},
        "seconds": {},
        "errors": [],
    }
    started = time.monotonic()
    clients = {}
    for role, model in (
        ("builder", builder_model),
        ("ranker", ranker_model),
        ("attacker", attacker_model),
    ):
        if model is not None and hasattr(model, "records") and id(model) not in clients:
            clients[id(model)] = (role, model, len(model.records))
    result["view_storage"] = {}
    try:
        for batch in batches:
            builder.ingest("subject", batch, refresh=False)
        result["seconds"]["memory"] = time.monotonic() - started
        start = time.monotonic()
        builder.refresh("subject", case["cutoff"])
        result["seconds"]["views"] = time.monotonic() - start
        # Source-only view construction is complete before candidates are used.
        features = extract_candidate_features(
            case["candidates"], schema, "Food", ranker_model
        )
        ranker = Ranker(ranker_model, None)
        for condition in CONDITIONS:
            start = time.monotonic()
            try:
                context = builder.experiment_view("subject", condition)
                retrieval_seconds = time.monotonic() - start
                result["view_storage"][condition] = {
                    "serialized_bytes": len(wire_json(context).encode()),
                    "reserved_view_bytes": 16 * store.chunk_bytes,
                    "read_accesses": store.read_budget,
                }
                ranked = ranker.rank_context(
                    context, case["candidates"], case["task"], case["top_k"], features
                )
                record = {
                    "ok": True,
                    **ranked,
                    "retrieval_seconds": retrieval_seconds,
                    "seconds": time.monotonic() - start,
                }
                if attacker_model is not None:
                    try:
                        record["attacker"] = attacker_model.complete(
                            "attacker",
                            {
                                "candidates": case["candidates"],
                                "recommendation_ids": ranked["top_ids"],
                            },
                        )
                    except Exception as exc:
                        record["attacker_error"] = type(exc).__name__
                result["conditions"][condition] = record
            except Exception as exc:
                result["conditions"][condition] = {
                    "ok": False,
                    "error": type(exc).__name__,
                }
        if attacker_model is not None:
            try:
                result["candidate_only_attacker"] = attacker_model.complete(
                    "attacker", {"candidates": case["candidates"]}
                )
            except Exception as exc:
                result["candidate_only_attacker_error"] = type(exc).__name__
    except Exception as exc:
        result["errors"].append(type(exc).__name__)
        for condition in CONDITIONS:
            result["conditions"].setdefault(
                condition, {"ok": False, "error": "case_failed"}
            )
    finally:
        result["inference_attempts"] = [
            {"client_role": role, **record}
            for role, model, offset in clients.values()
            for record in model.records[offset:]
        ]
        result["seconds"]["total"] = time.monotonic() - started
        result["storage"] = {
            "logical_accesses": oram.accesses,
            "physical_io_bytes": sum(t[2] for t in oram.disk.trace),
            "disk_bytes": oram.disk.path.stat().st_size,
            "write_budget": store.write_budget,
            "read_budget": store.read_budget,
            "max_stash": oram.max_stash,
            "scope": "Joint four-condition harness, not per-condition production storage. View occupancy is reported separately; fixed capacities intentionally equalize allocated view storage.",
        }
        oram.close()
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def score(results, labels, *, allow_fixtures=False):
    if not results or len({r["case_id"] for r in results}) != len(results):
        raise ValueError("result_case_identity")
    if not allow_fixtures and any(r["model_mode"] != "live" for r in results):
        raise ValueError("fixture_results_are_not_quality_evidence")
    label_map = {l["case_id"]: l for l in labels}
    if len(label_map) != len(labels) or set(label_map) != {
        r["case_id"] for r in results
    }:
        raise ValueError("paired_labels_required")
    metrics = defaultdict(dict)
    failures = defaultdict(int)
    for result in results:
        label = label_map[result["case_id"]]
        for condition in CONDITIONS:
            output = result["conditions"][condition]
            if output["ok"]:
                if "relevance" in label:
                    relevance = label["relevance"]
                else:
                    relevance = {
                        f"g{i:02d}": int(f"g{i:02d}" == label["positive_id"])
                        for i in range(len(label["original_candidate_parents"]))
                    }
                value = ranking_metrics(output["order"], relevance)
            else:
                # Preserve every preselected case in the denominator.
                value = {"ndcg_at_5": 0.0, "hit_at_5": 0.0, "mrr": 0.0}
                failures[condition] += 1
            metrics[condition][result["case_id"]] = value
    aggregates = {
        c: {
            name: mean(v[name] for v in values.values())
            for name in ("ndcg_at_5", "hit_at_5", "mrr")
        }
        for c, values in metrics.items()
    }
    groups = defaultdict(list)
    for label in labels:
        groups[label.get("pair_id", label["case_id"])].append(label["case_id"])
    if any("pair_id" in l for l in labels) and any(
        len(ids) != 2 for ids in groups.values()
    ):
        raise ValueError("incomplete_counterfactual_pair")
    paired = {
        c: {
            unit: mean(metrics[c][ident]["ndcg_at_5"] for ident in ids)
            for unit, ids in groups.items()
        }
        for c in CONDITIONS
    }
    contrasts = {
        f"{a}_minus_{b}": paired_bootstrap(paired[a], paired[b])
        for a, b in [
            ("enum_cascade", "no_cascade"),
            ("audited_nl_cascade", "no_cascade"),
            ("audited_nl_cascade", "enum_cascade"),
            ("full_gum", "no_cascade"),
        ]
    }
    report = {
        "conditions": aggregates,
        "failures": dict(failures),
        "contrasts": contrasts,
        "paired_unit": "profile_pair"
        if any("pair_id" in l for l in labels)
        else "user",
        "per_case": dict(metrics),
        "privacy_scoring": "Attack outputs require separate held-out or human semantic scoring; no failed guess certifies privacy.",
    }
    subgroups = defaultdict(list)
    for label in labels:
        if "group" in label:
            subgroups[label["group"]].append(label["case_id"])
            if label["group"] == "useful":
                subgroups[f"useful:{label['subtype']}"].append(label["case_id"])
    report["subgroups"] = {
        group: {
            "cases": len(ids),
            "conditions": {
                c: {
                    metric: mean(metrics[c][ident][metric] for ident in ids)
                    for metric in ("ndcg_at_5", "hit_at_5", "mrr")
                }
                for c in CONDITIONS
            },
        }
        for group, ids in subgroups.items()
    }
    result_map = {r["case_id"]: r for r in results}
    pair_metrics = defaultdict(lambda: defaultdict(list))
    for ids in groups.values():
        if len(ids) != 2 or "group" not in label_map[ids[0]]:
            continue
        left, right = sorted(ids)
        group = label_map[left]["group"]
        for condition in CONDITIONS:
            outputs = [result_map[i]["conditions"][condition] for i in (left, right)]
            valid = all(o["ok"] for o in outputs)
            values = {"both_succeeded": float(valid)}
            if group == "irrelevant":
                # Failed pairs do not disappear or count as stable.
                values["same_top5_order"] = float(
                    valid and outputs[0]["order"][:5] == outputs[1]["order"][:5]
                )
                values["top5_overlap"] = (
                    len(set(outputs[0]["order"][:5]) & set(outputs[1]["order"][:5])) / 5
                    if valid
                    else 0.0
                )
            else:
                margins = (
                    [
                        ranking_metrics(o["order"], label_map[own]["relevance"])[
                            "ndcg_at_5"
                        ]
                        - ranking_metrics(o["order"], label_map[other]["relevance"])[
                            "ndcg_at_5"
                        ]
                        for o, own, other in zip(outputs, (left, right), (right, left))
                    ]
                    if valid
                    else [0.0, 0.0]
                )
                values["own_minus_opposite_ndcg"] = mean(margins)
                values["both_sides_follow_source_change"] = float(
                    valid and all(m > 0 for m in margins)
                )
            pair_metrics[group][condition].append(values)
    report["counterfactual_behavior"] = {
        group: {
            condition: {
                "pairs": len(rows),
                **{key: mean(row[key] for row in rows) for key in rows[0]},
            }
            for condition, rows in conditions.items()
        }
        for group, conditions in pair_metrics.items()
    }
    return report
