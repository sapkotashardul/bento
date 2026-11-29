"""Label-blind execution and separate scoring; live clients are supplied explicitly."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextvars
import json
from pathlib import Path
from statistics import mean
import time

from bento.batching import chronological_batches, wire_json
from bento.cascades import CONDITIONS
from bento.eval.metrics import paired_bootstrap, ranking_metrics
from bento.eval.runtime import SharedRuntime
from bento.inference import CURRENT_CASE_ID, ScriptedModel
from bento.ranker import Ranker, extract_candidate_features


def validate_case(case):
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


def rank_conditions(
    case, *, fetch_view, view_capacity, ranker_model, attacker_model, schema
):
    """One feature pass, identical candidates, and four rankings in both runners."""
    result = {"conditions": {}, "view_storage": {}}
    feature_started = time.monotonic()
    features = extract_candidate_features(
        case["candidates"], schema, "Food", ranker_model
    )
    result["candidate_features_seconds"] = time.monotonic() - feature_started
    ranker = Ranker(ranker_model, None)
    # Fetch all views sequentially first so replay-protected view frames stay ordered.
    fetched = {}
    for condition in CONDITIONS:
        start = time.monotonic()
        try:
            context = fetch_view(condition)
            retrieval_seconds = time.monotonic() - start
            result["view_storage"][condition] = {
                "serialized_bytes": len(wire_json(context).encode()),
                **view_capacity(condition),
            }
            fetched[condition] = (context, retrieval_seconds)
        except Exception as exc:
            result["conditions"][condition] = {
                "ok": False,
                "error": type(exc).__name__,
            }

    def _rank_one(item):
        condition, (context, retrieval_seconds) = item
        ranking_started = time.monotonic()
        try:
            ranked = ranker.rank_context(
                context, case["candidates"], case["task"], case["top_k"], features
            )
            ranking_seconds = time.monotonic() - ranking_started
            return condition, {
                "ok": True,
                **ranked,
                "retrieval_seconds": retrieval_seconds,
                "ranking_seconds": ranking_seconds,
                "seconds": retrieval_seconds + ranking_seconds,
            }
        except Exception as exc:
            return condition, {"ok": False, "error": type(exc).__name__}

    if not isinstance(ranker_model, ScriptedModel) and len(fetched) > 1:
        with ThreadPoolExecutor(max_workers=len(fetched)) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, _rank_one, item)
                for item in fetched.items()
            ]
            for fut in futures:
                condition, record = fut.result()
                result["conditions"][condition] = record
    else:
        for item in fetched.items():
            condition, record = _rank_one(item)
            result["conditions"][condition] = record

    if attacker_model is not None:
        attack_tasks = [
            (
                condition,
                {
                    "candidates": case["candidates"],
                    "recommendation_ids": result["conditions"][condition]["top_ids"],
                },
            )
            for condition in CONDITIONS
            if result["conditions"].get(condition, {}).get("ok")
        ]
        attack_tasks.append(("__candidate_only__", {"candidates": case["candidates"]}))

        def _attack_one(item):
            key, payload = item
            try:
                return key, True, attacker_model.complete("attacker", payload)
            except Exception as exc:
                return key, False, type(exc).__name__

        if not isinstance(attacker_model, ScriptedModel) and len(attack_tasks) > 1:
            with ThreadPoolExecutor(max_workers=len(attack_tasks)) as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, _attack_one, task)
                    for task in attack_tasks
                ]
                outcomes = [fut.result() for fut in futures]
        else:
            outcomes = [_attack_one(task) for task in attack_tasks]

        for key, ok, value in outcomes:
            if key == "__candidate_only__":
                result["candidate_only_attacker" if ok else "candidate_only_attacker_error"] = value
            else:
                result["conditions"][key]["attacker" if ok else "attacker_error"] = value
    return result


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
    shared_runtime=None,
    remote_ranking=None,
    persist_result=True,
    allow_concurrent=False,
):
    if model_mode not in {"fixture", "live"}:
        raise ValueError("model_mode")
    validate_case(case)
    batches = chronological_batches(
        case["source_observations"],
        count_tokens,
        max_reviews=max_reviews,
        max_tokens=max_batch_tokens,
        cutoff=case["cutoff"],
    )
    directory = Path(directory)
    if persist_result or shared_runtime is None:
        directory.mkdir(parents=True, exist_ok=False)
    user = case["case_id"]
    runtime = shared_runtime or SharedRuntime(
        [user], path=directory / "private-store", model=builder_model, schema=schema
    )
    if (
        runtime.closed
        or runtime.model is not builder_model
        or runtime.schema.data != schema.data
        or user not in runtime.users
    ):
        raise ValueError("shared_runtime_configuration")
    if allow_concurrent:
        with runtime.case_lock:
            if user in runtime.started_cases:
                raise ValueError("case_already_started")
            runtime.started_cases.add(user)
    else:
        if not runtime.case_lock.acquire(blocking=False):
            raise ValueError("sequential_case_execution_required")
        if user in runtime.started_cases:
            runtime.case_lock.release()
            raise ValueError("case_already_started")
        runtime.started_cases.add(user)
    builder, store = runtime.builder, runtime.store
    before_storage = runtime.snapshot()
    case_token = CURRENT_CASE_ID.set(user)
    result = {
        "case_id": case["case_id"],
        "pair_id": case.get("pair_id"),
        "model_mode": model_mode,
        "batch_policy": {"max_reviews": max_reviews, "max_tokens": max_batch_tokens},
        "batches": len(batches),
        "batch_measurements": [],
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
            batch_start, batch_ok = time.monotonic(), False
            update_counts = {}
            try:
                ingested = builder.ingest(user, batch, refresh=False)
                update_counts = ingested["update_counts"]
                batch_ok = True
            finally:
                result["batch_measurements"].append(
                    {
                        "seconds": time.monotonic() - batch_start,
                        "ok": batch_ok,
                        "observations": len(batch),
                        "propositions": update_counts,
                    }
                )
        result["seconds"]["memory"] = time.monotonic() - started
        start = time.monotonic()
        refreshed = builder.refresh(user, case["cutoff"])
        result["view_decisions"] = refreshed["view_decisions"]
        result["seconds"]["views"] = time.monotonic() - start
        # Source-only view construction is complete before candidates are used.
        if remote_ranking is None:
            ranked_results = rank_conditions(
                case,
                fetch_view=lambda condition: builder.experiment_view(user, condition),
                view_capacity=lambda condition: {
                    "reserved_view_bytes": len(
                        store.records[(user, f"Food:{condition}")]["addresses"]
                    )
                    * store.chunk_bytes,
                    "read_accesses": store.read_budget,
                },
                ranker_model=ranker_model,
                attacker_model=attacker_model,
                schema=schema,
            )
        else:
            # Only public candidates and an opaque case ID cross this control boundary.
            # The remote Ranker fetches context directly from Builder after refresh.
            ranked_results = remote_ranking(
                {key: case[key] for key in ("case_id", "candidates", "task", "top_k")}
            )
        result.update(ranked_results)
        for mode, condition in (("enum", "enum_cascade"), ("nl", "audited_nl_cascade")):
            decisions = [d for d in result["view_decisions"] if d["mode"] == mode]
            failed = bool(decisions and decisions[-1]["outcome"] == "invalid_or_failed")
            result["conditions"][condition]["view_construction_ok"] = not failed
            if failed:
                result["conditions"][condition]["ranking_ok"] = result["conditions"][condition]["ok"]
                result["conditions"][condition].update(ok=False, error="view_construction_failed")
    except Exception as exc:
        result["errors"].append(type(exc).__name__)
        for condition in CONDITIONS:
            result["conditions"].setdefault(
                condition, {"ok": False, "error": "case_failed"}
            )
    finally:
        CURRENT_CASE_ID.reset(case_token)
        result["inference_attempts"] = result.pop("remote_inference_attempts", []) + [
            {"client_role": role, **record}
            for role, model, offset in clients.values()
            for record in model.records[offset:]
            if not allow_concurrent or record.get("case_id") in (None, user)
        ]
        result["seconds"]["total"] = time.monotonic() - started
        with builder.lock:
            if user in builder.memory:
                record = store.records[(user, "__memory__")]
                result["memory_storage"] = {
                    "serialized_bytes": len(
                        wire_json(builder.memory[user].snapshot()).encode()
                    ),
                    "json_capacity_bytes": len(record["addresses"]) * store.chunk_bytes - 8,
                    "model_mode": model_mode,
                }
        try:
            after_storage = runtime.snapshot()
            result["storage"] = {
                **after_storage,
                **{
                    key: after_storage[key] - before_storage[key]
                    for key in (
                        "logical_accesses",
                        "view_block_accesses",
                        "padding_block_accesses",
                        "written_json_bytes",
                        "written_reserved_bytes",
                        "physical_io_bytes",
                        "scheduled_slots",
                        "dummy_slots",
                        "dummy_slot_io_bytes",
                    )
                },
                "shared_users": len(runtime.users),
                "concurrent_mode": allow_concurrent,
                "scope": "Case access/I/O deltas include scheduled dummy work during this case. disk_bytes and max_stash describe the shared tree, not an additive per-case allocation. All four research conditions are stored together.",
            }
        finally:
            if not allow_concurrent:
                runtime.case_lock.release()
            if shared_runtime is None:
                runtime.close()
    if persist_result:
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
