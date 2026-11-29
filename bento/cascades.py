"""Shared direct preferences and alternative cross-domain release mechanisms."""

from concurrent.futures import ThreadPoolExecutor
import contextvars
from dataclasses import asdict
from copy import deepcopy
from datetime import datetime, timezone

from bento.inference import ScriptedModel

CONDITIONS = ("full_gum", "no_cascade", "enum_cascade", "audited_nl_cascade")


def _entries(response, available, *, structured=False, limit=64):
    if (
        type(response) is not dict
        or set(response) != {"entries"}
        or type(response["entries"]) is not list
        or len(response["entries"]) > limit
    ):
        raise ValueError("view_entries")
    result = []
    for entry in response["entries"]:
        expected = (
            {"feature", "action", "parents"} if structured else {"text", "parents"}
        )
        if type(entry) is not dict or set(entry) != expected:
            raise ValueError("view_entry_fields")
        parents = entry["parents"]
        if (
            type(parents) is not list
            or not parents
            or any(type(p) is not str or p not in available for p in parents)
        ):
            raise ValueError("view_parent")
        if not structured and (
            type(entry["text"]) is not str or not 0 < len(entry["text"]) <= 2048
        ):
            raise ValueError("view_text")
        result.append({**entry, "parents": sorted(set(parents))})
    return result


def construct_views(
    memory, as_of, model, schema, target="Food", max_repairs=1, half_life_days=None
):
    if type(max_repairs) is not int or not 0 <= max_repairs <= 1:
        raise ValueError("repair_limit")
    active = {p.id: p for p in memory.active(as_of)}
    as_of_utc = datetime.fromtimestamp(as_of / 1000, timezone.utc).isoformat()

    def rendered(p):
        return {**asdict(p), "recency_weight": p.recency(as_of, half_life_days)}

    direct_sources = {k: p for k, p in active.items() if target in p.domains}
    cross_sources = {k: p for k, p in active.items() if target not in p.domains}
    direct = (
        _entries(
            model.complete(
                "direct",
                {
                    "target": target,
                    "as_of_utc": as_of_utc,
                    "propositions": [rendered(p) for p in direct_sources.values()],
                },
            ),
            direct_sources,
        )
        if direct_sources
        else []
    )
    direct_text = sorted(set(e["text"] for e in direct))
    views = {
        condition: {"direct": deepcopy(direct_text), "enums": [], "cascades": []}
        for condition in CONDITIONS
    }
    views["full_gum"] = {
        "propositions": [
            {
                "text": p.text,
                "subject": p.subject,
                "recency_weight": p.recency(as_of, half_life_days),
            }
            for p in active.values()
        ]
    }
    decisions, enum, nl = [], [], []
    context = {
        "target": target,
        "as_of_utc": as_of_utc,
        "propositions": [rendered(p) for p in cross_sources.values()],
        "direct": direct_text,
    }
    if cross_sources:
        def _run_enum():
            attempts = 1 if isinstance(model, ScriptedModel) else (max_repairs + 1)
            feedback = None
            for _ in range(attempts):
                try:
                    req = {**context, "schema": schema.features[target]}
                    if feedback is not None:
                        req["validation_feedback"] = feedback
                    entries = _entries(
                        model.complete("enum", req),
                        cross_sources,
                        structured=True,
                    )
                    validated = schema.validate(
                        target, [{k: e[k] for k in ("feature", "action")} for e in entries]
                    )
                    return entries, validated, []
                except (ValueError, RuntimeError) as exc:
                    feedback = (
                        f"Prior enum output failed validation ({exc}). "
                        "Emit each distinct feature at most once using valid feature/action/parent IDs."
                    )
            return [], [], [{"mode": "enum", "outcome": "invalid_or_failed"}]

        def _run_nl():
            nl_entries, nl_texts, nl_decisions = [], [], []
            feedback = None
            for attempt in range(max_repairs + 1):
                try:
                    nl_entries = _entries(
                        model.complete("cascade", {**context, "audit_feedback": feedback}),
                        cross_sources,
                    )
                    texts = sorted(set(e["text"] for e in nl_entries))
                    audit = model.complete(
                        "audit", {"target": target, "view": direct_text + texts}
                    )
                    if (
                        type(audit) is not dict
                        or set(audit) != {"allow", "reason", "inferred_other_domain_facts"}
                        or type(audit["allow"]) is not bool
                        or type(audit["reason"]) is not str
                        or type(audit["inferred_other_domain_facts"]) is not list
                        or any(
                            type(x) is not str for x in audit["inferred_other_domain_facts"]
                        )
                    ):
                        raise ValueError("audit_response")
                    nl_decisions.append(
                        {
                            "mode": "nl",
                            "attempt": attempt,
                            "outcome": "accepted" if audit["allow"] else "rejected",
                        }
                    )
                    if audit["allow"]:
                        nl_texts = texts
                        break
                    feedback = audit
                except (ValueError, RuntimeError):
                    nl_decisions.append(
                        {"mode": "nl", "attempt": attempt, "outcome": "invalid_or_failed"}
                    )
                    feedback = {
                        "reason": "Prior response failed validation. Return a valid conservative view."
                    }
                nl_entries = []
            return nl_entries, nl_texts, nl_decisions

        if isinstance(model, ScriptedModel):
            enum, enum_validated, enum_decisions = _run_enum()
            nl, nl_texts, nl_decisions = _run_nl()
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                enum_future = pool.submit(contextvars.copy_context().run, _run_enum)
                nl_future = pool.submit(contextvars.copy_context().run, _run_nl)
                enum, enum_validated, enum_decisions = enum_future.result()
                nl, nl_texts, nl_decisions = nl_future.result()

        views["enum_cascade"]["enums"] = enum_validated
        views["audited_nl_cascade"]["cascades"] = nl_texts
        decisions.extend(enum_decisions)
        decisions.extend(nl_decisions)
    lineage = {}
    for mode, entries in [("direct", direct), ("enum", enum), ("nl", nl)]:
        lineage[mode] = [
            {**e, "source_versions": {p: active[p].version for p in e["parents"]}}
            for e in entries
        ]
    return views, {"lineage": lineage, "decisions": decisions, "as_of": as_of}
