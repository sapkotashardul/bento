"""Summarize measured overheads; never infer billed VM time from LLM request time.

python -m bento.eval.overheads --report results/run/report.json --out results/run
Optional --lifecycle supplies actual VM lifetimes plus documented hourly rates.
No cloud API or model is called by this module.
"""

import argparse
import json
import math
from pathlib import Path

from bento.cascades import CONDITIONS
from bento.measurements import distribution, inference_summary


def estimate_cost(lifecycle, completed_users, completed_rankings):
    if lifecycle is None:
        return {
            "status": "not_measured",
            "reason": "Provide VM creation/deletion timestamps and documented rates; controller/request timings are not billed GPU time.",
        }
    items = lifecycle["vms"]
    if not items or len({x["name"] for x in items}) != len(items):
        raise ValueError("unique_vm_lifetimes_required")
    rows = []
    for item in items:
        numbers = [
            item[k] for k in ("created_at_unix", "deleted_at_unix", "usd_per_hour")
        ]
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in numbers
        ):
            raise ValueError("finite_nonnegative_lifetime_and_rate_required")
        start, end, rate = numbers
        if end < start or not item.get("rate_source"):
            raise ValueError("invalid_lifetime_or_missing_rate_source")
        rows.append(
            {
                "name": item["name"],
                "vm_seconds": end - start,
                "estimated_compute_usd": (end - start) * rate / 3600,
                "rate_source": item["rate_source"],
            }
        )
    other = lifecycle.get("other_cost_usd", 0)
    if type(other) not in (int, float) or not math.isfinite(other) or other < 0:
        raise ValueError("invalid_other_cost")
    total = sum(x["estimated_compute_usd"] for x in rows) + other
    return {
        "status": "estimate_from_recorded_vm_lifetimes_not_invoice",
        "vms": rows,
        "other_cost_usd": other,
        "total_usd": total,
        "all_in_usd_per_completed_user": total / completed_users
        if completed_users
        else None,
        "all_in_usd_per_completed_ranking": total / completed_rankings
        if completed_rankings
        else None,
        "scope": "Includes startup, idle time, failed work and evaluation calls in VM lifetimes. Per-ranking division is pilot amortization, not steady-state serving cost. Disk/network/registry costs must be supplied in other_cost_usd; zero means not included.",
    }


def summarize(report, lifecycle=None):
    cases = report["cases"]
    cloud = report.get("cloud_measurements", {})
    conditions = list(CONDITIONS)
    timings = {}
    for c in conditions:
        rows = [r.get("conditions", {}).get(c, {}) for r in cases]
        good = [r for r in rows if r.get("ok")]
        timings[c] = {
            "attempted_cases": len(rows),
            "successful_cases": len(good),
            "failed_or_missing_cases": len(rows) - len(good),
            **{
                k: distribution([r[k] for r in good if k in r])
                for k in ("retrieval_seconds", "ranking_seconds", "seconds")
            },
        }
    records = [a for r in cases for a in r.get("inference_attempts", [])]
    stages = inference_summary(records)
    completed_users = sum(
        bool(r.get("conditions"))
        and all(r.get("conditions", {}).get(c, {}).get("ok") for c in CONDITIONS)
        and not r.get("errors")
        for r in cases
    )
    completed_rankings = sum(x["successful_cases"] for x in timings.values())
    allocations = [r.get("storage", {}).get("disk_bytes") for r in cases]
    allocations = [x for x in allocations if x is not None]
    per_condition_storage = {}
    for c in conditions:
        rows = [r.get("view_storage", {}).get(c, {}) for r in cases]
        per_condition_storage[c] = {
            k: distribution([v[k] for v in rows if k in v])
            for k in (
                "serialized_bytes",
                "reserved_view_bytes",
                "view_frame_bytes",
                "view_wrapper_bytes",
                "view_padding_and_encryption_bytes",
            )
        }
    services = cloud.get("services", {})
    rpc = dict(cloud.get("controller_rpc", {}))
    for role, service in services.items():
        if "outbound_peer_rpc" in service:
            rpc[role + "_to_peer"] = service["outbound_peer_rpc"]
    return {
        "measurement_version": 1,
        "evidence_mode": "live"
        if cases and all(c.get("model_mode") == "live" for c in cases)
        else "fixture_or_unspecified_not_quality_or_cloud_performance_evidence",
        "cases": len(cases),
        "completed_users": completed_users,
        "completed_rankings": completed_rankings,
        "latency_seconds_by_condition": timings,
        "builder_phase_seconds": {
            k: distribution(
                [r["seconds"][k] for r in cases if k in r.get("seconds", {})]
            )
            for k in ("memory", "views", "total")
        },
        "batch_update_seconds": distribution(
            [b["seconds"] for r in cases for b in r.get("batch_measurements", [])]
        ),
        "candidate_features_seconds": distribution(
            [
                r["candidate_features_seconds"]
                for r in cases
                if "candidate_features_seconds" in r
            ]
        ),
        "inference_by_stage_excluding_warmup": stages,
        "startup_and_service_totals": services,
        "controller_seconds": cloud.get("controller_seconds", {}),
        "communication_by_outbound_link": rpc,
        "view_sizes_and_transfer_by_condition": per_condition_storage,
        "storage": {
            "shared_tree_allocation_bytes_max": max(allocations)
            if allocations
            else None,
            "case_interval_totals": {
                k: sum(r.get("storage", {}).get(k, 0) for r in cases)
                for k in (
                    "logical_accesses",
                    "physical_io_bytes",
                    "scheduled_slots",
                    "dummy_slots",
                    "dummy_slot_io_bytes",
                    "view_block_accesses",
                    "padding_block_accesses",
                    "written_json_bytes",
                    "written_reserved_bytes",
                )
            },
            "cases_with_storage_measurements": sum("storage" in r for r in cases),
            "scope": "Shared allocation counted once across users and four conditions. Case deltas cover case intervals only; service snapshots include between-case work. Dummy-slot I/O is a subset of total I/O; padding_block_accesses counts padding within successful real operations. Written byte totals count repeated writes, not unique allocated storage. Counters reset on process restore.",
        },
        "cost": estimate_cost(lifecycle, completed_users, completed_rankings),
        "limitations": [
            "Latency samples include n; a five-user pilot cannot establish production p95 or throughput.",
            "No GPU kernel utilization or idle GPU time measured. Model request time is not GPU busy time.",
            "RPC is encrypted but variable-sized and unpaced. View frames are padded; device cover-traffic tests are a separate local experiment.",
            "HTTP body byte counts are not packet captures or billed network bytes. Telemetry collection excludes its own response from the remote snapshot.",
            "Stage and wall-clock times overlap; do not sum them into end-to-end latency.",
            "Storage I/O counts bytes at the store API; OS caching means these are not physical SSD traffic measurements.",
            "Attacker calls are evaluation-only; inference_summary identifies them separately. Failed requests may lack completion usage.",
            "These measurements do not prove semantic privacy, anonymity, side-channel resistance, or TEE-only overhead.",
        ],
    }


def write_report(value, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overheads.json").write_text(json.dumps(value, indent=2) + "\n")
    lines = [
        "# Bento overhead report",
        "",
        f"Evidence: **{value['evidence_mode']}**.",
        "",
        f"Completed users: {value['completed_users']}/{value['cases']}; successful rankings: {value['completed_rankings']}.",
        "",
        "| Condition | Successful cases | Median retrieval (s) | Median rank (s) | Median retrieval + rank (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in value["latency_seconds_by_condition"].items():

        def median(key, row=row):
            v = row[key]["median"]
            return "not measured" if v is None else f"{v:.4f}"

        lines.append(
            f"| {name} | {row['successful_cases']}/{row['attempted_cases']} | {median('retrieval_seconds')} | {median('ranking_seconds')} | {median('seconds')} |"
        )
    lines += [
        "",
        "## Inference (experiment only; excludes startup warmup)",
        "",
        "| Stage | Attempts | Failed | Request seconds | Reported output tokens | Usage coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in value["inference_by_stage_excluding_warmup"].items():
        lines.append(
            f"| {name} | {row['attempts']} | {row['failed_attempts']} | {row['request_seconds']['total']:.4f} | {row['reported_completion_tokens']} | {row['attempts_with_completion_usage']}/{row['attempts']} |"
        )
    lines += [
        "",
        "## Storage",
        "",
        f"Shared allocated tree: {value['storage']['shared_tree_allocation_bytes_max']} bytes (counted once).",
        "",
        "```json",
        json.dumps(value["storage"]["case_interval_totals"], indent=2),
        "```",
        "",
        "## View serialization and transfer",
        "",
        "| Condition | Mean JSON bytes | Mean reserved bytes | Mean encrypted frame bytes |",
        "|---|---:|---:|---:|",
    ]
    for name, row in value["view_sizes_and_transfer_by_condition"].items():

        def mean(k, row=row):
            v = row[k]
            return f"{v['total'] / v['n']:.1f}" if v["n"] else "not measured"

        lines.append(
            f"| {name} | {mean('serialized_bytes')} | {mean('reserved_view_bytes')} | {mean('view_frame_bytes')} |"
        )
    lines += [
        "",
        "## Startup (per service)",
        "",
        "| Service | Phase | Seconds |",
        "|---|---|---:|",
    ]
    for role, service in value["startup_and_service_totals"].items():
        for phase, seconds in service.get("startup_phase_seconds", {}).items():
            lines.append(f"| {role} | {phase} | {seconds:.4f} |")
    lines += [
        "",
        "## Communication (outbound client accounting)",
        "",
        "| Link | Phase | Requests | Request body bytes | Response body bytes | Missing responses |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for link, stats in value["communication_by_outbound_link"].items():
        for phase, row in stats.get("phases", {}).items():
            lines.append(
                f"| {link} | {phase} | {row['requests']} | {row['request_body_bytes']} | {row['response_body_bytes']} | {row['missing_responses']} |"
            )
    lines += [
        "",
        "## Cost",
        "",
        "```json",
        json.dumps(value["cost"], indent=2),
        "```",
        "",
        "## Measurement limits",
        "",
    ]
    lines += ["- " + x for x in value["limitations"]]
    (out / "OVERHEADS.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    write_report(
        summarize(
            json.loads(a.report.read_text()),
            json.loads(a.lifecycle.read_text()) if a.lifecycle else None,
        ),
        a.out,
    )


if __name__ == "__main__":
    main()
