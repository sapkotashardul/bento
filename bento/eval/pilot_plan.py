"""Validate local pilot configuration and compute call/budget envelopes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .audit_amazon import ROOT

REQUIRED_PINS = (
    "model_revision",
    "inference_image_digest",
    "frozen_schema_sha256",
    "frozen_prompts_sha256",
)

REQUIRED_READINESS_CHECKS = (
    "data_validated",
    "storage_and_protocol_tests_pass",
    "end_to_end_services_tested",
    "attestation_verifier_implemented_and_tested",
    "gcloud_login_verified",
    "dedicated_service_identity_and_network_plan_ready",
    "runtime_limit_and_cleanup_script_tested",
)


def summarize(config: dict, root: Path = ROOT) -> dict:
    if not config.get("project") or str(config["project"]).startswith("YOUR_"):
        raise ValueError("configure_the_intended_project")
    if config.get("split") != "dev" or config.get("users") != 5:
        raise ValueError("initial_pilot_is_five_development_users")
    if config.get("max_simultaneous_gpu_vms") != 2 or not 0 < config.get("max_run_hours", 0) <= 2:
        raise ValueError("initial_resource_limits")

    input_file = root / config["input_file"]
    digest = hashlib.sha256(input_file.read_bytes()).hexdigest()
    if digest != config["input_sha256"]:
        raise ValueError("dataset_changed")

    cases = json.loads(input_file.read_bytes())["cases"]
    dev_ids = [case["case_id"] for case in cases if case["split"] == "dev"][: config["users"]]
    if len(dev_ids) != config["users"]:
        raise ValueError("insufficient_development_users")

    hours = config["max_run_hours"]
    storage = config["storage"]
    estimate = {
        "two_gpu_vms": hours * config["max_simultaneous_gpu_vms"] * config["gpu"]["planning_rate_usd_per_hour"],
        "persistent_disks": (
            storage["total_persistent_disk_gib"]
            * storage["usd_per_gib_hour"]
            * storage["budgeted_disk_hours"]
        ),
        "network_logging_other_allowance": config["network_logging_other_allowance_usd"],
    }
    total = sum(estimate.values())
    remaining_budget = config["authorized_total_usd"] - config["spent_by_this_work_usd"]
    if not 0 < total <= config["allocated_first_run_usd"] <= remaining_budget:
        raise ValueError("budget_exceeded")

    logical_calls = config["users"] * sum(config["max_calls_per_user"].values())
    max_attempts = logical_calls * config["max_attempts_per_call"]

    readiness = config.get("prelaunch_readiness")
    blockers: list[str] = []
    if type(readiness) is not dict:
        blockers.append("invalid_prelaunch_readiness")
        blockers.extend(REQUIRED_READINESS_CHECKS)
    else:
        for key in REQUIRED_READINESS_CHECKS:
            if readiness.get(key) is not True:
                blockers.append(key)
        for key, value in readiness.items():
            if key not in REQUIRED_READINESS_CHECKS and value is not True:
                blockers.append(key)

    for key in REQUIRED_PINS:
        value = config.get(key)
        if type(value) is not str or not value.strip():
            blockers.append(key)

    if config.get("status") != "ready":
        blockers.append("launch_status_not_ready")

    return {
        "project": config["project"],
        "selected_dev_case_ids": dev_ids,
        "budget_envelope_usd": {k: round(v, 4) for k, v in estimate.items()},
        "total_budget_envelope_usd": round(total, 2),
        "first_run_allocation_usd": config["allocated_first_run_usd"],
        "authorized_total_usd": config["authorized_total_usd"],
        "logical_call_cap": logical_calls,
        "attempt_cap_including_retries": max_attempts,
        "generated_token_cap": max_attempts * config["max_new_tokens_per_attempt"],
        "launch_ready": not blockers,
        "unresolved": blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pilot.json")
    args = parser.parse_args()
    if not args.config.exists():
        parser.error("Copy pilot.example.json to pilot.json and configure it first.")

    config = json.loads(args.config.read_text())
    result = summarize(config)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "pilot-plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
