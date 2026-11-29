"""Validate local pilot configuration and compute call/budget envelopes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def artifact_sha256(path: Path) -> str:
    """Hash a file, or a deterministic directory bundle including relative paths."""
    if path.is_symlink():
        raise ValueError("artifact_symlink")
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise ValueError("artifact_missing")
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError("artifact_empty")
    for file in files:
        if file.is_symlink():
            raise ValueError("artifact_symlink")
        name, content = file.relative_to(path).as_posix().encode(), file.read_bytes()
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(len(content).to_bytes(8, "big") + content)
    return digest.hexdigest()


def _number(value, name: str, *, positive: bool = False, integer: bool = False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid_numeric:{name}")
    if (integer and type(value) is not int) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid_numeric:{name}")
    return value


def summarize(config: dict, root: Path = ROOT) -> dict:
    for name in (
        "users",
        "max_simultaneous_gpu_vms",
        "max_attempts_per_call",
        "max_new_tokens_per_attempt",
    ):
        _number(config.get(name), name, positive=True, integer=True)
    for name in ("max_run_hours", "allocated_first_run_usd", "authorized_total_usd"):
        _number(config.get(name), name, positive=True)
    for name in ("spent_by_this_work_usd", "network_logging_other_allowance_usd"):
        _number(config.get(name), name)
    _number(config["gpu"].get("planning_rate_usd_per_hour"), "gpu_rate", positive=True)
    for name in (
        "total_persistent_disk_gib",
        "usd_per_gib_hour",
        "budgeted_disk_hours",
    ):
        _number(config["storage"].get(name), name, positive=True)
    if (
        not isinstance(config.get("max_calls_per_user"), dict)
        or not config["max_calls_per_user"]
    ):
        raise ValueError("call_limits_required")
    for name, value in config["max_calls_per_user"].items():
        _number(value, f"calls:{name}", integer=True)
    if not config.get("project") or str(config["project"]).startswith("YOUR_"):
        raise ValueError("configure_the_intended_project")
    if config.get("split") != "dev" or config.get("users") != 5:
        raise ValueError("initial_pilot_is_five_development_users")
    if (
        config.get("max_simultaneous_gpu_vms") != 2
        or not 0 < config.get("max_run_hours", 0) <= 2
    ):
        raise ValueError("initial_resource_limits")

    input_file = root / config["input_file"]
    digest = hashlib.sha256(input_file.read_bytes()).hexdigest()
    if digest != config["input_sha256"]:
        raise ValueError("dataset_changed")

    cases = json.loads(input_file.read_bytes())["cases"]
    dev_ids = [case["case_id"] for case in cases if case["split"] == "dev"][
        : config["users"]
    ]
    if len(dev_ids) != config["users"]:
        raise ValueError("insufficient_development_users")

    hours = config["max_run_hours"]
    storage = config["storage"]
    estimate = {
        "two_gpu_vms": hours
        * config["max_simultaneous_gpu_vms"]
        * config["gpu"]["planning_rate_usd_per_hour"],
        "persistent_disks": (
            storage["total_persistent_disk_gib"]
            * storage["usd_per_gib_hour"]
            * storage["budgeted_disk_hours"]
        ),
        "network_logging_other_allowance": config[
            "network_logging_other_allowance_usd"
        ],
    }
    total = sum(estimate.values())
    remaining_budget = config["authorized_total_usd"] - config["spent_by_this_work_usd"]
    if not 0 < total <= config["allocated_first_run_usd"] <= remaining_budget:
        raise ValueError("budget_exceeded")

    per_case = config.get("max_calls_by_case")
    if per_case is not None:
        if type(per_case) is not dict or set(per_case) != set(dev_ids):
            raise ValueError("call_limits_case_mismatch")
        for ident, value in per_case.items():
            _number(value, f"calls:{ident}", positive=True, integer=True)
        logical_calls = sum(per_case.values())
    else:
        logical_calls = config["users"] * sum(config["max_calls_per_user"].values())
    bootstrap = config.get("bootstrap_logical_calls", 0)
    _number(bootstrap, "bootstrap_logical_calls", integer=True)
    logical_calls += bootstrap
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

    for field, pin in (
        ("schema_file", "frozen_schema_sha256"),
        ("prompts_dir", "frozen_prompts_sha256"),
    ):
        try:
            if not config.get(field) or artifact_sha256(
                root / config[field]
            ) != config.get(pin):
                blockers.append(f"artifact_mismatch:{field}")
        except (ValueError, OSError, TypeError):
            blockers.append(f"artifact_mismatch:{field}")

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
        "bootstrap_logical_calls": bootstrap,
        "attempt_cap_including_retries": max_attempts,
        "generated_token_cap": max_attempts * config["max_new_tokens_per_attempt"],
        "launch_ready": not blockers,
        "unresolved": blockers,
        "scope": "Planning only; does not provision resources or enforce a billing cap.",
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
