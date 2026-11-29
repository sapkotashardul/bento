"""Local planning only. This module has no cloud or model client."""
import hashlib
import argparse
import json
from pathlib import Path

from .audit_amazon import ROOT


def summarize(config, root=ROOT):
    if not config["project"] or config["project"].startswith("YOUR_"):
        raise ValueError("configure_the_intended_project")
    if config["split"] != "dev" or config["users"] != 5:
        raise ValueError("initial_pilot_is_five_development_users")
    if config["max_simultaneous_gpu_vms"] != 2 or not 0 < config["max_run_hours"] <= 2:
        raise ValueError("initial_resource_limits")
    input_file = root / config["input_file"]
    digest = hashlib.sha256(input_file.read_bytes()).hexdigest()
    if digest != config["input_sha256"]:
        raise ValueError("dataset_changed")
    cases = json.loads(input_file.read_bytes())["cases"]
    dev = [c["case_id"] for c in cases if c["split"] == "dev"][:config["users"]]
    if len(dev) != config["users"]:
        raise ValueError("insufficient_development_users")
    hours = config["max_run_hours"]
    storage = config["storage"]
    estimate = {
        "two_gpu_vms": hours * config["max_simultaneous_gpu_vms"] * config["gpu"]["planning_rate_usd_per_hour"],
        "persistent_disks": storage["total_persistent_disk_gib"] * storage["usd_per_gib_hour"] * storage["budgeted_disk_hours"],
        "network_logging_other_allowance": config["network_logging_other_allowance_usd"],
    }
    total = sum(estimate.values())
    if not 0 < total <= config["allocated_first_run_usd"] <= config["authorized_total_usd"] - config["spent_by_this_work_usd"]:
        raise ValueError("budget_exceeded")
    calls = config["users"] * sum(config["max_calls_per_user"].values())
    attempts = calls * config["max_attempts_per_call"]
    blockers = [k for k, v in config["prelaunch_readiness"].items() if not v]
    blockers += [k for k in ("model_revision", "inference_image_digest", "frozen_schema_sha256", "frozen_prompts_sha256")
                 if not config[k]]
    if config["status"] != "ready":
        blockers.append("launch_status_not_ready")
    return {
        "purpose": "Local cost and call-count planning; this program cannot launch resources or invoke models.",
        "project": config["project"], "selected_dev_case_ids": dev,
        "budget_envelope_usd": {k: round(v, 4) for k, v in estimate.items()},
        "total_budget_envelope_usd": round(total, 2),
        "first_run_allocation_usd": config["allocated_first_run_usd"],
        "authorized_total_usd": config["authorized_total_usd"],
        "logical_call_cap": calls, "attempt_cap_including_retries": attempts,
        "generated_token_cap": attempts * config["max_new_tokens_per_attempt"],
        "launch_ready": not blockers, "unresolved": blockers,
        "limitations": ["Rates are planning allowances, not a billing hard cap.",
                        "Budget alerts do not stop resources. VM time limits and disk cleanup must be implemented and verified.",
                        "A VM restart resets a duration limit. Do not auto-restart or create replacements outside the recorded budget.",
                        "Inference throughput and actual cloud cost are unmeasured; no full-evaluation duration is asserted."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pilot.json")
    args = parser.parse_args()
    if not args.config.exists():
        parser.error("Copy pilot.example.json to pilot.json and configure it first. No cloud actions are taken.")
    config = json.loads(args.config.read_text())
    result = summarize(config)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/pilot-plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
